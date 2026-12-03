from .inference_threads import preserve_cpu_threads

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import torch
import threading
import time
from datetime import datetime
from collections import deque
import hashlib
import logging
import sqlite3
from pathlib import Path
from uuid import uuid4
from math import isfinite

from .centroid_tracker import CentroidTracker
from .line_counter import LineCounter
from .posture_classifier import PostureClassifier
from .face_processor import FaceProcessor
from .zone_events import ZoneDwell
from .zone_analyzer import IDRelinker, ZoneAnalyzer
from .alert_system import AlertSystem
from .email_notifications import EmailNotifications
from .fall_alerts import RecentFallAlerts
from .hardhat_detector import HardhatDetector
from .person_detection import detect_people_in_tiles
from .ppe_detector import (
    PPEDetector, add_hardhat_fallback, associate_evidence, confirm_hardhat_evidence,
    validate_crop_limit, validate_image_size,
)
from .risk_scorer import RiskScorer            # FIX #2 — wire RiskScorer
from .config_loader import get_config          # FIX #3 — load config.yaml

logger = logging.getLogger(__name__)

class Enhanced2A2SDetector:
    """Main enhanced surveillance system with accurate detection"""
    
    def __init__(self, cap, camera_id: str = "cam_01", *, alert_path=None,
                 enable_notifications=True, replay=False, device=None,
                 person_image_size=None, ppe_image_size=None, ppe_worker_crops=None,
                 hardhat_model=None, person_tile_fallback=None, fall_only_crops=None, hardhat_fallback=None,
                 hardhat_tile_confidence=None, hardhat_worker_confidence=None):
        self.cap = cap

        # FIX #3 — load per-camera config instead of hardcoded constants
        cfg = get_config(camera_id)
        self.camera_id = camera_id
        self.device = cfg.get('device', 'cpu') if device is None else device
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was configured but is unavailable')

        self.person_image_size = validate_image_size(
            cfg.get("person_image_size", 640) if person_image_size is None else person_image_size,
            "Person model",
        )

        self.person_tile_fallback = (
            cfg.get("person_tile_fallback", False) if person_tile_fallback is None else person_tile_fallback
        )
        if type(self.person_tile_fallback) is not bool:
            raise ValueError("person_tile_fallback must be true or false")

        # Core components
        self.yolo_model = None
        self.tracker = CentroidTracker(max_disappeared=50, max_distance=120)
        self.posture_classifier = PostureClassifier()
        self.face_processor = FaceProcessor()
        clock = (lambda: self.frame_count / self.fps) if replay else time.monotonic
        self.alert_system = AlertSystem(log_file=alert_path or cfg["alert_logging"]["log_file"],
                                        camera_id=camera_id, clock=clock)
        self.ppe_worker_crops = validate_crop_limit(
            cfg["ppe_detection"].get("worker_crops", 0) if ppe_worker_crops is None else ppe_worker_crops
        )
        self.fall_only_crops = (
            cfg["ppe_detection"].get("fall_only_crops", False) if fall_only_crops is None else fall_only_crops
        )
        if type(self.fall_only_crops) is not bool:
            raise ValueError("fall_only_crops must be true or false")
        self.ppe_detector = PPEDetector(             # FIX #2 — wire PPEDetector
            confidence_threshold=cfg['ppe_detection']['confidence_threshold'],
            model_path=cfg['ppe_detection']['model_path'],
            alert_classes=cfg['ppe_detection']['alert_classes'],
            device=self.device,
            image_size=cfg['ppe_detection'].get('image_size', 640) if ppe_image_size is None else ppe_image_size,
        )
        hardhat_path = cfg["ppe_detection"].get("hardhat_model_path") if hardhat_model is None else hardhat_model
        tile_confidence = (cfg["ppe_detection"].get("hardhat_tile_confidence")
                           if hardhat_tile_confidence is None else hardhat_tile_confidence)
        worker_confidence = (cfg["ppe_detection"].get("hardhat_worker_confidence")
                             if hardhat_worker_confidence is None else hardhat_worker_confidence)
        if (tile_confidence is not None or worker_confidence is not None) and not hardhat_path:
            raise ValueError("Hard-hat crops require a primary hard-hat ONNX model")
        self.hardhat_detector = HardhatDetector(
            hardhat_path, self.ppe_detector.confidence_threshold, tile_confidence=tile_confidence,
            worker_confidence=worker_confidence,
        ) if hardhat_path else None
        fallback_path = cfg["ppe_detection"].get("hardhat_fallback_path") if hardhat_fallback is None else hardhat_fallback
        if fallback_path and (not hardhat_path or Path(fallback_path).resolve() == Path(hardhat_path).resolve()):
            raise ValueError("Hard-hat fallback needs a different ONNX file from the primary hard-hat model")
        self.hardhat_fallback = (
            HardhatDetector(fallback_path, self.ppe_detector.confidence_threshold)
            if fallback_path else None
        )
        self.risk_scorer = RiskScorer(config=cfg)    # FIX #2 — wire RiskScorer

        # FIX #11 — dedicated lock so stats reads/writes are thread-safe
        self._stats_lock = threading.Lock()
        self._processing_lock = threading.RLock()

        # Threading
        self.running = False
        self._stop = threading.Event()
        self.reconnecting = False
        self.processing_failed = False
        self.detection_thread = None
        self._frame_lock = threading.Lock()
        self._published_frames = deque(maxlen=600)
        
        # Frame management
        self.last_frame_at = None
        self.export_jpeg = None
        self.export_frame = None
        self.frame_width = 1280
        self.frame_height = 720
        
        # Zone analytics
        self.zone_analyzer = ZoneAnalyzer(self.frame_width, self.frame_height)

        # Line counter for entry/exit
        line_y = self.frame_height // 2
        self.line_counter = LineCounter((100, line_y), (self.frame_width - 100, line_y))

        # Frame tracking for video timestamps
        self.frame_count = 0
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) if cap else 30.0
        if not isfinite(self.fps) or self.fps <= 0:
            self.fps = 30.0

        # FIX #3 — read thresholds and detection settings from config
        self.crowd_threshold = cfg.get('crowd_threshold', 5)
        self.inactivity_threshold = cfg.get('inactivity_threshold', 120)  # seconds of VIDEO time
        self.confidence_threshold = float(cfg.get('confidence_threshold', 0.35))
        self.person_class_id = int(cfg.get('person_class_id', 0))
        proximity = cfg['machinery_proximity']
        self.machine_classes = proximity['machinery_classes']
        self.meters_per_pixel = proximity.get('meters_per_pixel')
        self.blur_faces = True
        self.pixelated_preview = False
        self.show_poses = True
        self.show_zones = False
        self.show_line_counter = True
        
        # Statistics (JSON serializable)
        self.stats = {
            'total_detections': 0,
            'current_people_count': 0,
            'entry_count': 0,
            'exit_count': 0,
            'crowd_alerts': 0,
            'inactivity_alerts': 0
        }

        # Pose cache — avoids running MediaPipe on every person every frame (perf)
        self._pose_cache: dict = {}
        self.ppe_frames = {}
        self.recent_falls = RecentFallAlerts()
        self.hardhat_observations = {}
        self.ppe_threshold = cfg['ppe_detection']['min_consec_frames']
        self.fall_threshold = cfg['fall_detection']['min_consec_frames']
        self.stationary_since = {}
        self.incidents = None
        self.set_zone(cfg["zone_intrusion"])
        self.profile = None
        
        # Initialize
        self.initialize_models()
        model_path = Path(str(getattr(self.yolo_model, "ckpt_path", "")))
        self.model_version = model_path.name
        if model_path.is_file():
            with model_path.open("rb") as checkpoint:
                self.model_version += " · " + hashlib.file_digest(checkpoint, "sha256").hexdigest()[:12]
        if enable_notifications:
            self.alert_system.notifications = EmailNotifications.from_environment()
        
    def set_zone(self, settings):
        with self._processing_lock:
            self._finish_incident_capture()
            self.zone_settings = settings
            self.zone_dwell = ZoneDwell(settings)
            self.active_breaches = set()

    def _finish_incident_capture(self):
        if self.incidents:
            try:
                self.incidents.end_capture()
            except (OSError, sqlite3.Error):
                logger.exception("Could not finalize incident evidence")

    def initialize_models(self):
        """Initialize YOLO model using config if available"""
        try:
            import os
            cfg = get_config(self.camera_id)
            model_path = cfg.get('model_path', 'yolov8s.pt' if os.path.exists('yolov8s.pt') else 'yolov8n.pt')
            self.yolo_model = YOLO(model_path)
            preserve_cpu_threads(self.yolo_model)
            self.yolo_model.to(self.device)
            logger.info(f"YOLO model loaded successfully ({model_path})")
        except Exception as e:
            raise RuntimeError("Unable to load person detection model") from e
    
    def start_detection(self):
        """Start detection in separate thread"""
        if not self.running:
            if self.detection_thread and self.detection_thread.is_alive():
                raise RuntimeError("Camera worker is still stopping")
            self._stop.clear()
            self.reconnecting = False
            self.processing_failed = False
            with self._frame_lock:
                self.last_frame_at = None
                self.export_jpeg = None
                self._published_frames.clear()
            if hasattr(self.cap, "start"):
                self.cap.start()
            self.running = True
            self.detection_thread = threading.Thread(target=self.detection_loop)
            self.detection_thread.daemon = True
            self.detection_thread.start()
            logger.info("Enhanced 2A2S Detection started")
    
    def stop_detection(self):
        """Stop detection"""
        self.running = False
        self._stop.set()
        if self.detection_thread and self.detection_thread.is_alive():
            self.detection_thread.join(timeout=5)
            if self.detection_thread.is_alive():
                raise RuntimeError("Camera worker is still stopping")
        self._reset_observations()
        if hasattr(self.cap, "stop"):
            self.cap.stop()
        elif getattr(self.cap, "recorded", None) is False:
            self.cap.release()
        logger.info("Detection stopped")
    
    def _reset_observations(self):
        with self._processing_lock:
            next_id = self.tracker.next_object_id
            self.tracker = CentroidTracker(max_disappeared=50, max_distance=120)
            self.tracker.next_object_id = next_id
            self.stationary_since.clear()
            self.zone_dwell.history.clear()
            self.active_breaches.clear()
            self._finish_incident_capture()
            self.ppe_frames.clear()
            self.recent_falls.clear()
            self.hardhat_observations.clear()
            self._pose_cache.clear()
            self.line_counter.object_states.clear()
            self.line_counter._last_direction.clear()
            self.zone_analyzer.relinker = IDRelinker()
            self.frame_count = 0
            with self._stats_lock:
                self.stats['current_people_count'] = 0
            with self._frame_lock:
                self.export_frame = None
                self.export_jpeg = None

    def detection_loop(self):
        consecutive_errors = 0
        retry_delay = 0.25
        live = getattr(self.cap, 'recorded', None) is False

        while self.running:
            try:
                ret, frame = self.cap.read()
                if self._stop.is_set():
                    break
                if not ret:
                    if not self.reconnecting:
                        self.reconnecting = True
                        with self._frame_lock:
                            self.last_frame_at = None
                            self.export_jpeg = None
                        self._reset_observations()
                    if not hasattr(self.cap, 'recorded'):
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._stop.wait(retry_delay if live else 0.1)
                    retry_delay = min(4, retry_delay * 2)
                    continue
                retry_delay = 0.25

                # Resize frame
                frame = cv2.resize(frame, (self.frame_width, self.frame_height))

                # Process frame
                with self._processing_lock:
                    observed_at = getattr(self.cap, "last_capture_time", None) if live else None
                    processed_frame = self.process_frame(frame, observed_at)
                self.frame_count += 1
                
                if self._stop.is_set():
                    break
                encoded, jpeg = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not encoded:
                    raise RuntimeError('Failed to encode camera frame')
                consecutive_errors = 0
                with self._frame_lock:
                    self.export_frame = processed_frame
                    self.export_jpeg = jpeg.tobytes()
                    published = time.monotonic()
                    self.last_frame_at = observed_at if observed_at is not None else published
                    self._published_frames.append(published)
                    self.reconnecting = False
                    self.processing_failed = False
                
                # FIX #8 — removed time.sleep(0.033) from detection loop.
                # YOLO inference naturally throttles speed; sleeping here AND in
                # generate_frames() was doubling latency to ~60 ms per frame.
                
            except Exception:
                logger.exception("Detection pipeline failed to process a frame")
                with self._frame_lock:
                    self.processing_failed = True
                    self.last_frame_at = None
                    self.export_jpeg = None
                    self.export_frame = None
                self.ppe_frames.clear()
                self.hardhat_observations.clear()
                consecutive_errors += 1
                if consecutive_errors >= 10:
                    self.running = False
                    self._reset_observations()
                    if hasattr(self.cap, "stop"):
                        self.cap.stop()
                    break
                self._stop.wait(1)
    
    def process_frame(self, frame, video_time=None):
        """Process single frame with all detection and analysis"""
        # FIX #9 — use video_time (frame_count / fps) throughout for consistency
        if video_time is None:
            video_time = self.frame_count / self.fps
        timestamp = datetime.now()

        inference_frame = frame.copy()
        if self.pixelated_preview:
            mosaic = cv2.resize(inference_frame, (80, 45), interpolation=cv2.INTER_AREA)
            frame = cv2.resize(mosaic, (self.frame_width, self.frame_height), interpolation=cv2.INTER_NEAREST)
        start = time.perf_counter()
        results = self.yolo_model(inference_frame, imgsz=self.person_image_size, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        confident = detections.confidence >= self.confidence_threshold
        people = (detections.class_id == self.person_class_id) & confident
        person_boxes = detections.xyxy[people].astype(int).tolist()
        if not person_boxes and self.person_tile_fallback:
            person_boxes = detect_people_in_tiles(
                inference_frame, self.yolo_model, self.person_image_size,
                self.person_class_id, self.confidence_threshold,
            )
        person_time = time.perf_counter() - start
        machine_mask = np.isin(detections.class_id, self.machine_classes) & confident
        machines = [((x1 + x2) / 2, y2) for x1, _, x2, y2 in detections.xyxy[machine_mask]]
        # Run both models before updating tracking and alert state.
        start = time.perf_counter()
        ppe_alerts, ppe_frame = self.ppe_detector.process_frame(
            inference_frame if self.pixelated_preview else frame,
            annotate=not self.pixelated_preview, raise_on_error=True,
        )
        if self.ppe_worker_crops:
            # Keep the extra inference budget bounded even in crowded scenes.
            selected = sorted(person_boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
            ppe_alerts.extend(self.ppe_detector.detect_worker_crops(
                inference_frame, selected[:self.ppe_worker_crops],
                fall_only=self.fall_only_crops,
            ))
        if self.hardhat_detector is not None and person_boxes:
            ppe_alerts.extend(self.hardhat_detector.detect(inference_frame, person_boxes))
        if not self.pixelated_preview:
            frame = ppe_frame
        ppe_time = time.perf_counter() - start
        with self._stats_lock:
            self.stats['total_detections'] += len(person_boxes)

        # 2. Update tracker
        objects_info = self.tracker.update(person_boxes)
        centers = {int(key): info['centroid'] for key, info in objects_info.items()}
        zone_events = self.zone_dwell.update(centers, self.frame_width, self.frame_height, video_time)
        breaches = {track for track, (_, _, breached) in zone_events.items() if breached}
        hidden_tracks = self.zone_dwell.history.keys() - zone_events.keys()
        self.active_breaches.intersection_update(breaches | hidden_tracks)
        incident_alerts = []
        zone = self.zone_settings
        for track in sorted(breaches - self.active_breaches):
            dwell, frames, _ = zone_events[track]
            name = zone.get("name", "Danger zone")
            try:
                event = self.alert_system.log_alert(
                    "zone_intrusion", f"Track {track} stayed in {name} for {dwell:.2f} seconds",
                    person_id=str(track), duration_video_sec=dwell, consec_frames=frames,
                    frame_reference=self.frame_count,
                    extra={"zone": zone, "model": self.model_version,
                           "incident_id": uuid4().hex if self.incidents else None},
                )
            except OSError:
                logger.exception("Could not save a zone alert")
            else:
                self.active_breaches.add(track)
                incident_alerts.append(event)
        for cache in (self.stationary_since, self._pose_cache):
            for key in set(cache) - centers.keys():
                del cache[key]
        with self._stats_lock:                           # FIX #11 — thread-safe write
            self.stats['current_people_count'] = len(objects_info)
        
        pose_time = 0.0
        confirmations = {}
        evidence = associate_evidence(ppe_alerts, objects_info)
        if self.hardhat_fallback is not None:
            add_hardhat_fallback(evidence, objects_info, inference_frame, self.hardhat_fallback)
        if self.hardhat_detector is not None:
            hardhats = {key for key in evidence if key[1] == "no-hardhat"}
            self.hardhat_observations = confirm_hardhat_evidence(
                self.hardhat_observations, self.frame_count, hardhats, self.ppe_threshold,
            )
        for key, event in evidence.items():
            person_id, _ = key
            count = self.ppe_frames.get(key, 0) + 1
            confirmations[key] = count
            threshold = self.fall_threshold if event['type'] == 'possible_fall' else self.ppe_threshold
            extra = {"detection_class": event["class"], "evidence_view": event.get("view", "full_frame")}
            if key in self.hardhat_observations:
                frames = self.hardhat_observations[key]
                extra.update(evidence_observations=len(frames), evidence_window_frames=frames[-1] - frames[0] + 1)
                confirmed = len(frames) >= threshold
            else:
                confirmed = count >= threshold
            if confirmed:
                fall = event["type"] == "possible_fall"
                if fall and self.recent_falls.is_duplicate(person_id, objects_info, video_time):
                    continue
                recorded = self.alert_system.fire(
                    event['type'], event['message'], person_id=person_id, scope=key,
                    confidence=event['confidence'], consec_frames=count,
                    frame_reference=self.frame_count, extra=extra,
                )
                if fall and recorded:
                    self.recent_falls.record(person_id, objects_info[person_id]["bbox"], video_time)
        self.ppe_frames = confirmations

        # 5. Draw tracking information with bounding boxes and IDs
        for obj_id_str, info in objects_info.items():
            try:
                obj_id = int(obj_id_str)
                centroid = info['centroid']
                bbox = info['bbox']
                
                # Draw bounding box
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw centroid
                cv2.circle(frame, (int(centroid[0]), int(centroid[1])), 5, (0, 255, 0), -1)
                
                # Draw ID label with background
                label = f"ID: {obj_id}"
                (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + label_width + 10, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1 + 5, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # Draw trail
                positions = info['positions_history']
                if len(positions) > 1:
                    for i in range(1, len(positions)):
                        pt1 = tuple(map(int, positions[i-1]))
                        pt2 = tuple(map(int, positions[i]))
                        cv2.line(frame, pt1, pt2, (255, 0, 0), 2)
                
                # 6. Pose estimation — cached so MediaPipe only runs every 3 frames per person
                if self.show_poses:
                    if self.frame_count % 3 == 0:
                        start = time.perf_counter()
                        posture, _ = self.posture_classifier.classify_posture(inference_frame, bbox)
                        pose_time += time.perf_counter() - start
                        self._pose_cache[obj_id] = posture
                    posture = self._pose_cache.get(obj_id, "Unknown")
                    cv2.putText(frame, posture, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # 7. Risk score display (FIX #2 — RiskScorer now wired)
                dwell, _, breach = zone_events.get(obj_id, (0.0, 0, False))
                if dwell or breach:
                    cv2.putText(frame, f"Zone {dwell:.1f}/{self.zone_dwell.seconds:g}s",
                                (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (65, 220, 255), 2)
                proximity_m = None
                if machines and self.meters_per_pixel:
                    foot = np.array([(x1 + x2) / 2, y2])
                    proximity_m = min(np.linalg.norm(foot - m) for m in machines) * self.meters_per_pixel
                risk_result = self.risk_scorer.compute_labeled(
                    dwell_sec=dwell,
                    proximity_m=proximity_m,
                    hour=timestamp.hour,
                )
                risk_label = risk_result['risk_label']
                risk_color = {
                    'CRITICAL': (0, 0, 255), 'HIGH': (0, 100, 255),
                    'MEDIUM': (0, 165, 255), 'LOW': (0, 255, 0),
                }.get(risk_label, (255, 255, 255))
                cv2.putText(frame, f"Risk:{risk_label}", (x1, y2 + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, risk_color, 2)

                # FIX #9 — Check for inactivity using video_time, not wall-clock
                if not info['is_stationary']:
                    self.stationary_since.pop(obj_id, None)
                else:
                    stationary_duration = video_time - self.stationary_since.setdefault(obj_id, video_time)
                    # video_time is in seconds from start of video
                    # We use frame_count / fps as a proxy for "video seconds elapsed since stationary"
                    if stationary_duration >= self.inactivity_threshold:
                        cv2.putText(frame, "INACTIVE!", (int(centroid[0]) - 30, int(centroid[1]) + 60), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                        if self.alert_system.fire('inactivity',
                                                  f'Person {obj_id} stationary for {stationary_duration:.0f}s',
                                                  person_id=str(obj_id),
                                                  frame_reference=self.frame_count):
                            with self._stats_lock:   # FIX #11
                                self.stats['inactivity_alerts'] += 1
                            
            except Exception as e:
                logger.error(f"Error processing object {obj_id_str}: {e}")
                continue
        
        # 8. Update line counter
        self.line_counter.update(objects_info)
        with self._stats_lock:                          # FIX #11
            self.stats['entry_count'] = self.line_counter.entry_count
            self.stats['exit_count'] = self.line_counter.exit_count
        
        # Draw counting line
        if self.show_line_counter:
            cv2.line(frame, self.line_counter.line_start, self.line_counter.line_end, (255, 255, 0), 3)
            cv2.putText(frame, f"Entry: {self.line_counter.entry_count} | Exit: {self.line_counter.exit_count}", 
                      (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # 9. Zone analysis and heatmap
        current_zones = self.zone_analyzer.update_zones(objects_info, video_time)
        if self.show_zones:
            frame = self.zone_analyzer.get_heatmap_overlay(frame)
        
        # 10. Crowd detection
        if len(objects_info) >= self.crowd_threshold:
            cv2.putText(frame, f"CROWD DETECTED ({len(objects_info)} people)!", 
                      (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if self.alert_system.fire('crowd', f'{len(objects_info)} people detected',
                                      frame_reference=self.frame_count):
                with self._stats_lock:              # FIX #11
                    self.stats['crowd_alerts'] += 1
        
        if self.incidents:
            try:
                self.incidents.append(video_time, inference_frame, zone["danger_zone_norm"],
                                      objects_info, incident_alerts)
            except (OSError, sqlite3.Error):
                logger.exception("Could not save incident evidence")
        polygon = np.rint(self.zone_dwell.polygon * [self.frame_width, self.frame_height]).astype(np.int32)
        cv2.polylines(frame, [polygon], True, (65, 220, 255), 2)
        start = time.perf_counter()
        if self.blur_faces and not self.pixelated_preview:
            frame, _ = self.face_processor.process_faces(frame, blur_faces=True, source=inference_frame)
        if self.profile is not None:
            self.profile.append({"person_ms": person_time * 1000, "ppe_ms": ppe_time * 1000,
                                 "pose_ms": pose_time * 1000, "face_ms": (time.perf_counter() - start) * 1000})
        # 11. Add information overlay — FIX #4: use return value
        frame = self.add_info_overlay(frame, timestamp)
        
        return frame
    
    def add_info_overlay(self, frame, timestamp):
        """Add comprehensive information overlay. FIX #4 — returns modified frame."""
        try:
            # Background for stats
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, frame.shape[0]-220), (450, frame.shape[0]-10), (0, 0, 0), -1)
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            with self._stats_lock:                   # FIX #11 — safe read
                stats_snap = self.stats.copy()

            # Stats text
            y_offset = frame.shape[0] - 200
            cv2.putText(frame, f"Current People: {stats_snap['current_people_count']}", 
                      (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Entries: {stats_snap['entry_count']} | Exits: {stats_snap['exit_count']}", 
                      (15, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Crowd Alerts: {stats_snap['crowd_alerts']}", 
                      (15, y_offset + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Inactivity Alerts: {stats_snap['inactivity_alerts']}", 
                      (15, y_offset + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Total Detections: {stats_snap['total_detections']}", 
                      (15, y_offset + 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Timestamp
            cv2.putText(frame, timestamp.strftime("%Y-%m-%d %H:%M:%S"), 
                      (frame.shape[1] - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # System status
            status_color = (0, 255, 0) if self.running else (0, 0, 255)
            cv2.putText(frame, "SYSTEM: ACTIVE" if self.running else "SYSTEM: INACTIVE", 
                      (frame.shape[1] - 250, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            
            # Recent alerts — key may be 'alert_type' (new schema) or 'type' (legacy)
            recent_alerts = self.alert_system.get_recent_alerts(3)
            for i, alert in enumerate(recent_alerts):
                atype = alert.get('alert_type', alert.get('type', 'alert')).upper()
                alert_text = f"{atype}: {alert['message'][:30]}..."
                cv2.putText(frame, alert_text, (15, y_offset + 150 + i*20), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                          
        except Exception as e:
            logger.error(f"Error adding info overlay: {e}")

        # FIX #4 — must return the modified frame (was previously a void function)
        return frame
    
    def get_processing_fps(self):
        """Count successfully published frames over a trailing ten-second window."""
        cutoff = time.monotonic() - 10
        with self._frame_lock:
            if not self.running or len(self._published_frames) < 2:
                return None
            start = max(self._published_frames[0], cutoff)
            span = time.monotonic() - start
            count = sum(published > start for published in self._published_frames)
            return round(count / span, 2) if span > 0 else None

    def get_stream_jpeg(self, max_age=10):
        with self._frame_lock:
            if self.running and self.last_frame_at is not None and time.monotonic() - self.last_frame_at < max_age:
                return self.export_jpeg
            return None

    def get_export_frame(self):
        """Get current frame for web interface"""
        with self._frame_lock:
            return self.export_frame.copy() if self.export_frame is not None else None
    
    def update_parameters(self, params):
        """Update system parameters"""
        if not isinstance(params, dict):
            raise ValueError("Expected a JSON object")
        limits = {"crowd_threshold": (1, 50), "inactivity_threshold": (30, 3600)}
        switches = {"blur_faces", "show_poses", "show_zones", "show_line_counter"}
        for key, value in params.items():
            if key in limits:
                low, high = limits[key]
                if type(value) is not int or not low <= value <= high:
                    raise ValueError(f"{key} must be an integer from {low} to {high}")
            elif key not in switches or type(value) is not bool:
                raise ValueError(f"Invalid setting: {key}")
        with self._processing_lock:
            for key, value in params.items():
                setattr(self, key, value)

    def get_analytics_data(self):
        """Get current analytics data for API (JSON serializable). FIX #11 — thread-safe read."""
        try:
            with self._stats_lock:
                stats_snap = self.stats.copy()
            return {
                'stats': stats_snap,
                'current_objects': stats_snap['current_people_count'],
                'models': {'person': self.yolo_model is not None, 'ppe': self.ppe_detector.model_available,
                           'pose': getattr(self.posture_classifier, 'mp_available', False)},
                'zones': dict(self.zone_analyzer.zone_counts),
                'recent_alerts': self.alert_system.get_recent_alerts(5),
                'email_delivery': (self.alert_system.notifications.status()
                                   if self.alert_system.notifications else {'enabled': False}),
                'timestamp': datetime.now().isoformat(),
                'system_status': 'active' if self.running else 'inactive'
            }
        except Exception as e:
            logger.error(f"Error getting analytics data: {e}")
            return {'error': str(e)}
    
    def reset_statistics(self):
        with self._processing_lock:
            self._reset_statistics()

    def _reset_statistics(self):
        """Reset all statistics. FIX #11 — holds lock while resetting."""
        with self._stats_lock:
            self.stats = {
                'total_detections': 0,
                'current_people_count': 0,
                'entry_count': 0,
                'exit_count': 0,
                'crowd_alerts': 0,
                'inactivity_alerts': 0
            }
        self.line_counter.reset_counts()
        self.zone_analyzer.heatmap.fill(0)
        self.zone_analyzer.zone_counts.clear()
        self.alert_system.clear_recent()
        self._pose_cache.clear()
        logger.info("Statistics reset successfully")
    
    def cleanup(self):
        """Clean up resources"""
        self.stop_detection()
        if self.cap:
            self.cap.release()
        if getattr(self.posture_classifier, "mp_available", False):
            self.posture_classifier.detector.close()
