import cv2
from math import atan2, degrees, hypot, isfinite
import logging
import os

logger = logging.getLogger(__name__)

class PostureClassifier:
    """Estimate posture from visible, aspect-corrected MediaPipe landmarks."""
    
    def __init__(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            self.mp = mp
            # Ensure model path is correct relative to the project root
            model_path = os.path.join('weights', 'pose_landmarker_lite.task')
            if not os.path.exists(model_path):
                logger.error(f"MediaPipe pose landmarker model not found at {model_path}")
                self.mp_available = False
                return
                
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                output_segmentation_masks=False)
            self.detector = vision.PoseLandmarker.create_from_options(options)
            self.mp_available = True
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Tasks API: {e}")
            self.mp_available = False
        
    def classify_posture(self, image, bbox=None):
        """Classify posture from image region with improved accuracy"""
        if not getattr(self, 'mp_available', False):
            return "Unknown", None
            
        try:
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                # Add padding for better pose detection
                padding = 20
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image.shape[1], x2 + padding)
                y2 = min(image.shape[0], y2 + padding)
                roi = image[int(y1):int(y2), int(x1):int(x2)]
            else:
                roi = image
                
            if roi.size == 0:
                return "Unknown", None
                
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_roi)
            detection_result = self.detector.detect(mp_image)
            
            if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
                landmarks = detection_result.pose_landmarks[0]
                posture = self.analyze_pose_landmarks(landmarks, roi.shape[1] / roi.shape[0])
                return posture, landmarks
            else:
                return "Unknown", None
                
        except Exception as e:
            logger.error(f"Error in posture classification: {e}")
            return "Unknown", None
    
    @staticmethod
    def analyze_pose_landmarks(landmarks, aspect_ratio=1.0):
        if len(landmarks) < 29:
            return "Unknown"

        def point(index):
            landmark = landmarks[index]
            if (landmark.visibility is None or landmark.visibility < 0.6
                    or not 0 <= landmark.x <= 1 or not 0 <= landmark.y <= 1):
                return None
            return landmark.x * aspect_ratio, landmark.y

        def joint_angle(hip, knee, ankle):
            upper = (hip[0] - knee[0], hip[1] - knee[1])
            lower = (ankle[0] - knee[0], ankle[1] - knee[1])
            if min(hypot(*upper), hypot(*lower)) < 0.025:
                return None
            dot = upper[0] * lower[0] + upper[1] * lower[1]
            cross = upper[0] * lower[1] - upper[1] * lower[0]
            return degrees(atan2(abs(cross), dot))

        if not isfinite(aspect_ratio) or aspect_ratio <= 0:
            return "Unknown"
        votes = set()
        for side in (0, 1):
            shoulder, hip, knee, ankle = (point(index + side) for index in (11, 23, 25, 27))
            if None in (shoulder, hip, knee, ankle):
                continue
            dx, dy = hip[0] - shoulder[0], hip[1] - shoulder[1]
            if hypot(dx, dy) < 0.08:
                continue
            angle = joint_angle(hip, knee, ankle)
            if angle is None:
                continue
            torso_from_horizontal = degrees(atan2(abs(dy), abs(dx)))
            if torso_from_horizontal <= 25 and abs(ankle[1] - shoulder[1]) <= 0.2:
                votes.add("Lying")
            elif torso_from_horizontal >= 55 and shoulder[1] < hip[1]:
                if angle >= 155 and hip[1] < knee[1] < ankle[1]:
                    votes.add("Standing")
                elif 65 <= angle <= 125 and abs(knee[1] - hip[1]) <= 0.12 and ankle[1] > knee[1]:
                    votes.add("Sitting")
        return next(iter(votes)) if len(votes) == 1 else "Unknown"
