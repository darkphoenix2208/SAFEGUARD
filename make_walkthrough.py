"""Render a captioned portfolio walkthrough with evidence from the bundled clip."""
import base64
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate_zone import evaluate
from modules.enhanced_detector import Enhanced2A2SDetector
from modules.incidents import IncidentStore

SIZE = (1280, 720)
FPS = 20
INK = (246, 232, 219)
MUTED = (200, 176, 146)
ACCENT = (176, 230, 151)
BG = (34, 22, 14)


def text(image, label, x, y, size=.65, color=INK, weight=1):
    cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def card(chapter, title, subtitle):
    image = np.full((SIZE[1], SIZE[0], 3), BG, np.uint8)
    text(image, "SAFEGUARD AI  /  " + chapter, 60, 55, .65, ACCENT, 2)
    text(image, title, 60, 125, 1.35, INK, 2)
    text(image, subtitle, 60, 174, .62, MUTED)
    return image


def collect_evidence(directory):
    cap = cv2.VideoCapture("test1.mp4")
    detector = Enhanced2A2SDetector(cap, alert_path=directory / "alerts.jsonl",
                                  enable_notifications=False, replay=True)
    detector.pixelated_preview = True
    detector.incidents = IncidentStore(directory / "incidents.sqlite3")
    detector.set_zone({"name": "Demonstration zone", "version": "portfolio-demo",
                       "danger_zone_norm": [[0, 0], [1, 0], [1, 1], [0, 1]],
                       "dwell_threshold_sec": .2, "min_consec_frames": 8})
    try:
        for index in range(36):
            ok, frame = cap.read()
            if not ok:
                break
            detector.frame_count = index
            detector.process_frame(cv2.resize(frame, SIZE))
        detector.incidents.end_capture()
        incident = detector.incidents.list()[0]
        frames = detector.incidents.frames(incident["id"])
        detector.incidents.review(incident["id"], "confirmed", "Confirmed for the full-frame demonstration zone.")
        assert detector.incidents.list()[0]["verdict"] == "confirmed"
        return incident, frames
    finally:
        detector.cleanup()


def render(path, incident, samples):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("Could not initialize the video encoder")
    try:
        for i in range(FPS * 72):
            seconds = i / FPS
            if seconds < 8:
                screen = card("PORTFOLIO WALKTHROUGH", "From camera alert to review",
                              "Draw a boundary. See why a rule fired. Replay the evidence.")
                for number, label in enumerate(("Configure the zone", "Inspect the evidence", "Compare the rules"), 1):
                    y = 285 + 100 * (number - 1)
                    text(screen, f"0{number}", 80, y, 1, ACCENT, 2)
                    text(screen, label, 155, y, .98, INK, 2)
            elif seconds < 33:
                elapsed = seconds - 8
                screen = card("SIMULATED SCENARIO", "Draw the boundary and test the rule",
                              "Three scripted paths make the timing and dwell threshold easy to inspect.")
                left, top, right, bottom = 420, 275, 880, 520
                cv2.rectangle(screen, (90, 228), (1190, 610), (55, 42, 29), -1)
                cv2.rectangle(screen, (left, top), (right, bottom), (75, 182, 240), 3)
                text(screen, "RESTRICTED ZONE", left + 18, top + 28, .57, (75, 182, 240), 2)
                scene = min(2, int(elapsed / 8))
                phase = (elapsed - 8 * scene) / 8
                x = min(690 if scene == 2 else 1100, int(155 + phase*1060))
                y = 552 if scene == 0 else 420
                labels = ("Outside pass", "Brief crossing", "Sustained entry")
                hit = scene == 2 and phase >= .52
                cv2.circle(screen, (x, y), 17, (112, 141, 255) if hit else ACCENT, -1)
                text(screen, labels[scene] + ("  /  Alert fired" if hit else ""), 100, 655, .85, ACCENT, 2)
            elif seconds < 57:
                elapsed = seconds - 33
                screen = card("ACTUAL DETECTOR OUTPUT", "Open the incident and scrub the replay",
                              "Redacted frames from the bundled clip. Full-frame zone used for this demonstration.")
                trigger = next(index for index, frame in enumerate(samples) if frame["offset"] >= 0)
                position = min(len(samples)-1, trigger + int(elapsed) - 6)
                item = samples[max(0, position)]
                image = cv2.imdecode(np.frombuffer(base64.b64decode(item["image"]), np.uint8), cv2.IMREAD_COLOR)
                screen[221:581, 62:702] = image
                text(screen, f"Replay  {item['offset']:+.2f}s", 64, 618, .8, ACCENT, 2)
                text(screen, "Track " + incident["person_id"], 745, 290, .93, INK, 2)
                text(screen, f"Dwell {incident['duration_video_sec']:.2f} s", 745, 345, .75)
                text(screen, f"Threshold {incident['zone']['dwell_threshold_sec']:.2f} s", 745, 390, .75)
                text(screen, "Review saved" if elapsed > 17 else "Review pending", 745, 490, .83, ACCENT, 2)
                if elapsed > 17:
                    text(screen, "Confirmed for this demo zone", 745, 535, .61, MUTED)
            else:
                screen = card("CONTROLLED EVALUATION", "Fewer nuisance alerts, one missed entry",
                              "Five scripted trajectories isolate the rule behavior.")
                metrics = evaluate()["summary"]
                for row, key in enumerate(("immediate", "dwell")):
                    y = 325 + row * 110
                    data = metrics[key]
                    text(screen, "Immediate" if row == 0 else "Dwell rule", 75, y, .95, INK, 2)
                    text(screen, f"{data['detected']} caught   {data['missed']} missed   {data['false']} false alerts", 370, y, 1, ACCENT, 2)
                text(screen, "The missed event had an occlusion that reset dwell.", 75, 570, .8, MUTED)
            cv2.rectangle(screen, (0, 716), (int(SIZE[0] * seconds / 72), 719), ACCENT, -1)
            writer.write(screen)
    finally:
        writer.release()


def main():
    output = Path("release/Safeguard-Walkthrough.mp4")
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory() as working:
        incident, frames = collect_evidence(Path(working))
        render(output, incident, frames)
    capture = cv2.VideoCapture(str(output))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == FPS * 72
        for position in (0, FPS * 18, FPS * 42, FPS * 65, FPS * 72 - 1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            assert capture.read()[0]
    finally:
        capture.release()
    print(output)


if __name__ == "__main__":
    main()

