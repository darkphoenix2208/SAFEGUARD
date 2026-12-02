# Safeguard AI

Safeguard is a local construction-site video analysis project. The main dashboard runs a person detector, PPE detector and pose landmarker on recorded footage or a camera. It displays observed people and entry/exit counts and records confirmed events to `logs/alerts.jsonl`.

## Portfolio demo

The separate `Safeguard-Walkthrough.mp4` is a 72-second captioned introduction with redacted detector evidence. Open `static/guided-demo.html` directly in a browser to try the simulated site. Change the zone and dwell threshold, play the scenario, and jump to an alert. Start the Flask dashboard for real inference and choose **Incident replay & zones** to draw a polygon over a camera snapshot, review recorded incidents, and save a decision.

Each new zone incident keeps the threshold, polygon version, triggering track, and model checksum. Evidence uses heavily pixelated frames with zone and track overlays. The archive contains up to about five seconds of available lead-up and three seconds after the trigger, depending on capture rate and continuity. Evidence and review decisions are stored locally for up to seven days, with a cap of 100 incidents. Operators can delete an individual replay. Ordinary alert logging uses its existing retention and is separate from evidence deletion.

See [the portfolio case study](docs/portfolio-case-study.md) for experiment results and the walkthrough.

## Run the included demo

Extract the entire release into one folder. Install Python 3.13, open the project folder, and run `setup_and_run.bat` on Windows or `bash setup_and_run.sh` on Linux. Select option 1 and open http://127.0.0.1:8080. The default source is the bundled `test1.mp4`. The first setup downloads Python dependencies. Model weights are included in the release archive.

To use an existing Python environment, install `documentations/requirements.txt` and run `python app.py` from the project root. Set `SAFEGUARD_SOURCE` to a file, a camera index such as 0, or a video stream URL. Select a camera profile using `SAFEGUARD_CAMERA_ID`. The default profile is `cam_01`.

## Events and models

- The main path uses YOLO person detections with centroid association, the local PPE checkpoint and a MediaPipe pose model. The PPE checkpoint also emits possible fall detections. PPE and possible fall events require repeated observations associated with a visible person.
- The live servers and offline demo use the polygon and continuous dwell rule in `modules/zone_events.py`. Leaving the polygon or losing the observation resets dwell. Different tracking algorithms can still yield different IDs.
- Edit the normalized polygon and thresholds in `config.yaml`. The main risk indicator combines measured zone dwell and time of day. Optional machinery distance requires a camera-specific scale calibrated at the processing resolution. A constant scale is appropriate only over a calibrated region. The risk indicator is a heuristic.
- The alternate motion dashboard runs via `python app2.py` at http://127.0.0.1:5000. Local events and external delivery are separate. Optional WhatsApp sending requires pywhatkit, a signed-in desktop browser and an explicitly configured recipient in `SAFEGUARD_WHATSAPP_NUMBER`.
- Both services bind to loopback. For authenticated local access, set `SAFEGUARD_OPERATOR_PASSWORD` and optionally `SAFEGUARD_VIEWER_PASSWORD` before starting the service. The usernames are `operator` and `viewer`. Basic authentication requires HTTPS for network deployments. Do not expose an unauthenticated loopback service through a reverse proxy.
- The React landing page and directory are optional. From each folder under `frontend`, run `npm ci` then `npm run dev`. The landing page runs on port 3000 and the directory on 3001. The directory supports `VITE_SAFETY_URL` and `VITE_MOTION_URL`.

## Camera recovery and email

The main dashboard clears the old frame and live people count after a failed read. Recorded clips rewind. Live sources reopen automatically, with pauses that increase up to four seconds between attempts. Emergency Stop interrupts the retry delay. Live acquisition keeps the latest unread frame and counts overwritten frames. Recorded evaluation processes each frame in order. For independent camera processes, assign each one its own `SAFEGUARD_SOURCE`, `SAFEGUARD_CAMERA_ID`, `SAFEGUARD_PORT` and `SAFEGUARD_DATA_DIR`.

To enable email on the main dashboard, set `SAFEGUARD_SMTP_HOST`, `SAFEGUARD_EMAIL_FROM` and `SAFEGUARD_EMAIL_TO`. The default implicit TLS port is 465, configurable with `SAFEGUARD_SMTP_PORT`. For an authenticated relay, also set `SAFEGUARD_SMTP_USERNAME` and `SAFEGUARD_SMTP_PASSWORD`. Start the app, then use its manual alert button to test using your own inbox. The dashboard shows messages awaiting a response, messages accepted by the SMTP server, and failures. Local JSONL alerts are written first. Pending emails are held in memory, and SMTP acceptance does not confirm inbox delivery.

## Rebuild the downloads

Run `python build_release.py` with the YOLO checkpoint in the project root or provide `--checkpoint`. The application ZIP includes model checksums. The browser ZIP contains the static demo files and can run without Python. Unzip it and open `guided-demo.html`. The same files include `index.html` for static hosting.

## Verification

Install `requirements.txt` for test tooling and run `python -m pytest tests -q`. The recorded-video test also needs the runtime dependencies and bundled YOLO weights. Run `python generate_demo.py` to render the included construction clip with ByteTrack. In each frontend directory, run `npm run lint` and `npm run build`.

To benchmark the actual dashboard detector, run `python evaluate_video.py test_proximity.mp4`. Add `--max-frames 12` for a quick smoke run. For a labeled clip, pass `--labels expected.json`. The label file is an array of objects with `alert_type`, `start_frame`, and `end_frame` using inclusive, zero-based frame numbers. The report lists matched, missed, and unexpected alerts. Label every alert type you want included in the comparison, and prefer short, independently labeled test clips. The benchmark sends no notifications and uses video time for cooldowns.

Set `SAFEGUARD_PREVIEW=pixelated` for a lower-detail, faster live preview. The detectors still receive the original frame. The default preview keeps face blurring and full scene detail.

The existing checkpoints support demonstration and evaluation. Site accuracy, false-alert rates and physical-camera recovery require labeled on-site footage and hardware validation. Treat alerts as prompts for human review.
