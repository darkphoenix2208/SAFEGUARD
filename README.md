# Safeguard AI

**Local computer vision for construction-site safety monitoring.** Safeguard flags restricted-zone entry, possible falls, and missing personal protective equipment (PPE) from a camera or recording. Operators can configure a zone, inspect redacted evidence, and record a decision.

[Quick start](#run-locally) · [Deployment](#run-as-a-service) · [Validation results](#local-validation-results) · [System design](docs/SYSTEM_DESIGN.md)

![Safeguard incident workspace showing a pixelated replay with a restricted zone, a selected incident, and the review form](images/incident-review.png)

*The incident workspace shown with a sample review built from bundled footage.*

## How a gate crossing is counted

The counter checks the tracked path against the **visible line segment**. Passing beyond an endpoint does not count. A worker who enters, walks back around the endpoint and enters again generates two entries. A touch followed by a retreat generates none. Direction depends on endpoint order.

Run `python -m pytest tests/test_runtime.py -k "gate or crossing"` to replay synthetic paths without a camera or model checkpoint. These checks isolate counting logic from detection accuracy.

## From camera to review

```mermaid
flowchart LR
    A["Camera or recording"] --> B["Detect and track workers"]
    B --> C["Evaluate zone, PPE, and fall evidence"]
    C --> D["Record confirmed alerts"]
    D --> E["Review redacted zone replay"]
```

## What the system does

| Capability | How it works |
| --- | --- |
| Restricted zones | An operator draws a polygon and sets a dwell threshold. A short occlusion can preserve an existing track's dwell, but hidden time does not count. |
| PPE and possible falls | A separate checkpoint emits evidence. Safeguard associates it with a visible worker, discards ambiguous overlaps, and requires repeated evidence before sending an alert. |
| Posture | A MediaPipe landmarker estimates standing, sitting, or lying. Low-visibility or inconclusive geometry yields Unknown. This overlay is separate from possible-fall alerts. |
| Incident review | Zone incidents retain a pixelated frame sequence and the rule and model version used at the trigger. Operators can record a verdict or delete the replay. |
| Camera recovery | Live capture reconnects automatically and keeps the newest unread frame. Readiness returns HTTP 503 until the service processes a fresh frame. |

## Run locally

Use Python 3.13 from the repository root.

```console
python -m venv .venv
```

Activate `.venv\Scripts\Activate.ps1` in PowerShell or run `source .venv/bin/activate` in Bash, then install the runtime and start the dashboard.

```console
python -m pip install -r documentations/requirements.txt
python app.py
```

Open [the dashboard](http://127.0.0.1:8080), select **Start Camera**, then open **Incident replay & zones** to configure a boundary. The default source is `test1.mp4`. The default person checkpoint is `yolov8s.pt`, which Ultralytics can download on first use. For offline deployments, stage the checkpoint locally and set `model_path` in [config.yaml](config.yaml). The repo includes the PPE and pose checkpoints under [weights](weights).

### Try the zone rules in your browser

Open [the guided replay](static/guided-demo.html) locally to try the zone boundary and dwell controls with simulated worker paths. The full application uses a camera frame to draw the polygon and stores redacted evidence for zone alerts.

![Guided zone replay showing a simulated worker path, a restricted area, and dwell controls](images/zone-replay-demo.png)

## Run as a service

Set `SAFEGUARD_SOURCE` and `SAFEGUARD_OPERATOR_PASSWORD` in the process environment, then start:

```console
python app.py --production
```

Production mode starts the configured source automatically, requires the configured PPE checkpoint and class names, and serves HTTP through Waitress on loopback. Put HTTPS in front of Waitress for network access. The authenticated `/readyz` endpoint returns 200 when a processed frame is fresh and 503 while the camera starts, reconnects, stops, goes stale, or encounters a processing error. `/health_check` returns dashboard status, frame age, recent processed FPS, and the number of overwritten source frames. Readiness indicates frame freshness. Use the FPS metric to assess throughput separately.

On Render, the same production command listens on `0.0.0.0` using Render's `PORT`. Set `SAFEGUARD_OPERATOR_PASSWORD` as a service secret, set `SAFEGUARD_SOURCE=test1.mp4` for the bundled recording, and use `python app.py --production --cpu-threads 2 --opencv-threads 2` as the start command. Use the platform's TCP health check and verify frame readiness separately with an authenticated request to `/readyz`.

| Setting | Purpose |
| --- | --- |
| `SAFEGUARD_SOURCE` | Recording path, local camera index such as `0`, or a supported stream URL. |
| `SAFEGUARD_OPERATOR_PASSWORD` | Password for the `operator` account, which can change settings and review incidents. |
| `SAFEGUARD_VIEWER_PASSWORD` | Optional password for the read-only `viewer` account. |
| `SAFEGUARD_CAMERA_ID` | Camera profile in `config.yaml`. Defaults to `cam_01`. |
| `SAFEGUARD_PORT` | Loopback HTTP port. Defaults to `8080`. |
| `SAFEGUARD_DATA_DIR` | Directory for zones, structured alerts, and the incident database. Defaults to `logs`. Use a separate port and data directory per camera process. |
| `SAFEGUARD_PREVIEW` | Set to `pixelated` for a lower-detail live view. Models still receive the original image. |

The YAML configuration selects CPU or CUDA for both YOLO models. A CUDA profile requires a CUDA-enabled PyTorch environment. Optional email uses `SAFEGUARD_SMTP_HOST`, `SAFEGUARD_EMAIL_FROM`, and `SAFEGUARD_EMAIL_TO`. The default SMTP port is 465 with implicit TLS. Set `SAFEGUARD_SMTP_PORT`, `SAFEGUARD_SMTP_USERNAME`, and `SAFEGUARD_SMTP_PASSWORD` where required. Alerts are written locally before email delivery is attempted. The delivery queue is in memory.

## Validate with representative footage

```console
python evaluate_video.py site-clip.mp4 --zone zone.json --labels expected.json --alert-type zone_intrusion --warmup 5
```

Export the zone object from `GET /api/zone`. The labels file is a JSON array of objects with `alert_type`, `start_frame`, and `end_frame`. Frame indices start at zero and both endpoints are inclusive. For an item-specific PPE label, set `detection_class` to the model class, such as `no-hardhat`. Repeat `--alert-type` to score selected types. Omit it when the labels cover every alert type. Each emitted alert can match one labeled event, and unmatched emissions count against precision. The report includes overall and per-type precision, recall, and F1, plus processing throughput and stage latency. Recorded evaluation processes frames in order and sends no notifications.

Validate with clips from the intended camera covering shifts, lighting, occlusion, and empty scenes. Review alert errors by type, measure sustained speed on the target hardware, and verify recovery after a physical disconnect. The bundled clip and controlled trajectories exercise the pipeline. Site accuracy and real-time capacity still need measurement. Operators should review alerts before acting on them.

## Benchmark a faster profile

Start with the default input size of 640 for both models. For the same clips and labels, compare smaller inputs with `--person-image-size` and `--ppe-image-size`. Use `--pixelated-preview` to bypass face scanning while the models continue to read the original frame. Smaller inputs can miss distant workers or equipment. Compare each alert type against labels before changing the camera profile.

For a repeatable validation run, set targets that match the camera and the incidents you want to detect. This example sets illustrative thresholds for a zone-labeled clip.

```console
python evaluate_video.py site-clip.mp4 --zone zone.json --labels expected.json --alert-type zone_intrusion --warmup 5 --cpu-threads 2 --opencv-threads 2 --person-image-size 512 --ppe-image-size 416 --pixelated-preview --min-fps 2 --max-p95-ms 800 --min-precision 0.9 --min-recall 0.9
```

The command exits with status 1 when a requested check fails, including when a scored alert type lacks evidence for a required precision or recall value. With `--max-false-alerts-per-hour`, the command checks unexpected alerts against the clip duration. Use longer, representative recordings for this rate. The p95 measurement covers processing a frame, including decode and preview encoding, during recorded replay. Measure live camera and alert delivery latency separately.

On the bundled 60-frame zone excerpt, the 512/416 profile processed 2.76 FPS with 455 ms p95 frame processing time and matched the single labeled zone alert. A 416/416 run reached 3.00 FPS and missed that alert. Both runs used pixelated preview and two threads each for PyTorch and OpenCV. This excerpt does not cover PPE or fall accuracy.

To deploy a validated profile, set `person_image_size` and `ppe_detection.image_size` in the camera's YAML configuration. Set `SAFEGUARD_PREVIEW=pixelated` if the evaluation used that preview. Pass the same thread settings to the service with `python app.py --production --cpu-threads 2 --opencv-threads 2`.

For a CUDA comparison, install the CUDA-enabled PyTorch build for the target machine and pass `--device cuda`. This moves both YOLO models to the GPU. MediaPipe pose estimation and OpenCV preview processing still use the CPU. Compare throughput and per-stage latency on the same footage, then use `device: cuda` in the camera profile if the machine meets the deployment target.

## Test enlarged worker views

Run the same labeled clip with `--ppe-worker-crops 0` and `--ppe-worker-crops 1`. With crops enabled, the detector runs its full-frame pass and sends an enlarged view of up to the configured number of workers to the PPE and fall checkpoint. It associates the added detections with tracks in the original frame and applies the same confidence and confirmation rules. Alerts record `evidence_view` as `full_frame` or `worker_crop`.

For a fall-focused profile, use `--ppe-worker-crops 1 --fall-only-crops` in the evaluator, or set `worker_crops: 1` and `fall_only_crops: true` under `ppe_detection` in your camera profile. This adds fall evidence from worker views while keeping PPE evidence on the full-frame path.

Set `ppe_detection.worker_crops` from 0 to 4 in a camera profile to try the setting live. The default is 0 because extra inference reduces processing capacity. With a limited budget, larger visible workers are selected first. Compare both accuracy and throughput before enabling it in a deployment.

## Evaluate a dedicated hard-hat model

The optional hard-hat detector uses explicit `NO-Hardhat` evidence from a local 640 × 640 YOLO ONNX export. It uses the same worker association and confidence threshold as the bundled PPE detector. When the optional model is active, hard-hat alerts can tolerate one missed frame. With the default settings, five explicit detections for the same worker must occur within six processed frames. Other PPE and fall alerts keep their existing consecutive-frame rules. An alert from this model records `evidence_view: hardhat_model`. Hard-hat alerts under this rule also record how many observations were used and how many frames they span.

Install the optional dependency with `python -m pip install onnxruntime==1.32.0`. Obtain a compatible local ONNX export, set `ppe_detection.hardhat_model_path` in the camera profile, or pass `--hardhat-model path/to/model.onnx` for a single evaluation run.

The local comparison used `best.onnx` from the [pinned construction PPE model release](https://huggingface.co/mancalazure/construction-ppe-safety/blob/70cc801710f246765f70ada7248d9560ec749bb2/best.onnx). Its SHA-256 is `1d5f3cf69883e89ba6e2b3836a0b21623044e9a682f1f00dfbacac97b99baf94`. The model card and the ONNX metadata list different licenses. Check the applicable terms with the publisher before commercial deployment. Safeguard ships the adapter code.

To try both checkpoints on the same camera, set `ppe_detection.hardhat_fallback_path` to a second ONNX file. In the evaluator, pass `--hardhat-model primary.onnx --hardhat-fallback backup.onnx`. The second model runs when at least one visible track lacks a missing-hard-hat detection. Its detections must match a single worker, and each worker still contributes at most one observation per frame. Both checkpoints use the configured PPE confidence threshold. Alerts supported by the second model at confirmation record `evidence_view: hardhat_fallback`. Compare alert quality and throughput on representative footage before enabling two checkpoints on a camera.

### Small heads in distant camera views

With a primary hard-hat ONNX checkpoint configured, set `ppe_detection.hardhat_tile_confidence: 0.50` on the camera to run four additional overlapping crops. The detector retains the original full-frame detections and merges duplicate boxes before associating evidence with workers. A tile can contribute at most one observation to a worker's confirmation window per frame. Alerts can record `evidence_view: hardhat_tile`. The extra passes are disabled by default because they increase CPU work.

Both video evaluators accept `--hardhat-tile-confidence 0.50`. To compare box-level recall, run the image evaluator twice against the same annotations. The manifest is a JSON list of FiftyOne records with `filepath` and `ground_truth.detections`. Place each image under its original basename alongside the manifest or supply `--media-dir`.

```console
python evaluate_hardhat.py manifest.json buildvision.onnx
python evaluate_hardhat.py manifest.json buildvision.onnx --hardhat-tile-confidence 0.50
```

On 60 additional labeled images the extra views recovered seven more heads. The model still missed 126 of 181. See the [validation details](docs/expanded-validation.md#small-head-localization-on-additional-images).

Set `ppe_detection.hardhat_worker_confidence: 0.40` to inspect up to four worker crops in one additional ONNX pass. This mode uses the person detector's existing worker boxes and records `evidence_view: hardhat_worker_crop` when a crop supplies the alert evidence. Leave `hardhat_tile_confidence` blank when using worker crops. Both video evaluators accept `--hardhat-worker-confidence 0.40`.

```console
python evaluate_hardhat.py manifest.json buildvision.onnx --person-model yolov8s.pt --hardhat-worker-confidence 0.40
```

## Local validation results

The [video regression suite](docs/expanded-validation.md#run-the-sample-videos-as-a-regression-suite) runs labeled online and bundled excerpts through the runtime detector. It checks worker coverage, expected alerts, and unexpected alerts.

See the [expanded validation](docs/expanded-validation.md) for the 200-image hard-hat benchmark, the comparison of two ONNX checkpoints, and the additional online video tests.

| Check | Result |
| --- | --- |
| One-minute replay paced at 29.97 FPS through the live capture path | 44 frames processed (0.73 FPS), 1,755 overwritten source frames, 3.95 s p95 displayed-frame age. Tested on an Intel i5-1335U with 512/416 inputs and pixelated preview. |
| Missing hard hat, bundled scaffolding footage | The 512/416 full-frame pass emitted no PPE alert. The 512/416 crop pass and the 640/640 full-frame pass emitted a missing-vest alert. All three configurations missed the hard hat. The optional hard-hat model caught the labeled event at frame 4. |
| Visible hard hat and vest, bundled construction footage | No PPE alerts over the 45-frame sample with either 512/416 configuration or with the optional hard-hat model. |
| Staged falls, UR Fall Detection sequences 01 and 02, camera 0 | The 512/416 full-frame pass matched 1 of 2 events. With one worker crop per frame it matched both, with no extra fall alerts in the two excerpts. |

These results cover a few short clips. Site-wide accuracy and sustained throughput still need measurement on the intended camera and hardware. The staged fall clips came from the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html), by Bogdan Kwolek and Michał Kępski, for local noncommercial evaluation.

### Hard-hat checks across camera conditions

These 20-frame windows used the same pinned ONNX model, 512-pixel person input, 416-pixel PPE input, and pixelated preview. Frame ranges are zero-based and inclusive. Workers can appear in multiple frames, so the observation count is a coverage signal.

| Bundled source | Frames | Person observations | Hard-hat result |
| --- | --- | ---: | --- |
| `test_crowd.mp4` | 40–59 | 30 | The consecutive-frame rule missed the worker. The one-frame tolerance recovered the alert at source frame 49. |
| `test_crowd.mp4` | 225–244 | 48 | One missing-hard-hat alert at frame 241 in the dusty scene. This is a scene-level check. |
| `test_proximity.mp4` | 175–194 | 56 | No missing-hard-hat alert in the sample with visible helmets and overlapping workers. |
| `test_ppe_closeup.mp4` | 200–219 | 24 | No missing-hard-hat alert in the indoor helmeted sample. |
| `test_construction.mp4` | 1805–1824 | 20 | No missing-hard-hat alert as a helmeted worker walked away from the camera. |
| `test_lowlight.mp4` | 105–124 | 0 | Coverage failure. No worker was detected for PPE assessment. |
| `test_aerial.mp4` | 225–244 | 0 | Coverage failure. The distant workers were too small for PPE assessment at these settings. |

For a helmet-only replay evaluation, label windows with `detection_class: "no-hardhat"` and use `--alert-type ppe_violation --detection-class no-hardhat`. The JSON report includes `frames_with_people`. Before interpreting a quiet alert log, verify that the person detector saw workers during the relevant frames.

### Recover workers in difficult views

Try `--person-tile-fallback` in the evaluator or set `person_tile_fallback: true` in a camera profile. When full-frame inference finds no person, Safeguard retries with two overlapping views at the same confidence threshold. It maps the detections back to the original frame and merges overlapping boxes before tracking.

| Excerpt | Frames with a person detection, full frame | With tile fallback |
| --- | ---: | ---: |
| Low light, frames 105–124 | 0/20 | 20/20 |
| Aerial, frames 225–244 | 0/20 | 18/20 |

Visual spot checks confirmed worker detections in both samples. Some low-light boxes covered only part of a worker. These counts describe person coverage and do not establish helmet accuracy. The fallback is opt-in because it adds up to two inference passes per frame and can affect zone tracking when a view has limited detail.

## Storage and maintenance

Zone replay keeps up to roughly five seconds before and three seconds after a trigger, subject to available frames. Evidence is capped at 100 incidents with a seven-day retention window. Deleting a replay leaves the separate JSONL alert record intact. The [system design notes](docs/SYSTEM_DESIGN.md) and [case study](docs/portfolio-case-study.md) provide project background and earlier evaluation results.

Run `python -m pytest tests -q` for the Python suite. A full recorded-video test requires the runtime dependencies and local person checkpoint. For each optional React app under `frontend`, run `npm ci`, `npm run lint`, and `npm run build`.

The separate motion dashboard runs via `python app2.py` on port 5000. To rebuild distribution archives, run `python build_release.py` with the local person checkpoint available.

### CPU hard-hat camera profile

The `hardhat_cpu` camera profile uses a YOLO11s primary checkpoint and a second checkpoint for workers without primary evidence. To run it on Windows, use the following commands from the repository root after installing the application dependencies and configuring your camera and service token.

```powershell
python -m pip install onnxruntime==1.32.0 openvino==2026.5.0
python install_hardhat.py
python install_hardhat.py --fallback
$env:SAFEGUARD_CAMERA_ID = 'hardhat_cpu'
$env:SAFEGUARD_HARDHAT_BACKEND = 'openvino'
$env:SAFEGUARD_PREVIEW = 'pixelated'
python app.py --production --cpu-threads 2 --opencv-threads 2
```

The installer pins both downloads and checks their SHA-256 hashes. The primary model found 130 of 181 labeled bare heads on the 60-image sample, with 28 unmatched predictions and four of 30 helmet-only images flagged. The publisher lists SHWD among its training datasets, so overlap with public benchmark imagery is possible. The five video checks exercise worker association and temporal confirmation. The fallback license discrepancy described above applies to this profile. [Primary model card](https://huggingface.co/nduka1999/nd_ppe_yolo11s/tree/90f3e8915ef403dbbc77bb6ba713916321e2970f)

The service and replay tools reapply an explicit `--cpu-threads` setting after YOLO initializes each CPU predictor. To check throughput clip by clip, pass `--min-fps 1` to `evaluate_suite.py`. The command exits unsuccessfully if any clip falls below the threshold or fails its annotated alert checks. The metric includes decoding, detection, tracking, rendering, and JPEG encoding. It measures recorded processing speed. A live camera can also drop frames or incur capture and transport delays.

An Intel system with a supported OpenVINO GPU device can use `SAFEGUARD_HARDHAT_BACKEND=openvino-gpu` for the dedicated hard-hat checkpoints. The other models still use the configured application device. Compare complete replay runs on the deployment machine before selecting a backend.
