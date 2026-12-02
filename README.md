# Safeguard AI

Safeguard monitors construction-site camera footage for restricted-zone entry, possible falls, and missing personal protective equipment (PPE). Operators can configure a zone, review the evidence around a zone alert, and record a decision. Inference and evidence storage run on the machine hosting the service.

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

## Run as a service

Set `SAFEGUARD_SOURCE` and `SAFEGUARD_OPERATOR_PASSWORD` in the process environment, then start:

```console
python app.py --production
```

Production mode starts the configured source automatically, requires the configured PPE checkpoint and class names, and serves HTTP through Waitress on loopback. Put HTTPS in front of Waitress for network access. The authenticated `/readyz` endpoint returns 200 when a processed frame is fresh and 503 while the camera starts, reconnects, stops, goes stale, or encounters a processing error. `/health_check` returns the dashboard status and frame age.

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

Export the zone object from `GET /api/zone`. The labels file is a JSON array of objects with `alert_type`, `start_frame`, and `end_frame`. Frame indices start at zero and both endpoints are inclusive. Repeat `--alert-type` to score selected types. Omit it when the labels cover every alert type. Each emitted alert can match one labeled event, and unmatched emissions count against precision. The report includes overall and per-type precision, recall, and F1, plus processing throughput and stage latency. Recorded evaluation processes frames in order and sends no notifications.

Validate with clips from the intended camera covering shifts, lighting, occlusion, and empty scenes. Review alert errors by type, measure sustained speed on the target hardware, and verify recovery after a physical disconnect. The bundled clip and controlled trajectories exercise the pipeline. Site accuracy and real-time capacity still need measurement. Operators should review alerts before acting on them.

## Benchmark a faster profile

Start with the default PPE size of 640. For the same clip and labels, rerun the evaluation with `--ppe-image-size 416 --pixelated-preview`. The pixelated preview bypasses face scanning while both YOLO models still read the original frame. A smaller PPE input can miss small or distant items. Compare PPE and possible-fall recall before setting `ppe_detection.image_size: 416` in the camera profile and `SAFEGUARD_PREVIEW=pixelated` in the service environment.

For a CUDA comparison, install the CUDA-enabled PyTorch build for the target machine and pass `--device cuda`. This moves both YOLO models to the GPU. MediaPipe pose estimation and OpenCV preview processing still use the CPU. Compare throughput and per-stage latency on the same footage, then use `device: cuda` in the camera profile if the machine meets the deployment target.

## Storage and maintenance

Zone replay keeps up to roughly five seconds before and three seconds after a trigger, subject to available frames. Evidence is capped at 100 incidents with a seven-day retention window. Deleting a replay leaves the separate JSONL alert record intact. The [system design notes](docs/SYSTEM_DESIGN.md) and [case study](docs/portfolio-case-study.md) provide project background and earlier evaluation results.

Run `python -m pytest tests -q` for the Python suite. A full recorded-video test requires the runtime dependencies and local person checkpoint. For each optional React app under `frontend`, run `npm ci`, `npm run lint`, and `npm run build`.

The separate motion dashboard runs via `python app2.py` on port 5000. To rebuild distribution archives, run `python build_release.py` with the local person checkpoint available.
