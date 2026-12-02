# Safeguard AI

Safeguard turns zone intrusions into incidents an operator can replay and review. Draw a boundary over the monitored scene, choose a dwell threshold, and inspect the frames around the alert. The saved timeline preserves the rule and model version used at the time.

## Architecture

```mermaid
flowchart LR
  A[Camera or recorded clip] --> B[Person detection and tracking]
  B --> C[Polygon membership and dwell]
  C --> D[Structured alert]
  D --> E[Redacted replay and rule snapshot]
  E --> F[Operator review]
  C --> G[Offline evaluation]
```

The live reader keeps the newest unread frame under load. Offline evaluation keeps all frames in order. The replay ring samples processed frames and pixelates the underlying image before storing it. Track and zone overlays remain legible. Saving a revised zone ends the earlier capture segment and resets dwell state.

## Controlled comparison

Run `python evaluate_zone.py` to reproduce the five scenarios.

| Rule | Found | Missed | False alerts | Duplicates |
|---|---:|---:|---:|---:|
| First observation inside | 2 | 0 | 16 | 1 |
| One-second dwell and five observations | 1 | 1 | 0 | 0 |

Boundary jitter repeatedly reopened the immediate alert. The dwell rule blocked that behavior and the brief crossing. In the occlusion scenario, neither visible segment reached one second, so dwell reset and the alert was missed. Those counts describe scripted tracking inputs. Camera-level precision and recall require independently labeled footage.

## Recorded-footage check

A visual annotation of the first 60 frames of the bundled proximity clip identified one worker staying inside the central work area. Under the recorded zone and one-second threshold, the detector produced one matching alert at frame 30. No additional zone alerts appeared in that excerpt. The check covers one scene-level event and does not measure performance on an independent site.

[Annotation, polygon, and raw result](portfolio_recorded_check.json)

## Performance experiment

Compare the face-blurred and pixelated previews on the same clip, using identical detector inputs:

```text
python evaluate_video.py test_proximity.mp4 --max-frames 12 --warmup 3 --opencv-threads 2
python evaluate_video.py test_proximity.mp4 --max-frames 12 --warmup 3 --opencv-threads 2 --pixelated-preview
```

[Raw benchmark measurements](portfolio_benchmark.json) include median and 95th-percentile timings for person inference, PPE inference, pose, and face processing. This short CPU run profiles the pipeline. It cannot establish site-level event accuracy.

## Walkthrough

The 72-second video shows scripted paths, actual redacted frames produced by the detector, a recorded operator review, and the controlled comparison. Rebuild it from the bundled clip with `python make_walkthrough.py`. The walkthrough uses a full-frame demonstration zone with a 0.2-second threshold so the evidence sequence is easy to reproduce.

## Résumé wording

Built a computer-vision safety dashboard with editable camera zones, reviewable incident replays, and reproducible event evaluation. Compared immediate and dwell-based alerts across five controlled scenarios and documented the false-alert and occlusion tradeoff.
