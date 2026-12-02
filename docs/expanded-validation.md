# Expanded detector validation

## Hard hats on 200 public images

The benchmark sampled 100 images labeled with at least one unhelmeted head and 100 with helmets and no annotated unhelmeted heads. Images came from the [Voxel51 Hard Hat Detection dataset](https://huggingface.co/datasets/Voxel51/hard-hat-detection/tree/d11e7d6b69ba1a22422db3230c0415d39a699d7c). The sample was selected from the pinned `samples.json` by sorting by filepath, grouping by presence of the `head` label, and sampling the positive group first and the helmet-only group second with Python 3.13 `random.Random(20261202)`. The checkpoint and checksum are documented in the [README](../README.md#evaluate-a-dedicated-hard-hat-model). Its confidence threshold was 0.30.

| Image-level check | Correctly flagged / 100 positives | False flags / 100 helmet-only images | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Dedicated hard-hat model on the source image | 90 | 14 | 86.5% | 90% |
| Hard-hat model with Safeguard person association | 81 | 11 | 88.0% | 81% |

The association run used a 1280 × 720 working frame and a 512-pixel person-model input. It detected at least one person in 186 images. Image-level scoring asks whether at least one missing-hard-hat box was produced. Still images do not exercise video tracking or the five-observation alert rule.

For worker localization, the model-only run matched predictions in descending confidence order to unused annotated head boxes at intersection-over-union of at least 0.50. It matched **38 of 579** annotated unhelmeted heads (6.6% recall), with 298 unmatched predicted boxes (11.3% precision). It matched 5 of 153 heads whose boxes were less than 5% of the image height. The image-level hit rate can therefore look good even when the model misses most individual heads. Training-set overlap is unknown. The balanced sample does not estimate false alerts per camera-hour.

## Fall replay on five additional public excerpts

Source footage came from the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html), by Bogdan Kwolek and Michał Kępski, for local noncommercial evaluation. All excerpts use camera 0. The evaluation retained every second RGB frame and encoded the excerpts at 15 FPS. The labels below are manually inspected event windows in zero-based source frame indices, inclusive. The dashboard evaluator used person/PPE inputs of 512/416, pixelated preview, and the default fall confirmation threshold of five processed frames. Only possible-fall alerts were scored.

| Excerpt | Source frames replayed | Expected fall window | Frames processed per profile | Full-frame alert | Full frame plus one worker crop |
| --- | --- | --- | ---: | --- | --- |
| Fall 03 | 135–214 | 166–214 | 40 | Missed | Frame 175 |
| Fall 04 | 0–95 | 35–95 | 48 | Frame 74 | Frame 42 |
| Fall 05 | 76–150 | 94–150 | 38 | Missed | Frame 124 |
| Everyday activity 01 | 60–149 | None | 45 | No fall alert | No fall alert |
| Everyday activity 03 | 60–179 | None | 60 | No fall alert | No fall alert |

Full-frame inference matched one of three staged falls. One worker crop per frame matched all three. Neither profile emitted an extra fall alert across these excerpts, including the two everyday-activity clips. This is a small indoor comparison on preselected excerpts at a fixed replay rate. It does not estimate falls or false alerts on a live worksite.

## Additional online video and checkpoint comparison

The online PPE video came from the [Atharion PPE compliance dashboard repository](https://github.com/atharion-team/ppe-compliance-dashboard/blob/main/example/PPE.mp4). The replay used every second frame of each 30 FPS excerpt at 15 FPS, person/PPE sizes 512/416, and pixelated preview. The results count tracks with missing-hard-hat alerts. The mixed scene contains several workers and this is a scene-level comparison.

| Source frames | Visible equipment | Original hard-hat checkpoint | BuildVision v0.3 |
| --- | --- | --- | --- |
| 80–139 | Two helmeted workers | No hard-hat alerts | No hard-hat alerts |
| 1120–1179 | Workers without hard hats among the crew | Two tracks alerted at frame 1128 | One track alerted at frame 1158 |

The additional UR Fall 06 excerpt used source frames 20–99, with a manually checked fall window at frames 36–99. It matched at frame **84** with full-frame inference and at frame **44** with one worker crop. This is a 40-source-frame improvement within this replay. The crop profile adds compute, so an actual live alert can have different latency.

### Individual head localization comparison

Both checkpoints were replayed over the same 200 images above at confidence 0.30 and scored at 0.50 box overlap. The [BuildVision v0.3 ONNX export](https://huggingface.co/constructelligence/construction-site-safety-hazards/blob/93c57c54782a7402c99bba658e7111c699c8d5fc/buildvision-hazards-v0.3.onnx) is published under AGPL-3.0. The tested SHA-256 is `55f4dd2f53158eac4ff093d938b9fbda80c99454a03672145bbc36f539988249`.

| Checkpoint or experiment | Matched annotated heads / 579 | Unmatched predictions | Helmet-only images falsely flagged / 100 | Positive images flagged / 100 |
| --- | ---: | ---: | ---: | ---: |
| Original hard-hat checkpoint | 38 | 298 | 14 | 90 |
| Original plus overlapping tiles at 0.40 crop confidence | 44 | 361 | 19 | — |
| BuildVision v0.3 | 199 | 69 | 3 | 72 |

BuildVision improved box-level precision from 11.3% to 74.3% and recall from 6.6% to 34.4% on this sample. Its image-level sensitivity was lower. The tiling experiment added only six matches alongside 63 additional unmatched predictions, so it was excluded from the shipped detector. To compare the checkpoint with your own recordings, pass the verified local ONNX file to `--hardhat-model` or configure `ppe_detection.hardhat_model_path`.

With worker association enabled on the same 200 images, BuildVision flagged 67 of 100 positive images and 4 of 100 helmet-only images, compared with 81 and 11 for the original model. On the existing scaffolding regression clip, both checkpoints alerted at frame 4. BuildVision missed the dusty crowd excerpt where the original model alerted at source frame 49. The original checkpoint remains the recommended starting point for those specific conditions. Compare both on the intended camera before changing its profile.

## Optional two-checkpoint hard-hat profile

BuildVision can serve as the primary checkpoint and the original hard-hat model as the fallback. The fallback supplies evidence only for a visible worker without a primary missing-hard-hat detection. Both use the camera's configured confidence threshold and the same alert confirmation window.

The combined profile retained the scaffolding alert at frame 4 and both dusty-window alerts at source frames 49 and 241. The second checkpoint adds CPU inference cost, so the mode is opt-in.

In seven replay excerpts, the combined profile produced both expected track alerts in the online mixed-PPE excerpt at source frame 1128. It also preserved all three expected alerts in the original scaffolding and dusty excerpts, with zero missing-hard-hat alerts in the three helmeted comparison excerpts. These are targeted regressions. The single-model localization metrics above remain the relevant measurements for individual head boxes.

## Run the sample videos as a regression suite

The [sample manifest](sample-replays.json) defines source frame ranges, alert windows, and minimum worker coverage. It includes the online construction sample, dusty and scaffold footage, staged falls, a non-fall activity excerpt, and a restricted-zone event. Reports retain every alert. The pass/fail checks use the annotated alert classes and windows. For the hard-hat cases, repeat alerts from a single track cannot count as a second worker.

To reproduce from the repository root, keep the external downloads in `.pytest_cache/data-validation/`. Place [Atharion's PPE.mp4](https://github.com/atharion-team/ppe-compliance-dashboard/blob/main/example/PPE.mp4) there as `external-ppe.mp4`. Download camera 0 RGB archives for `fall-04`, `fall-06`, `fall-07`, plus `adl-03` and `adl-05` from the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) and name each `<sequence>-resumed.zip`. The other source videos are already in the repository. External video files are kept in the local cache.

```console
python prepare_replays.py docs/sample-replays.json --source-root . --media-dir .pytest_cache/replays
python evaluate_suite.py docs/sample-replays.json --media-dir .pytest_cache/replays --hardhat-model path/to/buildvision.onnx --hardhat-fallback path/to/original.onnx
```

The benchmark uses the same two ONNX checkpoints documented above, a 512-pixel person input, a 416-pixel PPE input, pixelated preview, and one fall-only worker crop for the fall cases. The command writes JSON results and exits with status 1 when a case fails.

The new Fall 07 replay exposed a duplicate alert when the same person acquired a second tracking ID. Safeguard now checks recent fall alerts before sending another. It suppresses a new ID only when the earlier ID is no longer visible, the boxes overlap sufficiently, and the earlier alert was within two seconds. Separate workers with active IDs continue to alert independently.

## Small-head localization on additional images

A separate 60-image sample contained 181 annotated bare heads across 30 positive images and 30 helmet-only comparison images. All 60 file hashes were distinct from the 200-image benchmark. Both runs used the same BuildVision weights at 0.30 full-frame confidence. The additional views used 0.50 confidence. Each annotated head could match one prediction at IoU ≥ 0.50.

| Mode | Matched heads | Missed heads | Unmatched predictions | Helmet-only images flagged |
| --- | ---: | ---: | ---: | ---: |
| Full frame | 48 | 133 | 16 | 0/30 |
| Full frame and four crops | 55 | 126 | 18 | 0/30 |
| Full frame and a single pass of up to four worker crops | 52 | 129 | 17 | 0/30 |

To reproduce the second sample, exclude the earlier 200 filepaths from the pinned Voxel51 records. With Python 3.13 and a single `random.Random(746325)`, draw 30 rows from the remaining filepath-sorted positive group, then 30 from the remaining filepath-sorted helmet-only group. Use the two image evaluator commands in the README. Source scenes may be related and the checkpoint's training overlap is unknown.
