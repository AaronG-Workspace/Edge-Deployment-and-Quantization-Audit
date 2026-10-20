# Go/No-Go Thresholds: Week 6 Edge Deployment and Quantization Audit

Frozen on 2026-10-16, before any benchmark ran. SHA256 of this file is recorded in README.md.
Editing this file after the freeze voids the audit. If a threshold turns out to be wrong, the fix is a new audit with a new frozen file, not an edit.

## Edge stand-in (declared)

- Hardware: Lenovo laptop, Intel Core Ultra 7 155U (2 P-cores, 8 E-cores, 2 LP E-cores), 16 GB RAM, Windows 11, no GPU.
- Runtime: ONNX Runtime, CPU execution provider, batch 1, intra_op_num_threads = 4, inter_op_num_threads = 1.
- Conditions: plugged in, Windows power mode "Best performance", Zoom recording running during the live session (declared, inflates latency, applies equally to every candidate).
- This CPU has AVX-VNNI, so INT8 kernels are real integer kernels. Absolute numbers do not transfer to Jetson or Raspberry Pi hardware. They are a stand-in profile; the relative FP32 vs INT8 comparison is the evidence.

## Candidate configurations (6 points on the Pareto chart)

| Candidate | Precision | Input size |
|---|---|---|
| fp32_640 | FP32 | 640 |
| fp32_480 | FP32 | 480 |
| fp32_320 | FP32 | 320 |
| int8_640 | INT8 PTQ (static, calibrated) | 640 |
| int8_480 | INT8 PTQ (static, calibrated) | 480 |
| int8_320 | INT8 PTQ (static, calibrated) | 320 |

Model: ultralytics YOLOv8n pretrained on COCO, person class only, no training. Pruning is out of scope for this audit.

## Thresholds (one failed threshold = no-go for that candidate)

| # | Metric | Threshold | Measured on |
|---|---|---|---|
| T1 | Clean mAP50 (IoU 0.5) | >= 0.85 | test split, scored once |
| T2 | Quantization budget: INT8 clean mAP50-95 minus FP32 clean mAP50-95 at the same input size | drop <= 2.0 points | test split |
| T3 | Recall at operating threshold (conf 0.25, IoU 0.5) under low light, severity 2 | >= 0.80 | corrupted test split |
| T4 | Amplification: (INT8 corrupted drop) minus (FP32 corrupted drop), mAP50-95, same input size | <= 3.0 points in every corruption x severity cell | corrupted test split |
| T5 | p95 latency, batch 1, model forward pass only | <= 50 ms (20 fps SLA) | 1,000 timed runs after 50 discarded warmup runs, on the stand-in above |
| T6 | Deployed artifact size (the .onnx file) | <= 15 MB (1 MB = 1,048,576 bytes) | disk |

Every cell in the readiness table carries its image count and box count. A cell with 80 images has an interval of several mAP points; the brief says so.

## Corruption suite (fixed values, not ranges; p = 1.0; seeded; applied to test images only)

| Corruption | Severity 1 | Severity 2 | Severity 3 |
|---|---|---|---|
| Gaussian noise, std on 0-255 scale | 10 | 25 | 50 |
| Motion blur, kernel size (px) | 7 | 15 | 25 |
| Low light: gamma, then contrast change | gamma 1.5, contrast -0.2 | gamma 2.2, contrast -0.4 | gamma 3.0, contrast -0.6 |
| Rain overlay: drop length, blur, brightness coefficient | 10, 3, 0.9 | 20, 5, 0.8 | 30, 7, 0.7 |

Corruptions are pixel-level only, so ground-truth boxes are unchanged. The exact Albumentations call and parameters are logged to results/corruptions.json before any corrupted image is scored.

## Decision rule

1. Drop every candidate that fails any threshold T1 to T6.
2. Among survivors, drop dominated points: another survivor is both faster at p95 and higher in clean mAP50-95.
3. Recommend the surviving frontier point with the highest clean mAP50-95.
4. If no candidate survives, the verdict is NO-GO. It gets escalated with the failing thresholds named, not softened.

## Evidence that would reverse the verdict (template, filled in at decision time)

- A GO becomes a NO-GO if: a stratum not in this test set (night without streetlight, crowd, child or wheelchair pedestrians) scores below T3 on the city's own footage; or the city's hardware measures p95 above 50 ms; or production monitoring shows recall drift below 0.80 for one week.
- A NO-GO becomes a GO if: the failing threshold passes after recalibration on deployment-drawn images that include low light; or a narrower ODD (daytime only, with the night switch-off in MANAGE 2.4) is accepted in writing by the operations director.

## Leakage rules binding this audit

- Seed 42 for random, numpy, and torch.
- Split once, seed 42, into calibration / validation / test, written to data/splits/{calibration,validation,test}.csv with an md5 per image file. Every later step loads from these CSVs. Nothing re-splits.
- Calibration images come only from calibration.csv. They never appear in validation.csv or test.csv (checked by a script, result printed in the notebook).
- Quantization configuration (per-channel or per-tensor, symmetric or asymmetric, calibration method, calibration image count) is chosen on the validation split only.
- The test split is scored once per cell, after every choice is frozen. Raw predictions are saved to results/preds/ so any metric can be recomputed without a second pass.
- No statistic of any kind is computed from test images. Preprocessing is fixed (letterbox to input size, scale to 0-1).
- Corruptions are applied to the test split for the reported curves, never to the validation split.
