# Edge Deployment and Quantization Audit

A go/no-go audit of a YOLOv8n pedestrian detector for an edge device. I compared six candidates (FP32 and INT8 at input sizes 640, 480, and 320) against six pass/fail thresholds. I wrote those thresholds down and hashed them before taking any measurements, so the results couldn't move the goalposts.

**Verdict: GO on `int8_480`**, on the condition that its latency passes when measured on the target Jetson Nano. It keeps clean mAP50-95 at 0.8748, only 1.19 points below its FP32 version, against a 2.0-point limit. Its p95 latency is 27.80 ms against a 50 ms SLA, about half of FP32's 54.32 ms at the same size. The file is 3.42 MB instead of 12.19 MB.

![Pareto chart of p95 latency vs clean and corrupted mAP50-95](results/pareto.png)

## Results

Test split: 80 images, 157 scored pedestrians. Latency is from the laptop CPU stand-in described below.

| Candidate | Size (MB) | p95 latency (ms) | Clean mAP50-95 | Clean mAP50 | Outcome |
|---|---|---|---|---|---|
| fp32_640 | 12.26 | 94.66 | 0.8695 | 0.9737 | Fails T5 (latency) |
| fp32_480 | 12.19 | 54.32 | 0.8867 | 0.9817 | Fails T5 (latency) |
| fp32_320 | 12.14 | 25.61 | 0.8688 | 0.9890 | Passes, on the frontier |
| int8_640 | 3.49 | 46.57 | 0.8663 | 0.9732 | Passes, dominated |
| **int8_480** | **3.42** | **27.80** | **0.8748** | **0.9819** | **Pick** |
| int8_320 | 3.37 | 14.96 | 0.8601 | 0.9871 | Passes, on the frontier |

**int8_480 against the frozen thresholds**

| # | Threshold | Measured | Result |
|---|---|---|---|
| T1 | Clean mAP50 ≥ 0.85 | 0.9819 [95% CI 0.9671, 0.9953] | PASS |
| T2 | INT8 clean mAP50-95 drop vs FP32 ≤ 2.0 pts | 1.19 [0.47, 1.92] | PASS |
| T3 | Recall at conf 0.25 under low light, severity 2 ≥ 0.80 | 1.0000 | PASS |
| T4 | Extra corruption damage from INT8 ≤ 3.0 pts in every cell | 0.18 worst (low light s3) | PASS |
| T5 | p95 latency ≤ 50 ms | 27.80 ms | PASS on the stand-in only |
| T6 | File size ≤ 15 MB | 3.42 MB | PASS |

The full six-candidate table, the severity grid, and the decision steps are in [results/readiness.md](results/readiness.md). The deployment brief written for an operations director is [brief.md](brief.md).

**What I found**

- **INT8 is 1.7 to 2× faster and about 3.5× smaller at every input size.** It costs between 0.32 and 1.19 mAP50-95 points.
- **Latency was the only threshold that eliminated anything.** Both large FP32 models missed the 50 ms SLA.
- **The pick's accuracy lead is within noise.** int8_480 beats fp32_320 by 0.60 points, but the 95% interval runs from −1.13 to +2.37. If int8_480 fails latency on the Nano, the frozen rule picks fp32_320 next.
- **Quantization barely adds to corruption damage, but severe blur hurts every model.** INT8 adds at most 0.18 points on top of what FP32 loses for int8_480. At motion blur severity 3, though, int8_480 still loses 34.82 points, and no threshold gates that.
- **The detection head's decode tail has to stay in FP32.** Quantizing it collapsed every score to zero on validation. The INT8 models run 63 of 64 Conv nodes as integer kernels and keep the 24-node decode tail in FP32.

## How it works

**Model.** Ultralytics YOLOv8n pretrained on COCO, person class only, with no training. It's exported to static-shape ONNX at 640, 480, and 320.

**Data.** Penn-Fudan, 170 daytime street and campus images, split once with seed 42 into calibration 50, validation 40, and test 80. The test split has 157 scored pedestrians. Another 51 small or heavily occluded pedestrians are marked as ignore boxes, so they count as neither hits nor misses.

**Quantization.** ONNX Runtime static post-training quantization in QDQ format, with unsigned 8-bit activations and signed 8-bit per-channel weights. Calibration is Percentile, using all 50 calibration images. I picked this setup from a sweep over per-channel vs per-tensor and MinMax vs Entropy vs Percentile, scored on validation only. A fixed rule made the pick: the smallest worst-case drop vs FP32 across the three sizes. With only 40 validation images, that's a rule-based choice, not proof that it beats the other configs.

**Corruptions.** Gaussian noise, motion blur, low light, and rain at three fixed severities each, from Albumentations 2.0.8. They're seeded and applied to test images only.

**Latency.** ONNX Runtime on CPU, batch 1, 4 threads. Each candidate gets 50 warmup runs and then 1,000 timed runs around `session.run` only, in its own subprocess. The stand-in device is a laptop with an Intel Core Ultra 7 155U. That CPU has AVX-VNNI, so the INT8 kernels really run as integer math.

**Intervals.** 95% paired percentile bootstrap, 100 resamples, seed 42.

## Keeping the audit honest

1. **Thresholds frozen first.** `thresholds.md` was frozen on 2026-10-16 before any benchmark ran, and its SHA256 is in `thresholds.sha256`. The decision rule is in the same file.
2. **Evaluation code frozen.** `src/eval.py` refuses to score the test set unless `eval.py` and `preprocess.py` match the hashes in `results/*_frozen.sha256`.
3. **Split once, checked by md5.** `data/splits/` records an md5 per image. `src/check_splits.py` confirms the three splits don't overlap.
4. **Choices made on validation only.** The quantization sweep never opens `test.csv`.
5. **Test scored once per cell.** Raw predictions are saved in `results/preds/`. A rerun refuses to score again, and `--force` recomputes metrics from the saved predictions only.
6. **Rerun rule declared in advance.** The latency rerun rule in `src/latency_rule.py` was written before the first run. Run 1 was set aside under that rule and archived in `results/latency_run1/`. Every latency verdict came out the same in both runs.
7. **Byte-exact files.** `.gitattributes` turns off line-ending conversion, so the hash checks pass on any machine.

## Limitations

- **Stand-in hardware.** Latency comes from a laptop CPU, not the Jetson Nano, so T5 is provisional. A Zoom recording was running during the measurement. That was declared in advance and applied equally to every candidate.
- **Daytime only.** Penn-Fudan has no night, dusk, or rain footage. The low light and rain conditions are synthetic.
- **80 test images.** A single mAP value carries an interval several points wide. The paired FP32 vs INT8 differences (T2, T4) are tighter.
- **Easy pedestrians.** Small or occluded people are excluded from scoring, and there are no labels for children, wheelchair users, or other groups.

## Technical notes

- **Percentile calibration depends on image order.** In ONNX Runtime 1.31, Percentile calibration uses the same `HistogramCalibrater` as Entropy. The first image sets the histogram bin width, and later images only add bins of that width. I confirmed this in the installed `onnxruntime/quantization/calibrate.py` and `quantize.py`. `CalibStridedMinMax=1` sends each calibration image through its own pass, which keeps memory near 0.5 GB at 640 instead of about 22 GB. The order of `calibration.csv` is fixed (sorted by path), so the models are reproducible: `int8_640` scores 0.8818 validation mAP50-95, the same as in the rehearsal sweep. A different order could give different ranges. The rehearsal found Percentile within 0.05% of all-at-once calibration, but only at 320 with 10 images.
- **Latency was rerun once.** Run 1 was set aside because Windows' System process (pid 4) hit 26.4% of total CPU during the fp32_640 timed loop. fp32_640 p95 went from 110.74 ms in run 1 to 94.66 ms in run 2. int8_480 measured 28.01 ms in run 1 and 27.80 ms in run 2. Run 2 is the one reported. No other process went above 10% in that run, and every std stayed within 3× its rehearsal value.

## Reproduce it

**Not included in this repo:** the Penn-Fudan images (photos of real pedestrians, third-party data), their corrupted copies, and the YOLOv8n weights. `models/` holds only the six audited ONNX candidates. They're exports of Ultralytics YOLOv8n and carry its AGPL-3.0 license.

**Setup**

1. Tested with Python 3.12, ultralytics 8.4.182, onnxruntime 1.31.0, torch 2.14.1, torchvision 0.29.1, torchmetrics 1.9.0, albumentations 2.0.8, and opencv 5.0.0.
2. Put `PennFudanPed.zip` and `yolov8n.pt` in `cache/`, or set `AUDIT_CACHE` to the folder that holds them.

**Run**

The notebook runs every step in order with its outputs saved:

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 audit.ipynb
```

Set `AUDIT_FAST=1` to match the recorded run: it uses the frozen quantization config with no sweep, 100 bootstrap resamples, and forward-pass-only latency. Leave it unset for the full audit.

Each step can also run on its own from the project root, for example `python -m src.data` or `python -m src.score_test`. Steps refuse to overwrite existing results. `--force` rebuilds, and for scoring steps it recomputes metrics from the saved predictions only.

## Repo layout

| Path | Role |
|---|---|
| `audit.ipynb` | Runs every step, with outputs saved |
| `thresholds.md` | Frozen thresholds, corruption values, decision rule, and leakage rules |
| `brief.md` | Deployment readiness brief for the operations director |
| `src/data.py` | Unzips Penn-Fudan, parses boxes, splits once with seed 42 |
| `src/check_splits.py` | Confirms the splits are disjoint and match on disk |
| `src/export.py` | Exports FP32 ONNX at three sizes and checks parity with PyTorch |
| `src/eval.py`, `src/preprocess.py` | Frozen evaluation harness and preprocessing |
| `src/quantize.py` | INT8 quantization and the validation-only config sweep |
| `src/score_test.py` | Scores the clean test split once |
| `src/corrupt.py`, `src/score_corrupted.py` | Builds the corrupted test images and scores them once |
| `src/latency.py`, `src/latency_rule.py` | Latency measurement and the rerun rule declared before it |
| `src/report.py` | Bootstrap intervals, readiness table, and Pareto chart |
| `src/build_notebook.py` | Writes `audit.ipynb` |
| `data/splits/` | Frozen calibration, validation, and test splits with md5 per image |
| `models/` | The six audited ONNX candidates |
| `results/` | Metrics, predictions, latency logs, readiness table, and chart |

## Context

Built for CST 620 Computer Vision (Week 6) in the M.S. in Computer Science program at Concordia University Saint Paul. The code was written with Claude Code.
