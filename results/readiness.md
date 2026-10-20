# Readiness: YOLOv8n person detector, FP32 vs INT8 at 640 / 480 / 320

Test split: 80 images, 157 GT boxes, 51 ignore boxes per cell. Measured on the CPU stand-in (Intel Core Ultra 7 155U, 14 logical CPUs) through ONNX Runtime 1.31.0 CPUExecutionProvider, intra_op 4 / inter_op 1; latency: Zoom recording running, live measurement, forward pass only; the city's hardware is the next test of T5. Bootstrap: 100 resamples, seed 42.

## Measurements, one row per candidate

Test split: 80 images, 157 GT boxes, 51 ignore boxes per cell. Measured on the CPU stand-in (Intel Core Ultra 7 155U, 14 logical CPUs) through ONNX Runtime 1.31.0 CPUExecutionProvider, intra_op 4 / inter_op 1; latency: Zoom recording running, live measurement, forward pass only; the city's hardware is the next test of T5. Bootstrap: 100 resamples, seed 42. Intervals: 95% paired percentile bootstrap.

| candidate | precision | input | size MB | p50 ms | p95 ms | p99 ms | clean mAP50-95 [95% CI] | clean mAP50 [95% CI] | recall@0.25 | s3 noise | s3 blur | s3 low light | s3 rain | worst drop pts (cell) | worst amplification pts [95% CI] (cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_640 | FP32 | 640 | 12.26 | 88.64 | 94.66 | 97.33 | 0.8695 [0.8312, 0.9036] | 0.9737 [0.9583, 0.9895] | 1.0000 | 0.5793 | 0.4430 | 0.8150 | 0.8524 | 42.65 (motion_blur_s3) | reference |
| fp32_480 | FP32 | 480 | 12.19 | 50.28 | 54.32 | 57.05 | 0.8867 [0.8551, 0.9125] | 0.9817 [0.9659, 0.9933] | 1.0000 | 0.6804 | 0.5397 | 0.8237 | 0.8689 | 34.70 (motion_blur_s3) | reference |
| fp32_320 | FP32 | 320 | 12.14 | 23.31 | 25.61 | 26.55 | 0.8688 [0.8427, 0.8968] | 0.9890 [0.9785, 0.9972] | 1.0000 | 0.7652 | 0.6124 | 0.8078 | 0.8575 | 25.64 (motion_blur_s3) | reference |
| int8_640 | INT8 (QDQ U8S8, FP32 decode tail) | 640 | 3.49 | 42.82 | 46.57 | 48.40 | 0.8663 [0.8311, 0.8951] | 0.9732 [0.9558, 0.9902] | 1.0000 | 0.5611 | 0.4368 | 0.7878 | 0.8437 | 42.95 (motion_blur_s3) | 2.41 [0.09, 4.05] (low_light_s3) |
| int8_480 | INT8 (QDQ U8S8, FP32 decode tail) | 480 | 3.42 | 25.51 | 27.80 | 28.74 | 0.8748 [0.8478, 0.9031] | 0.9819 [0.9671, 0.9953] | 1.0000 | 0.6724 | 0.5266 | 0.8100 | 0.8625 | 34.82 (motion_blur_s3) | 0.18 [-1.12, 1.19] (low_light_s3) |
| int8_320 | INT8 (QDQ U8S8, FP32 decode tail) | 320 | 3.37 | 13.02 | 14.96 | 15.79 | 0.8601 [0.8351, 0.8872] | 0.9871 [0.9754, 0.9968] | 1.0000 | 0.7501 | 0.5976 | 0.7941 | 0.8533 | 26.24 (motion_blur_s3) | 1.29 [-0.04, 2.22] (gaussian_noise_s2) |

Worst amplification interval: for the cell that is worst by point estimate (not an interval on the maximum over 12 cells, which would carry selection bias).

## Thresholds (thresholds.md, by point estimate)

Test split: 80 images, 157 GT boxes, 51 ignore boxes per cell. Measured on the CPU stand-in (Intel Core Ultra 7 155U, 14 logical CPUs) through ONNX Runtime 1.31.0 CPUExecutionProvider, intra_op 4 / inter_op 1; latency: Zoom recording running, live measurement, forward pass only; the city's hardware is the next test of T5. Bootstrap: 100 resamples, seed 42.

| candidate | T1 clean mAP50 >= 0.85 [95% CI] | T2 drop <= 2.0 pts [95% CI] | T3 recall low light s2 >= 0.80 | T4 amplification <= 3.0 pts | T5 p95 <= 50 ms | T6 size <= 15 MB | all six |
|---|---|---|---|---|---|---|---|
| fp32_640 | PASS 0.9737 [0.9583, 0.9895] | n/a | PASS 0.9936 | n/a | FAIL 94.66 | PASS 12.26 | FAIL: T5 |
| fp32_480 | PASS 0.9817 [0.9659, 0.9933] | n/a | PASS 1.0000 | n/a | FAIL 54.32 | PASS 12.19 | FAIL: T5 |
| fp32_320 | PASS 0.9890 [0.9785, 0.9972] | n/a | PASS 0.9936 | n/a | PASS 25.61 | PASS 12.14 | PASS |
| int8_640 | PASS 0.9732 [0.9558, 0.9902] | PASS 0.32 [-0.34, 1.26] | PASS 0.9936 | PASS 2.41 [0.09, 4.05] (low_light_s3) | PASS 46.57 | PASS 3.49 | PASS |
| int8_480 | PASS 0.9819 [0.9671, 0.9953] | PASS 1.19 [0.47, 1.92] | PASS 1.0000 | PASS 0.18 [-1.12, 1.19] (low_light_s3) | PASS 27.80 | PASS 3.42 | PASS |
| int8_320 | PASS 0.9871 [0.9754, 0.9968] | PASS 0.87 [0.27, 1.68] | PASS 0.9936 | PASS 1.29 [-0.04, 2.22] (gaussian_noise_s2) | PASS 14.96 | PASS 3.37 | PASS |

T2 and T4 are INT8-only (n/a for the FP32 references). T2 interval: paired bootstrap of FP32 minus INT8 at the same size. T4 interval: the worst cell by point estimate. Verdicts use the point estimate, as frozen; an interval that crosses a limit is reported, not used to flip a verdict.

Intervals that cross a limit while the point estimate passes: int8_640 T4 (interval reaches 4.05 vs limit 3).

Latency rerun: run 1 (results/latency_run1/) was set aside under the rerun rule declared before it (src/latency_rule.py; above 10% of total CPU: System (pid 4, 26.4%)); run 2 is the one reported here. T5 verdicts are the same in both runs; the largest p95 change is fp32_640 (110.74 -> 94.66 ms).

## Decision rule (thresholds.md, applied as frozen, by point estimate)

1. Drop every candidate that fails any threshold: fp32_640 (T5), fp32_480 (T5).
   Survivors: fp32_320, int8_640, int8_480, int8_320.
2. Drop dominated survivors (another survivor is both faster at p95 and higher in clean mAP50-95): int8_640 (by fp32_320, int8_480).
   Frontier: int8_320, fp32_320, int8_480.
3. Recommend the frontier point with the highest clean mAP50-95: **int8_480** (0.8748).
4. If no candidate survives, the verdict is NO-GO.

Test split: 80 images, 157 GT boxes, 51 ignore boxes per cell. Measured on the CPU stand-in (Intel Core Ultra 7 155U, 14 logical CPUs) through ONNX Runtime 1.31.0 CPUExecutionProvider, intra_op 4 / inter_op 1; latency: Zoom recording running, live measurement, forward pass only; the city's hardware is the next test of T5. Bootstrap: 100 resamples, seed 42.

| go/no-go | safety rationale |
|---|---|
| **GO: int8_480** | int8_480 passes T1-T6 by point estimate and finds 100.0% of the 157 GT pedestrians at the operating threshold under low light severity 2, but its p95 is 27.80 ms against the 50 ms SLA on the stand-in (Zoom recording running, live measurement); the city's hardware is the next test of T5, and the GO stands only if p95 stays within 50 ms there. |

## What flips the pick

Test split: 80 images, 157 GT boxes, 51 ignore boxes per cell. Measured on the CPU stand-in (Intel Core Ultra 7 155U, 14 logical CPUs) through ONNX Runtime 1.31.0 CPUExecutionProvider, intra_op 4 / inter_op 1; latency: Zoom recording running, live measurement, forward pass only; the city's hardware is the next test of T5. Bootstrap: 100 resamples, seed 42.

- **int8_480 latency margin.** p95 27.80 ms, 22.20 ms under the 50 ms SLA. Worst 100-run block p95: forward 28.34 ms.
- **int8_480 minus fp32_320, clean mAP50-95:** +0.60 points, 95% paired bootstrap CI [-1.13, +2.37]; the interval includes 0, so the lead is within noise on 80 images.
- **fp32_320 headroom.** p95 25.61 ms, 24.39 ms under the SLA; worst 100-run block p95 forward 25.91 ms. Size 12.14 MB vs 3.42 MB (fp32_320 is 3.5x larger).
- **Within-run drift.** The median of the last 100 timed runs exceeds the first 100 in 4 of 6 measurements (largest: fp32_320 forward, 21.4 -> 23.9 ms), consistent with the turbo budget recovering during each 5 s pause and decaying under sustained load. Dropping the first 100 runs moves any p95 by at most 0.10 ms, but the p95 of the first and last 500 runs differs by up to 0.70 ms, so a longer sustained load than 1,000 runs could raise p95.
- **The pick depends on T5 on the city's hardware.** If int8_480's p95 exceeds 50 ms there, it fails T5 and the frozen rule picks fp32_320 (clean mAP50-95 0.8688).

## Evidence that would reverse the verdict

Template from thresholds.md (unchanged there), filled in here:

- A GO becomes a NO-GO if: a stratum not in this test set (night without streetlight, crowd, child or wheelchair pedestrians) scores below T3 on the city's own footage; or the city's hardware measures p95 above 50 ms; or production monitoring shows recall drift below 0.80 for one week.
- A NO-GO becomes a GO if: the failing threshold passes after recalibration on deployment-drawn images that include low light; or a narrower ODD (daytime only, with the night switch-off in MANAGE 2.4) is accepted in writing by the operations director.

For this verdict (GO: int8_480): the hardware condition has a measured stand-in value (Zoom recording running, live measurement), int8_480 p95 27.80 ms (worst 100-run block 28.34 ms), and the city's hardware is the next test of T5. Recall under low light s2 is 1.0000 on 80 test images; strata absent from this test set (night without streetlight, crowds, child or wheelchair pedestrians) are untested. The recall-drift condition has no data yet: production monitoring starts at deployment.
