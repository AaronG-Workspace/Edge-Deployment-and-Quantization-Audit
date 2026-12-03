# Deployment Readiness Brief: Pedestrian Detector, INT8 Edge Candidate

Prepared for: Operations Director. Prepared by: Aaron Gritz, MLOps. Date: 2026-10-20.
Thresholds frozen before measurement on 2026-10-16 (thresholds.md, SHA256 e0a581b8). Evaluation code frozen before the single test pass (eval.py 08a63940, preprocess.py db5534ee).

## 1. Verdict

**GO: int8_480** (YOLOv8n, INT8 post-training static quantization, input 480), conditional on a p95 latency measurement on the Jetson Nano, which this audit did not run.
Clean mAP50-95 0.8748 [95% CI 0.8478, 0.9031], p95 latency 27.80 ms against a 50 ms SLA, 3.42 MB on disk. Every candidate was judged against the six frozen thresholds; 4 of 6 survived and int8_480 is the surviving frontier point with the highest clean mAP50-95.

Safety rationale, one sentence: the tightest margin is the quantization budget, where int8_480 loses 1.19 mAP50-95 points to its FP32 counterpart on clean daytime test images against a 2.0-point limit, and the upper end of its 95% interval (1.92) sits only 0.08 points under that limit.

Target hardware: the 27.80 ms comes from the laptop CPU stand-in; the Jetson Nano was not measured. The audited artifact is an ONNX Runtime INT8 model. TensorRT INT8 is not available on the original Jetson Nano's Maxwell GPU, so it cannot be the fallback; TensorRT on that GPU means FP16, which would be a new candidate with no accuracy or latency evidence in this audit. A Jetson Orin Nano does support TensorRT INT8, but that would still be a different runtime and quantizer from the one audited. Before rollout, int8_480 has to be timed on the Nano under the T5 protocol; a p95 above 50 ms turns this GO into a NO-GO (section 5).

## 2. What was measured, and on what

- Model: pretrained YOLOv8n, person class only, no training. INT8 artifacts are mixed precision: 63 of 64 Conv nodes run as integer kernels, the 24-node decode tail stays FP32 because quantizing it collapses every score to zero (measured on validation: mAP50-95, mAP50 and recall all 0.0).
- Data: Penn-Fudan, 170 daytime campus and street images, split once with seed 42 into calibration 50 / validation 40 / test 80. The test split holds 157 scored pedestrians plus 51 small or heavily occluded ones that are ignored by the matcher, not scored.
- Hardware: Intel Core Ultra 7 155U laptop CPU through ONNX Runtime 1.31.0, 4 threads, as the declared stand-in for the edge device. The FP32 vs INT8 accuracy comparison should carry over to any device that runs these same ONNX models under ONNX Runtime; latency, absolute or relative, does not transfer, and the Jetson Nano was not measured.
- Quantization configuration was chosen on validation only (per-channel weights, Percentile calibration over all 50 calibration images, QDQ format with unsigned 8-bit activations and signed 8-bit weights); the test split was scored once per condition and the predictions are on disk.

## 3. Evidence against the frozen thresholds (int8_480)

| # | Threshold | Measured | Margin | Result |
|---|---|---|---|---|
| T1 | clean mAP50 >= 0.85 | 0.9819 [CI 0.9671, 0.9953] | +0.1319 | PASS |
| T2 | INT8 clean mAP50-95 drop <= 2.0 pts | 1.19 [CI 0.47, 1.92] | 0.81 pts | PASS |
| T3 | recall at conf 0.25 under low light s2 >= 0.80 | 1.0000 | +0.2000 | PASS |
| T4 | worst amplification <= 3.0 pts | 0.18 at low_light_s3 [CI -1.12, 1.19] | 2.82 pts | PASS |
| T5 | p95 latency <= 50 ms | 27.80 ms (p50 25.51, p99 28.74) | 22.20 ms | PASS on the stand-in; Jetson Nano not measured |
| T6 | size <= 15 MB | 3.42 MB | 11.58 MB | PASS |

Full six-candidate table, severity grid, and Pareto chart: results/readiness.md and results/pareto.png.

## 4. Benchmark number versus field reliability

The clean number is a ceiling, not a forecast. What this audit can say: int8_480 loses at most 34.82 mAP50-95 points under the four synthetic corruptions at severity 3, and quantization adds at most 0.18 points on top of what FP32 loses. What it cannot say:

- Severe noise and blur, which no threshold gates. At severity 3, Gaussian noise costs int8_480 20.23 mAP50-95 points (FP32 at 480: 20.63) and motion blur costs 34.82 points (FP32: 34.70); under that blur its recall at the operating threshold falls to 0.8025. Across all six candidates, severity-3 drops run from 10.36 to 30.52 points for noise and from 25.64 to 42.95 points for blur. T4 only limits what INT8 adds on top of FP32 and T3 only covers low light at severity 2, so these losses pass every threshold. Of the three frontier points, int8_480 keeps the least under severity-3 blur: mAP50-95 0.5266, against 0.6124 for fp32_320 and 0.5976 for int8_320.
- Daytime only. Penn-Fudan has no night, dusk, or rain footage; the low light and rain cells are synthetic proxies built from daytime pixels.
- Easy pedestrians. 51 of the 208 people in the test images are small or heavily occluded and are excluded from scoring. Recall on that stratum is unmeasured, and it is the stratum a surveillance camera sees most.
- No demographic or mobility strata. Children, wheelchair users, and skin-tone groups are not labeled, so the demographic effects documented for face recognition (NISTIR 8280) cannot be ruled out here.
- 80 test images. Single mAP values carry intervals of several points; the paired FP32 minus INT8 differences are tighter, which is why the budget thresholds (T2, T4) are the ones to trust most.
- Stand-in hardware. Latency on the target device must be re-measured before rollout (T5 is provisional until then). The target is a Jetson Nano, which has neither the stand-in's CPU nor a TensorRT INT8 path on its GPU.

## 5. Evidence that would reverse this verdict

- A GO becomes a NO-GO if: a stratum not in this test set (night without streetlight, crowd, child or wheelchair pedestrians) scores below T3 on the city's own footage; or the city's hardware measures p95 above 50 ms; or production monitoring shows recall drift below 0.80 for one week. Measured so far: recall under low light s2 is 1.0000 on 80 daytime test images, and the listed strata are untested; int8_480 p95 is 27.80 ms on the stand-in (worst 100-run block 28.34 ms) and has not been measured on the Jetson Nano; recall drift has no data until monitoring starts.
- A NO-GO becomes a GO if: the failing threshold passes after recalibration on deployment-drawn images that include low light; or a narrower ODD (daytime only, with the night switch-off in MANAGE 2.4) is accepted in writing by the operations director. Measured so far: not triggered, since the verdict is GO. If int8_480 fails T5 on the Nano, the decision rule has to be re-run with Nano latencies for every candidate; on the stand-in numbers the next pick would be fp32_320 (clean mAP50-95 0.8688, p95 25.61 ms).

## 6. Where each piece of evidence lands in the NIST AI RMF

| Evidence in this audit | AI RMF 1.0 subcategory |
|---|---|
| Operating domain stated: daytime fixed-camera pedestrian detection, CPU-class edge device | MAP 1.5 |
| Thresholds frozen and hashed before any measurement; test set documented and scored once | MEASURE 2.1 |
| Clean accuracy, latency percentiles, and size measured on the declared stand-in | MEASURE 2.3 |
| Corruption grid with drop and amplification against the clean baseline; generalization limits listed in section 4 | MEASURE 2.5 |
| Safety thresholds on recall under low light and on worst-case amplification | MEASURE 2.6 |
| Unmeasured strata named (small or occluded, night, children, wheelchair users) | MEASURE 2.11 |
| Raw predictions and timings saved so a separate evaluator can recompute every reported number; that recompute has not been done yet | MEASURE 1.3 |
| Go/no-go decision with the rule written down in advance | MANAGE 1.1 |
| Residual risk and reversal evidence documented in section 5 | MANAGE 1.4 |
| Night switch-off or fallback to the FP32 model if recall drifts | MANAGE 2.4 |
| Post-deployment recall monitoring with the drift trigger named above | MANAGE 4.1 |

## 7. References

Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR. https://arxiv.org/abs/1903.12261

Intel. (2023, August 7). INT8 quantization for x86 CPU in PyTorch. PyTorch Blog. https://pytorch.org/blog/int8-quantization/

National Institute of Standards and Technology. (2023). Artificial intelligence risk management framework (AI RMF 1.0) (NIST AI 100-1). https://doi.org/10.6028/NIST.AI.100-1

Xiao, Y., Liu, A., Zhang, T., Qin, H., Guo, J., & Liu, X. (2023). RobustMQ: Benchmarking robustness of quantized models. Visual Intelligence, 1, Article 30. https://doi.org/10.1007/s44267-023-00031-w
