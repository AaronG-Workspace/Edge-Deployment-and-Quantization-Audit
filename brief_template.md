# Deployment Readiness Brief: Pedestrian Detector, INT8 Edge Candidate

Prepared for: Operations Director. Prepared by: {name}, MLOps. Date: {date}.
Thresholds frozen before measurement on 2026-10-16 (thresholds.md, SHA256 {thresholds_sha_first8}). Evaluation code frozen before the single test pass (eval.py {eval_sha_first8}, preprocess.py {preprocess_sha_first8}).

## 1. Verdict

**{GO or NO-GO}: {candidate}** (YOLOv8n, INT8 post-training static quantization, input {size}).
Clean mAP50-95 {map} [95% CI {lo}, {hi}], p95 latency {p95} ms against a 50 ms SLA, {size_mb} MB on disk. Every candidate was judged against the six frozen thresholds; {n_survivors} of 6 survived and {candidate} is the surviving frontier point with the highest clean mAP50-95.

Safety rationale, one sentence: {one sentence naming the worst measured degradation, its margin to its threshold, and the operating condition it applies to}.

## 2. What was measured, and on what

- Model: pretrained YOLOv8n, person class only, no training. INT8 artifacts are mixed precision: 63 of 64 Conv nodes run as integer kernels, the 24-node decode tail stays FP32 because quantizing it collapses every score to zero (measured on validation).
- Data: Penn-Fudan, 170 daytime campus and street images, split once with seed 42 into calibration 50 / validation 40 / test 80. The test split holds 157 scored pedestrians plus 51 small or heavily occluded ones that are ignored by the matcher, not scored.
- Hardware: Intel Core Ultra 7 155U laptop CPU through ONNX Runtime {ort_version}, 4 threads, as the declared stand-in for the edge device. Relative FP32 vs INT8 numbers transfer; absolute milliseconds do not.
- Quantization configuration was chosen on validation only ({config}); the test split was scored once per condition and the predictions are on disk.

## 3. Evidence against the frozen thresholds ({candidate})

| # | Threshold | Measured | Margin | Result |
|---|---|---|---|---|
| T1 | clean mAP50 >= 0.85 | {v} [CI {lo}, {hi}] | {m} | {PASS/FAIL} |
| T2 | INT8 clean mAP50-95 drop <= 2.0 pts | {v} [CI {lo}, {hi}] | {m} | {PASS/FAIL} |
| T3 | recall at conf 0.25 under low light s2 >= 0.80 | {v} | {m} | {PASS/FAIL} |
| T4 | worst amplification <= 3.0 pts | {v} at {cell} [CI {lo}, {hi}] | {m} | {PASS/FAIL} |
| T5 | p95 latency <= 50 ms | {v} ms (p50 {p50}, p99 {p99}) | {m} | {PASS/FAIL} |
| T6 | size <= 15 MB | {v} MB | {m} | {PASS/FAIL} |

Full six-candidate table, severity grid, and Pareto chart: results/readiness.md and results/pareto.png.

## 4. Benchmark number versus field reliability

The clean number is a ceiling, not a forecast. What this audit can say: {candidate} loses at most {worst_drop} mAP50-95 points under the four synthetic corruptions at severity 3, and quantization adds at most {worst_amp} points on top of what FP32 loses. What it cannot say:

- Daytime only. Penn-Fudan has no night, dusk, or rain footage; the low light and rain cells are synthetic proxies built from daytime pixels.
- Easy pedestrians. 51 of the 208 people in the test images are small or heavily occluded and are excluded from scoring. Recall on that stratum is unmeasured, and it is the stratum a surveillance camera sees most.
- No demographic or mobility strata. Children, wheelchair users, and skin-tone groups are not labeled, so the demographic effects documented for face recognition (NISTIR 8280) cannot be ruled out here.
- 80 test images. Single mAP values carry intervals of several points; the paired FP32 minus INT8 differences are tighter, which is why the budget thresholds (T2, T4) are the ones to trust most.
- Stand-in hardware. Latency on the target device must be re-measured before rollout (T5 is provisional until then).

## 5. Evidence that would reverse this verdict

{Copy the two bullets from thresholds.md and fill in the measured numbers. A GO reverses if ... A NO-GO reverses if ...}

## 6. Where each piece of evidence lands in the NIST AI RMF

| Evidence in this audit | AI RMF 1.0 subcategory |
|---|---|
| Operating domain stated: daytime fixed-camera pedestrian detection, CPU-class edge device | MAP 1.5 |
| Thresholds frozen and hashed before any measurement; test set documented and scored once | MEASURE 2.1 |
| Clean accuracy, latency percentiles, and size measured on the declared stand-in | MEASURE 2.3 |
| Corruption grid with drop and amplification against the clean baseline; generalization limits listed in section 4 | MEASURE 2.5 |
| Safety thresholds on recall under low light and on worst-case amplification | MEASURE 2.6 |
| Unmeasured strata named (small or occluded, night, children, wheelchair users) | MEASURE 2.11 |
| Independent recompute of every reported number by a separate evaluator and reviewer | MEASURE 1.3 |
| Go/no-go decision with the rule written down in advance | MANAGE 1.1 |
| Residual risk and reversal evidence documented in section 5 | MANAGE 1.4 |
| Night switch-off or fallback to the FP32 model if recall drifts | MANAGE 2.4 |
| Post-deployment recall monitoring with the drift trigger named above | MANAGE 4.1 |

## 7. References

Hendrycks, D., & Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR. https://arxiv.org/abs/1903.12261

Intel. (2023, August 7). INT8 quantization for x86 CPU in PyTorch. PyTorch Blog. https://pytorch.org/blog/int8-quantization/

National Institute of Standards and Technology. (2023). Artificial intelligence risk management framework (AI RMF 1.0) (NIST AI 100-1). https://doi.org/10.6028/NIST.AI.100-1

Xiao, Y., Liu, A., Zhang, T., Qin, H., Guo, J., & Liu, X. (2023). RobustMQ: Benchmarking robustness of quantized models. Visual Intelligence, 1, Article 30. https://doi.org/10.1007/s44267-023-00031-w
