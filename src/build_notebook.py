"""Write audit.ipynb (cells only, no outputs). Execute it afterwards with nbconvert (README run step 12).

Run from the project root: python -m src.build_notebook
"""
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from src.latency import ENV_JSON, provenance

ROOT = Path(__file__).resolve().parents[1]
ENV = json.loads(ENV_JSON.read_text(encoding="utf-8")) if ENV_JSON.exists() else None
PROV = provenance(ENV) if ENV else "latency not yet measured at build time"
REVERSE = not ENV or "reverse" in ENV["protocol"]["passes"]  # unmeasured: the default run has a reverse pass
ORDER = (f"{'forward then reverse' if REVERSE else 'forward only'} "
         "(fp32_640, fp32_480, fp32_320, int8_640, int8_480, int8_320); "
         f"{ENV['protocol']['pause_s']:g} s pause between candidates" if ENV else "latency not yet measured at build time")

cells = [
    new_markdown_cell(
        "# Edge deployment and quantization audit\n"
        "YOLOv8n (COCO pretrained, person class only, no training) on Penn-Fudan.\n"
        "All numbers are measured on the CPU stand-in (Intel Core Ultra 7 155U) through ONNX Runtime, CPUExecutionProvider. "
        "Go/no-go thresholds are frozen in `thresholds.md`.\n\n"
        "Mode: the first code cell prints FULL or FAST. `AUDIT_FAST=1` (live run) quantizes only `results/quant_config.json` "
        "(no sweep), uses 100 bootstrap resamples, and measures latency forward-only with a 5 s pause; unset, the full audit runs."
    ),
    new_code_cell(
        "import os\n"
        "\n"
        "import src  # first: sets the ultralytics offline flags before anything imports ultralytics\n"
        "from ultralytics.utils import AUTOINSTALL, ONLINE\n"
        "\n"
        'FAST = os.environ.get("AUDIT_FAST") == "1"  # live-run mode; unset = full audit defaults\n'
        "RESAMPLES = 100 if FAST else 1000\n"
        'QUANT_CONFIG = "results/quant_config.json" if FAST else None\n'
        'print(f"mode: {\'FAST (AUDIT_FAST=1)\' if FAST else \'FULL\'} | quantization sweep: "\n'
        '      f"{\'skipped, \' + QUANT_CONFIG + \' only\' if FAST else \'run (finished models and predictions are reused)\'} | "\n'
        '      f"bootstrap resamples: {RESAMPLES:,} | latency, if measured here: "\n'
        '      f"{\'forward pass only, 5 s pause\' if FAST else \'forward and reverse passes, 10 s pause\'}")\n'
        'print(f"ultralytics ONLINE={ONLINE}  AUTOINSTALL={AUTOINSTALL}")'
    ),
    new_markdown_cell(
        "## Step 1: Data splits\n"
        "| item | value |\n|---|---|\n"
        "| source | `Annotation/*.txt` (PASCAL boxes, 1-based pixels) |\n"
        "| GT boxes | 345 original objects |\n"
        "| ignore boxes | 78 objects from `added-object-list.txt` (iscrowd at eval) |\n"
        "| split | seed 42: calibration 50 / validation 40 / test 80 |\n"
        "| re-run | refuses to overwrite; only `python -m src.data --force` rebuilds, byte-identical |"
    ),
    new_code_cell("from src import data\n\ndata.main()"),
    new_code_cell("%run -m src.check_splits"),
    new_markdown_cell(
        "## Step 2: FP32 export\n"
        "Static-shape ONNX (opset 17, `dynamic=False`, onnxslim) at 640 / 480 / 320. "
        "Parity check: row 0 of `validation.csv` through PyTorch and an ONNX Runtime CPU session. "
        "Existing `.onnx` files are kept on re-run (an export stamps a date, which would change the md5 that saved predictions check); "
        "only `python -m src.export --force` rebuilds."
    ),
    new_code_cell("from src import export\n\nexport.main()"),
    new_markdown_cell(
        "## Step 3: Evaluation harness\n"
        "| item | value |\n|---|---|\n"
        "| runtime | ONNX Runtime CPU, intra_op 4, inter_op 1, batch 1 |\n"
        "| decode | person score (class 0), conf > 0.001, xywh to xyxy, NMS IoU 0.7, max_det 300, letterbox undone to original pixels |\n"
        "| conditions | `clean` reads `data/raw`; `{corruption}_s{severity}` reads the same filenames from "
        "`data/corrupted/{corruption}/{severity}/`, test split only |\n"
        "| GT | 345 boxes, label 0, PASCAL 1-based shifted to continuous `[x1-1, y1-1, x2, y2]` "
        "(worth ~2 mAP50-95 points: 0.8796 vs 0.8601; frozen convention) |\n"
        "| ignore | 78 added objects as `iscrowd=1`: detections on them are neither TP nor FP |\n"
        "| mAP | torchmetrics `MeanAveragePrecision`, `faster_coco_eval`, maxDets 1/10/300 |\n"
        "| recall | same saved predictions filtered to conf > 0.25, single IoU 0.5 |\n"
        "| saved preds | `results/preds/{candidate}_{split}_{condition}.json`; header holds model md5, sha256 of "
        "`src/eval.py` and `src/preprocess.py`, library versions, settings; each image entry holds the md5 of the file read |\n"
        "| stale | any header field or image md5 that differs from the current files makes loading raise, naming the file |\n"
        "| freeze | test scoring refuses unless the loaded `src/eval.py` and `src/preprocess.py` match "
        "`results/eval_frozen.sha256` and `results/preprocess_frozen.sha256` |\n"
        "\nSanity check on the validation split only. `test.csv` is not read in this step."
    ),
    new_code_cell("from src import eval as ev\n\nev.main()"),
    new_code_cell(
        "ev.check_frozen()\n"
        "for f, path in ev.FROZEN.items():\n"
        '    print(f"{f} is frozen: loaded sha256 {ev.LOADED_SHA256[f]} matches results/{path.name}")'
    ),
    new_markdown_cell(
        "## Step 4: INT8 quantization sweep (validation only)\n"
        "| item | value |\n|---|---|\n"
        "| calibration | `calibration.csv` only, all 50 images, frozen preprocessing; one image per collect pass "
        "(`CalibStridedMinMax=1`, ~0.5 GB instead of ~22 GB at 640) |\n"
        "| quantization | ONNX Runtime `quant_pre_process` + `quantize_static`, QDQ, U8S8 (QUInt8 activations, QInt8 weights), "
        "`reduce_range=False`, activations asymmetric, weights symmetric |\n"
        "| sweep | `per_channel` {False, True} x `calibrate_method` {MinMax, Entropy, Percentile} x size {640, 480, 320}, "
        "validation clean, frozen harness |\n"
        "| pick | one config for all sizes: smallest worst-case mAP50-95 drop vs FP32, then smallest mean drop |\n"
        "| decode tail | 24 Detect post-processing nodes stay FP32; the tail-quantized ablation (640, validation) measures why |\n"
        "| artifacts | `models/int8_{640,480,320}.onnx` (copies of the winners), `results/quant_sweep.json` |\n"
        "| precision | mixed: everything outside the decode tail runs as integer ops (63/64 Conv as `QLinearConv`, SiLU, Concat, "
        "MaxPool, Resize); float compute is confined to the 24-node decode tail |\n"
        "| caveats | `entropy*` rows are order-dependent under one-image-per-pass calibration (all-at-once Entropy would equal MinMax); "
        "the pick is a fixed-rule choice on 40 images, within noise of the runner-up |\n"
        "\n`test.csv` is not read in this step."
    ),
    new_code_cell("from src import quantize\n\nquantize.main(config=QUANT_CONFIG)  # FAST: only the frozen config, no sweep"),
    new_markdown_cell(
        "## Step 5: Clean test, scored once\n"
        "| item | value |\n|---|---|\n"
        "| candidates | fp32_640, fp32_480, fp32_320, int8_640, int8_480, int8_320 |\n"
        "| scoring | frozen harness; each candidate scored once on the 80-image test split, predictions saved to "
        "`results/preds/{candidate}_test_clean.json` |\n"
        "| output | `results/clean.csv`; a rerun refuses and shows the saved results; `--force` recomputes from saved predictions only |\n"
        "| T1 | clean mAP50 >= 0.85 (thresholds.md) |\n"
        "| T2 | FP32 minus INT8 clean mAP50-95 at the same size, drop <= 2.0 points (thresholds.md) |\n"
        "\nPoint estimates on 80 images; the interval of several mAP points is added with the bootstrap in the readiness table step."
    ),
    new_code_cell("from src import score_test\n\nscore_test.main()"),
    new_markdown_cell(
        "## Step 6a: Corrupted test images\n"
        "| corruption | Albumentations 2.0.8 call (s1 / s2 / s3) | note |\n|---|---|---|\n"
        "| gaussian_noise | `GaussNoise(std_range=(s/255, s/255))`, std 10 / 25 / 50 | library truncates noise toward zero on uint8 "
        "(about 0.4 of std) and clipping at 0/255 lowers s3 further: measured 9.60 / 24.58 / 49.08 on mid-gray (below) |\n"
        "| motion_blur | `MotionBlur(blur_limit=(k, k), direction_range=(0, 0), allow_shifted=False)`, k 7 / 15 / 25 | "
        "centered symmetric kernel: content does not move, GT boxes stay valid |\n"
        "| low_light | `RandomGamma` 1.5 / 2.2 / 3.0, then `RandomBrightnessContrast(contrast_limit=c)`, c -0.2 / -0.4 / -0.6 | "
        "native semantics `pixel * (1 + c)`: 'contrast -0.2' is a 0.8 scale toward black, not a stretch around the mean |\n"
        "| rain | `RandomRain(drop_length, blur_value, brightness_coefficient)`, 10,3,0.9 / 20,5,0.8 / 30,7,0.7 | other parameters at defaults |\n"
        "\nTest images only, p = 1.0, seed per image `int(md5[:8], 16)`, lossless PNGs in `data/corrupted/{corruption}/{severity}/`. "
        "Exact calls are in `results/corruptions.json`, written before any corrupted image was scored. "
        "`corrupt.py` never imports `eval.py` or `preprocess.py`."
    ),
    new_code_cell("from src import corrupt\n\ncorrupt.main()"),
    new_markdown_cell(
        "## Step 6b: Corruption sweep (12 conditions x 6 candidates, each scored once)\n"
        "| item | value |\n|---|---|\n"
        "| scoring | frozen harness, predictions in `results/preds/{candidate}_test_{corruption}_s{severity}.json` |\n"
        "| drop_vs_clean | clean mAP50-95 (`clean.csv`) minus corrupted mAP50-95, points |\n"
        "| amplification | INT8 drop minus FP32 drop at the same size and condition, points (blank for FP32) |\n"
        "| T3 | recall at conf 0.25, IoU 0.5 under low_light_s2 >= 0.80 |\n"
        "| T4 | amplification <= 3.0 points in every corruption x severity cell |\n"
        "| output | `results/corrupted.csv`; a rerun refuses and shows the saved results; `--force` recomputes from saved predictions only |"
    ),
    new_code_cell("from src import score_corrupted\n\nscore_corrupted.main()"),
    new_markdown_cell(
        f"## Step 7: Latency and size ({PROV})\n"
        "| item | value |\n|---|---|\n"
        "| timed | ONNX Runtime `session.run` only (no preprocessing, no NMS), batch 1, CPUExecutionProvider, intra_op 4 / inter_op 1, "
        "ORT_ENABLE_ALL |\n"
        "| protocol | each candidate in a fresh subprocess; one fixed input (validation.csv row 0, frozen preprocessing); "
        "50 warmup runs discarded, 1,000 timed with `perf_counter_ns`; Python GC off during the timed loop |\n"
        f"| order | {ORDER} |\n"
        "| outputs | `results/latency.csv` (forward, T5 judged here), "
        f"{'`results/latency_reverse.csv` (thermal-drift check), ' if REVERSE else ''}"
        "raw timings in `results/latency_raw/`, environment in `results/latency_env.json` |\n"
        "| T5 / T6 | p95 <= 50 ms / .onnx file <= 15 MB (1 MB = 1,048,576 bytes) |\n"
        f"| condition | {PROV}; the city's hardware is the next test of T5 |"
    ),
    new_code_cell("from src import latency\n\nlatency.main(forward_only=FAST, pause=5 if FAST else latency.PAUSE_S)  # refuses if latency.csv exists"),
    new_markdown_cell(
        "## Step 8: Readiness table, bootstrap intervals, Pareto chart\n"
        "| item | value |\n|---|---|\n"
        "| inputs | saved test predictions (through the stale check) and the step 5-7 CSVs; no model runs |\n"
        "| bootstrap | 1,000 resamples of the 80 test images, seed 42, one index matrix for every series (paired); "
        "frozen metric code; `results/bootstrap.csv`, samples in `results/bootstrap_samples.npz` |\n"
        "| decision | thresholds.md rule applied as frozen, by point estimate; intervals reported beside it |\n"
        "| outputs | `results/readiness.md`, `results/pareto.png` |\n"
        "\n`thresholds.md` is unchanged: its reversal template is filled in inside `readiness.md` only."
    ),
    new_code_cell(
        "from IPython.display import Image, Markdown, display\n\n"
        "from src import report\n\n"
        "report.main(resamples=RESAMPLES)\n"
        'display(Markdown(report.READINESS.read_text(encoding="utf-8")))\n'
        "display(Image(filename=str(report.PARETO)))"
    ),
]
for i, cell in enumerate(cells):
    cell["id"] = f"cell-{i:02d}"  # deterministic ids, so a rebuild with unchanged cells is byte-identical

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "week6", "display_name": "week6 (uv 3.12)", "language": "python"},
    "language_info": {"name": "python"},
})

if __name__ == "__main__":
    nbformat.write(nb, ROOT / "audit.ipynb")
    print(f"wrote {ROOT.name}/audit.ipynb: {len(cells)} cells, no outputs (execute it with nbconvert)")
