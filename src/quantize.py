"""Step 4: INT8 post-training static quantization (ONNX Runtime QDQ, U8S8), one config chosen on validation only.

Calibration reads calibration.csv only (all 50 images through the frozen preprocessing). The per_channel x
calibrate_method sweep is scored on validation through the frozen harness (src/eval.py). test.csv is never opened.
The "INT8" models are mixed precision: the Detect decode tail stays FP32 (measured by the tail-quantized ablation).

Run from the project root: python -m src.quantize                          (sweep, pick, ablation, verify)
                           python -m src.quantize --config results/quant_config.json   (that config only, no sweep)
"""
import argparse
import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics.utils.torch_utils import get_cpu_info

from src import eval as ev
from src.data import ROOT, SEED, load_split
from src.preprocess import preprocess

MODELS = ROOT / "models"
SWEEP_LOG = ROOT / "results" / "quant_sweep.json"
CONFIG_JSON = ROOT / "results" / "quant_config.json"
SIZES = (640, 480, 320)
METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}
CONFIGS = [(per_channel, method) for per_channel in (False, True) for method in METHODS]  # tie order: per-tensor, minmax first
MB = 1_048_576
T6_MB = 15
# From the step 4 review (ORT 1.31 source + a 320 / 10-image experiment): what one-image-per-pass calibration does per method.
ENTROPY_NOTE = ("entropy* rows: with CalibStridedMinMax=1, ORT's Entropy histogram gains bins only for tensors whose range "
                "grows after the first calibration image, so these models depend on image order. All-at-once Entropy with "
                "ORT 1.31 defaults (128 bins = 128 quantized bins) reduces to MinMax. MinMax rows are exact; Percentile is "
                "within 0.05% of all-at-once. The pick is unchanged if entropy rows are replaced by their MinMax rows.")
# Fixed for every sweep point (ORT 1.31 guidance for x86 CPUs with VNNI); only per_channel and calibrate_method vary.
QUANT_ARGS = {"quant_format": QuantFormat.QDQ, "activation_type": QuantType.QUInt8, "weight_type": QuantType.QInt8, "reduce_range": False}
EXTRA_OPTIONS = {
    "ActivationSymmetric": False,
    "WeightSymmetric": True,
    # One calibration image per collect pass: ~0.5 GB at 640 instead of ~22 GB of activations held at once. Exact for
    # MinMax; histogram methods merge per pass with aligned bins (the first image sets the bin width).
    "CalibStridedMinMax": 1,
}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class CalibrationReader(CalibrationDataReader):
    """The 50 calibration images through the frozen preprocessing; reads calibration.csv and nothing else."""

    def __init__(self, size):
        self.files = [ROOT / r["image_path"] for r in load_split("calibration")]
        self.size = size
        self.set_range(0, len(self.files))

    def __len__(self):
        return len(self.files)

    def set_range(self, start_index, end_index):
        self.queue = iter(self.files[start_index:end_index])

    def get_next(self):
        file = next(self.queue, None)
        return None if file is None else {"images": preprocess(file, self.size)[0]}


def decode_tail(model):
    """Detect-head post-processing after the cv2/cv3 conv branches: DFL, anchor math, class Sigmoid, final Concat.

    Its last Concat joins boxes (0-640 px) with class scores (0-1); one 8-bit scale would round every score to 0."""
    tail = [n.name for n in model.graph.node
            if n.name.startswith("/model.22/") and not n.name.startswith(("/model.22/cv2.", "/model.22/cv3."))]
    producer = next(n.name for n in model.graph.node if model.graph.output[0].name in n.output)
    assert len(tail) == 24 and producer in tail, f"unexpected decode tail: {len(tail)} nodes, output from {producer}"
    return tail


def quantize(size, per_channel, method, quantize_tail=False):
    """Quantize fp32_{size} with one config; return the candidate name (models/{name}.onnx). Existing files are kept."""
    name = f"int8_{'pc' if per_channel else 'pt'}_{method}{'_tailq' if quantize_tail else ''}_{size}"
    out = MODELS / f"{name}.onnx"
    if out.exists():
        print(f"{out.name} exists, not re-quantizing")
        return name
    prep = MODELS / f"prep_fp32_{size}.onnx"
    if not prep.exists():
        quant_pre_process(MODELS / f"fp32_{size}.onnx", prep)
    quantize_static(prep, out, CalibrationReader(size), per_channel=per_channel, calibrate_method=METHODS[method],
                    nodes_to_exclude=[] if quantize_tail else decode_tail(onnx.load(prep)),
                    extra_options=dict(EXTRA_OPTIONS), **QUANT_ARGS)
    print(f"quantized {out.name}")
    return name


def scored(name, size, fp32):
    m = ev.metrics(ev.predict(name, "validation", "clean"))
    return {"size": size, "candidate": name, "model_md5": md5(MODELS / f"{name}.onnx"), "mAP50-95": m["mAP50-95"],
            "mAP50": m["mAP50"], "recall": m["recall"], "drop_pts": 100 * (fp32["mAP50-95"] - m["mAP50-95"])}


def pick(rows):
    """One config for all sizes: smallest worst-case validation mAP50-95 drop across sizes, then smallest mean drop."""
    drops = {cfg: [r["drop_pts"] for r in rows if (r["per_channel"], r["method"]) == cfg] for cfg in CONFIGS}
    return min(CONFIGS, key=lambda cfg: (max(drops[cfg]), sum(drops[cfg]) / len(drops[cfg])))


def install(per_channel, method):
    """Copy the chosen config's three models to models/int8_{size}.onnx; never silently replace a different file."""
    winners = {}
    for size in SIZES:
        source = MODELS / f"int8_{'pc' if per_channel else 'pt'}_{method}_{size}.onnx"
        target = MODELS / f"int8_{size}.onnx"
        if target.exists() and md5(target) != md5(source):
            raise RuntimeError(f"{target.name} exists and differs from the sweep winner {source.name}; delete it deliberately")
        if not target.exists():
            shutil.copy2(source, target)
        winners[size] = {"model": target.relative_to(ROOT).as_posix(), "source": source.name, "md5": md5(target)}
    return winners


def graph_ops(path):
    """Op counts in the file and in the graph ONNX Runtime actually runs after its CPU optimizations, plus the output."""
    with tempfile.TemporaryDirectory() as tmp:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.optimized_model_filepath = str(Path(tmp) / "optimized.onnx")
        opts.log_severity_level = 3  # the saved graph is only counted, so ORT's "hardware specific" save warning is noise
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        size = sess.get_inputs()[0].shape[2]
        out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, size, size), np.float32)})[0]
        runtime = Counter(n.op_type for n in onnx.load(Path(tmp) / "optimized.onnx").graph.node)
    return Counter(n.op_type for n in onnx.load(path).graph.node), runtime, out


def tail_runs_int8(path, tail):
    """True if any decode-tail output feeds a QuantizeLinear, i.e. the tail is quantized."""
    nodes = onnx.load(path).graph.node
    outputs = {o for n in nodes if n.name in tail for o in n.output}
    return any(n.op_type == "QuantizeLinear" and n.input[0] in outputs for n in nodes)


def verify(models, tail):
    stand_in = f"measured on the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} CPUExecutionProvider"
    print(f"\nVerification, {stand_in}")
    print(f"{'model':<26} {'MB':>6} {'T6<=15':>6} {'nodes':>5} {'Q':>4} {'DQ':>4} {'Conv':>4} {'QLinearConv':>11} "
          f"{'Conv->QLinear':>13} {'float Conv':>10} {'tail INT8':>9} {'output':>15}")
    out = []
    for name in models:
        path = MODELS / f"{name}.onnx"
        file_ops, runtime, y = graph_ops(path)
        convs = file_ops["Conv"]
        qconv = runtime["QLinearConv"]
        row = {"model": path.name, "MB": path.stat().st_size / MB, "nodes": sum(file_ops.values()), "Q": file_ops["QuantizeLinear"],
               "DQ": file_ops["DequantizeLinear"], "Conv": convs, "QLinearConv": qconv, "conv_share": qconv / convs,
               "float_conv": runtime["Conv"] + runtime["FusedConv"], "tail_int8": tail_runs_int8(path, tail),
               "output": f"{tuple(y.shape)} {y.dtype}"}
        assert y.shape[:2] == (1, 84) and y.dtype == np.float32, f"{path.name}: output {y.shape} {y.dtype}"
        out.append(row)
        print(f"{row['model']:<26} {row['MB']:>6.2f} {'pass' if row['MB'] <= T6_MB else 'FAIL':>6} {row['nodes']:>5} {row['Q']:>4} "
              f"{row['DQ']:>4} {convs:>4} {qconv:>11} {f'{qconv}/{convs} {row['conv_share']:.0%}':>13} {row['float_conv']:>10} "
              f"{str(row['tail_int8']):>9} {str(tuple(y.shape)):>15}")
    return out


def config_record(per_channel, method):
    """The chosen configuration as a file a live run can replay (--config); only per_channel and the method vary."""
    return {"per_channel": per_channel, "calibrate_method": method, **{k: str(v) for k, v in QUANT_ARGS.items()}, **EXTRA_OPTIONS,
            "calibration": "calibration.csv, all 50 images", "decode_tail": "24 Detect post-processing nodes excluded (FP32)",
            "chosen_on": "validation split, see results/quant_sweep.json"}


def from_config(path):
    """Quantize only the configuration in `path` at every size, install it as models/int8_{size}.onnx, verify. No sweep."""
    path = Path(path) if Path(path).is_absolute() else ROOT / path
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg.get("per_channel"), bool) or cfg.get("calibrate_method") not in METHODS:
        raise RuntimeError(f"{path}: per_channel must be true/false and calibrate_method one of {list(METHODS)}")
    want = config_record(cfg["per_channel"], cfg["calibrate_method"])
    wrong = [k for k in want if k != "chosen_on" and cfg.get(k) != want[k]]
    if wrong:
        raise RuntimeError(f"{path}: fixed settings differ from src/quantize.py: {', '.join(wrong)}")
    for size in SIZES:
        quantize(size, cfg["per_channel"], cfg["calibrate_method"])
    install(cfg["per_channel"], cfg["calibrate_method"])
    print(f"config mode ({path.relative_to(ROOT).as_posix()}): per_channel={cfg['per_channel']}, "
          f"calibrate_method={cfg['calibrate_method']}; sweep and tail ablation skipped")
    verify([f"{p}_{s}" for s in SIZES for p in ("fp32", "int8")], decode_tail(onnx.load(MODELS / "prep_fp32_640.onnx")))


def main(config=None):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if config:
        return from_config(config)
    fp32 = {size: ev.metrics(ev.predict(f"fp32_{size}", "validation", "clean")) for size in SIZES}
    rows = []
    for size in SIZES:
        for per_channel, method in CONFIGS:
            name = quantize(size, per_channel, method)
            rows.append({"per_channel": per_channel, "method": method, **scored(name, size, fp32[size])})
    per_channel, method = pick(rows)
    tailq = scored(quantize(640, per_channel, method, quantize_tail=True), 640, fp32[640])
    winners = install(per_channel, method)
    tail = decode_tail(onnx.load(MODELS / "prep_fp32_640.onnx"))

    stand_in = f"measured on the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} CPUExecutionProvider"
    print(f"\nQuantization sweep on the validation split (40 images, 91 GT, 10 ignore), {stand_in}")
    print(f"{'size':>4} {'per_channel':>11} {'method':<10} {'mAP50-95':>8} {'drop pts':>8} {'mAP50':>6} {'recall':>6}")
    for size in SIZES:
        print(f"{size:>4} {'FP32':>11} {'-':<10} {fp32[size]['mAP50-95']:>8.4f} {'-':>8} {fp32[size]['mAP50']:>6.4f} {fp32[size]['recall']:>6.4f}")
        for r in (r for r in rows if r["size"] == size):
            mark = "  <- picked" if (r["per_channel"], r["method"]) == (per_channel, method) else ""
            label = r["method"] + ("*" if r["method"] == "entropy" else "")
            print(f"{size:>4} {str(r['per_channel']):>11} {label:<10} {r['mAP50-95']:>8.4f} {r['drop_pts']:>8.2f} "
                  f"{r['mAP50']:>6.4f} {r['recall']:>6.4f}{mark}")
    drops = [r["drop_pts"] for r in rows if (r["per_channel"], r["method"]) == (per_channel, method)]
    print(ENTROPY_NOTE)
    print(f"picked per_channel={per_channel}, calibrate_method={method}: worst drop {max(drops):.2f} pts, mean {np.mean(drops):.2f} pts "
          "(chosen by the fixed rule; on 40 images the gap to the runner-up is within noise)")
    print(f"ablation, same config with the decode tail quantized (640, validation): mAP50-95 {tailq['mAP50-95']:.4f} "
          f"(drop {tailq['drop_pts']:.2f} pts), mAP50 {tailq['mAP50']:.4f}, recall {tailq['recall']:.4f}")

    checks = verify([f"{p}_{s}" for s in SIZES for p in ("fp32", "int8")] + [tailq["candidate"]], tail)
    SWEEP_LOG.write_text(json.dumps({
        "selection": "validation split only; smallest worst-case mAP50-95 drop vs FP32 across 640/480/320, then smallest mean drop",
        "fixed": {**{k: str(v) for k, v in QUANT_ARGS.items()}, **EXTRA_OPTIONS, "calibration": "calibration.csv, all 50 images",
                  "decode_tail_excluded": tail},
        "fp32_validation": fp32,
        "sweep": rows,
        "picked": {"per_channel": per_channel, "calibrate_method": method},
        "notes": [ENTROPY_NOTE, "Validation has 40 images: the pick is a fixed-rule choice, not evidence it beats the other configs."],
        "ablation_tail_quantized": tailq,
        "winners": winners,
        "verification": checks,
    }, indent=1, default=str), encoding="utf-8")
    CONFIG_JSON.write_text(json.dumps(config_record(per_channel, method), indent=1), encoding="utf-8")
    print(f"wrote {SWEEP_LOG.relative_to(ROOT).as_posix()}, {CONFIG_JSON.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="quantize only this configuration (e.g. results/quant_config.json) and skip the sweep")
    main(parser.parse_args().config)
