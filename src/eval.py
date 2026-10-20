"""Step 3: evaluation harness. Score one ONNX candidate on one split and condition, save post-NMS predictions,
and compute every metric from the saved file only.

Conditions: "clean" reads data/raw; "{corruption}_s{severity}" reads the same filenames from
data/corrupted/{corruption}/{severity}/ (test split only). GT and ignore boxes are identical for every condition.

A saved predictions file is reused only while its header (model md5, code sha256, library versions, settings) and
the md5 of every image it read still match; otherwise loading raises and names the stale file. Test scoring also
requires the loaded src/eval.py and src/preprocess.py to match results/eval_frozen.sha256 and
results/preprocess_frozen.sha256. So each test condition is scored once, by the frozen harness, and never served
from a stale file.

Run from the project root: python -m src.eval   (self-check + validation sanity run; never reads test.csv)
"""
import hashlib
import json
import re
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision
from torchmetrics.detection import MeanAveragePrecision
from ultralytics.utils.ops import scale_boxes
from ultralytics.utils.torch_utils import get_cpu_info

from src.data import ROOT, load_split
from src.preprocess import SHA256 as PREPROCESS_SHA256
from src.preprocess import preprocess

MODELS = ROOT / "models"
PREDS = ROOT / "results" / "preds"
CORRUPTED = ROOT / "data" / "corrupted"
FROZEN = {"src/eval.py": ROOT / "results" / "eval_frozen.sha256", "src/preprocess.py": ROOT / "results" / "preprocess_frozen.sha256"}
CONF, NMS_IOU, MAX_DET = 0.001, 0.7, 300
OP_CONF, OP_IOU = 0.25, 0.5  # operating point for recall (T3)
CONDITION_RE = re.compile(r"^(?P<corruption>[a-z0-9_]+)_s(?P<severity>[1-9][0-9]*)$")
# Code that shapes predictions, hashed when this process loaded it: the hash must describe the code that runs.
LOADED_SHA256 = {"src/eval.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "src/preprocess.py": PREPROCESS_SHA256}
VERSIONS = {p: version(p) for p in ("ultralytics", "onnxruntime", "torch", "torchmetrics", "albumentations", "torchvision")}
VERSIONS["opencv (cv2)"] = cv2.__version__  # two opencv wheels are installed; record the one actually loaded


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def image_file(row, split, condition):
    """The image file a condition reads for one split row (boxes never change: corruptions are pixel-level only)."""
    if condition == "clean":
        return ROOT / row["image_path"]
    m = CONDITION_RE.match(condition)
    if not m:
        raise ValueError(f"condition must be 'clean' or '{{corruption}}_s{{severity}}', got {condition!r}")
    if split != "test":
        raise ValueError(f"corrupted condition {condition!r} on {split}: corruptions apply to the test split only (thresholds.md)")
    return CORRUPTED / m["corruption"] / m["severity"] / Path(row["image_path"]).name


def check_frozen(frozen=FROZEN):
    """Test is scored only by the frozen harness: each loaded source must match its results/*_frozen.sha256."""
    bad = []
    for f, path in frozen.items():
        h = path.read_text(encoding="ascii").strip().lower() if path.exists() else None
        if h != LOADED_SHA256[f]:
            bad.append(f"{path.name} {'is missing' if h is None else f'does not match the loaded {f}'}")
    if bad:
        raise RuntimeError(f"refusing to score test: {'; '.join(bad)}")


def header(candidate, split, condition):
    edited = [f for f, h in LOADED_SHA256.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if edited:
        raise RuntimeError(f"{', '.join(edited)} changed on disk after this process imported it; restart the kernel first")
    model = MODELS / f"{candidate}.onnx"
    return {
        "candidate": candidate,
        "split": split,
        "condition": condition,
        "model": model.relative_to(ROOT).as_posix(),
        "model_md5": _md5(model),
        "code_sha256": dict(LOADED_SHA256),
        "versions": dict(VERSIONS),
        "conf": CONF,
        "nms_iou": NMS_IOU,
        "max_det": MAX_DET,
    }


def stale_inputs(have, want):
    """Names of the inputs whose saved value differs from the current one (empty list = fresh)."""
    out = [f"{want['model']} md5" if k == "model_md5" else k
           for k in want if k not in ("code_sha256", "versions") and have.get(k) != want[k]]
    out += [f"{f} sha256" for f in want["code_sha256"] if have.get("code_sha256", {}).get(f) != want["code_sha256"][f]]
    return out + [f"{p} version" for p in want["versions"] if have.get("versions", {}).get(p) != want["versions"][p]]


def load_fresh(path, want=None):
    """Load a predictions file; raise, naming it, if anything that shaped it changed since it was written."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    h = saved["header"]
    stale = stale_inputs(h, want or header(h["candidate"], h["split"], h["condition"]))
    changed = [p["image_path"] for p in saved["images"] if not (ROOT / p["image_path"]).exists() or _md5(ROOT / p["image_path"]) != p["md5"]]
    if changed:
        stale.append(f"{len(changed)} image file(s), first {changed[0]}")
    if stale:
        raise RuntimeError(f"stale predictions file {Path(path).relative_to(ROOT).as_posix()}: {', '.join(stale)} changed "
                           "since it was written. Not loading it; delete it deliberately to re-score.")
    return saved


def session(model_path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def decode(out, size, orig_shape):
    """(1, 84, N) raw output -> post-NMS person boxes (xyxy, original-image pixels) and scores, best first."""
    p = torch.from_numpy(out[0])  # rows: cx, cy, w, h, then 80 COCO class scores
    keep = p[4] > CONF  # person is COCO class 0; use its own score, not the argmax class (as ultralytics val does)
    xy, wh, scores = p[:2, keep].T, p[2:4, keep].T, p[4, keep]
    boxes = torch.cat([xy - wh / 2, xy + wh / 2], dim=1)
    keep = torchvision.ops.nms(boxes, scores, NMS_IOU)[:MAX_DET]
    return scale_boxes((size, size), boxes[keep], orig_shape), scores[keep]


def predict(candidate, split, condition):
    """Run the candidate over a split once and save results/preds/{candidate}_{split}_{condition}.json;
    reuse it only if fresh."""
    if split == "test":
        check_frozen()
    path = PREDS / f"{candidate}_{split}_{condition}.json"
    name = path.relative_to(ROOT).as_posix()
    want = header(candidate, split, condition)
    if path.exists():
        load_fresh(path, want)
        print(f"reusing {name} (header and image md5s match)")
        return path

    size = int(candidate.rsplit("_", 1)[1])
    sess = session(MODELS / f"{candidate}.onnx")
    images = []
    for row in load_split(split):
        file = image_file(row, split, condition)
        md5 = _md5(file)
        if condition == "clean" and md5 != row["md5"]:
            raise RuntimeError(f"{row['image_path']} md5 differs from {split}.csv")
        x, shape = preprocess(file, size)
        boxes, scores = decode(sess.run(None, {sess.get_inputs()[0].name: x})[0], size, shape)
        images.append({"image_path": file.relative_to(ROOT).as_posix(), "md5": md5, "boxes": boxes.tolist(), "scores": scores.tolist()})
    PREDS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"header": want, "images": images}), encoding="utf-8")
    print(f"scored {len(images)} {split} images ({condition}) with {want['model']} -> {name}")
    return path


def _continuous(boxes):
    """PASCAL 1-based inclusive pixel boxes -> continuous 0-based coordinates: [xmin-1, ymin-1, xmax, ymax].

    Penn-Fudan annotations say "Top left pixel co-ordinates : (1, 1)". Pixel i (1-based) covers [i-1, i] in the
    continuous coordinates the model predicts in, so a box from pixel xmin to pixel xmax spans [xmin-1, xmax].
    The shift is worth about 2 mAP50-95 points: fp32_640 on validation scores 0.8796 with it and 0.8601 without
    (independent faster_coco_eval recompute in the step 3 review); mAP50 barely moves (0.9746 vs 0.9745).
    Frozen convention: changing it mid-audit would move every mAP50-95 cell and void comparisons across them.
    """
    return [[x1 - 1, y1 - 1, x2, y2] for x1, y1, x2, y2 in boxes]


def targets(rows):
    """GT boxes as label 0; the 78 added objects as iscrowd=1 so the COCO matcher skips detections on them."""
    out = []
    for r in rows:
        boxes = _continuous(r["boxes"]) + _continuous(r["ignore_boxes"])
        out.append({
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.zeros(len(boxes), dtype=torch.int64),
            "iscrowd": torch.tensor([0] * len(r["boxes"]) + [1] * len(r["ignore_boxes"]), dtype=torch.int64),
        })
    return out


def _coco(preds, gt, **kwargs):
    m = MeanAveragePrecision(iou_type="bbox", backend="faster_coco_eval", max_detection_thresholds=[1, 10, MAX_DET], **kwargs)
    m.update(preds, gt)
    return m.compute()


def score(preds, rows):
    """mAP50-95 and mAP50 over all saved detections; recall at conf > 0.25, IoU 0.5 from the same detections, filtered."""
    gt = targets(rows)
    full = _coco(preds, gt)
    op = [{k: v[p["scores"] > OP_CONF] for k, v in p.items()} for p in preds]
    recall = _coco(op, gt, iou_thresholds=[OP_IOU])[f"mar_{MAX_DET}"]
    return {"mAP50-95": full["map"].item(), "mAP50": full["map_50"].item(), "recall": recall.item()}


def metrics(path):
    """Every metric from a saved predictions file (refused if stale); the model is not run."""
    saved = load_fresh(path)
    h = saved["header"]
    rows = load_split(h["split"])
    expected = [image_file(r, h["split"], h["condition"]).relative_to(ROOT).as_posix() for r in rows]
    assert expected == [p["image_path"] for p in saved["images"]], f"{path}: images differ from {h['split']}.csv"
    preds = [{
        "boxes": torch.tensor(p["boxes"], dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(p["scores"], dtype=torch.float32),
        "labels": torch.zeros(len(p["scores"]), dtype=torch.int64),
    } for p in saved["images"]]
    counts = {"images": len(rows), "gt_boxes": sum(r["n_boxes"] for r in rows), "ignore_boxes": sum(len(r["ignore_boxes"]) for r in rows)}
    return {"candidate": h["candidate"], "split": h["split"], "condition": h["condition"], **counts, **score(preds, rows)}


def print_table(results, title):
    print(f"{title}, measured on the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} "
          "CPUExecutionProvider, intra_op 4 / inter_op 1")
    print(f"{'candidate':<10} {'split':<10} {'condition':<16} {'images':>6} {'GT':>4} {'ignore':>6} "
          f"{'mAP50-95':>8} {'mAP50':>6} {'recall@0.25,IoU0.5':>18}")
    for r in results:
        print(f"{r['candidate']:<10} {r['split']:<10} {r['condition']:<16} {r['images']:>6} {r['gt_boxes']:>4} {r['ignore_boxes']:>6} "
              f"{r['mAP50-95']:>8.4f} {r['mAP50']:>6.4f} {r['recall']:>18.4f}")


def selfcheck():
    """Synthetic asserts: the letterbox round-trips through decode, the metric honors iscrowd and the operating conf,
    conditions resolve to the right files, and the stale and freeze checks fire. Reads no test data."""
    h, w, box = 300, 500, [100, 50, 220, 260]  # a white rectangle at known continuous x1, y1, x2, y2
    img = np.zeros((h, w, 3), np.uint8)
    img[box[1]:box[3], box[0]:box[2]] = 255
    with tempfile.TemporaryDirectory() as tmp:
        cv2.imwrite(str(Path(tmp) / "rect.png"), img)
        for size in (640, 480, 320):
            x, shape = preprocess(Path(tmp) / "rect.png", size)
            ys, xs = np.nonzero(x[0, 0] > 0.9)  # rectangle pixels in the letterboxed input; pad is 114/255
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            out = np.zeros((1, 84, 1), np.float32)
            out[0, :5, 0] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0.9]
            got = decode(out, size, shape)[0][0].tolist()
            assert np.allclose(got, box, atol=2), f"letterbox round trip at {size}: {got} vs {box}"

    rows = load_split("validation")
    gt = targets(rows)

    def fake(gt_score, detect_ignore=True):
        """Every GT box detected at gt_score; every ignore box detected at 1.0 (ranked above all GT) or not at all."""
        out = []
        for t in gt:
            keep = (t["iscrowd"] == 0) | detect_ignore
            scores = torch.where(t["iscrowd"].bool(), 1.0, gt_score)
            out.append({"boxes": t["boxes"][keep], "labels": t["labels"][keep], "scores": scores[keep]})
        return out

    as_fp = score(fake(0.9), rows)  # if ignore detections counted as FP, precision would drop
    assert all(abs(v - 1) < 1e-9 for v in as_fp.values()), f"ignore boxes scored as FP: {as_fp}"
    as_gt = score(fake(0.9, detect_ignore=False), rows)  # if ignore boxes counted as GT, recall would drop
    assert all(abs(v - 1) < 1e-9 for v in as_gt.values()), f"ignore boxes scored as GT: {as_gt}"
    low = score(fake(0.2), rows)  # GT detections below the operating conf: mAP unchanged, recall must drop to 0
    assert abs(low["mAP50-95"] - 1) < 1e-9 and low["recall"] == 0, f"operating-conf filter wrong: {low}"

    def raises(fn, exc):
        try:
            fn()
        except exc:
            return True
        return False

    row = rows[0]  # path resolution only; no file is opened
    assert image_file(row, "validation", "clean") == ROOT / row["image_path"]
    assert image_file(row, "test", "low_light_s2") == CORRUPTED / "low_light" / "2" / Path(row["image_path"]).name
    for bad in ("lowlight", "low_light_s0", "Low_light_s2", "low_light_2", "clean_s"):
        assert raises(lambda: image_file(row, "test", bad), ValueError), f"bad condition accepted: {bad}"
    assert raises(lambda: image_file(row, "validation", "low_light_s2"), ValueError), "corruption accepted on validation"

    want = header("fp32_640", "validation", "clean")
    edited = {**want, "model_md5": "0", "code_sha256": {**want["code_sha256"], "src/eval.py": "0"},
              "versions": {**want["versions"], "torch": "0"}}
    assert stale_inputs(want, want) == []
    assert stale_inputs(edited, want) == ["models/fp32_640.onnx md5", "src/eval.py sha256", "torch version"]

    with tempfile.TemporaryDirectory() as tmp:
        frozen = {f: Path(tmp) / p.name for f, p in FROZEN.items()}
        assert raises(lambda: check_frozen(frozen), RuntimeError), "missing freeze files accepted"
        for f, p in frozen.items():
            p.write_text(LOADED_SHA256[f].upper() + "\n")
        check_frozen(frozen)
        for f, p in frozen.items():  # each file alone, wrong or missing, must block test scoring
            p.write_text("0" * 64)
            assert raises(lambda: check_frozen(frozen), RuntimeError), f"wrong {p.name} accepted"
            p.unlink()
            assert raises(lambda: check_frozen(frozen), RuntimeError), f"missing {p.name} accepted"
            p.write_text(LOADED_SHA256[f])
    print("selfcheck OK: letterbox round trip at 640/480/320, ignore boxes neither TP nor FP, recall honors conf 0.25, "
          "condition paths, stale check, freeze check")


def main():
    selfcheck()
    result = metrics(predict("fp32_640", "validation", "clean"))
    print_table([result], "\nValidation sanity check (validation split only, not test)")


if __name__ == "__main__":
    main()
