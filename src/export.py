"""Step 2: export YOLOv8n to static-shape FP32 ONNX at 640/480/320, then check parity with PyTorch on one validation image.

Run from the project root: python -m src.export [--force]
Existing files are kept (ultralytics stamps an export date, so a re-export changes the md5 that saved predictions check).
"""
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_cpu_info

from src.data import CACHE, ROOT, SEED, load_split
from src.preprocess import preprocess

MODELS = ROOT / "models"
SIZES = (640, 480, 320)
MB = 1_048_576


def export(size, pt, force=False):
    out = MODELS / f"fp32_{size}.onnx"
    if out.exists() and not force:
        print(f"{out.name} exists, not re-exporting (pass --force to rebuild)")
    else:
        path = YOLO(pt).export(format="onnx", imgsz=size, opset=17, dynamic=False, simplify=True, batch=1, device="cpu")
        Path(path).replace(out)
    model = onnx.load(out)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    assert opset == 17 and dims == [1, 3, size, size], f"{out.name}: opset {opset}, input {dims}"
    return out


def parity(onnx_path, torch_model, x):
    """Same tensor through PyTorch and an ORT CPU session; return output shape and max |diff| (all, boxes px, scores)."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    with torch.no_grad():
        ref = torch_model(torch.from_numpy(x))[0].numpy()
    assert got.shape == ref.shape, f"{onnx_path.name}: ORT {got.shape} vs torch {ref.shape}"
    diff = np.abs(got - ref)
    return got.shape, diff.max(), diff[:, :4].max(), diff[:, 4:].max()


def main(force=False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    MODELS.mkdir(exist_ok=True)
    pt = MODELS / "yolov8n.pt"
    if not pt.exists():
        shutil.copy2(CACHE / "yolov8n.pt", pt)  # ultralytics writes the .onnx next to the .pt; keep the cache untouched
    torch_model = YOLO(pt).model.eval()
    image = load_split("validation")[0]["image_path"]

    rows = []
    for size in SIZES:
        path = export(size, pt, force)
        rows.append((path, *parity(path, torch_model, preprocess(ROOT / image, size)[0])))

    print(f"\nFP32 export parity, measured on the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} CPUExecutionProvider")
    print(f"parity image: {image} (validation.csv row 0)")
    print(f"{'model':<15} {'output shape':<15} {'max|diff|':>10} {'boxes px':>10} {'scores':>10} {'size MB':>8}")
    for path, shape, d_all, d_box, d_score in rows:
        print(f"{path.name:<15} {str(shape):<15} {d_all:>10.2e} {d_box:>10.2e} {d_score:>10.2e} {path.stat().st_size / MB:>8.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-export even if the .onnx files exist")
    main(parser.parse_args().force)
