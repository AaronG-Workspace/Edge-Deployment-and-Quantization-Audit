"""Step 1: unzip Penn-Fudan, parse the PASCAL boxes, split once with seed 42 into CSVs.

Run from the project root: python -m src.data [--force]
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("AUDIT_CACHE", ROOT / "cache"))  # holds PennFudanPed.zip and yolov8n.pt
RAW = ROOT / "data" / "raw"
DATASET = RAW / "PennFudanPed"
SPLITS = ROOT / "data" / "splits"
SEED = 42
SIZES = {"calibration": 50, "validation": 40, "test": 80}
FIELDS = ["image_path", "md5", "n_boxes", "boxes", "ignore_boxes"]

IMAGE_RE = re.compile(r'^Image filename : "(.+)"', re.M)
COUNT_RE = re.compile(r"^Objects with ground truth : (\d+)", re.M)
BOX_RE = re.compile(r"^Bounding box for object (\d+).*:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)", re.M)


def parse_annotation(txt):
    """Return (image path relative to data/raw, {object index: [xmin, ymin, xmax, ymax]}) as written (1-based pixels)."""
    text = txt.read_text(encoding="ascii")
    objects = {int(i): [int(v) for v in box] for i, *box in BOX_RE.findall(text)}
    expected = int(COUNT_RE.search(text).group(1))
    assert len(objects) == expected, f"{txt.name}: parsed {len(objects)} boxes, header says {expected}"
    assert all(0 < x1 < x2 and 0 < y1 < y2 for x1, y1, x2, y2 in objects.values()), f"{txt.name}: bad box {objects}"
    return IMAGE_RE.search(text).group(1), objects


def added_objects():
    """(image filename, object index) pairs labeled after the original paper; scored as ignore regions, not GT."""
    lines = (DATASET / "added-object-list.txt").read_text(encoding="ascii").splitlines()[1:]
    return {(name, int(idx)) for name, idx in (line.split("\t") for line in lines if line.strip())}


def build_rows():
    added = added_objects()
    rows = []
    for txt in sorted((DATASET / "Annotation").glob("*.txt")):
        image, objects = parse_annotation(txt)
        path = RAW / image
        boxes = [b for i, b in sorted(objects.items()) if (path.name, i) not in added]
        ignore = [b for i, b in sorted(objects.items()) if (path.name, i) in added]
        rows.append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
            "n_boxes": len(boxes),
            "boxes": json.dumps(boxes, separators=(",", ":")),
            "ignore_boxes": json.dumps(ignore, separators=(",", ":")),
        })
    n_ignore = sum(len(json.loads(r["ignore_boxes"])) for r in rows)
    assert (len(rows), sum(r["n_boxes"] for r in rows), n_ignore) == (170, 345, len(added)), "expected 170 images, 345 GT boxes, every added object found"
    return rows


def split(rows):
    # Sort first so the seeded shuffle never depends on filesystem listing order.
    rows = sorted(rows, key=lambda r: r["image_path"])
    random.Random(SEED).shuffle(rows)
    out, start = {}, 0
    for name, n in SIZES.items():
        out[name] = sorted(rows[start:start + n], key=lambda r: r["image_path"])
        start += n
    return out


def load_split(name):
    """The only way later code reads a split."""
    with open(SPLITS / f"{name}.csv", newline="", encoding="utf-8") as f:
        return [{**r, "n_boxes": int(r["n_boxes"]), "boxes": json.loads(r["boxes"]), "ignore_boxes": json.loads(r["ignore_boxes"])}
                for r in csv.DictReader(f)]


def main(force=False):
    if not DATASET.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(CACHE / "PennFudanPed.zip") as z:
            z.extractall(RAW)
        print(f"unzipped PennFudanPed.zip -> {DATASET.relative_to(ROOT).as_posix()}")
    else:
        print(f"{DATASET.relative_to(ROOT).as_posix()} already present, not unzipping")

    existing = [f"{n}.csv" for n in SIZES if (SPLITS / f"{n}.csv").exists()]
    if existing and not force:
        print(f"refusing to overwrite {', '.join(existing)} in data/splits/ (pass --force to rebuild)")
        return

    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, rows in split(build_rows()).items():
        # Fixed newline, encoding, and JSON separators so --force rebuilds byte-identical files.
        with open(SPLITS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote data/splits/{name}.csv: {len(rows)} images, {sum(r['n_boxes'] for r in rows)} boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild the split CSVs (byte-identical)")
    main(parser.parse_args().force)
