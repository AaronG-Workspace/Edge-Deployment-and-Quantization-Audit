"""Assert the three splits are disjoint by md5, then print image and box counts per split.

Run from the project root: python -m src.check_splits
"""
import hashlib
from itertools import combinations

from src.data import ROOT, SIZES, load_split

splits = {name: load_split(name) for name in SIZES}
md5s = {name: {r["md5"] for r in rows} for name, rows in splits.items()}

for name, rows in splits.items():
    assert len(md5s[name]) == len(rows), f"{name}: duplicate md5 inside the split"
    for r in rows:
        assert hashlib.md5((ROOT / r["image_path"]).read_bytes()).hexdigest() == r["md5"], f"md5 mismatch: {r['image_path']}"
for a, b in combinations(md5s, 2):
    overlap = md5s[a] & md5s[b]
    assert not overlap, f"{a} and {b} share {len(overlap)} images"

print(f"{'split':<12} {'images':>6} {'boxes':>6} {'ignore':>6}")
for name, rows in splits.items():
    print(f"{name:<12} {len(rows):>6} {sum(r['n_boxes'] for r in rows):>6} {sum(len(r['ignore_boxes']) for r in rows):>6}")
total_images = sum(len(rows) for rows in splits.values())
total_boxes = sum(r["n_boxes"] for rows in splits.values() for r in rows)
total_ignore = sum(len(r["ignore_boxes"]) for rows in splits.values() for r in rows)
print(f"{'total':<12} {total_images:>6} {total_boxes:>6} {total_ignore:>6}")
assert (total_images, total_boxes, total_ignore) == (170, 345, 78), "expected 170 images, 345 GT boxes, 78 ignore boxes"
print("OK: splits disjoint by md5, every md5 matches the file on disk")
