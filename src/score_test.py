"""Step 5: score all six candidates once on the clean test split, write results/clean.csv, check T1 and T2.

Test predictions come from the frozen harness (src/eval.py refuses test scoring unless eval.py and preprocess.py
match their frozen hashes) and are saved to results/preds/{candidate}_test_clean.json. A rerun never re-scores:
clean.csv blocks it, and with --force the metrics are recomputed from the saved predictions only.

Run from the project root: python -m src.score_test [--force]
"""
import argparse
import csv
import hashlib
import re

import onnxruntime as ort
from ultralytics.utils.torch_utils import get_cpu_info

from src import eval as ev
from src.data import ROOT

CANDIDATES = ("fp32_640", "fp32_480", "fp32_320", "int8_640", "int8_480", "int8_320")
CLEAN_CSV = ROOT / "results" / "clean.csv"
FIELDS = ["candidate", "images", "gt_boxes", "ignore_boxes", "map50_95", "map50", "recall_025"]


def thresholds():
    """{T1..T6: limit} read from the frozen thresholds.md (refused if it no longer matches thresholds.sha256)."""
    text = (ROOT / "thresholds.md").read_bytes()
    raw = (ROOT / "thresholds.sha256").read_bytes()  # this one was saved by PowerShell as UTF-16 with a BOM
    frozen = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "ascii").split()[0].lower()
    if hashlib.sha256(text).hexdigest() != frozen:  # not an assert: python -O must not skip it
        raise RuntimeError("thresholds.md does not match thresholds.sha256")
    found = dict(re.findall(r"^\| (T\d) \|[^|\n]*\| (?:drop )?(?:>=|<=) ([\d.]+)", text.decode("utf-8"), re.M))
    if sorted(found) != [f"T{i}" for i in range(1, 7)]:
        raise RuntimeError(f"could not parse T1-T6 from thresholds.md, got {sorted(found)}")
    return {k: float(v) for k, v in found.items()}


def score():
    """The one test pass: predict() scores each candidate once and reuses its saved file afterwards."""
    results = [ev.metrics(ev.predict(c, "test", "clean")) for c in CANDIDATES]
    with open(CLEAN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({"candidate": r["candidate"], "images": r["images"], "gt_boxes": r["gt_boxes"],
                             "ignore_boxes": r["ignore_boxes"], "map50_95": f"{r['mAP50-95']:.6f}",
                             "map50": f"{r['mAP50']:.6f}", "recall_025": f"{r['recall']:.6f}"})
    print(f"wrote {CLEAN_CSV.relative_to(ROOT).as_posix()}")


def load_clean():
    """clean.csv is the single source for the printed table and the verdicts, on first run and on refusal alike."""
    with open(CLEAN_CSV, newline="", encoding="utf-8") as f:
        return [{**r, **{k: int(r[k]) for k in FIELDS[1:4]}, **{k: float(r[k]) for k in FIELDS[4:]}} for r in csv.DictReader(f)]


def report(rows, t1, t2):
    print(f"\nClean test split, measured on the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} "
          "CPUExecutionProvider, intra_op 4 / inter_op 1")
    print(f"{'candidate':<10} {'images':>6} {'GT':>4} {'ignore':>6} {'mAP50-95':>8} {'mAP50':>6} {'recall@0.25,IoU0.5':>18}")
    for r in rows:
        print(f"{r['candidate']:<10} {r['images']:>6} {r['gt_boxes']:>4} {r['ignore_boxes']:>6} "
              f"{r['map50_95']:>8.4f} {r['map50']:>6.4f} {r['recall_025']:>18.4f}")

    by_name = {r["candidate"]: r for r in rows}
    print(f"\nT1: clean mAP50 >= {t1} (test).  T2: FP32 minus INT8 clean mAP50-95 at the same size, drop <= {t2} points (test).")
    # Verdict values at stored precision, so a FAIL just under a limit never prints as a passing-looking rounded number.
    print(f"{'candidate':<10} {'T1 mAP50':>8} {'T1':>4}   {'T2 drop pts':>11} {'T2':>9}")
    for r in rows:
        name = r["candidate"]
        t1_ok = "PASS" if r["map50"] >= t1 else "FAIL"
        if name.startswith("int8_"):
            # clean.csv holds 6 decimals, so drops are exact to 1e-4 pts; rounding removes float noise at the 2.0 boundary
            drop = round(100 * (by_name[name.replace("int8_", "fp32_")]["map50_95"] - r["map50_95"]), 4)
            t2_cell = f"{drop:>11.4f} {'PASS' if drop <= t2 else 'FAIL':>9}"
        else:
            t2_cell = f"{'-':>11} {'reference':>9}"
        print(f"{name:<10} {r['map50']:>8.6f} {t1_ok:>4}   {t2_cell}")


def main(force=False):
    t = thresholds()
    t1, t2 = t["T1"], t["T2"]
    if CLEAN_CSV.exists() and not force:
        print(f"refusing to re-run: {CLEAN_CSV.relative_to(ROOT).as_posix()} exists (pass --force to recompute it from the "
              "saved test predictions); showing the saved results")
    else:
        score()
    report(load_clean(), t1, t2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute clean.csv from the saved test predictions")
    main(parser.parse_args().force)
