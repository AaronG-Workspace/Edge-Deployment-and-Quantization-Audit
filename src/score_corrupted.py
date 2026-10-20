"""Step 6b: score all six candidates once on the 12 corrupted test conditions, write results/corrupted.csv, check T3, T4.

Uses the frozen harness (src/eval.py); each (candidate, condition) is scored once and saved to
results/preds/{candidate}_test_{condition}.json. A rerun never re-scores: corrupted.csv blocks it, and --force
recomputes from the saved predictions only. Drops are measured against results/clean.csv (step 5).

Run from the project root: python -m src.score_corrupted [--force]
"""
import argparse
import csv
import json

import onnxruntime as ort
from ultralytics.utils.torch_utils import get_cpu_info

from src import eval as ev
from src.data import ROOT
from src.score_test import CANDIDATES, load_clean, thresholds

CORRUPTED_CSV = ROOT / "results" / "corrupted.csv"
CORRUPTIONS_LOG = ROOT / "results" / "corruptions.json"
FIELDS = ["candidate", "corruption", "severity", "images", "gt_boxes", "ignore_boxes", "map50_95", "map50", "recall_025",
          "drop_vs_clean", "amplification"]
T3_CELL = ("low_light", 2)  # thresholds.md T3: low light, severity 2
SHORT = {"gaussian_noise": "noise", "motion_blur": "blur", "low_light": "light", "rain": "rain"}


def conditions():
    """(corruption, severity) as logged in results/corruptions.json, which must exist before anything is scored."""
    return [(c["corruption"], c["severity"]) for c in json.loads(CORRUPTIONS_LOG.read_text(encoding="utf-8"))["conditions"]]


def score():
    """The one pass per (candidate, condition); drops in mAP50-95 points vs clean, from 6-decimal values as in T2."""
    clean = {r["candidate"]: r["map50_95"] for r in load_clean()}
    conds = conditions()
    rows = []
    for k, (corruption, severity) in enumerate(conds, 1):
        cond = f"{corruption}_s{severity}"
        cell = {}
        for c in CANDIDATES:
            m = ev.metrics(ev.predict(c, "test", cond))
            map50_95 = round(m["mAP50-95"], 6)
            cell[c] = {"candidate": c, "corruption": corruption, "severity": severity, "images": m["images"],
                       "gt_boxes": m["gt_boxes"], "ignore_boxes": m["ignore_boxes"], "map50_95": map50_95,
                       "map50": round(m["mAP50"], 6), "recall_025": round(m["recall"], 6),
                       "drop_vs_clean": round(100 * (clean[c] - map50_95), 4), "amplification": None}
        for c in CANDIDATES:
            if c.startswith("int8_"):
                cell[c]["amplification"] = round(cell[c]["drop_vs_clean"] - cell[c.replace("int8_", "fp32_")]["drop_vs_clean"], 4)
        rows += cell.values()
        worst = max(cell[c]["amplification"] for c in CANDIDATES if c.startswith("int8_"))
        print(f"[{k:>2}/{len(conds)}] {cond:<17} mAP50-95 " + " ".join(f"{c} {cell[c]['map50_95']:.3f}" for c in CANDIDATES)
              + f" | worst amplification {worst:+.2f} pts")

    with open(CORRUPTED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, **{k: f"{r[k]:.6f}" for k in ("map50_95", "map50", "recall_025")},
                             "drop_vs_clean": f"{r['drop_vs_clean']:.4f}",
                             "amplification": "" if r["amplification"] is None else f"{r['amplification']:.4f}"})
    print(f"wrote {CORRUPTED_CSV.relative_to(ROOT).as_posix()} ({len(rows)} rows)")


def load_corrupted():
    with open(CORRUPTED_CSV, newline="", encoding="utf-8") as f:
        return [{**r, **{k: int(r[k]) for k in ("severity", "images", "gt_boxes", "ignore_boxes")},
                 **{k: float(r[k]) for k in ("map50_95", "map50", "recall_025", "drop_vs_clean")},
                 "amplification": float(r["amplification"]) if r["amplification"] else None} for r in csv.DictReader(f)]


def report(rows, t3, t4):
    conds = list(dict.fromkeys((r["corruption"], r["severity"]) for r in rows))
    get = {(r["candidate"], r["corruption"], r["severity"]): r for r in rows}
    labels = [f"{SHORT[c]}{s}" for c, s in conds]
    r0 = rows[0]
    print(f"\nCorrupted test split ({r0['images']} images, {r0['gt_boxes']} GT, {r0['ignore_boxes']} ignore per cell), measured on "
          f"the CPU stand-in ({get_cpu_info()}) through ONNX Runtime {ort.__version__} CPUExecutionProvider, intra_op 4 / inter_op 1")
    for title, key, names in (("mAP50-95 drop vs clean, points", "drop_vs_clean", CANDIDATES),
                              ("amplification = INT8 drop minus FP32 drop, points", "amplification", [c for c in CANDIDATES if c.startswith("int8_")])):
        print(f"\n{title}")
        print(f"{'candidate':<10} " + " ".join(f"{x:>7}" for x in labels))
        for c in names:
            print(f"{c:<10} " + " ".join(f"{get[(c, *cs)][key]:>7.2f}" for cs in conds))

    print(f"\nT3: recall at conf 0.25, IoU 0.5 under low light severity 2 >= {t3}.  "
          f"T4: amplification <= {t4} points in every corruption x severity cell.")
    print(f"{'candidate':<10} {'T3 recall':>9} {'T3':>4}   {'T4 worst amplification (cell)':>30} {'T4':>9}")
    for c in CANDIDATES:
        recall = get[(c, *T3_CELL)]["recall_025"]
        if c.startswith("int8_"):
            worst = max((get[(c, *cs)]["amplification"], f"{cs[0]}_s{cs[1]}") for cs in conds)
            t4_cell = f"{worst[0]:>9.4f} ({worst[1]:<17}) {'PASS' if worst[0] <= t4 else 'FAIL':>9}"
        else:
            t4_cell = f"{'-':>30} {'reference':>9}"
        print(f"{c:<10} {recall:>9.6f} {'PASS' if recall >= t3 else 'FAIL':>4}   {t4_cell}")


def main(force=False):
    t = thresholds()
    if CORRUPTED_CSV.exists() and not force:
        print(f"refusing to re-run: {CORRUPTED_CSV.relative_to(ROOT).as_posix()} exists (pass --force to recompute it from the "
              "saved test predictions); showing the saved results")
    else:
        score()
    report(load_corrupted(), t["T3"], t["T4"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute corrupted.csv from the saved test predictions")
    main(parser.parse_args().force)
