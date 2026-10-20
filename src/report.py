"""Step 8: bootstrap intervals, Pareto chart and readiness table, from saved predictions and CSVs only (no model runs).

Bootstrap: 1,000 resamples by default (--resamples N) of the 80 test images (seed 42), one index matrix shared by every series so all
differences are paired, scored with the frozen harness's own metric (src.eval.targets + src.eval._coco). The decision
rule is applied exactly as frozen in thresholds.md, by point estimate; intervals are reported beside it.

Run from the project root: python -m src.report [--force] [--resamples N]   (--force recomputes the bootstrap samples)
"""
import argparse
import csv
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src import eval as ev  # noqa: E402
from src.data import ROOT, SEED, load_split  # noqa: E402
from src.latency import ENV_JSON, RAW, SUMMARY, provenance  # noqa: E402
from src.latency import load as load_latency  # noqa: E402
from src.latency_rule import CPU_LIMIT, tripped  # noqa: E402
from src.score_corrupted import load_corrupted  # noqa: E402
from src.score_test import CANDIDATES, load_clean, thresholds  # noqa: E402

RESULTS = ROOT / "results"
SAMPLES = RESULTS / "bootstrap_samples.npz"
BOOTSTRAP_CSV = RESULTS / "bootstrap.csv"
PARETO = RESULTS / "pareto.png"
READINESS = RESULTS / "readiness.md"
RUN1 = RESULTS / "latency_run1"  # a first latency run set aside under src/latency_rule.py
B = 1000  # default resample count; --resamples overrides it
CORRUPTIONS = ("gaussian_noise", "motion_blur", "low_light", "rain")
SHORT = {"gaussian_noise": "noise", "motion_blur": "blur", "low_light": "low light", "rain": "rain"}
METRICS = ("mAP50-95", "mAP50")
INK = {"surface": "#fcfcfb", "primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
       "axis": "#c3c2b7", "frontier": "#2a78d6"}  # reference palette: chart chrome + categorical slot 1


# ---------- facts from the saved CSVs ----------

def facts():
    """Everything the table and chart need, per candidate, from clean.csv, corrupted.csv and latency*.csv."""
    clean = {r["candidate"]: r for r in load_clean()}
    cells = {(r["candidate"], r["corruption"], r["severity"]): r for r in load_corrupted()}
    fwd = load_latency(SUMMARY["forward"])
    rev = load_latency(SUMMARY["reverse"]) if SUMMARY["reverse"].exists() else {}  # absent after latency --forward-only
    out = {}
    for c in CANDIDATES:
        mine = [r for (cand, _, _), r in cells.items() if cand == c]
        drop = max(mine, key=lambda r: r["drop_vs_clean"])
        amp = max(mine, key=lambda r: r["amplification"]) if c.startswith("int8_") else None
        out[c] = {
            "precision": "INT8 (QDQ U8S8, FP32 decode tail)" if c.startswith("int8_") else "FP32",
            "input": int(c.rsplit("_", 1)[1]),
            "size_mb": fwd[c]["size_mb"], "p50": fwd[c]["p50_ms"], "p95": fwd[c]["p95_ms"], "p99": fwd[c]["p99_ms"],
            "p95_reverse": rev[c]["p95_ms"] if rev else None,
            "map50_95": clean[c]["map50_95"], "map50": clean[c]["map50"], "recall": clean[c]["recall_025"],
            "s3": {k: cells[(c, k, 3)]["map50_95"] for k in CORRUPTIONS},
            "worst_drop": (drop["drop_vs_clean"], f"{drop['corruption']}_s{drop['severity']}"),
            "worst_amp": (amp["amplification"], f"{amp['corruption']}_s{amp['severity']}") if amp else None,
            "t3_recall": cells[(c, "low_light", 2)]["recall_025"],
            "counts": (clean[c]["images"], clean[c]["gt_boxes"], clean[c]["ignore_boxes"]),
        }
        out[c]["worst_s3"] = min(out[c]["s3"].values())
    return out


def verdicts(F, t):
    """{candidate: {T1..T6: (passed or None when not applicable, value)}} by point estimate, as frozen."""
    out = {}
    for c, f in F.items():
        fp32 = F.get(c.replace("int8_", "fp32_"))
        t2 = round(100 * (fp32["map50_95"] - f["map50_95"]), 4) if c.startswith("int8_") else None
        out[c] = {
            "T1": (f["map50"] >= t["T1"], f["map50"]),
            "T2": (t2 <= t["T2"], t2) if t2 is not None else (None, None),
            "T3": (f["t3_recall"] >= t["T3"], f["t3_recall"]),
            "T4": (f["worst_amp"][0] <= t["T4"], f["worst_amp"][0]) if f["worst_amp"] else (None, None),
            "T5": (f["p95"] <= t["T5"], f["p95"]),
            "T6": (f["size_mb"] <= t["T6"], f["size_mb"]),
        }
    return out


def decide(F, V):
    """thresholds.md decision rule: drop any failure; drop dominated survivors; pick the frontier's best clean mAP50-95."""
    failures = {c: [k for k, (ok, _) in v.items() if ok is False] for c, v in V.items()}
    survivors = [c for c in CANDIDATES if not failures[c]]
    dominated = {c: [o for o in survivors if F[o]["p95"] < F[c]["p95"] and F[o]["map50_95"] > F[c]["map50_95"]] for c in survivors}
    frontier = [c for c in survivors if not dominated[c]]
    pick = max(frontier, key=lambda c: F[c]["map50_95"]) if frontier else None
    return {"failures": {c: f for c, f in failures.items() if f}, "survivors": survivors,
            "dominated": {c: d for c, d in dominated.items() if d}, "frontier": frontier, "pick": pick}


# ---------- bootstrap ----------

def needed_series(F):
    series = [(c, "clean") for c in CANDIDATES] + [(c, "low_light_s3") for c in CANDIDATES]
    for c, f in F.items():  # each INT8's worst amplification cell, and its FP32 pair, so that column has an interval too
        if f["worst_amp"]:
            for cand in (c.replace("int8_", "fp32_"), c):
                if (cand, f["worst_amp"][1]) not in series:
                    series.append((cand, f["worst_amp"][1]))
    return series


def preds_path(candidate, condition):
    return ev.PREDS / f"{candidate}_test_{condition}.json"


def load_preds(candidate, condition):
    saved = ev.load_fresh(preds_path(candidate, condition))  # refuses a stale predictions file
    return [{"boxes": torch.tensor(p["boxes"], dtype=torch.float32).reshape(-1, 4), "scores": torch.tensor(p["scores"], dtype=torch.float32),
             "labels": torch.zeros(len(p["scores"]), dtype=torch.int64)} for p in saved["images"]]


def sources(series):
    return {f"{c}|{cond}": hashlib.md5(preds_path(c, cond).read_bytes()).hexdigest() for c, cond in series}


def compute_bootstrap(series, resamples):
    """Point estimate and `resamples` paired resamples of (mAP50-95, mAP50) per series, with the frozen metric."""
    gt = ev.targets(load_split("test"))
    idx = np.random.default_rng(SEED).integers(0, len(gt), size=(resamples, len(gt)))
    clean = {r["candidate"]: r for r in load_clean()}
    corr = {(r["candidate"], f"{r['corruption']}_s{r['severity']}"): r for r in load_corrupted()}
    arrays = {"idx": idx}
    for k, (c, cond) in enumerate(series, 1):
        preds = load_preds(c, cond)
        full = ev._coco(preds, gt)  # the harness's own metric call (same settings as ev.score)
        point = np.array([full["map"].item(), full["map_50"].item()])
        saved = clean[c] if cond == "clean" else corr[(c, cond)]
        assert np.allclose(point, [saved["map50_95"], saved["map50"]], atol=1e-6), f"{c} {cond}: {point} vs saved CSV"
        samples = np.empty((resamples, 2))
        for b, draw in enumerate(idx):
            m = ev._coco([preds[i] for i in draw], [gt[i] for i in draw])
            samples[b] = m["map"].item(), m["map_50"].item()
        arrays[f"{c}|{cond}|point"], arrays[f"{c}|{cond}|samples"] = point, samples
        print(f"[{k:>2}/{len(series)}] bootstrap {c} {cond}: mAP50-95 {point[0]:.4f} "
              f"[{np.percentile(samples[:, 0], 2.5):.4f}, {np.percentile(samples[:, 0], 97.5):.4f}]")
    arrays["sources"] = np.array(json.dumps(sources(series)))
    np.savez(SAMPLES, **arrays)


def saved_resamples():
    return np.load(SAMPLES)["idx"].shape[0]


def load_bootstrap(series):
    """{(candidate, condition): (point[2], samples[n, 2])}; refuses samples built from different prediction files."""
    z = np.load(SAMPLES)
    saved = json.loads(str(z["sources"]))
    now = sources(series)
    stale = [k for k in now if saved.get(k) != now[k]]
    if stale:
        raise RuntimeError(f"{SAMPLES.relative_to(ROOT).as_posix()} was built from other prediction files ({', '.join(stale)}); rerun with --force")
    return {(c, cond): (z[f"{c}|{cond}|point"], z[f"{c}|{cond}|samples"]) for c, cond in series}


def ci(samples):
    return tuple(np.percentile(samples, [2.5, 97.5]))


def bootstrap_rows(S, F):
    rows = []

    def add(kind, cand, ref, cond, metric, unit, point, samples):
        lo, hi = ci(samples)
        rows.append({"kind": kind, "candidate": cand, "reference": ref, "condition": cond, "metric": metric, "unit": unit,
                     "point": point, "ci_low": lo, "ci_high": hi})

    for (c, cond), (pt, smp) in S.items():
        for k, metric in enumerate(METRICS):
            add("value", c, "", cond, metric, "fraction", pt[k], smp[:, k])
    for size in (640, 480, 320):
        f, q = S[(f"fp32_{size}", "clean")], S[(f"int8_{size}", "clean")]
        for k, metric in enumerate(METRICS):
            add("fp32_minus_int8", f"fp32_{size}", f"int8_{size}", "clean", metric, "points", 100 * (f[0][k] - q[0][k]), 100 * (f[1][:, k] - q[1][:, k]))
    a, b = S[("fp32_480", "clean")], S[("fp32_640", "clean")]
    for k, metric in enumerate(METRICS):
        add("fp32_480_minus_fp32_640", "fp32_480", "fp32_640", "clean", metric, "points", 100 * (a[0][k] - b[0][k]), 100 * (a[1][:, k] - b[1][:, k]))
    for q in (c for c in CANDIDATES if c.startswith("int8_")):
        f = q.replace("int8_", "fp32_")
        for cell in dict.fromkeys(["low_light_s3", F[q]["worst_amp"][1]]):
            amp = lambda x: 100 * ((x[(q, "clean")] - x[(q, cell)]) - (x[(f, "clean")] - x[(f, cell)]))  # noqa: E731
            add("amplification", q, f, cell, "mAP50-95", "points", amp({k: v[0][0] for k, v in S.items()}),
                amp({k: v[1][:, 0] for k, v in S.items()}))
    return rows


def write_bootstrap_csv(rows, resamples):
    with open(BOOTSTRAP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "candidate", "reference", "condition", "metric", "unit", "point", "ci_low", "ci_high",
                                          "resamples", "images", "seed"], lineterminator="\n")
        w.writeheader()
        for r in rows:
            fmt = "{:.6f}" if r["unit"] == "fraction" else "{:.4f}"
            w.writerow({**r, **{k: fmt.format(r[k]) for k in ("point", "ci_low", "ci_high")}, "resamples": resamples, "images": 80, "seed": SEED})


def find(rows, kind, cand, cond, metric="mAP50-95"):
    return next(r for r in rows if (r["kind"], r["candidate"], r["condition"], r["metric"]) == (kind, cand, cond, metric))


# ---------- latency detail from the raw timings ----------

def raw_ms(which, c):
    with open(RAW[which] / f"{c}.csv", newline="", encoding="utf-8") as f:
        return np.array([int(r["ns"]) for r in csv.DictReader(f)]) / 1e6


def worst_block_p95(ms, block=100):
    return max(np.percentile(ms[i:i + block], 95) for i in range(0, len(ms), block))


def worst_blocks(c):
    """{pass: worst 100-run block p95} for the latency passes that were measured (forward only after --forward-only)."""
    return {w: worst_block_p95(raw_ms(w, c)) for w in RAW if (RAW[w] / f"{c}.csv").exists()}


def fmt_blocks(blocks):
    return ", ".join(f"{w} {v:.2f} ms" for w, v in blocks.items())


def drift():
    """Within-run drift over every measured run: first-100 vs last-100 median, and p95 sensitivity to dropping the first 100."""
    runs = [(w, c, raw_ms(w, c)) for w in RAW for c in CANDIDATES if (RAW[w] / f"{c}.csv").exists()]
    rises = [(w, c, np.median(ms[:100]), np.median(ms[-100:])) for w, c, ms in runs]
    up = [r for r in rises if r[3] > r[2]]
    largest = max(up, key=lambda r: r[3] / r[2]) if up else None
    p95_shift = max(abs(np.percentile(ms[100:], 95) - np.percentile(ms, 95)) for _, _, ms in runs)
    halves = max(abs(np.percentile(ms[:len(ms) // 2], 95) - np.percentile(ms[len(ms) // 2:], 95)) for _, _, ms in runs)
    return len(up), len(runs), largest, p95_shift, halves


# ---------- chart ----------

# Label offsets in points, (dx, dy, ha), per panel; placed after looking at the render so labels clear marks and lines.
LABEL_OFFSETS = {
    "map50_95": {"fp32_320": (-9, 8, "right"), "int8_320": (9, -14, "left"), "fp32_480": (13, 7, "left")},
    "worst_s3": {"int8_320": (9, -14, "left"), "int8_480": (9, -14, "left"), "fp32_480": (13, 7, "left")},
}


def pareto_chart(F, D, S, t, caption):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": INK["axis"],
                         "axes.labelcolor": INK["secondary"], "xtick.color": INK["muted"], "ytick.color": INK["muted"],
                         "text.color": INK["primary"]})
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.6, 8.4), facecolor=INK["surface"],
                                      gridspec_kw={"hspace": 0.24, "top": 0.835, "bottom": 0.15, "left": 0.1, "right": 0.97})
    frontier = sorted(D["frontier"], key=lambda c: F[c]["p95"])
    for ax, key, title in ((top, "map50_95", "Clean test mAP50-95, 95% bootstrap interval"),
                           (bottom, "worst_s3", "Worst severity-3 corrupted mAP50-95 (lowest of noise, blur, low light, rain); "
                                                "frontier from the clean decision rule")):
        ax.set_facecolor(INK["surface"])
        ax.grid(color=INK["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=10, color=INK["primary"])
        ax.axvline(t["T5"], color=INK["secondary"], linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.plot([F[c]["p95"] for c in frontier], [F[c][key] for c in frontier], color=INK["frontier"], linewidth=2, zorder=2)
        for c in CANDIDATES:
            x, y = F[c]["p95"], F[c][key]
            color = INK["frontier"] if c in frontier else INK["muted"]
            marker = "X" if c in D["failures"] else ("o" if c.startswith("fp32_") else "s")
            if ax is top:
                lo, hi = ci(S[(c, "clean")][1][:, 0])
                ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=1.2, capsize=3, zorder=2)
            ax.scatter(x, y, s=80, marker=marker, color=color, edgecolors=INK["surface"], linewidths=2, zorder=4)
            if c == D["pick"]:
                ax.scatter(x, y, s=330, facecolors="none", edgecolors=INK["primary"], linewidths=1.3, zorder=3)
            dx, dy, ha = LABEL_OFFSETS[key].get(c, (9, 4, "left"))
            ax.annotate(c, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, ha=ha,
                        color=INK["primary"] if c in frontier else INK["secondary"], zorder=5)
        ax.text(t["T5"], 1.0, f"  T5 SLA: p95 ≤ {t['T5']:g} ms", transform=ax.get_xaxis_transform(), va="top", fontsize=8,
                color=INK["secondary"])
    top.set_ylabel("mAP50-95")
    bottom.set_ylabel("mAP50-95")
    bottom.set_xlabel("p95 latency, ms (ONNX Runtime session.run, batch 1, forward pass)")
    bottom.set_xlim(0, max(F[c]["p95"] for c in CANDIDATES) * 1.18)
    fig.text(0.1, 0.96, "Pareto view: p95 latency vs accuracy", fontsize=12.5, color=INK["primary"], weight="bold")
    fig.text(0.1, 0.895, caption.replace("; latency", ";\nlatency"), fontsize=8.3, color=INK["secondary"], va="center", linespacing=1.5)
    handles = [Line2D([], [], color=INK["frontier"], marker="o", linewidth=2, label="frontier (connected)"),
               Line2D([], [], color=INK["muted"], marker="o", linestyle="none", label="dominated survivor"),
               Line2D([], [], color=INK["muted"], marker="X", linestyle="none", label="fails a threshold"),
               Line2D([], [], color=INK["secondary"], marker="o", linestyle="none", label="FP32"),
               Line2D([], [], color=INK["secondary"], marker="s", linestyle="none", label="INT8"),
               Line2D([], [], color=INK["primary"], marker="o", markerfacecolor="none", markersize=12, linestyle="none", label="pick"),
               Line2D([], [], color=INK["secondary"], linestyle=(0, (4, 3)), label="T5 SLA")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8.3, bbox_to_anchor=(0.53, 0.035))
    fig.savefig(PARETO, dpi=150, facecolor=INK["surface"], metadata={"Software": None})
    plt.close(fig)


# ---------- readiness.md ----------

def reversal_template():
    """The 'Evidence that would reverse the verdict' bullets, read verbatim from the frozen thresholds.md."""
    text = (ROOT / "thresholds.md").read_text(encoding="utf-8")
    section = text.split("## Evidence that would reverse the verdict", 1)[1].split("\n## ", 1)[0]
    return [line[2:].strip() for line in section.splitlines() if line.startswith("- ")]


def fmt_ci(lo, hi, digits=4):
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def rerun_note(t):
    """One line on an archived first latency run, or None when there was no rerun."""
    if not (RUN1 / "latency.csv").exists():
        return None
    first, final = load_latency(RUN1 / "latency.csv"), load_latency(SUMMARY["forward"])
    noisy, busy = tripped(RUN1 / "latency.csv", RUN1 / "latency_cpu.csv")
    why = [f"std above 3x rehearsal: {', '.join(noisy)}"] if noisy else []
    why += [f"above {CPU_LIMIT:g}% of total CPU: {', '.join(busy)}"] if busy else []
    same = all((first[c]["p95_ms"] <= t["T5"]) == (final[c]["p95_ms"] <= t["T5"]) for c in CANDIDATES)
    moved = max(CANDIDATES, key=lambda c: abs(first[c]["p95_ms"] - final[c]["p95_ms"]))
    return (f"Latency rerun: run 1 (results/latency_run1/) was set aside under the rerun rule declared before it "
            f"(src/latency_rule.py; {'; '.join(why) or 'no trip recorded'}); run 2 is the one reported here. T5 verdicts are "
            f"{'the same' if same else 'different'} in both runs; the largest p95 change is {moved} "
            f"({first[moved]['p95_ms']:.2f} -> {final[moved]['p95_ms']:.2f} ms).")


def readiness(F, V, D, S, rows, t, env, caption):
    pick = D["pick"]
    cell = lambda ok, text: f"{'PASS' if ok else 'FAIL'} {text}" if ok is not None else "n/a"  # noqa: E731
    md = ["# Readiness: YOLOv8n person detector, FP32 vs INT8 at 640 / 480 / 320", "", caption.replace("\n", " "), ""]

    md += ["## Measurements, one row per candidate", "", caption.replace("\n", " ") + " Intervals: 95% paired percentile bootstrap.", "",
           "| candidate | precision | input | size MB | p50 ms | p95 ms | p99 ms | clean mAP50-95 [95% CI] | clean mAP50 [95% CI] | recall@0.25 "
           "| s3 noise | s3 blur | s3 low light | s3 rain | worst drop pts (cell) | worst amplification pts [95% CI] (cell) |",
           "|---" * 16 + "|"]
    for c in CANDIDATES:
        f = F[c]
        m95 = find(rows, "value", c, "clean")
        m50 = find(rows, "value", c, "clean", "mAP50")
        if f["worst_amp"]:
            a = find(rows, "amplification", c, f["worst_amp"][1])
            amp = f"{f['worst_amp'][0]:.2f} {fmt_ci(a['ci_low'], a['ci_high'], 2)} ({f['worst_amp'][1]})"
        else:
            amp = "reference"
        md.append(f"| {c} | {f['precision']} | {f['input']} | {f['size_mb']:.2f} | {f['p50']:.2f} | {f['p95']:.2f} | {f['p99']:.2f} "
                  f"| {f['map50_95']:.4f} {fmt_ci(m95['ci_low'], m95['ci_high'])} | {f['map50']:.4f} {fmt_ci(m50['ci_low'], m50['ci_high'])} "
                  f"| {f['recall']:.4f} | " + " | ".join(f"{f['s3'][k]:.4f}" for k in CORRUPTIONS)
                  + f" | {f['worst_drop'][0]:.2f} ({f['worst_drop'][1]}) | {amp} |")
    md += ["", "Worst amplification interval: for the cell that is worst by point estimate (not an interval on the maximum over 12 cells, "
           "which would carry selection bias).", ""]

    md += ["## Thresholds (thresholds.md, by point estimate)", "", caption.replace("\n", " "), "",
           f"| candidate | T1 clean mAP50 >= {t['T1']:.2f} [95% CI] | T2 drop <= {t['T2']:.1f} pts [95% CI] | T3 recall low light s2 >= {t['T3']:.2f} "
           f"| T4 amplification <= {t['T4']:.1f} pts | T5 p95 <= {t['T5']:g} ms | T6 size <= {t['T6']:g} MB | all six |", "|---" * 8 + "|"]
    for c in CANDIDATES:
        v = V[c]
        m50 = find(rows, "value", c, "clean", "mAP50")
        t2 = (f"{v['T2'][1]:.2f} " + fmt_ci(*(lambda r: (r["ci_low"], r["ci_high"]))(find(rows, "fp32_minus_int8", c.replace("int8_", "fp32_"), "clean")), 2)
              if v["T2"][0] is not None else "")
        t4 = ""
        if v["T4"][1] is not None:
            a = find(rows, "amplification", c, F[c]["worst_amp"][1])
            t4 = f"{v['T4'][1]:.2f} {fmt_ci(a['ci_low'], a['ci_high'], 2)} ({F[c]['worst_amp'][1]})"
        md.append(f"| {c} | {cell(v['T1'][0], f'{v['T1'][1]:.4f} ' + fmt_ci(m50['ci_low'], m50['ci_high']))} | {cell(v['T2'][0], t2)} "
                  f"| {cell(v['T3'][0], f'{v['T3'][1]:.4f}')} | {cell(v['T4'][0], t4)} "
                  f"| {cell(v['T5'][0], f'{v['T5'][1]:.2f}')} | {cell(v['T6'][0], f'{v['T6'][1]:.2f}')} "
                  f"| {'FAIL: ' + ', '.join(D['failures'][c]) if c in D['failures'] else 'PASS'} |")
    md += ["", "T2 and T4 are INT8-only (n/a for the FP32 references). T2 interval: paired bootstrap of FP32 minus INT8 at the same size. "
           "T4 interval: the worst cell by point estimate. Verdicts use the point estimate, as frozen; an interval that crosses a limit "
           "is reported, not used to flip a verdict.", ""]
    crossing = [f"{c} {k} (interval reaches {hi:.2f} vs limit {lim:g})" for c in CANDIDATES for k, kind, lim in (("T2", "fp32_minus_int8", t["T2"]), ("T4", "amplification", t["T4"]))
                if c.startswith("int8_") for hi in [find(rows, kind, c.replace("int8_", "fp32_") if kind == "fp32_minus_int8" else c,
                                                         "clean" if kind == "fp32_minus_int8" else F[c]["worst_amp"][1])["ci_high"]] if hi > lim]
    if crossing:
        md += ["Intervals that cross a limit while the point estimate passes: " + "; ".join(crossing) + ".", ""]
    rerun = rerun_note(t)
    if rerun:
        md += [rerun, ""]

    md += ["## Decision rule (thresholds.md, applied as frozen, by point estimate)", "",
           "1. Drop every candidate that fails any threshold: " + (", ".join(f"{c} ({', '.join(f)})" for c, f in D["failures"].items()) or "none") + ".",
           f"   Survivors: {', '.join(D['survivors']) or 'none'}.",
           "2. Drop dominated survivors (another survivor is both faster at p95 and higher in clean mAP50-95): "
           + (", ".join(f"{c} (by {', '.join(by)})" for c, by in D["dominated"].items()) or "none") + ".",
           f"   Frontier: {', '.join(sorted(D['frontier'], key=lambda c: F[c]['p95'])) or 'none'}.",
           f"3. Recommend the frontier point with the highest clean mAP50-95: **{pick or 'none'}**"
           + (f" ({F[pick]['map50_95']:.4f})." if pick else "."),
           "4. If no candidate survives, the verdict is NO-GO.", ""]

    md += [caption.replace("\n", " "), ""]
    prov = provenance(json.loads(ENV_JSON.read_text(encoding="utf-8")))
    if pick:
        verdict = f"GO: {pick}"
        applicable = "T1-T6" if pick.startswith("int8_") else "every applicable threshold (T1, T3, T5, T6; T2 and T4 apply to INT8 only)"
        rationale = (f"{pick} passes {applicable} by point estimate and finds {F[pick]['t3_recall']:.1%} of the {F[pick]['counts'][1]} GT pedestrians "
                     "at the operating threshold under "
                     f"low light severity 2, but its p95 is {F[pick]['p95']:.2f} ms against the {t['T5']:g} ms SLA on the stand-in ({prov}); "
                     f"the city's hardware is the next test of T5, and the GO stands only if p95 stays within {t['T5']:g} ms there.")
    else:
        verdict = "NO-GO"
        rationale = ("No candidate passes all six thresholds (" + "; ".join(f"{c}: {', '.join(f)}" for c, f in D["failures"].items())
                     + "), so the verdict is escalated with the failing thresholds named, not softened.")
    md += ["| go/no-go | safety rationale |", "|---|---|", f"| **{verdict}** | {rationale} |", ""]

    if pick:
        V_alt = {c: dict(v) for c, v in V.items()}
        V_alt[pick]["T5"] = (False, None)
        alt = decide(F, V_alt)["pick"]
        bp = worst_blocks(pick)
        pair = S[(pick, "clean")], S[(alt, "clean")] if alt else None
        n_up, n_runs, largest, p95_shift, halves = drift()
        pause = json.loads(ENV_JSON.read_text(encoding="utf-8"))["protocol"]["pause_s"]
        md += ["## What flips the pick", "", caption.replace("\n", " "), "",
               f"- **{pick} latency margin.** p95 {F[pick]['p95']:.2f} ms, {t['T5'] - F[pick]['p95']:.2f} ms under the {t['T5']:g} ms SLA. "
               f"Worst 100-run block p95: {fmt_blocks(bp)}" + (" (above the SLA)." if max(bp.values()) > t["T5"] else ".")]
        if alt:
            d = 100 * (pair[0][0][0] - pair[1][0][0])
            lo, hi = ci(100 * (pair[0][1][:, 0] - pair[1][1][:, 0]))
            within = lo <= 0 <= hi
            size_ratio = F[alt]["size_mb"] / F[pick]["size_mb"]
            size_cmp = f"{alt} is {size_ratio:.1f}x larger" if size_ratio >= 1 else f"{alt} is {1 / size_ratio:.1f}x smaller"
            md += [f"- **{pick} minus {alt}, clean mAP50-95:** {d:+.2f} points, 95% paired bootstrap CI [{lo:+.2f}, {hi:+.2f}]"
                   + ("; the interval includes 0, so the lead is within noise on 80 images." if within
                      else "; the interval excludes 0, so the lead holds on these 80 images."),
                   f"- **{alt} headroom.** p95 {F[alt]['p95']:.2f} ms, {t['T5'] - F[alt]['p95']:.2f} ms under the SLA; worst 100-run block p95 "
                   f"{fmt_blocks(worst_blocks(alt))}. Size {F[alt]['size_mb']:.2f} MB vs {F[pick]['size_mb']:.2f} MB ({size_cmp})."]
            if alt.startswith("int8_"):
                t2 = find(rows, "fp32_minus_int8", alt.replace("int8_", "fp32_"), "clean")
                md += [f"- **{alt} quantization budget.** T2 drop {t2['point']:.2f} points, 95% CI [{t2['ci_low']:.2f}, {t2['ci_high']:.2f}]: "
                       f"the upper end is {t['T2'] - t2['ci_high']:.2f} points under the {t['T2']:g}-point budget, so as the fallback pick it "
                       "passes T2 with little room on 80 images."]
        if largest:
            md += [f"- **Within-run drift.** The median of the last 100 timed runs exceeds the first 100 in {n_up} of {n_runs} measurements "
                   f"(largest: {largest[1]} {largest[0]}, {largest[2]:.1f} -> {largest[3]:.1f} ms), consistent with the turbo budget recovering "
                   f"during each {pause:g} s pause and decaying under sustained load. Dropping the first 100 runs moves any p95 by at most "
                   f"{p95_shift:.2f} ms, but the p95 of the first and last 500 runs differs by up to {halves:.2f} ms, so a longer sustained "
                   "load than 1,000 runs could raise p95."]
        md += [f"- **The pick depends on T5 on the city's hardware.** If {pick}'s p95 exceeds {t['T5']:g} ms there, it fails T5 and the "
               f"frozen rule picks {alt or 'nothing (NO-GO)'}" + (f" (clean mAP50-95 {F[alt]['map50_95']:.4f})." if alt else "."), ""]

    md += ["## Evidence that would reverse the verdict", "", "Template from thresholds.md (unchanged there), filled in here:", ""]
    for line in reversal_template():
        md.append(f"- {line}")
    if pick:
        md += ["", f"For this verdict ({verdict}): the hardware condition has a measured stand-in value ({prov}), {pick} p95 {F[pick]['p95']:.2f} ms "
               f"(worst 100-run block {max(worst_blocks(pick).values()):.2f} ms), and the "
               f"city's hardware is the next test of T5. Recall under low light s2 is {F[pick]['t3_recall']:.4f} on 80 test images; "
               "strata absent from this test set (night without streetlight, crowds, child or wheelchair pedestrians) are untested. "
               "The recall-drift condition has no data yet: production monitoring starts at deployment."]
    READINESS.write_text("\n".join(md) + "\n", encoding="utf-8")


# ---------- main ----------

def main(force=False, resamples=B):
    t = thresholds()
    F = facts()
    V = verdicts(F, t)
    D = decide(F, V)
    series = needed_series(F)
    if force or not SAMPLES.exists() or saved_resamples() != resamples:
        if SAMPLES.exists() and not force:
            print(f"saved samples hold {saved_resamples():,} resamples, {resamples:,} requested: recomputing")
        compute_bootstrap(series, resamples)
    else:
        print(f"reusing {SAMPLES.relative_to(ROOT).as_posix()} ({resamples:,} resamples; pass --force to recompute)")
    S = load_bootstrap(series)
    n = saved_resamples()
    rows = bootstrap_rows(S, F)
    write_bootstrap_csv(rows, n)

    env_all = json.loads(ENV_JSON.read_text(encoding="utf-8"))
    env = env_all["start"]
    images, gt, ignore = F[CANDIDATES[0]]["counts"]
    passes = "" if SUMMARY["reverse"].exists() else ", forward pass only"
    caption = (f"Test split: {images} images, {gt} GT boxes, {ignore} ignore boxes per cell. Measured on the CPU stand-in ({env['cpu']}, "
               f"{env['logical_cpus']} logical CPUs)\nthrough ONNX Runtime {env['onnxruntime']} CPUExecutionProvider, {env['threads']}; "
               f"latency: {provenance(env_all)}{passes}; the city's hardware is the next test of T5. Bootstrap: {n:,} resamples, seed 42.")
    pareto_chart(F, D, S, t, caption)
    readiness(F, V, D, S, rows, t, env, caption)
    print(f"wrote {', '.join(p.relative_to(ROOT).as_posix() for p in (BOOTSTRAP_CSV, PARETO, READINESS))}")
    print(f"decision: failures {D['failures']}, dominated {D['dominated']}, frontier {D['frontier']}, pick {D['pick']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute the bootstrap samples")
    parser.add_argument("--resamples", type=int, default=B, help=f"bootstrap resamples (default {B})")
    args = parser.parse_args()
    main(args.force, args.resamples)
