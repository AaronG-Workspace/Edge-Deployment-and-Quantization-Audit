"""Step 7: latency (ONNX Runtime session.run only) and model size of the six candidates on the CPU stand-in.

Each candidate is timed in its own subprocess: ORT CPU session, intra_op 4 / inter_op 1, ORT_ENABLE_ALL, one fixed
input (validation.csv row 0 through the frozen preprocessing, built once by the parent), 50 warmup runs discarded,
1,000 runs timed with perf_counter_ns around session.run only. A forward pass (T5 is judged on it) and a reverse-order
pass (thermal-drift check) run back to back, with a 10 s pause before every candidate after the first.

Run from the project root: python -m src.latency [--force]
"""
import argparse
import csv
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import winreg
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.data import ROOT

# The timed worker process loads only numpy and onnxruntime; parent-only modules (preprocess pulls in ultralytics
# and torch, score_test pulls in the eval stack) are imported inside the parent functions.
MODELS = ROOT / "models"
RAW = {"forward": ROOT / "results" / "latency_raw", "reverse": ROOT / "results" / "latency_raw" / "reverse"}
SUMMARY = {"forward": ROOT / "results" / "latency.csv", "reverse": ROOT / "results" / "latency_reverse.csv"}
ENV_JSON = ROOT / "results" / "latency_env.json"
WARMUP, RUNS, PAUSE_S, INTRA, INTER = 50, 1000, 10, 4, 1
MB = 1_048_576
FIELDS = ["candidate", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "size_mb"]
POWER_MODES = {"ded574b5-45a0-4f42-8737-46345c09c238": "Best performance", "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
               "": "Balanced", "00000000-0000-0000-0000-000000000000": "Balanced"}


def worker(candidate, input_npy, out_csv):
    """Runs in its own process. Times session.run only and writes the raw nanoseconds."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = INTRA
    opts.inter_op_num_threads = INTER
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(MODELS / f"{candidate}.onnx"), opts, providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"], sess.get_providers()
    feed = {sess.get_inputs()[0].name: np.load(input_npy)}
    for _ in range(WARMUP):
        sess.run(None, feed)
    times = np.empty(RUNS, np.int64)
    gc.disable()  # timeit's convention: a Python GC pause must not be counted as model time
    for i in range(RUNS):
        t0 = time.perf_counter_ns()
        sess.run(None, feed)
        times[i] = time.perf_counter_ns() - t0
    gc.enable()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "ns"])
        writer.writerows(enumerate(times.tolist()))


def summarize(candidate, raw_csv):
    with open(raw_csv, newline="", encoding="utf-8") as f:
        ms = np.array([int(r["ns"]) for r in csv.DictReader(f)]) / 1e6
    assert len(ms) == RUNS, f"{raw_csv}: {len(ms)} timings"
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])  # numpy default (linear interpolation)
    return {"candidate": candidate, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "mean_ms": ms.mean(),
            "std_ms": ms.std(ddof=1), "size_mb": (MODELS / f"{candidate}.onnx").stat().st_size / MB}


def environment():
    """What the stand-in actually was during the run, to set beside the thresholds.md declaration."""
    from ultralytics.utils.torch_utils import get_cpu_info

    class PowerStatus(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte),
                    ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]

    status = PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    ac = status.ac == 1
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes") as key:
        try:
            overlay = winreg.QueryValueEx(key, "ActiveOverlayAcPowerScheme" if ac else "ActiveOverlayDcPowerScheme")[0]
        except FileNotFoundError:
            overlay = ""
    tasks = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return {
        "cpu": get_cpu_info(),
        "logical_cpus": os.cpu_count(),
        "threads": f"intra_op {INTRA} / inter_op {INTER}",
        "graph_optimization": "ORT_ENABLE_ALL",
        "onnxruntime": ort.__version__,
        "power_plan": subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip(),
        "power_mode": f"{POWER_MODES.get(overlay, 'unknown')} ({overlay or 'no overlay'})",
        "ac_power": ac,
        "battery_saver": status.saver == 1,
        "zoom_running": any(line.strip('"').lower().startswith("zoom") for line in tasks.splitlines()),
    }


def measure(forward_only=False, pause=PAUSE_S):
    """Forward (then, by default, reverse) order, each candidate in a fresh subprocess, a pause before all but the first."""
    from src.data import load_split
    from src.preprocess import preprocess
    from src.score_test import CANDIDATES

    image = load_split("validation")[0]
    start = environment()
    with tempfile.TemporaryDirectory() as tmp:
        for size in {int(c.rsplit("_", 1)[1]) for c in CANDIDATES}:
            np.save(Path(tmp) / f"input_{size}.npy", preprocess(ROOT / image["image_path"], size)[0])
        passes = ["forward"] if forward_only else ["forward", "reverse"]
        order = {"forward": list(CANDIDATES), "reverse": list(reversed(CANDIDATES))}
        plan = [(name, c) for name in passes for c in order[name]]
        for k, (name, c) in enumerate(plan):
            if k:
                time.sleep(pause)
            out = RAW[name] / f"{c}.csv"
            subprocess.run([sys.executable, "-m", "src.latency", "--worker", c, "--input", str(Path(tmp) / f"input_{c.rsplit('_', 1)[1]}.npy"),
                            "--out", str(out)], cwd=ROOT, check=True)
            s = summarize(c, out)
            print(f"[{k + 1:>2}/{len(plan)}] {name:<7} {c:<9} p50 {s['p50_ms']:7.2f} ms  p95 {s['p95_ms']:7.2f} ms  p99 {s['p99_ms']:7.2f} ms")
    end = environment()

    if forward_only:  # a reverse pass from an earlier measurement does not belong to these numbers
        SUMMARY["reverse"].unlink(missing_ok=True)
        shutil.rmtree(RAW["reverse"], ignore_errors=True)
    for name in passes:
        with open(SUMMARY[name], "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for c in CANDIDATES:
                writer.writerow({k: v if k == "candidate" else f"{v:.4f}" for k, v in summarize(c, RAW[name] / f"{c}.csv").items()})
    ENV_JSON.write_text(json.dumps({
        "input": {"image": image["image_path"], "md5": image["md5"], "split": "validation", "row": 0},
        "protocol": {"warmup": WARMUP, "timed_runs": RUNS, "pause_s": pause, "timer": "time.perf_counter_ns around session.run only",
                     "gc": "disabled during the timed loop", "passes": passes, "order": {name: order[name] for name in passes}},
        "declared_in_thresholds_md": "plugged in, Windows power mode 'Best performance', Zoom recording running during the live session",
        "note": provenance({"start": start, "end": end}),
        "start": start,
        "end": end,
    }, indent=1), encoding="utf-8")
    print(f"wrote {', '.join(SUMMARY[p].relative_to(ROOT).as_posix() for p in passes)}, {ENV_JSON.relative_to(ROOT).as_posix()}, "
          "raw timings in results/latency_raw/")


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["candidate"]: {k: float(v) for k, v in r.items() if k != "candidate"} for r in csv.DictReader(f)}


def provenance(env):
    """Latency provenance line, from the Zoom check latency_env.json logged at the start and end of the run."""
    zoom = env["start"]["zoom_running"] or env["end"]["zoom_running"]
    return "Zoom recording running, live measurement" if zoom else "rehearsal measurement without Zoom"


def report(t5, t6):
    env = json.loads(ENV_JSON.read_text(encoding="utf-8"))
    s = env["start"]
    print(f"\nLatency, measured on the CPU stand-in ({s['cpu']}, {s['logical_cpus']} logical CPUs) through ONNX Runtime "
          f"{s['onnxruntime']} CPUExecutionProvider, {s['threads']}, {s['graph_optimization']}, batch 1, session.run only, "
          f"{WARMUP} warmup + {RUNS} timed runs, {env['protocol']['pause_s']:g} s pause between candidates")
    for when in ("start", "end"):
        e = env[when]
        print(f"  {when:<5}: {e['power_plan']} | power mode {e['power_mode']} | AC power {e['ac_power']} | "
              f"battery saver {e['battery_saver']} | Zoom running {e['zoom_running']}")
    print(f"  declared in thresholds.md: {env['declared_in_thresholds_md']}. This run: {provenance(env)}; "
          "the city's hardware is the next test of T5.")

    fwd = load(SUMMARY["forward"])
    print(f"\nForward pass (T5 judged here)\n{'candidate':<10} {'p50':>8} {'p95':>8} {'p99':>8} {'mean':>8} {'std':>7} {'MB':>7}   "
          f"{'T5 p95<=' + format(t5, 'g') + ' ms':>16} {'T6 <=' + format(t6, 'g') + ' MB':>13}")
    for c, r in fwd.items():
        print(f"{c:<10} {r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} {r['p99_ms']:>8.2f} {r['mean_ms']:>8.2f} {r['std_ms']:>7.2f} "
              f"{r['size_mb']:>7.2f}   {'PASS' if r['p95_ms'] <= t5 else 'FAIL':>16} {'PASS' if r['size_mb'] <= t6 else 'FAIL':>13}")

    if not SUMMARY["reverse"].exists():
        print("\nReverse pass: not run (--forward-only), so there is no thermal-drift check for this measurement.")
        return
    rev = load(SUMMARY["reverse"])
    print(f"\nReverse pass (thermal-drift check)\n{'candidate':<10} {'p95 fwd':>8} {'p95 rev':>8} {'rev-fwd':>8}")
    for c in fwd:
        print(f"{c:<10} {fwd[c]['p95_ms']:>8.2f} {rev[c]['p95_ms']:>8.2f} {rev[c]['p95_ms'] - fwd[c]['p95_ms']:>+8.2f}")
    worst = max(fwd, key=lambda c: abs(rev[c]["p95_ms"] - fwd[c]["p95_ms"]))
    diff = rev[worst]["p95_ms"] - fwd[worst]["p95_ms"]
    print(f"largest p95 difference between passes: {diff:+.2f} ms ({worst}, {100 * diff / fwd[worst]['p95_ms']:+.1f}% of its forward p95)")


def main(force=False, forward_only=False, pause=PAUSE_S):
    from src.score_test import thresholds

    t = thresholds()
    if SUMMARY["forward"].exists() and not force:
        print(f"refusing to re-measure: {SUMMARY['forward'].relative_to(ROOT).as_posix()} exists (pass --force to re-measure); "
              "showing the saved results")
    else:
        measure(forward_only, pause)
    report(t["T5"], t["T6"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-measure (overwrites the saved timings)")
    parser.add_argument("--forward-only", action="store_true", help="skip the reverse-order thermal-drift pass")
    parser.add_argument("--pause", type=float, default=PAUSE_S, help=f"seconds between candidates (default {PAUSE_S})")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--input", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.input, args.out)
    else:
        main(args.force, args.forward_only, args.pause)
