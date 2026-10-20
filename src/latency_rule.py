"""Rerun rule for the live latency run, declared before it started, and the CPU sampler the rule needs.

The first run stands unless (a) a candidate's forward-pass std_ms is above 3x its rehearsal value, or (b) a process other
than Zoom and the audit's own used more than 10% of total CPU (Task Manager convention: share of all logical CPUs) in
any 1 s sample during the run. Then results/latency* moves to results/latency_run1/ and the run is repeated once; no third.

Run from the project root:
  python -m src.latency_rule monitor <stop-file>   (beside src.latency; writes results/latency_cpu.csv until <stop-file> exists)
  python -m src.latency_rule check                 (applies the rule to results/latency.csv and results/latency_cpu.csv)
  python -m src.latency_rule scrub <csv>...        (rewrites an existing log under the privacy rule below)

Privacy: the log keeps executable paths with the user's home, venv and project folders replaced, and command lines only
for the audit's own processes, with every path dropped. Other processes' command lines can carry private arguments.
"""
import csv
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import psutil

from src.data import ROOT

CPU_CSV = ROOT / "results" / "latency_cpu.csv"
REHEARSAL = ROOT / "results" / "latency_rehearsal.csv"  # the rehearsal's forward-pass latency.csv, copied in as the std baseline
STD_FACTOR, CPU_LIMIT, LOG_FLOOR = 3, 10.0, 1.0  # CPU in percent of all logical CPUs
PRIVATE = ((Path.home(), "~"), (Path(sys.prefix), "<venv>"), (ROOT, "<project>"))


def redact(exe):
    """The executable path without the user's home, venv or project folder; the rest stays because it identifies Zoom."""
    for folder, label in PRIVATE:
        exe = re.sub(re.escape(str(folder)), label, exe, flags=re.IGNORECASE)
    return exe


def audit_cmdline(argv):
    """The audit's own command line with every path dropped; other processes' command lines are not kept."""
    if not any("src.latency" in a for a in argv):
        return ""
    return " ".join([Path(argv[0]).name] + ["<path>" if "\\" in a or "/" in a else a for a in argv[1:]])


def monitor(stop):
    n = psutil.cpu_count()
    t0 = time.monotonic()
    with open(CPU_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["t_s", "pid", "name", "cpu_pct", "exe", "cmdline"])
        while not Path(stop).exists():
            time.sleep(1)
            for p in psutil.process_iter(["name", "cpu_percent"]):  # cached instances, so cpu_percent covers the last second
                share = (p.info["cpu_percent"] or 0) / n
                if p.pid == 0 or share <= LOG_FLOOR:  # pid 0 is System Idle
                    continue
                try:
                    exe, argv = p.exe(), p.cmdline()
                except psutil.Error:
                    exe, argv = "", []
                writer.writerow([f"{time.monotonic() - t0:.1f}", p.pid, p.info["name"] or "", f"{share:.1f}", redact(exe),
                                 audit_cmdline(argv)])
            f.flush()


def scrub(path):
    """Rewrite a log made before the privacy rule existed, under that rule."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({**r, "exe": redact(r["exe"]), "cmdline": audit_cmdline(r["cmdline"].split())} for r in rows)


def other(row):
    """Not Zoom (by name or install folder) and not the audit (src.latency parent and workers, this sampler)."""
    zoom = row["name"].lower().startswith("zoom") or "\\zoom\\" in row["exe"].lower()
    return not zoom and "src.latency" not in row["cmdline"]


def stds(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["candidate"]: float(r["std_ms"]) for r in csv.DictReader(f)}


def peaks(cpu_csv):
    """[((name, pid), highest CPU share in any sample)] for processes other than Zoom and the audit, busiest first."""
    peak = defaultdict(float)
    with open(cpu_csv, newline="", encoding="utf-8") as f:
        for r in filter(other, csv.DictReader(f)):
            key = (r["name"], int(r["pid"]))
            peak[key] = max(peak[key], float(r["cpu_pct"]))
    return sorted(peak.items(), key=lambda kv: -kv[1])


def tripped(latency_csv, cpu_csv):
    """What trips the rule for one run: candidates with std above 3x rehearsal, processes above the CPU limit."""
    live, ref = stds(latency_csv), stds(REHEARSAL)
    return ([c for c in live if live[c] > STD_FACTOR * ref[c]],
            [f"{name} (pid {pid}, {v:.1f}%)" for (name, pid), v in peaks(cpu_csv) if v > CPU_LIMIT])


def check():
    assert not other({"name": "CptHost.exe", "exe": r"C:\Users\u\AppData\Roaming\Zoom\bin\CptHost.exe", "cmdline": ""})
    assert not other({"name": "python.exe", "exe": "", "cmdline": "python -m src.latency --worker int8_640"})
    assert other({"name": "MsMpEng.exe", "exe": "", "cmdline": ""})
    assert audit_cmdline([r"C:\u\python.exe", "-m", "src.latency", "--out", r"D:\p\f.csv"]) == "python.exe -m src.latency --out <path>"
    assert audit_cmdline(["Zoom.exe", "--url=zoommtg://join?confno=1"]) == ""

    latency_csv = ROOT / "results" / "latency.csv"
    live, ref = stds(latency_csv), stds(REHEARSAL)
    noisy, busy = tripped(latency_csv, CPU_CSV)
    print(f"{'candidate':<10} {'std ms':>7} {'rehearsal':>9} {'3x limit':>8}")
    for c in live:
        print(f"{c:<10} {live[c]:>7.2f} {ref[c]:>9.2f} {STD_FACTOR * ref[c]:>8.2f}{'  ABOVE' if c in noisy else ''}")
    top = peaks(CPU_CSV)
    print("peak CPU of other processes (Zoom and the audit excluded): "
          + (", ".join(f"{name} pid {pid} {v:.1f}%" for (name, pid), v in top[:5]) or f"none above {LOG_FLOOR:g}%"))
    if noisy or busy:
        print(f"RULE: rerun once. std above 3x rehearsal: {', '.join(noisy) or 'none'}; "
              f"above {CPU_LIMIT:g}% CPU: {', '.join(busy) or 'none'}")
    else:
        print(f"RULE: this run stands (no std above 3x rehearsal, no other process above {CPU_LIMIT:g}% CPU)")


if __name__ == "__main__":
    if sys.argv[1] == "monitor":
        monitor(sys.argv[2])
    elif sys.argv[1] == "scrub":
        for path in sys.argv[2:]:
            scrub(path)
    else:
        check()
