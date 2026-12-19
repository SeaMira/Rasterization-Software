#!/usr/bin/env python3
"""Markdown table of a run_joint.ps1 directory: median over the passes, and the range of the medians."""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

cases, loads = defaultdict(list), []
for path in sorted(Path(sys.argv[1]).glob("pass*/*/*/frames.csv")):
    with open(path, newline="") as file:
        times = sorted(float(row["ms"]) for row in csv.DictReader(file))
    n = len(times)
    cases[path.parts[-3:-1]].append((statistics.median(times), sum(times) / n, times[int(0.95 * n)], n))
    result = json.loads((path.parent / "result.json").read_text())
    loads += [result["cpu_load_before"], result["cpu_load_after"]]
print("| primitives | version | median ms | mean ms | p95 ms | medians min-max | passes | frames |\n|---|---|---|---|---|---|---|---|")
for (scope, name), runs in sorted(cases.items(), key=lambda c: (c[0][0], statistics.median(r[0] for r in c[1]))):
    med, mean, p95, n = (statistics.median(v) for v in zip(*runs))
    low, high = min(r[0] for r in runs), max(r[0] for r in runs)
    print(f"| {scope} | {name} | {med:.3f} | {mean:.3f} | {p95:.3f} | {low:.3f}-{high:.3f} | {len(runs)} | {n} |")
loads = [x for x in loads if x is not None]
print(f"\nCPU load around the runs: median {statistics.median(loads)} %, max {max(loads)} %")
