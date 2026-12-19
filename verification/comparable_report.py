#!/usr/bin/env python3
"""Markdown table of a run_comparable.ps1 directory.

Every value is the median over the passes; the spread is (max - min) / min of the mean frame
time. Read the mean and p95 next to the median: the path has a few very slow poses.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def stats(path):
    with open(path, newline="") as file:
        times = sorted(float(row["ms"]) for row in csv.DictReader(file))
    count = len(times)
    return statistics.median(times), sum(times) / count, times[min(int(0.95 * count), count - 1)]


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    cases = defaultdict(list)
    for path in sorted(Path(sys.argv[1]).glob("pass*/*/*/*/frames.csv")):
        group, config, target = path.parts[-4:-1]
        cases[group, config, target].append(stats(path))
    if not cases:
        print("no frames.csv found", file=sys.stderr)
        return 2
    print("| primitives | config | pipeline | median ms | mean ms | p95 ms | spread of the mean % | passes |")
    print("|---|---|---|---|---|---|---|---|")
    for (group, config, target), runs in sorted(cases.items()):
        median, mean, p95 = (statistics.median(values) for values in zip(*runs))
        means = [run[1] for run in runs]
        spread = 100.0 * (max(means) - min(means)) / min(means)
        print(f"| {group} | {config} | {target} | {median:.3f} | {mean:.3f} | {p95:.3f} | {spread:.1f} | {len(runs)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
