#!/usr/bin/env python3
"""Compare a run_all.ps1 output directory against verification/baseline.

    python verification/compare.py out/verify [out/verify2 ...]
    python verification/compare.py --make-baseline out/run1 out/run2 [out/run3 ...]

With several run directories each case is judged by its fastest run (a run that
shared the machine with a build only ever looks slower).

Exit code: 0 no regression, 1 regression, 2 usage error.
"""
import argparse
import csv
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_BASELINE = Path(__file__).resolve().parent / "baseline"


def read_json(path):
    # PowerShell 5.1 may prepend a BOM.
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else None


def frame_stats(path):
    if not path.exists():
        return None
    with path.open(newline="") as handle:
        ms = [float(row["ms"]) for row in csv.DictReader(handle)]
    if not ms:
        return None
    return {
        "frames": len(ms),
        "mean": statistics.fmean(ms),
        "median": statistics.median(ms),
        "p95": float(np.percentile(ms, 95)),
    }


def load_run(out_dir):
    """Map 'config/target' to the data of one run."""
    cases = {}
    for result_file in sorted(out_dir.glob("*/*/result.json")):
        folder = result_file.parent
        cases[f"{folder.parent.name}/{folder.name}"] = {
            "result": read_json(result_file),
            "stats": frame_stats(folder / "frames.csv"),
            "shots": {p.name: p for p in sorted(folder.glob("shot*.png"))},
        }
    return cases


def load_runs(out_dirs):
    """Map 'config/target' to the list of its runs (one entry per directory that has it)."""
    runs = {}
    for out_dir in out_dirs:
        for case, data in load_run(out_dir).items():
            runs.setdefault(case, []).append(data)
    return runs


def fastest(runs):
    """The successful run with the lowest median, or the first run when none succeeded."""
    good = [r for r in runs if r["result"]["ok"] and r["stats"]]
    return min(good, key=lambda r: r["stats"]["median"]) if good else runs[0]


def cpu_text(result):
    before, after = result.get("cpu_load_before"), result.get("cpu_load_after")
    return "-" if before is None else f"{before}/{after}"


def image_diff(first, second, threshold):
    """Percentage of pixels with a channel off by more than threshold, and PSNR in dB."""
    a = np.asarray(Image.open(first).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(second).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return 100.0, 0.0
    delta = np.abs(a - b)
    percent = 100.0 * float((delta.max(axis=2) > threshold).mean())
    mse = float((delta.astype(np.float64) ** 2).mean())
    psnr = math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    return percent, psnr


def image_name(case, shot):
    return f"{case.replace('/', '__')}__{shot}"


def pct(new, old):
    return 100.0 * (new - old) / old if old else 0.0


def fmt_psnr(value):
    return "inf" if value is None or math.isinf(value) else f"{value:.1f}"


def make_baseline(out_dirs, baseline, threshold):
    runs = load_runs(out_dirs)
    images = baseline / "images"
    if images.exists():
        shutil.rmtree(images)
    images.mkdir(parents=True)

    build = read_json(out_dirs[0] / "build_status.json") or {}
    cases = {}
    lines = [
        "# Baseline",
        "",
        f"Built from {len(out_dirs)} runs of the same binaries. Times are those of the fastest run of each case;",
        "noise is (slowest - fastest) / fastest over the runs; image noise is the largest difference between runs.",
        "",
        "| case | ok | median ms | mean ms | p95 ms | noise median % | noise mean % | image noise % (PSNR dB) | cpu % before/after |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for case, case_runs in runs.items():
        best = fastest(case_runs)
        ok = all(r["result"]["ok"] and r["stats"] for r in case_runs) and len(case_runs) == len(out_dirs)
        entry = {"ok": ok, "note": best["result"]["note"], "runs": len(case_runs), "shots": {}}
        if best["stats"]:
            entry["frames"] = best["stats"]["frames"]
            for key in ("mean", "median", "p95"):
                values = [r["stats"][key] for r in case_runs if r["stats"]]
                entry[key] = round(best["stats"][key], 4) if key == "median" else round(min(values), 4)
                entry[f"noise_{key}_pct"] = round(pct(max(values), min(values)), 2)
        noise_text = []
        for shot, path in best["shots"].items():
            noise, psnr = 0.0, math.inf
            for other in case_runs:
                if other is best or shot not in other["shots"]:
                    continue
                diff, value = image_diff(path, other["shots"][shot], threshold)
                if diff >= noise:
                    noise, psnr = diff, value
            # Allowed difference for later runs, calibrated from the observed noise.
            entry["shots"][shot] = {"noise_pct": round(noise, 4), "limit_pct": round(max(2.0 * noise, noise + 0.5), 4)}
            noise_text.append(f"{noise:.3f} ({fmt_psnr(psnr)})")
            shutil.copyfile(path, images / image_name(case, shot))
        cases[case] = entry
        cell = lambda key: f"{entry[key]:.3f}" if key in entry else "-"
        lines.append(
            f"| {case} | {'yes' if ok else 'NO ' + entry['note']} | {cell('median')} | {cell('mean')} | {cell('p95')} "
            f"| {cell('noise_median_pct')} | {cell('noise_mean_pct')} | {', '.join(noise_text) or '-'} "
            f"| {cpu_text(best['result'])} |"
        )

    summary = {"pixel_threshold": threshold, "build": build, "cases": cases}
    (baseline / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", newline="\n")
    (baseline / "summary.md").write_text("\n".join(lines) + "\n", newline="\n")
    print("\n".join(lines))
    return 0


def compare(out_dirs, args):
    summary = read_json(args.baseline / "summary.json")
    if summary is None:
        print(f"No baseline in {args.baseline}", file=sys.stderr)
        return 2
    runs = load_runs(out_dirs)
    build = read_json(out_dirs[0] / "build_status.json") or {}
    threshold = summary["pixel_threshold"]
    failures = []
    lines = ["# Verification report", "", "Runs: " + ", ".join(f"`{d}`" for d in out_dirs), ""]

    lines += ["## Build", "", "| target | baseline | now |", "|---|---|---|"]
    for target, was_ok in summary["build"].items():
        now = build.get(target)
        if was_ok and now is False:
            failures.append(f"{target}: does not build")
        lines.append(f"| {target} | {'ok' if was_ok else 'FAIL'} | {'-' if now is None else 'ok' if now else 'FAIL'} |")

    lines += [
        "",
        "## Runs",
        "",
        "Median tolerance of a case is max(--max-median-pct, the noise measured when the baseline was made).",
        "",
        "| case | median ms (base) | delta % | tolerance % | mean delta % | p95 delta % | image diff % / limit (PSNR dB) | cpu % | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    compared = 0
    for case, base in summary["cases"].items():
        if case not in runs:
            lines.append(f"| {case} | - | - | - | - | - | - | - | not run |")
            if args.require_all:
                failures.append(f"{case}: not run")
            continue
        now = fastest(runs[case])
        compared += 1
        problems = []
        if base["ok"] and not now["result"]["ok"]:
            problems.append(f"run failed ({now['result']['note']})")
        median = delta = tol_text = mean_delta = p95_delta = "-"
        stats = now["stats"]
        if stats and "median" in base:
            change = pct(stats["median"], base["median"])
            tolerance = max(args.max_median_pct, base.get("noise_median_pct", 0.0))
            median = f"{stats['median']:.3f} ({base['median']:.3f})"
            delta, tol_text = f"{change:+.1f}", f"{tolerance:.1f}"
            mean_delta = f"{pct(stats['mean'], base['mean']):+.1f}"
            p95_delta = f"{pct(stats['p95'], base['p95']):+.1f}"
            if change > tolerance and stats["median"] - base["median"] > args.min_delta_ms:
                problems.append(f"median {change:+.1f}%")
        elif "median" in base:
            problems.append("no frame times")
        images = []
        for shot, info in base["shots"].items():
            if shot not in now["shots"]:
                problems.append(f"missing {shot}")
                continue
            diff, psnr = image_diff(args.baseline / "images" / image_name(case, shot), now["shots"][shot], threshold)
            limit = info["limit_pct"] if args.max_diff_pct is None else args.max_diff_pct
            images.append(f"{diff:.3f} / {limit:.3f} ({fmt_psnr(psnr)})")
            if diff > limit:
                problems.append(f"{shot} differs {diff:.2f}%")
        failures += [f"{case}: {p}" for p in problems]
        lines.append(
            f"| {case} | {median} | {delta} | {tol_text} | {mean_delta} | {p95_delta} | {', '.join(images) or '-'} "
            f"| {cpu_text(now['result'])} | {'; '.join(problems) or 'ok'} |"
        )

    if compared == 0:
        failures.append("no baseline case found in the run directories")
    lines += ["", "## Result", ""]
    lines += [f"- REGRESSION {f}" for f in failures] or ["No regression."]
    if failures:
        lines += ["", "A timing regression with a high cpu % may be noise from another build: rerun that case and pass both run directories."]
    report = args.report or out_dirs[0] / "report.md"
    report.write_text("\n".join(lines) + "\n", newline="\n")
    print("\n".join(lines))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="*", type=Path, help="output directories of run_all.ps1")
    parser.add_argument("--make-baseline", nargs="+", type=Path, metavar="RUN", help="two or more runs")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--report", type=Path, help="markdown report (default FIRST_RUN/report.md)")
    parser.add_argument("--max-median-pct", type=float, default=5.0)
    parser.add_argument("--min-delta-ms", type=float, default=0.05, help="ignore smaller median increases")
    parser.add_argument("--max-diff-pct", type=float, help="override the calibrated per-image limits")
    parser.add_argument("--pixel-threshold", type=int, default=8, help="only for --make-baseline")
    parser.add_argument("--require-all", action="store_true", help="fail when a baseline case was not run")
    args = parser.parse_args()

    if args.make_baseline:
        if len(args.make_baseline) < 2:
            parser.error("--make-baseline needs at least two runs")
        return make_baseline(args.make_baseline, args.baseline, args.pixel_threshold)
    if not args.run:
        parser.error("give at least one run directory, or --make-baseline RUN1 RUN2")
    return compare(args.run, args)


if __name__ == "__main__":
    sys.exit(main())
