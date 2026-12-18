#!/usr/bin/env python3
"""Compare the screenshots of every pipeline with those of a reference pipeline.

    python verification/compare_pipelines.py out/verify
    python verification/compare_pipelines.py out/verify --reference std_gpu_cull --max-silhouette-pct 2

Input: a run_all.ps1 output directory (<dir>/<config>/<target>/shot*.png) or an
images folder in the layout of verification/baseline/images
(<config>__<target>__<shot>.png).

For each config and shot the reference image is compared with the image of every other
pipeline on
  - silhouette: share of pixels where "is background" disagrees (background = the color of
    the corner pixels of the reference; it is the clear color of every pipeline), and
  - color: share of pixels that are foreground in both and have a channel off by more
    than --threshold.

A markdown table is printed. Exit code 0, unless --max-silhouette-pct is given and some
silhouette difference is larger (then 1). Needs numpy and Pillow.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def collect(root):
    """Map (config, shot) -> {target: path}."""
    found = {}
    for path in sorted(root.glob("*/*/shot*.png")):  # run_all.ps1 layout
        found.setdefault((path.parent.parent.name, path.stem), {})[path.parent.name] = path
    for path in sorted(root.glob("*__*__*.png")):  # baseline/images layout
        config, target, shot = path.stem.split("__", 2)
        found.setdefault((config, shot), {})[target] = path
    return found


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def background_color(image):
    """Most common color among the four corners (the clear color)."""
    corners = [tuple(image[y, x]) for y in (0, -1) for x in (0, -1)]
    return np.array(max(set(corners), key=corners.count), dtype=np.int16)


def compare(reference, other, threshold):
    """(silhouette %, color %) or None if the sizes differ."""
    if reference.shape != other.shape:
        return None
    bg = background_color(reference)
    ref_fg = (reference != bg).any(axis=2)
    oth_fg = (other != bg).any(axis=2)
    silhouette = 100.0 * float((ref_fg != oth_fg).mean())
    both = ref_fg & oth_fg
    off = (np.abs(reference - other).max(axis=2) > threshold) & both
    color = 100.0 * float(off.mean())
    return silhouette, color


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="run_all.ps1 output directory")
    parser.add_argument("--reference", default="seq_cylinder_proj", help="reference pipeline (default seq_cylinder_proj)")
    parser.add_argument("--threshold", type=int, default=16, help="channel difference that counts as a color mismatch (default 16)")
    parser.add_argument("--max-silhouette-pct", type=float, default=None, help="exit 1 if a silhouette difference exceeds this")
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f"not a directory: {args.directory}", file=sys.stderr)
        return 2
    cases = collect(args.directory)
    if not cases:
        print(f"no screenshots found in {args.directory}", file=sys.stderr)
        return 2

    rows, worst, skipped = [], 0.0, 0
    for (config, shot), targets in sorted(cases.items()):
        if args.reference not in targets:
            skipped += 1
            continue
        reference = load(targets[args.reference])
        for target, path in sorted(targets.items()):
            if target == args.reference:
                continue
            result = compare(reference, load(path), args.threshold)
            if result is None:
                rows.append(f"| {config} | {shot} | {target} | size differs | - |")
                worst = max(worst, 100.0)
                continue
            worst = max(worst, result[0])
            rows.append(f"| {config} | {shot} | {target} | {result[0]:.3f} | {result[1]:.3f} |")

    print(f"Reference: `{args.reference}`, color threshold {args.threshold}\n")
    print("| config | shot | pipeline | silhouette diff % | color diff % |")
    print("|---|---|---|---|---|")
    print("\n".join(rows))
    if skipped:
        print(f"\n{skipped} config/shot pair(s) without a `{args.reference}` image were skipped.")

    if args.max_silhouette_pct is not None and worst > args.max_silhouette_pct:
        print(f"\nFAIL: silhouette difference {worst:.3f}% > {args.max_silhouette_pct}%")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
