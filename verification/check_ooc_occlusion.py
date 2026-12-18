#!/usr/bin/env python3
"""Checks that the HiZ occlusion culling of cuda_outofcore_pipeline removes nothing visible.

HiZ is conservative, so with a still camera it must give the picture of occlusion "none".
compare.py cannot see a violation that is already in the baseline; this compares two runs:

    run_all.ps1 -OutDir out/v -Configs package_552k_ooc_none,package_552k_ooc_hiz
    python verification/check_ooc_occlusion.py out/v

Exit code 1 if a screenshot lacks more than --max-missing-pct of the covered pixels.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TARGET = "cuda_outofcore_pipeline"


def covered(path):
    """Pixels where something was drawn (the background is a uniform 30, 30, 30)."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    return np.abs(rgb - 30).max(axis=2) > 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="output directory of run_all.ps1")
    parser.add_argument("--configs", nargs="+", default=["package_552k_ooc_hiz"])
    parser.add_argument("--reference", default="package_552k_ooc_none")
    parser.add_argument("--max-missing-pct", type=float, default=0.05)
    args = parser.parse_args()

    shots = sorted((args.run / args.reference / TARGET).glob("shot*.png"))
    if not shots:
        print(f"no screenshots of {args.reference} in {args.run}", file=sys.stderr)
        return 2
    failed = False
    for config in args.configs:
        for shot in shots:
            other = args.run / config / TARGET / shot.name
            if not other.exists():
                print(f"{config} {shot.name}: missing")
                failed = True
                continue
            reference = covered(shot)
            missing = 100.0 * (reference & ~covered(other)).sum() / max(int(reference.sum()), 1)
            bad = missing > args.max_missing_pct
            failed |= bad
            print(f"{config} {shot.name}: {missing:.3f} % of the covered pixels missing{'  FAIL' if bad else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
