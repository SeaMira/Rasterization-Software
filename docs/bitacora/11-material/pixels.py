"""Different pixels against a reference:  pixels.py <root> <ref tag/config> <tag/config> [...]
Counts pixels with a channel off by more than 8, and the ones that became background (holes)."""
import glob, os, sys
import numpy as np
from PIL import Image
def load(d):
    return {os.path.basename(f)[4:-4].lstrip("_") or "first": np.asarray(Image.open(f).convert("RGB")).astype(int)
            for f in glob.glob(f"{d}/*/shot*.png")}
root, ref = sys.argv[1], load(f"{sys.argv[1]}/{sys.argv[2]}")
empty = lambda a: np.abs(a - 30).max(2) <= 3
poses = sorted(ref, key=lambda p: (p != "first", int(p[1:]) if p != "first" else 0))
poses = [p for p in poses if all(p in load(f"{root}/{d}") for d in sys.argv[3:])]
print("| imagen | " + " | ".join(poses) + " | suma |\n|---" * 1 + "|---" * (len(poses) + 1) + "|")
for d in sys.argv[3:]:
    a, cells, total, thole = load(f"{root}/{d}"), [], 0, 0
    for p in poses:
        n = int((np.abs(a[p] - ref[p]).max(2) > 8).sum()); h = int((empty(a[p]) & ~empty(ref[p])).sum())
        total += n; thole += h; cells.append(f"{n} ({h})")
    print(f"| {d} | " + " | ".join(cells) + f" | {total} ({thole}) |")
