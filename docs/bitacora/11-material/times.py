"""Frame times of out/study runs:  times.py <root> <tag> [<tag>...]; passes are <tag>_1, <tag>_2, ..."""
import csv, glob, statistics as st, sys
import numpy as np
root = sys.argv[1]
print("| tag | config | median per pass (ms) | median | mean | p95 | cuadros > 10 ms |\n|---|---|---|---|---|---|---|")
for tag in sys.argv[2:]:
    by = {}
    for f in sorted(glob.glob(f"{root}/{tag}_[0-9]/*/*/frames.csv")):
        by.setdefault(f.replace("\\", "/").split("/")[-3], []).append([float(r["ms"]) for r in csv.DictReader(open(f))])
    for config, runs in by.items():
        med = [st.median(r) for r in runs]
        print(f"| {tag} | {config} | {' / '.join('%.3f' % m for m in med)} | **{st.median(med):.3f}** | "
              f"{st.median(st.fmean(r) for r in runs):.3f} | {st.median(np.percentile(r, 95) for r in runs):.3f} | "
              f"{st.median(sum(x > 10 for x in r) for r in runs):.0f} |")
