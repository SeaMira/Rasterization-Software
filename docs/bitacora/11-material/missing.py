"""Blocks wanted but not resident, per frame, in the timed part:  missing.py <root> <tag>..."""
import csv, glob, sys, re
import numpy as np
print("| caso | cuadros con huecos (%) | faltan por cuadro (media) | p95 | máximo | mediana (ms) | subidos / expulsados / descartados / precargados |\n|---|---|---|---|---|---|---|")
for tag in sys.argv[2:]:
    d = f"{sys.argv[1]}/{tag}"
    m = np.array([float(r["avg_numRequests"]) for r in csv.DictReader(open(f"{d}/stream.csv"))])[-480:]
    ms = [float(r["ms"]) for r in csv.DictReader(open(glob.glob(f"{d}/stream/*/frames.csv")[0]))]
    t = re.search(r"totals: (.*)", open(glob.glob(f"{d}/stream/*/log.txt")[0]).read()).group(1)
    t = " / ".join(re.findall(r"=(\d+)", t))
    print(f"| {tag} | {100*(m>0).mean():.0f} | {m.mean():.1f} | {np.percentile(m,95):.0f} | {m.max():.0f} | {np.median(ms):.3f} | {t} |")
