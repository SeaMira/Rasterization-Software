"""Summary of scale.sh runs:  scale.py <root> <tag> [...]"""
import csv, glob, re, sys
import numpy as np
names = ["acercarse", "entrar", "girar", "llegar a una", "entrar en ella"]
print("| prueba | mediana por tramo (ms): " + " / ".join(names) + " | mediana | p95 | > 16,7 ms (% del tiempo) | cuadros con huecos (%) por tramo | bloques que faltan (media) | subidos |\n" + "|---" * 8 + "|")
for tag in sys.argv[2:]:
    d = f"{sys.argv[1]}/{tag}"
    rows = list(csv.DictReader(open(glob.glob(f"{d}/scale/*/frames.csv")[0])))
    ms = np.array([float(r["ms"]) for r in rows]); pos = np.array([float(r["path_position"]) for r in rows])
    miss = np.array([float(r["avg_numRequests"]) for r in csv.DictReader(open(f"{d}/stream.csv"))])[-len(ms):]
    n = min(len(ms), len(miss)); part = np.minimum((pos[-n:] / max(pos.max(), 1e-9) * 5).astype(int), 4)
    med = " / ".join(f"{np.median(ms[-n:][part == k]):.2f}" for k in range(5))
    hole = " / ".join(f"{100 * (miss[-n:][part == k] > 0).mean():.0f}" for k in range(5))
    up = re.search(r"uploaded=(\d+)", open(glob.glob(f"{d}/scale/*/log.txt")[0]).read()).group(1)
    print(f"| {tag} | {med} | {np.median(ms):.2f} | {np.percentile(ms, 95):.2f} | {100 * ms[ms > 16.7].sum() / ms.sum():.0f} | {hole} | {miss.mean():.1f} | {up} |")
