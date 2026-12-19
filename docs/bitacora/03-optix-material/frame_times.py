import csv, json, re, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
names = {'hybrid':'binning','custom':'OptiX custom','nsph':'OptiX native spheres (custom cyl.)','curves':'OptiX custom spheres + curves','both':'OptiX native spheres + curves'}
rows = {}
cpu = []
for p in sorted(root.glob('pass*/*/*/*/*/result.json')):
    scope, v, cfg, target = p.parts[-5:-1]
    d = p.parent
    r = json.loads(p.read_text())
    cpu.append((r['cpu_load_before'], r['cpu_load_after']))
    t = sorted(float(x['ms']) for x in csv.DictReader(open(d/'frames.csv')))
    n = len(t)
    st = re.search(r'\[stage\] visibility frames=(\d+) median_ms=([\d.]+) mean_ms=([\d.]+) p95_ms=([\d.]+)', (d/'log.txt').read_text(errors='ignore'))
    rows.setdefault((scope, cfg, v), []).append((statistics.median(t), sum(t)/n, t[min(int(.95*n), n-1)], [float(x) for x in st.groups()[1:]] if st else None, r['ok']))
print("| scope | config | variant | frame median ms | mean ms | p95 ms | visibility stage median ms | stage mean | stage p95 | passes (medians) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for (scope, cfg, v), runs in sorted(rows.items(), key=lambda kv: (kv[0][0]!='both', kv[0][1], list(names).index(kv[0][2]))):
    m = lambda i: statistics.median(r[i] for r in runs)
    stg = [r[3] for r in runs if r[3]]
    sm = lambda i: f"{statistics.median(s[i] for s in stg):.3f}" if stg else '-'
    print(f"| {scope} | {cfg} | {names[v]} | {m(0):.3f} | {m(1):.3f} | {m(2):.3f} | {sm(0)} | {sm(1)} | {sm(2)} | {', '.join(f'{r[0]:.3f}' for r in runs)} |")
print("cpu load before/after:", sorted(set(cpu)))
