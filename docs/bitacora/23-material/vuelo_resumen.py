"""Summary of vuelo_frio.sh runs:  vuelo_resumen.py <tag> ...  (from the root of the repository)"""
import csv,glob,sys,numpy as np
for t in sys.argv[1:]:
    d='out/study/'+t; m=np.array([float(r['ms']) for r in csv.DictReader(open(glob.glob(d+'/scale/*/frames.csv')[0]))])
    q=np.array([float(r['avg_numRequests']) for r in csv.DictReader(open(d+'/stream.csv'))])[-len(m):]
    log=open(glob.glob(d+'/scale/*/log.txt')[0],errors='replace').read()
    print(f"{t:10} mediana {np.median(m):.2f} media {m.mean():.2f} p95 {np.percentile(m,95):.2f} max {m.max():.0f} lentos {(m>16.7).sum()} | faltan {q.mean():.1f} pico {q.max():.0f} por tramo {[int(x.mean()) for x in np.array_split(q,5)]} >0: {100*(q>0).mean():.0f}% >10: {100*(q>10).mean():.0f}% |",[l for l in log.splitlines() if 'totals' in l][0][25:])
