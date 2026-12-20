import csv,sys,glob
import numpy as np
r=list(csv.DictReader(open(sys.argv[1]))); k=list(r[0]); a=np.array([[float(x[c]) for c in k] for x in r]); a=a[a[:,0]>=60]
ms=np.array([float(x['ms']) for x in csv.DictReader(open(glob.glob(sys.argv[2])[0]))])
print('ms: median %.2f mean %.2f max %.1f slow %d'%(np.median(ms),ms.mean(),ms.max(),(ms>16.7).sum()))
c={n:i for i,n in enumerate(k)}
gpu=a[:,c['gcull']]+a[:,c['gupload']]+a[:,c['gdraw']]+a[:,c['gresolve']]
print('medians',{n:round(float(np.median(a[:,c[n]])),3) for n in k[1:]})
print(' '.join(k))
sel=np.where((gpu>10)|(a[:,1]>10))[0]
for i in sel[:60]: print(' '.join('%g'%v for v in a[i]))
print(len(sel),'gpu>10:',(gpu>10).sum(),'corr gdraw/psum',np.corrcoef(a[:,c['gdraw']],a[:,c['pmax']])[0,1])
for t in (1024,4096,16384,65536,262144): print('pmax>',t,(a[:,c['pmax']]>t).sum(),'gdraw mean',a[a[:,c['pmax']]>t][:,c['gdraw']].mean().round(2) if (a[:,c['pmax']]>t).any() else '-')
