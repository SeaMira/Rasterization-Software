"""How small can the blocks get: bits per atom of each part, over random blocks."""
import numpy as np, sys
path,n=sys.argv[1],int(sys.argv[2]); B=10780
import os
size=os.path.getsize(path); N=(size-48)//B; rng=np.random.default_rng(1); f=open(path,'rb')
H=int(sys.argv[3]) if len(sys.argv)>3 else 48
bits=lambda r: np.ceil(np.log2(np.maximum(r,0)+1)).astype(int)
tot={}
def add(k,v): tot.setdefault(k,[]).append(v)
for b in rng.integers(0,N-1,n):
    f.seek(H+int(b)*B); d=f.read(B); c=np.frombuffer(d,'<u4',1,24)[0]
    if c!=512: add('bad',1); continue
    a=np.frombuffer(d,'<f4',2048,28).reshape(-1,4).astype(np.float64); i=np.frombuffer(d,'<u4',512,28+8192).astype(np.int64); col=np.frombuffer(d,'u1',512,28+8192+2048)
    for s in (10,11,12,13):
        q=np.round(a[:,:3]*2**s); w=bits(q.max(0)-q.min(0)); add(f'pos 2^-{s} fixed',w.sum())
        o=np.argsort(i); dq=np.diff(q[o],axis=0); zz=np.where(dq>=0,2*dq,-2*dq-1); g=32
        W=[bits(zz[k:k+g].max(0)).sum()*len(zz[k:k+g])/512 for k in range(0,511,g)]; add(f'pos 2^-{s} by id, deltas in groups',sum(W))
    e=np.abs(np.round(a[:,:3]*4096)/4096-a[:,:3]).max(); add('max error 2^-12 (1e-6)',e*1e6)
    pal=len(set(zip(a[:,3],col))); add('palette entries',pal); add('palette bits',bits(np.array(pal-1)))
    add('id fixed',bits(i.max()-i.min()))
    s=np.sort(i); dd=np.diff(s)-1
    add('id sorted, groups of 32',sum(bits(dd[k:k+32].max())*len(dd[k:k+32]) for k in range(0,511,32))/512)
    dm=np.abs(np.diff(i)); add('extent max',(a[:,:3].max(0)-a[:,:3].min(0)).max())
for k,v in tot.items(): v=np.array(v,float); print(f'{k:36} mean {v.mean():9.2f}  p50 {np.median(v):8.2f} p99 {np.percentile(v,99):9.2f} max {v.max():9.2f}')
