import numpy as np,sys
m=sys.argv[1]; r=np.random.default_rng(1); N=20000; F=37
base=r.uniform(-1,1,(N,3))*60; dr=r.normal(size=(N,3)); ph=r.uniform(0,6.28,(N,1))
for name in('move','grow'):
  with open(f'{m}/traj_{name}.xyz','w') as f:
    for k in range(F):
      t=k/F
      # move: every atom swings; grow: the cloud starts tiny and opens up, so tile pairs change a lot
      p=base+6*dr*np.sin(6.28*t+ph) if name=='move' else base*(0.1+0.9*np.sin(3.1416*t)**2)+dr*.01
      f.write(f'{N}\nstep {k}\n'+''.join('%s %.4f %.4f %.4f\n'%('CNO'[i%3],*q) for i,q in enumerate(p)))
