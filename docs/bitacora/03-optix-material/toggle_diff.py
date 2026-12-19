import sys, numpy as np
from PIL import Image
root='out/tog'
print("| toggle | config | pose | custom | native spheres | curves | spheres+curves |  (differing px %, >8 vs binning with the same toggle)")
print("|---|---|---|---|---|---|---|")
for tog in ['spheres','cylinders','cylinder_caps']:
  for cfg in ['loaded_1aga','package_552k']:
    for shot,name in [('shot.png','0'),('shot_p195.png','195'),('shot_p-1.png','-1')]:
        ref=np.asarray(Image.open(f"{root}/{tog}/hybrid/{cfg}/cuda_hybrid_binning_pipeline/{shot}").convert('RGB')).astype(int)
        cells=[]
        for v in ['custom','spheres','curves','both']:
            img=np.asarray(Image.open(f"{root}/{tog}/{v}/{cfg}/cuda_optix_pipeline/{shot}").convert('RGB')).astype(int)
            cells.append(f"{(np.abs(img-ref).max(axis=2)>8).mean()*100:.3f}")
        bgfrac=(np.abs(ref-ref[0,0]).max(axis=2)>0).mean()*100
        print(f"| {tog} | {cfg} | {name} | "+" | ".join(cells)+f" | (binning foreground {bgfrac:.1f}%)")
