import sys, numpy as np
from PIL import Image
root = sys.argv[1]
ref_name = 'hybrid'
shots = ['shot.png', 'shot_p195.png', 'shot_p-1.png']
names = {'shot.png': '0', 'shot_p195.png': '195', 'shot_p-1.png': '-1'}
print("| config | pose | variant | differing px % (>8) | silhouette % | color diff % (fg in both, >16) |")
print("|---|---|---|---|---|---|")
for cfg in ['package_552k', 'loaded_1aga']:
    for shot in shots:
        ref = np.asarray(Image.open(f"{root}/{ref_name}/{cfg}/cuda_hybrid_binning_pipeline/{shot}").convert('RGB')).astype(int)
        bg = ref[0, 0]
        for v in ['custom', 'spheres', 'curves', 'both']:
            img = np.asarray(Image.open(f"{root}/{v}/{cfg}/cuda_optix_pipeline/{shot}").convert('RGB')).astype(int)
            d = np.abs(img - ref).max(axis=2)
            diff = (d > 8).mean() * 100
            fr = (np.abs(ref - bg).max(axis=2) > 0); fi = (np.abs(img - bg).max(axis=2) > 0)
            sil = (fr != fi).mean() * 100
            both = fr & fi
            col = ((d > 16) & both).sum() / img.shape[0] / img.shape[1] * 100
            print(f"| {cfg} | {names[shot]} | {v} | {diff:.3f} | {sil:.3f} | {col:.3f} |")
