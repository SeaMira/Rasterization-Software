# Verification report

Runs: `out\v3\new1`, `out\v3\new2`

## Build

| target | baseline | now |
|---|---|---|
| seq_cylinder_proj | ok | ok |
| fst_gpu_cylinders | ok | ok |
| snd_gpu_cylinders | ok | ok |
| std_gpu_cull | ok | ok |
| cuda_hybrid_binning_pipeline | ok | ok |
| cuda_outofcore_pipeline | ok | ok |
| cuda_optix_pipeline | ok | ok |

## Runs

Median tolerance of a case is max(--max-median-pct, the noise measured when the baseline was made).

| case | median ms (base) | delta % | tolerance % | mean delta % | p95 delta % | image diff % / limit (PSNR dB) | cpu % | verdict |
|---|---|---|---|---|---|---|---|---|
| loaded_1aga/cuda_hybrid_binning_pipeline | 0.434 (0.436) | -0.4 | 5.0 | -0.4 | +0.8 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 11/1 | ok |
| loaded_1aga/cuda_optix_pipeline | 0.446 (0.449) | -0.6 | 5.0 | +0.2 | +1.4 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/6 | ok |
| loaded_1aga/cuda_outofcore_pipeline | 0.608 (0.624) | -2.7 | 5.0 | +1.9 | +8.9 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/50 | ok |
| loaded_1aga/fst_gpu_cylinders | 4.348 (4.359) | -0.2 | 5.0 | +0.0 | +0.0 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 40/2 | ok |
| loaded_1aga/seq_cylinder_proj | 3.867 (3.809) | +1.5 | 18.7 | +0.3 | +6.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/23 | ok |
| loaded_1aga/snd_gpu_cylinders | 0.224 (0.209) | +7.3 | 18.7 | +7.8 | +6.6 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/34 | ok |
| loaded_1aga/std_gpu_cull | 0.237 (0.236) | +0.7 | 36.3 | +0.7 | +1.0 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/2 | ok |
| package_552k/cuda_hybrid_binning_pipeline | 1.545 (1.569) | -1.5 | 5.0 | -0.9 | -0.7 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 3/6 | ok |
| package_552k/cuda_optix_pipeline | 0.633 (0.626) | +1.1 | 5.0 | -0.1 | -1.6 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/26 | ok |
| package_552k/cuda_outofcore_pipeline | 1.124 (1.119) | +0.4 | 5.0 | -0.1 | -1.6 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/6 | ok |
| package_552k/fst_gpu_cylinders | 2.749 (2.676) | +2.7 | 5.0 | +0.0 | -0.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 50/60 | ok |
| package_552k/snd_gpu_cylinders | 42.957 (42.929) | +0.1 | 5.0 | -0.4 | +0.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 65/13 | ok |
| package_552k/std_gpu_cull | 1.900 (1.921) | -1.1 | 5.0 | +0.1 | +1.9 | 0.000 / 0.500 (inf), 0.002 / 0.502 (54.3), 0.000 / 0.500 (inf) | 0/1 | ok |
| package_552k_occ/fst_gpu_cylinders | 2.125 (2.076) | +2.3 | 5.0 | +0.4 | +0.5 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 9/14 | ok |
| package_552k_occ/snd_gpu_cylinders | 30.107 (30.017) | +0.3 | 5.0 | +0.2 | -0.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 19/4 | ok |
| package_552k_occ/std_gpu_cull | 1.646 (1.633) | +0.8 | 5.0 | +0.7 | +2.9 | 0.000 / 0.500 (inf), 0.001 / 0.502 (57.2), 0.000 / 0.500 (inf) | 4/4 | ok |
| package_552k_ooc_evict/cuda_outofcore_pipeline | 1.186 (1.177) | +0.8 | 5.0 | +0.9 | +3.6 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 2/20 | ok |
| package_552k_ooc_hiz/cuda_outofcore_pipeline | 0.928 (0.928) | +0.0 | 5.0 | +0.1 | +4.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 2/0 | ok |
| package_552k_ooc_none/cuda_outofcore_pipeline | 1.541 (1.540) | +0.1 | 5.0 | -0.2 | +2.3 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/40 | ok |
| package_default/seq_cylinder_proj | 44.247 (46.828) | -5.5 | 5.0 | -8.2 | -15.8 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 5/9 | ok |

## Result

No regression.
