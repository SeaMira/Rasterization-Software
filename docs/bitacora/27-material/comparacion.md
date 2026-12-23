# Verification report

Runs: `out\verify_ninja-release_0`, `out\verify_ninja-release_1`

## Build

| target | baseline | now |
|---|---|---|

## Runs

Median tolerance of a case is max(--max-median-pct, the noise measured when the baseline was made).

| case | median ms (base) | delta % | tolerance % | mean delta % | p95 delta % | image diff % / limit (PSNR dB) | cpu % | verdict |
|---|---|---|---|---|---|---|---|---|
| loaded_1aga/cuda_hybrid_binning_pipeline | 0.418 (0.433) | -3.4 | 5.0 | -2.6 | -2.9 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/3 | ok |
| loaded_1aga/cuda_optix_pipeline | 0.444 (0.446) | -0.2 | 5.0 | +0.2 | -4.3 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 4/27 | ok |
| loaded_1aga/cuda_outofcore_pipeline | 0.643 (0.618) | +4.0 | 6.3 | +0.4 | +5.5 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 22/3 | ok |
| loaded_1aga/fst_gpu_cylinders | 3.237 (4.318) | -25.0 | 5.0 | +26.6 | +9.8 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 68/34 | ok |
| loaded_1aga/seq_cylinder_proj | 3.805 (4.813) | -21.0 | 17.5 | -16.2 | -15.3 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/29 | ok |
| loaded_1aga/snd_gpu_cylinders | 0.288 (0.231) | +24.7 | 23.1 | +4.9 | +1.8 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/1 | median +24.7% |
| loaded_1aga/std_gpu_cull | 0.236 (0.243) | -3.1 | 13.0 | -3.8 | -2.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 3/6 | ok |
| package_552k/cuda_hybrid_binning_pipeline | 1.557 (1.556) | +0.1 | 5.0 | +0.5 | +0.7 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 5/1 | ok |
| package_552k/cuda_optix_pipeline | 0.631 (0.631) | -0.1 | 5.0 | +0.4 | +0.4 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 11/10 | ok |
| package_552k/cuda_outofcore_pipeline | 1.117 (1.131) | -1.2 | 5.0 | +0.1 | +1.1 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 39/40 | ok |
| package_552k/fst_gpu_cylinders | 2.679 (2.717) | -1.4 | 5.0 | +0.0 | -0.0 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/43 | ok |
| package_552k/snd_gpu_cylinders | 43.101 (43.103) | -0.0 | 5.0 | +0.7 | +1.9 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 19/1 | ok |
| package_552k/std_gpu_cull | 1.911 (1.913) | -0.1 | 5.0 | +0.0 | -0.4 | 0.000 / 0.500 (inf), 0.002 / 0.502 (55.2), 0.000 / 0.500 (inf) | 2/5 | ok |
| package_552k_occ/fst_gpu_cylinders | 2.052 (2.121) | -3.2 | 5.0 | +0.0 | -0.1 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 2/2 | ok |
| package_552k_occ/snd_gpu_cylinders | 30.081 (30.060) | +0.1 | 5.0 | +0.1 | +0.2 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/0 | ok |
| package_552k_occ/std_gpu_cull | 1.644 (1.642) | +0.1 | 5.0 | -0.1 | -2.5 | 0.000 / 0.500 (inf), 0.002 / 0.502 (54.2), 0.000 / 0.500 (inf) | 13/0 | ok |
| package_552k_ooc_evict/cuda_outofcore_pipeline | 1.177 (1.163) | +1.2 | 5.0 | -2.3 | -0.1 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 20/2 | ok |
| package_552k_ooc_hiz/cuda_outofcore_pipeline | 0.935 (0.931) | +0.4 | 5.0 | +0.0 | -0.1 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 0/5 | ok |
| package_552k_ooc_none/cuda_outofcore_pipeline | 1.549 (1.526) | +1.5 | 5.0 | -0.2 | -0.0 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 2/2 | ok |
| package_default/seq_cylinder_proj | 45.808 (50.250) | -8.8 | 5.0 | -11.6 | -17.3 | 0.000 / 0.500 (inf), 0.000 / 0.500 (inf), 0.000 / 0.500 (inf) | 1/2 | ok |

## Result

- REGRESSION loaded_1aga/snd_gpu_cylinders: median +24.7%

A timing regression with a high cpu % may be noise from another build: rerun that case and pass both run directories.
