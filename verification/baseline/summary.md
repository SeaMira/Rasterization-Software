# Baseline

Built from 3 runs of the same binaries. Times are those of the fastest run of each case;
noise is (slowest - fastest) / fastest over the runs; image noise is the largest difference between runs.

| case | ok | median ms | mean ms | p95 ms | noise median % | noise mean % | image noise % (PSNR dB) | cpu % before/after |
|---|---|---|---|---|---|---|---|---|
| loaded_1aga/cuda_hybrid_binning_pipeline | yes | 0.647 | 0.695 | 0.982 | 9.680 | 9.440 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |
| loaded_1aga/cuda_outofcore_pipeline | yes | 3.376 | 6.680 | 21.462 | 2.020 | 12.250 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |
| loaded_1aga/fst_gpu_cylinders | yes | 7.066 | 15.357 | 54.760 | 5.650 | 9.420 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 74/20 |
| loaded_1aga/seq_cylinder_proj | yes | 3.614 | 4.004 | 6.207 | 37.550 | 33.330 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |
| loaded_1aga/snd_gpu_cylinders | yes | 0.948 | 0.890 | 1.267 | 2.840 | 1.730 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |
| loaded_1aga/std_gpu_cull | yes | 0.339 | 0.361 | 0.435 | 9.350 | 15.780 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 72/40 |
| package_552k/cuda_hybrid_binning_pipeline | yes | 1.252 | 1.770 | 1.851 | 8.590 | 6.060 | 0.000 (inf), 0.399 (41.6), 0.197 (45.3) | - |
| package_552k/cuda_outofcore_pipeline | yes | 3.064 | 34.618 | 180.950 | 18.890 | 2.590 | 0.000 (72.0), 0.106 (47.9), 0.185 (45.2) | - |
| package_552k/fst_gpu_cylinders | yes | 3.020 | 86.843 | 354.311 | 6.840 | 0.340 | 0.032 (50.4), 0.503 (38.0), 0.296 (40.9) | - |
| package_552k/snd_gpu_cylinders | yes | 1754.130 | 1883.203 | 3979.184 | 49.730 | 18.670 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |
| package_552k/std_gpu_cull | yes | 1.564 | 1.552 | 1.986 | 3.100 | 3.120 | 0.000 (inf), 0.000 (69.9), 0.000 (inf) | - |
| package_552k_occ/fst_gpu_cylinders | yes | 3.712 | 92.484 | 396.469 | 1.660 | 0.170 | 0.149 (47.9), 0.188 (42.9), 0.224 (43.3) | - |
| package_552k_occ/snd_gpu_cylinders | yes | 1263.825 | 1781.301 | 4108.953 | 5.160 | 6.840 | 0.000 (inf), 0.000 (68.4), 0.000 (inf) | - |
| package_552k_occ/std_gpu_cull | yes | 1.539 | 1.520 | 2.030 | 14.190 | 208.270 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 3/30 |
| package_default/seq_cylinder_proj | yes | 46.162 | 47.251 | 81.130 | 36.760 | 95.910 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | - |

Measured on commit a5de644, i.e. `backup/pre-refactor-2026-12-17` (becaf08) plus the behaviour-neutral harness hooks:
this is the code **before** the December 2026 refactor.
