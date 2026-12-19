# Baseline

Built from 2 runs of the same binaries. Times are those of the fastest run of each case;
noise is (slowest - fastest) / fastest over the runs; image noise is the largest difference between runs.

| case | ok | median ms | mean ms | p95 ms | noise median % | noise mean % | image noise % (PSNR dB) | cpu % before/after |
|---|---|---|---|---|---|---|---|---|
| loaded_1aga/cuda_hybrid_binning_pipeline | yes | 0.636 | 0.686 | 1.006 | 2.530 | 3.780 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 55/31 |
| loaded_1aga/cuda_outofcore_pipeline | yes | 2.303 | 5.001 | 16.223 | 1.700 | 0.440 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 51/48 |
| loaded_1aga/fst_gpu_cylinders | yes | 4.327 | 9.239 | 32.314 | 2.250 | 0.040 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 18/74 |
| loaded_1aga/seq_cylinder_proj | yes | 4.832 | 5.258 | 8.093 | 2.480 | 0.590 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 29/34 |
| loaded_1aga/snd_gpu_cylinders | yes | 0.291 | 0.307 | 0.433 | 4.070 | 3.150 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 8/100 |
| loaded_1aga/std_gpu_cull | yes | 0.232 | 0.246 | 0.304 | 4.060 | 7.730 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 44/21 |
| package_552k/cuda_hybrid_binning_pipeline | yes | 2.149 | 2.200 | 3.164 | 0.590 | 0.300 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 50/58 |
| package_552k/cuda_outofcore_pipeline | yes | 1.894 | 33.314 | 184.727 | 0.060 | 0.590 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 31/46 |
| package_552k/fst_gpu_cylinders | yes | 2.732 | 55.968 | 219.775 | 0.790 | 0.060 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 26/26 |
| package_552k/snd_gpu_cylinders | yes | 43.504 | 45.373 | 95.151 | 0.780 | 0.130 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 57/87 |
| package_552k/std_gpu_cull | yes | 1.939 | 1.954 | 2.686 | 1.530 | 0.390 | 0.000 (inf), 0.003 (53.4), 0.000 (inf) | 76/44 |
| package_552k_occ/fst_gpu_cylinders | yes | 2.139 | 46.785 | 201.761 | 1.150 | 0.030 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 48/43 |
| package_552k_occ/snd_gpu_cylinders | yes | 30.462 | 38.380 | 82.292 | 0.620 | 0.030 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 93/35 |
| package_552k_occ/std_gpu_cull | yes | 1.668 | 1.678 | 2.535 | 1.570 | 0.080 | 0.000 (inf), 0.001 (56.6), 0.000 (inf) | 96/74 |
| package_552k_ooc_evict/cuda_outofcore_pipeline | yes | 1.528 | 7.216 | 23.245 | 1.010 | 1.320 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 48/70 |
| package_552k_ooc_hiz/cuda_outofcore_pipeline | yes | 2.003 | 33.328 | 177.601 | 6.210 | 0.170 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 48/31 |
| package_552k_ooc_none/cuda_outofcore_pipeline | yes | 2.473 | 34.519 | 184.491 | 3.090 | 0.990 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 43/31 |
| package_default/seq_cylinder_proj | yes | 50.697 | 50.698 | 80.438 | 34.540 | 35.560 | 0.000 (inf), 0.000 (inf), 0.000 (inf) | 32/73 |
