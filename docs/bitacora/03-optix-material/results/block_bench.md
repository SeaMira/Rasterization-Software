device: NVIDIA GeForce RTX 5070 Ti

## GAS of 512 atoms, batches (median of 5; 'gpu' = events around the whole batch, 'host' = wall clock incl. submission)
| spheres | flags | compaction | GASes | gpu ms total | gpu us per GAS | host ms total | compaction gpu ms | temp KB | output KB per GAS (before) | KB per GAS (final) |
|---|---|---|---|---|---|---|---|---|---|---|
| built-in | fast-trace | no | 1 | 0.138 | 138.3 | 0.316 | 0.000 | 20.0 | 41.8 | 41.8 |
| built-in | fast-trace | no | 64 | 8.615 | 134.6 | 9.334 | 0.000 | 20.0 | 41.8 | 41.8 |
| built-in | fast-trace | no | 256 | 35.982 | 140.6 | 36.523 | 0.000 | 20.0 | 41.8 | 41.8 |
| built-in | fast-trace | no | 1024 | 144.549 | 141.2 | 145.576 | 0.000 | 20.0 | 41.8 | 41.8 |
| built-in | fast-trace | yes | 1 | 0.139 | 138.8 | 0.301 | 0.015 | 20.0 | 42.0 | 19.8 |
| built-in | fast-trace | yes | 64 | 8.939 | 139.7 | 9.528 | 1.052 | 20.0 | 42.0 | 19.7 |
| built-in | fast-trace | yes | 256 | 37.188 | 145.3 | 37.812 | 4.838 | 20.0 | 42.0 | 19.7 |
| built-in | fast-trace | yes | 1024 | 149.847 | 146.3 | 150.748 | 19.915 | 20.0 | 42.0 | 19.7 |
| built-in | fast-build | no | 1 | 0.117 | 117.3 | 0.290 | 0.000 | 20.0 | 34.0 | 34.0 |
| built-in | fast-build | no | 64 | 7.883 | 123.2 | 8.397 | 0.000 | 20.0 | 34.0 | 34.0 |
| built-in | fast-build | no | 256 | 32.735 | 127.9 | 33.286 | 0.000 | 20.0 | 34.0 | 34.0 |
| built-in | fast-build | no | 1024 | 139.928 | 136.6 | 140.951 | 0.000 | 20.0 | 34.0 | 34.0 |
| built-in | fast-build | yes | 1 | 0.127 | 127.3 | 0.314 | 0.016 | 20.0 | 34.2 | 17.5 |
| built-in | fast-build | yes | 64 | 8.552 | 133.6 | 9.352 | 1.074 | 20.0 | 34.2 | 18.0 |
| built-in | fast-build | yes | 256 | 34.964 | 136.6 | 35.528 | 5.175 | 20.0 | 34.2 | 18.0 |
| built-in | fast-build | yes | 1024 | 139.877 | 136.6 | 140.692 | 20.113 | 20.0 | 34.2 | 18.0 |
| custom | fast-trace | no | 1 | 0.115 | 115.2 | 0.295 | 0.000 | 39.9 | 20.5 | 20.5 |
| custom | fast-trace | no | 64 | 7.778 | 121.5 | 8.278 | 0.000 | 39.9 | 20.5 | 20.5 |
| custom | fast-trace | no | 256 | 32.119 | 125.5 | 32.703 | 0.000 | 39.9 | 20.5 | 20.5 |
| custom | fast-trace | no | 1024 | 131.410 | 128.3 | 131.992 | 0.000 | 39.9 | 20.5 | 20.5 |
| custom | fast-trace | yes | 1 | 0.116 | 115.6 | 0.310 | 0.007 | 39.9 | 20.5 | 12.8 |
| custom | fast-trace | yes | 64 | 7.815 | 122.1 | 8.487 | 0.602 | 39.9 | 20.5 | 13.0 |
| custom | fast-trace | yes | 256 | 32.443 | 126.7 | 33.008 | 2.685 | 39.9 | 20.5 | 12.9 |
| custom | fast-trace | yes | 1024 | 130.502 | 127.4 | 131.095 | 11.402 | 39.9 | 20.5 | 13.0 |
| custom | fast-build | no | 1 | 0.102 | 102.1 | 0.262 | 0.000 | 39.9 | 14.0 | 14.0 |
| custom | fast-build | no | 64 | 6.987 | 109.2 | 7.486 | 0.000 | 39.9 | 14.0 | 14.0 |
| custom | fast-build | no | 256 | 29.235 | 114.2 | 29.710 | 0.000 | 39.9 | 14.0 | 14.0 |
| custom | fast-build | no | 1024 | 117.639 | 114.9 | 118.145 | 0.000 | 39.9 | 14.0 | 14.0 |
| custom | fast-build | yes | 1 | 0.104 | 104.1 | 0.268 | 0.007 | 39.9 | 14.0 | 10.2 |
| custom | fast-build | yes | 64 | 7.026 | 109.8 | 7.561 | 0.580 | 39.9 | 14.0 | 10.5 |
| custom | fast-build | yes | 256 | 29.495 | 115.2 | 30.043 | 2.733 | 39.9 | 14.0 | 10.5 |
| custom | fast-build | yes | 1024 | 117.516 | 114.8 | 118.025 | 10.683 | 39.9 | 14.0 | 10.5 |

## IAS over 1024 GAS of 512 built-in spheres (median of 9)
| instances | flags | gpu ms | host ms | temp KB | output KB |
|---|---|---|---|---|---|
| 1000 | fast-trace | 0.102 | 0.137 | 108.5 | 296.4 |
| 1000 | fast-build | 0.102 | 0.136 | 81.9 | 171.4 |
| 5000 | fast-trace | 0.127 | 0.162 | 536.2 | 1474.0 |
| 5000 | fast-build | 0.127 | 0.168 | 403.5 | 849.0 |
