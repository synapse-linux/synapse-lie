<!-- SPDX-License-Identifier: MIT -->
# R287: asynchronous row batches, complete original-model curve through 128K

All six original-model walks, the frozen independent review and its exact CPU
replay pass. All 103 inventory hashes verify; strong closure and independent
external retirement pass. There are 256 measured ABBA points and 128 declared
warmup points. Physical prefixes and all native 128-token output vectors agree
at every context, and the complete loaded GPU module is unchanged. This is
equivalence for these inputs, not a task-quality qualification.

The complete measured PP aggregate is **1108.701 to 1183.555 tokens/s
(+6.752%)**. Its two paired aggregates are +7.570% and +5.660%. AR is
27.225017 to 27.218111 tokens/s (-0.025367%), with mixed pair signs.
PP improves at 60 of 64 contexts; 25 contexts improve in both adjacent pairs.
Retain the positive result. It is not a uniform or history-independent gain:
2K regresses 10.789%, 116K 0.783%, 122K 1.606% and 124K 1.073%; 122K is
negative in both pairs. At 128K PP is 1313.500 to 1320.557 (+0.537%), with
one positive and one negative pair.

The individual curves show a large process-history difference in **both**
implementations. A1 control and B1 candidate remain slow over much of the
early/middle curve; B2 candidate and A2 control are much faster there. Thus
the ABBA aggregate is an observed outcome of this history, not an isolated
causal estimate for every context. The long 66K-128K band is +3.703% in
aggregate but its second pair is -1.191%. Do not fit context cutoffs from this
single history or claim the initial-read delay is solved. Normal R223 stays
selected pending non-regressing admission and the later 256K envelope.

![All individual measured curves](ROW-ASYNC-MODEL128K.svg)

## Exact scope and timing

Original Qwen3.8-Flash-Next-Q2 on gfx1151, ordinary C1 AR, no MTP; unchanged
`synapse-lie-bench --suite corpus-walk-core`, PP2048/chunk2048/TG128, physical
frontiers 2048 through 131072 in steps of 2048. Both arms allocate capacity
262273 with `--rope-scaling yarn2`. RAM prefix retention is 0, live-session
cache is off and SSD retention is 0. The original walker carries exact
prefix checkpoints; `LIE_BENCH_FORCE_SNAPSHOT=1` is identical in both arms.
Those carried prefixes are not the optional RAM/SSD prefix-retention cache.

The order is control warmup, candidate warmup, A1 control, B1 candidate,
B2 candidate, A2 control. Each is a fresh model process; no forced filesystem
cache eviction is performed. `--warmups 0` disables additional in-process
warmups; the two complete declared warmup walks above are separate processes.
The retained normal reference is reproduced with the same cold create/close
and post-main loaded-image witnesses as the candidate. Neither has the R285
hot read observer. Only the private C17 current-request row-batch path differs;
bench and server share its owner. Every numerical GPU byte remains identical.

PP is 2048 tokens divided by the actual core walk-point prefill duration,
including its preparation dependency waits. AR is 128 tokens divided by the
actual decode duration. Snapshot capture/restore, native job total time and
per-process wall time are retained separately; no faster timer is substituted.
This long-capacity process/history is not directly interchangeable with the
historical short 8K walk. The first-row result is therefore reported as
measured, without subtracting a historical number from a different run.

The [64-row comparison CSV](ROW-ASYNC-MODEL128K.csv) contains aggregate rates,
pair deltas and all four individual PP/AR samples. The [384-sample CSV](ROW-ASYNC-MODEL128K-ALL-SAMPLES.csv)
also contains both warmups, exact phase nanoseconds, snapshot costs, native
job totals and physical-prefix hashes. No samples are discarded.

## Complete measured curve

1K means 1024 physical tokens. Each row times the next 2048-token prefill
increment and 128 actual AR decode tokens. Control and candidate aggregates
are tokens divided by summed phase time, not arithmetic means of rates.
No frontier is omitted. Warmups are excluded from this comparison.

| Context | Control PP t/s | Candidate PP t/s | PP delta % | Control AR t/s | Candidate AR t/s | AR delta % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1021.396 | 911.199 | -10.789 | 27.662 | 27.779 | +0.425 |
| 4K | 789.230 | 1091.347 | +38.280 | 27.780 | 27.749 | -0.114 |
| 6K | 779.884 | 1090.794 | +39.866 | 27.650 | 27.785 | +0.486 |
| 8K | 789.261 | 1090.411 | +38.156 | 27.759 | 27.654 | -0.380 |
| 10K | 797.093 | 1093.919 | +37.239 | 27.774 | 27.759 | -0.055 |
| 12K | 782.678 | 1089.104 | +39.151 | 27.747 | 27.631 | -0.418 |
| 14K | 947.699 | 1088.272 | +14.833 | 27.735 | 27.732 | -0.010 |
| 16K | 1056.521 | 1098.005 | +3.926 | 27.723 | 27.694 | -0.105 |
| 18K | 1059.341 | 1084.070 | +2.334 | 27.708 | 27.698 | -0.037 |
| 20K | 1056.602 | 1097.787 | +3.898 | 27.518 | 27.674 | +0.570 |
| 22K | 1069.388 | 1110.297 | +3.825 | 27.662 | 27.555 | -0.386 |
| 24K | 1066.693 | 1106.320 | +3.715 | 27.627 | 27.630 | +0.009 |
| 26K | 1075.916 | 1094.876 | +1.762 | 27.634 | 27.530 | -0.378 |
| 28K | 1059.657 | 1112.802 | +5.015 | 27.613 | 27.606 | -0.029 |
| 30K | 1067.287 | 1105.296 | +3.561 | 27.598 | 27.584 | -0.050 |
| 32K | 1040.182 | 1091.546 | +4.938 | 27.553 | 27.542 | -0.043 |
| 34K | 1055.465 | 1105.361 | +4.727 | 27.556 | 27.550 | -0.024 |
| 36K | 1062.312 | 1100.290 | +3.575 | 27.527 | 27.424 | -0.375 |
| 38K | 1061.458 | 1090.382 | +2.725 | 27.514 | 27.503 | -0.040 |
| 40K | 1045.486 | 1100.176 | +5.231 | 27.496 | 27.480 | -0.061 |
| 42K | 1051.019 | 1091.765 | +3.877 | 27.479 | 27.366 | -0.409 |
| 44K | 1038.010 | 1070.948 | +3.173 | 27.457 | 27.449 | -0.028 |
| 46K | 1024.647 | 1089.414 | +6.321 | 27.443 | 27.435 | -0.029 |
| 48K | 1047.886 | 1067.949 | +1.915 | 27.414 | 27.403 | -0.041 |
| 50K | 1047.865 | 1088.546 | +3.882 | 27.411 | 27.410 | -0.002 |
| 52K | 1044.815 | 1084.804 | +3.827 | 27.378 | 27.364 | -0.053 |
| 54K | 1037.548 | 1080.216 | +4.112 | 27.249 | 27.353 | +0.383 |
| 56K | 1033.162 | 1087.378 | +5.248 | 27.339 | 27.330 | -0.033 |
| 58K | 1089.668 | 1164.570 | +6.874 | 27.336 | 27.331 | -0.021 |
| 60K | 1092.105 | 1178.873 | +7.945 | 27.310 | 27.304 | -0.023 |
| 62K | 1147.014 | 1181.331 | +2.992 | 27.267 | 27.254 | -0.048 |
| 64K | 1105.429 | 1169.016 | +5.752 | 27.247 | 27.254 | +0.025 |
| 66K | 996.392 | 1091.945 | +9.590 | 27.249 | 27.238 | -0.041 |
| 68K | 978.865 | 1032.352 | +5.464 | 27.229 | 27.235 | +0.023 |
| 70K | 946.649 | 1017.054 | +7.437 | 27.107 | 27.200 | +0.345 |
| 72K | 1181.673 | 1242.678 | +5.163 | 27.194 | 27.200 | +0.024 |
| 74K | 1318.742 | 1340.638 | +1.660 | 27.189 | 27.178 | -0.039 |
| 76K | 1269.531 | 1325.300 | +4.393 | 27.141 | 27.150 | +0.035 |
| 78K | 1309.929 | 1357.470 | +3.629 | 27.147 | 27.140 | -0.024 |
| 80K | 1304.044 | 1354.159 | +3.843 | 27.125 | 27.115 | -0.034 |
| 82K | 1303.185 | 1355.849 | +4.041 | 27.112 | 27.100 | -0.043 |
| 84K | 1301.278 | 1357.799 | +4.344 | 27.078 | 27.071 | -0.027 |
| 86K | 1300.390 | 1336.553 | +2.781 | 27.015 | 27.027 | +0.044 |
| 88K | 1272.928 | 1320.518 | +3.739 | 27.005 | 26.994 | -0.040 |
| 90K | 1295.855 | 1352.190 | +4.347 | 26.958 | 26.972 | +0.053 |
| 92K | 1268.468 | 1333.459 | +5.124 | 26.944 | 26.949 | +0.021 |
| 94K | 1263.698 | 1319.200 | +4.392 | 26.931 | 26.939 | +0.033 |
| 96K | 1281.003 | 1346.618 | +5.122 | 26.893 | 26.896 | +0.008 |
| 98K | 1277.029 | 1326.962 | +3.910 | 26.914 | 26.900 | -0.054 |
| 100K | 1271.504 | 1314.919 | +3.414 | 26.867 | 26.852 | -0.057 |
| 102K | 1261.101 | 1338.203 | +6.114 | 26.883 | 26.866 | -0.064 |
| 104K | 1247.933 | 1316.396 | +5.486 | 26.858 | 26.845 | -0.050 |
| 106K | 1241.176 | 1309.782 | +5.528 | 26.835 | 26.832 | -0.014 |
| 108K | 1272.138 | 1338.794 | +5.240 | 26.823 | 26.811 | -0.044 |
| 110K | 1256.817 | 1321.753 | +5.167 | 26.805 | 26.793 | -0.043 |
| 112K | 1283.469 | 1300.676 | +1.341 | 26.772 | 26.768 | -0.012 |
| 114K | 1284.510 | 1303.096 | +1.447 | 26.750 | 26.739 | -0.041 |
| 116K | 1286.809 | 1276.738 | -0.783 | 26.699 | 26.705 | +0.024 |
| 118K | 1271.891 | 1284.232 | +0.970 | 26.714 | 26.718 | +0.016 |
| 120K | 1271.393 | 1293.583 | +1.745 | 26.697 | 26.697 | +0.001 |
| 122K | 1302.454 | 1281.538 | -1.606 | 26.676 | 26.668 | -0.032 |
| 124K | 1293.198 | 1279.321 | -1.073 | 26.667 | 26.646 | -0.078 |
| 126K | 1268.403 | 1316.428 | +3.786 | 26.634 | 26.579 | -0.208 |
| 128K | 1313.500 | 1320.557 | +0.537 | 26.618 | 26.615 | -0.012 |

## Individual ABBA PP samples

Columns follow actual execution order. Rates are tokens/s.

| Context | A1 control | B1 candidate | B2 candidate | A2 control |
| --- | ---: | ---: | ---: | ---: |
| 2K | 833.320 | 887.193 | 936.540 | 1319.115 |
| 4K | 795.156 | 843.476 | 1545.527 | 783.392 |
| 6K | 798.703 | 847.252 | 1530.828 | 761.931 |
| 8K | 794.080 | 852.179 | 1513.526 | 784.500 |
| 10K | 801.296 | 859.301 | 1504.771 | 792.933 |
| 12K | 770.267 | 855.725 | 1497.518 | 795.494 |
| 14K | 802.494 | 858.067 | 1487.285 | 1157.059 |
| 16K | 820.425 | 872.149 | 1481.721 | 1483.404 |
| 18K | 824.192 | 856.496 | 1476.339 | 1482.238 |
| 20K | 822.559 | 875.411 | 1471.612 | 1476.796 |
| 22K | 840.873 | 892.607 | 1468.418 | 1468.456 |
| 24K | 837.853 | 889.355 | 1463.304 | 1467.508 |
| 26K | 850.013 | 897.048 | 1404.645 | 1465.354 |
| 28K | 847.303 | 900.128 | 1457.061 | 1414.053 |
| 30K | 842.829 | 892.012 | 1452.625 | 1454.696 |
| 32K | 811.516 | 896.560 | 1394.917 | 1448.271 |
| 34K | 846.129 | 893.682 | 1448.439 | 1402.434 |
| 36K | 838.815 | 888.164 | 1445.538 | 1448.169 |
| 38K | 840.046 | 896.805 | 1390.531 | 1441.361 |
| 40K | 835.992 | 891.541 | 1436.291 | 1395.085 |
| 42K | 827.876 | 881.390 | 1434.052 | 1438.837 |
| 44K | 813.426 | 873.184 | 1384.524 | 1433.903 |
| 46K | 797.878 | 879.367 | 1431.295 | 1431.504 |
| 48K | 827.393 | 854.048 | 1424.799 | 1428.593 |
| 50K | 826.404 | 878.907 | 1429.517 | 1431.472 |
| 52K | 825.666 | 876.938 | 1421.830 | 1422.333 |
| 54K | 816.798 | 871.356 | 1420.768 | 1421.811 |
| 56K | 812.474 | 881.452 | 1418.854 | 1418.445 |
| 58K | 885.202 | 987.262 | 1419.508 | 1416.961 |
| 60K | 889.023 | 1011.108 | 1413.385 | 1415.437 |
| 62K | 965.893 | 1043.403 | 1361.278 | 1411.738 |
| 64K | 926.999 | 999.452 | 1407.871 | 1368.920 |
| 66K | 773.153 | 895.889 | 1397.850 | 1400.878 |
| 68K | 752.714 | 840.866 | 1336.767 | 1399.274 |
| 70K | 717.484 | 801.507 | 1391.180 | 1390.907 |
| 72K | 1025.677 | 1120.432 | 1394.867 | 1393.632 |
| 74K | 1254.168 | 1330.670 | 1350.757 | 1390.327 |
| 76K | 1195.672 | 1267.845 | 1388.208 | 1353.116 |
| 78K | 1241.807 | 1329.732 | 1386.391 | 1385.959 |
| 80K | 1234.540 | 1324.972 | 1384.661 | 1381.841 |
| 82K | 1231.207 | 1329.496 | 1383.269 | 1384.102 |
| 84K | 1230.702 | 1334.194 | 1382.254 | 1380.441 |
| 86K | 1229.670 | 1334.632 | 1338.479 | 1379.740 |
| 88K | 1220.994 | 1268.461 | 1377.031 | 1329.476 |
| 90K | 1222.831 | 1326.310 | 1379.100 | 1378.155 |
| 92K | 1177.895 | 1329.336 | 1337.607 | 1374.129 |
| 94K | 1211.240 | 1269.121 | 1373.395 | 1320.905 |
| 96K | 1202.413 | 1323.353 | 1370.715 | 1370.585 |
| 98K | 1197.111 | 1323.327 | 1330.618 | 1368.381 |
| 100K | 1186.718 | 1264.966 | 1368.980 | 1369.337 |
| 102K | 1172.986 | 1314.711 | 1362.550 | 1363.530 |
| 104K | 1151.706 | 1308.925 | 1323.953 | 1361.705 |
| 106K | 1188.070 | 1261.793 | 1361.566 | 1299.251 |
| 108K | 1194.087 | 1318.823 | 1359.379 | 1361.106 |
| 110K | 1169.024 | 1354.995 | 1290.103 | 1358.867 |
| 112K | 1219.227 | 1354.382 | 1251.066 | 1354.857 |
| 114K | 1221.880 | 1357.114 | 1253.213 | 1353.907 |
| 116K | 1224.135 | 1356.225 | 1206.053 | 1356.248 |
| 118K | 1231.016 | 1309.800 | 1259.643 | 1315.575 |
| 120K | 1200.198 | 1239.996 | 1352.011 | 1351.567 |
| 122K | 1260.535 | 1253.645 | 1310.699 | 1347.256 |
| 124K | 1273.855 | 1220.364 | 1344.262 | 1313.138 |
| 126K | 1237.332 | 1290.620 | 1343.290 | 1301.075 |
| 128K | 1305.800 | 1303.571 | 1337.991 | 1321.291 |

## Individual ABBA AR samples

Columns follow actual execution order. Rates are tokens/s.

| Context | A1 control | B1 candidate | B2 candidate | A2 control |
| --- | ---: | ---: | ---: | ---: |
| 2K | 27.546 | 27.773 | 27.785 | 27.778 |
| 4K | 27.765 | 27.738 | 27.759 | 27.795 |
| 6K | 27.493 | 27.801 | 27.768 | 27.810 |
| 8K | 27.723 | 27.568 | 27.740 | 27.795 |
| 10K | 27.761 | 27.780 | 27.738 | 27.788 |
| 12K | 27.726 | 27.532 | 27.731 | 27.769 |
| 14K | 27.713 | 27.745 | 27.720 | 27.758 |
| 16K | 27.711 | 27.728 | 27.661 | 27.736 |
| 18K | 27.684 | 27.713 | 27.682 | 27.732 |
| 20K | 27.336 | 27.689 | 27.660 | 27.701 |
| 22K | 27.648 | 27.463 | 27.648 | 27.676 |
| 24K | 27.631 | 27.662 | 27.598 | 27.623 |
| 26K | 27.625 | 27.435 | 27.625 | 27.644 |
| 28K | 27.608 | 27.620 | 27.591 | 27.619 |
| 30K | 27.592 | 27.601 | 27.567 | 27.604 |
| 32K | 27.559 | 27.579 | 27.504 | 27.547 |
| 34K | 27.550 | 27.566 | 27.534 | 27.562 |
| 36K | 27.516 | 27.345 | 27.504 | 27.538 |
| 38K | 27.506 | 27.518 | 27.488 | 27.522 |
| 40K | 27.485 | 27.498 | 27.461 | 27.507 |
| 42K | 27.469 | 27.280 | 27.453 | 27.488 |
| 44K | 27.443 | 27.465 | 27.433 | 27.471 |
| 46K | 27.439 | 27.461 | 27.409 | 27.447 |
| 48K | 27.398 | 27.429 | 27.377 | 27.431 |
| 50K | 27.400 | 27.425 | 27.395 | 27.421 |
| 52K | 27.360 | 27.371 | 27.356 | 27.395 |
| 54K | 27.153 | 27.379 | 27.327 | 27.345 |
| 56K | 27.328 | 27.345 | 27.315 | 27.351 |
| 58K | 27.324 | 27.345 | 27.317 | 27.349 |
| 60K | 27.302 | 27.316 | 27.291 | 27.317 |
| 62K | 27.269 | 27.277 | 27.231 | 27.266 |
| 64K | 27.221 | 27.269 | 27.240 | 27.274 |
| 66K | 27.243 | 27.248 | 27.228 | 27.256 |
| 68K | 27.205 | 27.244 | 27.226 | 27.253 |
| 70K | 27.001 | 27.224 | 27.176 | 27.213 |
| 72K | 27.168 | 27.217 | 27.183 | 27.219 |
| 74K | 27.176 | 27.185 | 27.172 | 27.203 |
| 76K | 27.114 | 27.163 | 27.138 | 27.168 |
| 78K | 27.134 | 27.148 | 27.132 | 27.159 |
| 80K | 27.112 | 27.124 | 27.106 | 27.137 |
| 82K | 27.098 | 27.109 | 27.091 | 27.125 |
| 84K | 27.064 | 27.085 | 27.056 | 27.092 |
| 86K | 27.013 | 27.042 | 27.012 | 27.017 |
| 88K | 26.991 | 27.014 | 26.974 | 27.019 |
| 90K | 26.956 | 26.988 | 26.957 | 26.960 |
| 92K | 26.913 | 26.969 | 26.930 | 26.974 |
| 94K | 26.901 | 26.950 | 26.929 | 26.961 |
| 96K | 26.855 | 26.914 | 26.877 | 26.931 |
| 98K | 26.900 | 26.912 | 26.887 | 26.928 |
| 100K | 26.850 | 26.874 | 26.829 | 26.884 |
| 102K | 26.870 | 26.887 | 26.845 | 26.897 |
| 104K | 26.840 | 26.870 | 26.819 | 26.876 |
| 106K | 26.825 | 26.841 | 26.822 | 26.846 |
| 108K | 26.809 | 26.830 | 26.793 | 26.837 |
| 110K | 26.786 | 26.807 | 26.780 | 26.823 |
| 112K | 26.752 | 26.782 | 26.755 | 26.791 |
| 114K | 26.736 | 26.751 | 26.727 | 26.763 |
| 116K | 26.718 | 26.701 | 26.710 | 26.680 |
| 118K | 26.712 | 26.726 | 26.710 | 26.715 |
| 120K | 26.682 | 26.709 | 26.685 | 26.712 |
| 122K | 26.675 | 26.691 | 26.644 | 26.677 |
| 124K | 26.645 | 26.643 | 26.649 | 26.689 |
| 126K | 26.641 | 26.528 | 26.630 | 26.627 |
| 128K | 26.606 | 26.633 | 26.597 | 26.631 |

## Declared warmup walks

Separate fresh processes; these 128 points do not contribute to ABBA gains.
A fresh process does not establish a cold filesystem page cache.

| Context | Control PP t/s | Candidate PP t/s | Control AR t/s | Candidate AR t/s |
| --- | ---: | ---: | ---: | ---: |
| 2K | 779.540 | 876.213 | 27.204 | 27.675 |
| 4K | 766.137 | 836.852 | 27.600 | 27.533 |
| 6K | 774.039 | 841.052 | 27.541 | 27.786 |
| 8K | 774.594 | 843.863 | 27.394 | 27.366 |
| 10K | 780.325 | 847.802 | 27.483 | 27.733 |
| 12K | 760.519 | 847.972 | 27.454 | 27.687 |
| 14K | 777.665 | 823.378 | 27.531 | 27.688 |
| 16K | 795.252 | 861.257 | 27.647 | 27.726 |
| 18K | 804.505 | 866.494 | 27.402 | 27.450 |
| 20K | 803.683 | 863.611 | 27.178 | 27.649 |
| 22K | 809.300 | 874.013 | 27.514 | 27.380 |
| 24K | 809.174 | 867.457 | 27.485 | 27.606 |
| 26K | 802.411 | 882.550 | 27.567 | 27.645 |
| 28K | 821.179 | 858.765 | 27.605 | 27.615 |
| 30K | 818.901 | 873.797 | 27.387 | 27.610 |
| 32K | 817.717 | 872.759 | 27.508 | 27.570 |
| 34K | 816.203 | 877.061 | 27.061 | 27.554 |
| 36K | 816.797 | 874.025 | 27.517 | 27.323 |
| 38K | 824.388 | 876.464 | 27.510 | 27.514 |
| 40K | 788.672 | 873.755 | 27.478 | 27.503 |
| 42K | 805.621 | 862.221 | 27.447 | 27.284 |
| 44K | 794.452 | 712.925 | 27.423 | 26.122 |
| 46K | 801.001 | 811.706 | 27.434 | 27.412 |
| 48K | 795.994 | 767.643 | 27.200 | 27.396 |
| 50K | 799.231 | 786.944 | 27.396 | 27.424 |
| 52K | 793.923 | 840.534 | 27.329 | 23.793 |
| 54K | 767.344 | 713.370 | 27.277 | 24.431 |
| 56K | 786.552 | 693.956 | 27.307 | 25.539 |
| 58K | 787.768 | 740.598 | 27.323 | 27.238 |
| 60K | 761.058 | 766.903 | 27.290 | 27.310 |
| 62K | 774.948 | 852.009 | 27.230 | 27.275 |
| 64K | 759.105 | 873.040 | 27.256 | 27.274 |
| 66K | 764.006 | 823.339 | 27.232 | 27.258 |
| 68K | 752.831 | 785.780 | 27.225 | 27.214 |
| 70K | 717.013 | 773.065 | 27.143 | 26.885 |
| 72K | 1043.263 | 1058.997 | 27.183 | 27.214 |
| 74K | 1266.757 | 1256.918 | 27.173 | 27.177 |
| 76K | 1249.660 | 1192.184 | 27.152 | 27.131 |
| 78K | 1239.097 | 1248.903 | 27.135 | 27.126 |
| 80K | 1194.880 | 1241.942 | 27.114 | 27.104 |
| 82K | 1246.619 | 1240.890 | 27.095 | 27.120 |
| 84K | 1238.553 | 1238.634 | 27.040 | 27.062 |
| 86K | 1237.012 | 1240.763 | 27.021 | 27.039 |
| 88K | 1218.464 | 1225.314 | 26.992 | 27.006 |
| 90K | 1233.185 | 1238.436 | 26.954 | 26.945 |
| 92K | 1177.881 | 1184.012 | 26.941 | 26.931 |
| 94K | 1218.935 | 1221.458 | 26.862 | 26.939 |
| 96K | 1223.524 | 1232.533 | 26.885 | 26.845 |
| 98K | 1221.162 | 1219.561 | 26.906 | 26.915 |
| 100K | 1232.636 | 1231.974 | 26.627 | 26.615 |
| 102K | 1217.234 | 1210.091 | 26.864 | 26.888 |
| 104K | 1219.159 | 1206.052 | 26.839 | 26.863 |
| 106K | 1230.253 | 1206.011 | 26.811 | 26.844 |
| 108K | 1243.132 | 1214.967 | 26.780 | 26.829 |
| 110K | 1245.441 | 1224.866 | 26.774 | 26.811 |
| 112K | 1205.084 | 1193.677 | 26.753 | 26.778 |
| 114K | 1254.049 | 1250.783 | 26.731 | 26.746 |
| 116K | 1260.030 | 1257.902 | 26.727 | 26.736 |
| 118K | 1260.914 | 1208.471 | 26.663 | 26.724 |
| 120K | 1275.808 | 1287.404 | 26.666 | 26.702 |
| 122K | 1229.432 | 1297.644 | 26.673 | 26.678 |
| 124K | 1293.878 | 1251.182 | 26.600 | 26.667 |
| 126K | 1299.583 | 1309.121 | 26.605 | 26.642 |
| 128K | 1305.107 | 1320.427 | 26.608 | 26.624 |

## Complete-curve aggregates

Descriptive bands use all points in their stated range. They do not
establish a context cutoff or isolate process-history effects.

| Context range | Control PP t/s | Candidate PP t/s | PP delta % | Control AR t/s | Candidate AR t/s | AR delta % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K-8K | 834.140 | 1039.608 | +24.632 | 27.713 | 27.741 | +0.104 |
| 10K-32K | 994.333 | 1097.621 | +10.388 | 27.658 | 27.636 | -0.078 |
| 34K-64K | 1060.625 | 1108.161 | +4.482 | 27.401 | 27.388 | -0.049 |
| 66K-128K | 1241.463 | 1287.431 | +3.703 | 26.921 | 26.919 | -0.010 |
| 2K-128K | 1108.701 | 1183.555 | +6.752 | 27.225 | 27.218 | -0.025 |

## Resource observations

These are whole-child CPU/wall values including loading and final witnesses,
and 0.5-second owned-process samples. RSS is not total device memory or the
filesystem page cache. Sampled thread counts are not a complete kernel-worker
census; kernel metadata and stacks are not priced as exact allocation bytes.

| Case | Whole child wall s | User CPU s | System CPU s | Peak model RSS MiB | Peak threads | Peak CPU C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control-warmup | 475.156 | 463.662 | 263.159 | 4352.207 | 52 | 83.250 |
| candidate-warmup | 472.037 | 461.456 | 265.826 | 4352.965 | 52 | 84.125 |
| control-a | 471.174 | 461.597 | 264.633 | 4359.340 | 52 | 85.500 |
| candidate-a | 459.232 | 463.694 | 260.490 | 4353.047 | 52 | 83.875 |
| candidate-b | 427.431 | 463.630 | 258.303 | 4362.234 | 52 | 84.125 |
| control-b | 433.568 | 465.651 | 258.001 | 4359.719 | 52 | 84.125 |

Both measured candidates actually create 32 rings of width 8, each with a
bounded fallback-worker limit of 1. Each completes 256041 batches and 2048239
asynchronous rows, with zero async/I/O failures and no active/ready/borrowed
output left at close. Ordinary AR keeps the native single-row schedule.
Reader-owned bytes are 5703936 control and 6053424 candidate: +349488 bytes
(349184 ring bytes plus 304 structure bytes). Peak owned bytes are 6490368
and 6839856. This does not include kernel metadata/worker stacks.

Completed-read bytes are 672155200/672152640 for A1/A2 and
672126720/672125120 for B1/B2. These are returned row payloads, not physical
disk or DRAM traffic, and async read-operation counts are not syscall counts.
Minimum sampled host available memory is about 64.6 GiB; this does not
exclude zone-local allocation/reclaim effects. Maximum sampled model-window
CPU temperature is 85.5 C, below the frozen 100 C ceiling.

## Review, closure and remaining boundary

All actual command, case-review, frozen full-review, exact CPU-replay,
launcher and driver exits are 0. Local replay only maps remote logical paths
to the hash-verified collected files and pinned binaries; no frozen assertion
or measurement is changed. The completed journal is independently checked.
Two external scans find owned identities/groups absent and KFD empty; model
metadata, boot, ports and final release registry tail agree. The standing
`owner-waived-five-fds` policy is retained; no waived lock operations are
claimed. No new job or future grant follows this result.

Plan `1e848bac6b859531f95cff6afe289b5c6de480ccc718812e71ecb51ef179a623`.

Strong `df3d08ff871194d94b2a4bc5c52a115ad880e9caaf40d6d0fd67ba04ad1408ab`;
release `564223a7f459498d21e9e54937bf0242a1774ee2e182cd7eac09d097dbed15a7` at `2026-10-24T02:56:23.002417+00:00`.

[Machine-readable result and artifact identities](../../../../../development/validation/qwen-row-async-model128k-2026-10-24.json).

The matched 128K model-selection/performance substep is complete. R02
normal admission, initial-cold service/history attribution and full 256K
interference remain open. Existing P01/P02/P05/P07 work and the broader
optimization goal remain open; MTP optimization stays paused.
