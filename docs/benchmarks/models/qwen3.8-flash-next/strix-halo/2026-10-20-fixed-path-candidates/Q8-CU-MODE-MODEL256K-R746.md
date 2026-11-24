<!-- SPDX-License-Identifier: MIT -->
# R746: original-model Q8 CU-mode through256K

The full-context ordinary-AR aggregate is positive in both whole-curve orders. Retain the gain without a minimum-gain floor; normal delivery remains a separate gate.

Decision: `POSITIVE_AR_FULL_CONTEXT_RETAIN_NORMAL_DELIVERY_PENDING`. All eight model commands, both masked preflights,
all case/final reviews, 147 hashes, exact CPU replay,
independent integer-time publication and two external retirement scans pass.
NormalR718 remains selected; MTP optimization stays paused. This is not a
task-quality, concurrency, HTTP or complete optimization-target qualification.

## Complete measured curve

Rates are physical tokens divided by summed integer phase times. The four
measured ABBA walks supply two samples per arm/context. Two full process
warmups and two one-step profiles are retained separately, never mixed into
the rate means. Every768 unprofiled frontier sample and signed AB/BA cell
remains available, with no slow sample removed or fitted context selector.

| Context | Native PP tok/s | CU PP tok/s | PP change | Native AR tok/s | CU AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1711.567 | 1712.727 | +0.067759% | 27.7744 | 27.8299 | +0.199900% |
| 4K | 1604.048 | 1606.826 | +0.173164% | 27.7487 | 27.7838 | +0.126660% |
| 6K | 1579.742 | 1580.271 | +0.033478% | 27.7877 | 27.8515 | +0.229531% |
| 8K | 1575.997 | 1575.547 | -0.028586% | 27.7765 | 27.8271 | +0.182437% |
| 10K | 1560.953 | 1561.483 | +0.033916% | 27.7652 | 27.8118 | +0.167764% |
| 12K | 1552.389 | 1550.748 | -0.105745% | 27.7328 | 27.7602 | +0.098790% |
| 14K | 1542.279 | 1545.077 | +0.181442% | 27.7380 | 27.7940 | +0.201812% |
| 16K | 1536.293 | 1537.721 | +0.092998% | 27.7195 | 27.7764 | +0.205508% |
| 18K | 1533.598 | 1531.971 | -0.106112% | 27.7031 | 27.7574 | +0.196105% |
| 20K | 1526.351 | 1528.549 | +0.143997% | 27.6617 | 27.7007 | +0.140989% |
| 22K | 1518.084 | 1519.384 | +0.085595% | 27.6735 | 27.7298 | +0.203709% |
| 24K | 1515.966 | 1515.852 | -0.007500% | 27.6509 | 27.7082 | +0.207324% |
| 26K | 1514.858 | 1512.498 | -0.155779% | 27.6284 | 27.6917 | +0.229043% |
| 28K | 1508.966 | 1507.790 | -0.077914% | 27.5912 | 27.6352 | +0.159341% |
| 30K | 1503.744 | 1503.295 | -0.029819% | 27.6040 | 27.6572 | +0.192507% |
| 32K | 1496.873 | 1498.378 | +0.100555% | 27.5728 | 27.6249 | +0.188802% |
| 34K | 1500.379 | 1498.535 | -0.122904% | 27.5475 | 27.6015 | +0.196000% |
| 36K | 1494.795 | 1497.087 | +0.153315% | 27.5032 | 27.5733 | +0.254618% |
| 38K | 1491.295 | 1490.902 | -0.026361% | 27.5187 | 27.5760 | +0.208280% |
| 40K | 1483.817 | 1486.037 | +0.149601% | 27.5018 | 27.5513 | +0.179746% |
| 42K | 1486.493 | 1487.681 | +0.079928% | 27.4564 | 27.5110 | +0.198926% |
| 44K | 1483.946 | 1482.354 | -0.107273% | 27.4418 | 27.5028 | +0.222283% |
| 46K | 1481.449 | 1481.618 | +0.011366% | 27.4558 | 27.5057 | +0.181475% |
| 48K | 1476.136 | 1476.342 | +0.013899% | 27.4152 | 27.4683 | +0.193842% |
| 50K | 1477.911 | 1478.315 | +0.027330% | 27.4187 | 27.4599 | +0.150352% |
| 52K | 1471.912 | 1471.541 | -0.025199% | 27.3724 | 27.4352 | +0.229676% |
| 54K | 1470.068 | 1468.148 | -0.130569% | 27.3625 | 27.4191 | +0.206797% |
| 56K | 1468.195 | 1467.044 | -0.078432% | 27.3425 | 27.3921 | +0.181427% |
| 58K | 1467.459 | 1467.549 | +0.006091% | 27.3312 | 27.3847 | +0.195917% |
| 60K | 1466.313 | 1465.916 | -0.027072% | 27.3202 | 27.3718 | +0.189023% |
| 62K | 1462.707 | 1462.257 | -0.030745% | 27.2847 | 27.3372 | +0.192760% |
| 64K | 1456.786 | 1457.965 | +0.080955% | 27.2544 | 27.3088 | +0.199847% |
| 66K | 1449.232 | 1450.005 | +0.053277% | 27.2388 | 27.2809 | +0.154286% |
| 68K | 1446.656 | 1446.967 | +0.021524% | 27.2403 | 27.2881 | +0.175366% |
| 70K | 1441.616 | 1439.893 | -0.119497% | 27.2145 | 27.2723 | +0.212387% |
| 72K | 1443.522 | 1444.820 | +0.089865% | 27.2052 | 27.2544 | +0.180869% |
| 74K | 1441.639 | 1442.146 | +0.035136% | 27.1917 | 27.2390 | +0.174250% |
| 76K | 1438.206 | 1441.549 | +0.232438% | 27.1659 | 27.2116 | +0.168071% |
| 78K | 1434.122 | 1434.439 | +0.022070% | 27.1570 | 27.2111 | +0.198909% |
| 80K | 1432.887 | 1432.390 | -0.034725% | 27.1284 | 27.1756 | +0.174132% |
| 82K | 1432.965 | 1432.411 | -0.038672% | 27.1140 | 27.1640 | +0.184442% |
| 84K | 1429.808 | 1430.626 | +0.057218% | 27.0786 | 27.1253 | +0.172171% |
| 86K | 1429.418 | 1429.018 | -0.028007% | 27.0386 | 27.0911 | +0.194293% |
| 88K | 1426.291 | 1424.671 | -0.113559% | 27.0007 | 27.0475 | +0.173347% |
| 90K | 1425.786 | 1425.859 | +0.005090% | 26.9848 | 27.0362 | +0.190644% |
| 92K | 1421.317 | 1423.614 | +0.161561% | 26.9566 | 27.0067 | +0.186024% |
| 94K | 1422.359 | 1422.708 | +0.024559% | 26.9478 | 26.9993 | +0.191058% |
| 96K | 1418.940 | 1417.877 | -0.074946% | 26.8955 | 26.9514 | +0.207950% |
| 98K | 1419.899 | 1417.712 | -0.153998% | 26.9194 | 26.9695 | +0.186090% |
| 100K | 1420.017 | 1417.462 | -0.179943% | 26.8658 | 26.9142 | +0.180039% |
| 102K | 1412.078 | 1410.804 | -0.090213% | 26.8807 | 26.9316 | +0.189391% |
| 104K | 1411.371 | 1411.001 | -0.026236% | 26.8565 | 26.9089 | +0.195196% |
| 106K | 1412.889 | 1410.321 | -0.181797% | 26.8459 | 26.8961 | +0.186972% |
| 108K | 1408.111 | 1409.217 | +0.078560% | 26.8213 | 26.8706 | +0.183857% |
| 110K | 1405.478 | 1405.310 | -0.011911% | 26.8080 | 26.8612 | +0.198359% |
| 112K | 1403.539 | 1403.534 | -0.000349% | 26.7824 | 26.8313 | +0.182657% |
| 114K | 1404.198 | 1406.324 | +0.151392% | 26.7514 | 26.7956 | +0.165134% |
| 116K | 1403.506 | 1403.134 | -0.026531% | 26.7380 | 26.7928 | +0.204932% |
| 118K | 1400.724 | 1401.257 | +0.038109% | 26.7300 | 26.7773 | +0.177221% |
| 120K | 1400.527 | 1397.303 | -0.230200% | 26.7031 | 26.7504 | +0.177285% |
| 122K | 1395.847 | 1396.622 | +0.055509% | 26.6891 | 26.7446 | +0.207838% |
| 124K | 1395.906 | 1394.277 | -0.116685% | 26.6730 | 26.7211 | +0.180186% |
| 126K | 1391.646 | 1390.954 | -0.049710% | 26.6537 | 26.7067 | +0.198834% |
| 128K | 1390.133 | 1390.735 | +0.043299% | 26.6228 | 26.6727 | +0.187341% |
| 130K | 1389.785 | 1386.422 | -0.242001% | 26.6167 | 26.6552 | +0.144533% |
| 132K | 1386.241 | 1386.626 | +0.027819% | 26.5851 | 26.6385 | +0.200993% |
| 134K | 1384.397 | 1383.292 | -0.079769% | 26.5716 | 26.6204 | +0.183530% |
| 136K | 1382.438 | 1384.660 | +0.160685% | 26.5414 | 26.5948 | +0.201277% |
| 138K | 1382.690 | 1380.112 | -0.186436% | 26.5315 | 26.5792 | +0.180025% |
| 140K | 1377.480 | 1379.153 | +0.121469% | 26.5038 | 26.5555 | +0.194879% |
| 142K | 1376.597 | 1375.876 | -0.052382% | 26.4905 | 26.5425 | +0.196168% |
| 144K | 1377.660 | 1374.258 | -0.246983% | 26.4602 | 26.5073 | +0.178001% |
| 146K | 1375.917 | 1373.502 | -0.175534% | 26.4461 | 26.4923 | +0.174773% |
| 148K | 1376.799 | 1377.273 | +0.034432% | 26.4086 | 26.4531 | +0.168643% |
| 150K | 1372.309 | 1370.105 | -0.160607% | 26.3916 | 26.4454 | +0.203843% |
| 152K | 1368.441 | 1368.383 | -0.004279% | 26.3528 | 26.4064 | +0.203211% |
| 154K | 1369.534 | 1371.168 | +0.119297% | 26.3495 | 26.4013 | +0.196377% |
| 156K | 1368.488 | 1367.295 | -0.087226% | 26.3188 | 26.3679 | +0.186621% |
| 158K | 1365.247 | 1365.842 | +0.043591% | 26.3037 | 26.3559 | +0.198538% |
| 160K | 1361.167 | 1363.015 | +0.135759% | 26.2846 | 26.3260 | +0.157629% |
| 162K | 1359.123 | 1361.290 | +0.159443% | 26.2625 | 26.3223 | +0.227495% |
| 164K | 1363.986 | 1361.858 | -0.155994% | 26.2458 | 26.2864 | +0.154574% |
| 166K | 1361.936 | 1360.095 | -0.135197% | 26.2263 | 26.2729 | +0.177608% |
| 168K | 1357.093 | 1357.582 | +0.036067% | 26.1782 | 26.2354 | +0.218637% |
| 170K | 1356.717 | 1356.695 | -0.001604% | 26.1931 | 26.2496 | +0.215760% |
| 172K | 1356.983 | 1354.523 | -0.181272% | 26.1698 | 26.2183 | +0.185493% |
| 174K | 1353.460 | 1353.692 | +0.017105% | 26.1555 | 26.2089 | +0.204000% |
| 176K | 1350.225 | 1353.577 | +0.248199% | 26.1418 | 26.1964 | +0.208996% |
| 178K | 1351.375 | 1349.097 | -0.168570% | 26.1294 | 26.1767 | +0.180866% |
| 180K | 1349.945 | 1349.802 | -0.010574% | 26.1017 | 26.1522 | +0.193453% |
| 182K | 1346.138 | 1346.339 | +0.014894% | 26.0935 | 26.1407 | +0.180798% |
| 184K | 1347.042 | 1347.447 | +0.030042% | 26.0717 | 26.1166 | +0.172315% |
| 186K | 1347.752 | 1349.572 | +0.135034% | 26.0553 | 26.1073 | +0.199786% |
| 188K | 1346.520 | 1344.496 | -0.150348% | 26.0349 | 26.0820 | +0.181190% |
| 190K | 1340.935 | 1341.804 | +0.064810% | 26.0245 | 26.0786 | +0.207934% |
| 192K | 1342.594 | 1342.043 | -0.041054% | 25.9935 | 26.0498 | +0.216845% |
| 194K | 1339.000 | 1341.032 | +0.151718% | 25.9897 | 26.0409 | +0.196813% |
| 196K | 1338.941 | 1338.297 | -0.048068% | 25.9626 | 26.0093 | +0.179773% |
| 198K | 1335.197 | 1333.908 | -0.096591% | 25.9498 | 25.9962 | +0.178790% |
| 200K | 1338.001 | 1336.478 | -0.113851% | 25.9246 | 25.9753 | +0.195446% |
| 202K | 1334.697 | 1334.179 | -0.038856% | 25.9133 | 25.9730 | +0.230549% |
| 204K | 1332.125 | 1333.833 | +0.128274% | 25.8774 | 25.9373 | +0.231312% |
| 206K | 1330.519 | 1331.882 | +0.102426% | 25.8745 | 25.8966 | +0.085558% |
| 208K | 1330.471 | 1329.983 | -0.036638% | 25.8466 | 25.8980 | +0.198928% |
| 210K | 1328.737 | 1329.477 | +0.055749% | 25.8387 | 25.8865 | +0.184684% |
| 212K | 1325.952 | 1326.528 | +0.043439% | 25.7985 | 25.8573 | +0.227808% |
| 214K | 1323.024 | 1323.480 | +0.034408% | 25.8062 | 25.8452 | +0.151169% |
| 216K | 1322.251 | 1322.075 | -0.013376% | 25.7907 | 25.8345 | +0.169978% |
| 218K | 1322.822 | 1322.737 | -0.006448% | 25.7791 | 25.8277 | +0.188794% |
| 220K | 1320.678 | 1318.779 | -0.143779% | 25.7608 | 25.8040 | +0.167949% |
| 222K | 1319.242 | 1318.277 | -0.073123% | 25.7352 | 25.7969 | +0.239856% |
| 224K | 1316.897 | 1317.371 | +0.035937% | 25.7244 | 25.7703 | +0.178453% |
| 226K | 1316.706 | 1314.858 | -0.140343% | 25.7132 | 25.7662 | +0.205999% |
| 228K | 1314.215 | 1313.633 | -0.044287% | 25.6855 | 25.7313 | +0.178279% |
| 230K | 1308.119 | 1309.495 | +0.105157% | 25.6660 | 25.7150 | +0.190957% |
| 232K | 1309.243 | 1308.707 | -0.041003% | 25.6439 | 25.6859 | +0.163849% |
| 234K | 1309.573 | 1309.853 | +0.021409% | 25.6346 | 25.6766 | +0.163836% |
| 236K | 1308.762 | 1308.908 | +0.011141% | 25.5986 | 25.6446 | +0.179811% |
| 238K | 1305.091 | 1305.400 | +0.023688% | 25.5824 | 25.6216 | +0.153009% |
| 240K | 1301.395 | 1302.570 | +0.090282% | 25.5578 | 25.6013 | +0.170218% |
| 242K | 1300.936 | 1301.104 | +0.012892% | 25.5425 | 25.5915 | +0.191775% |
| 244K | 1298.069 | 1298.309 | +0.018536% | 25.5143 | 25.5633 | +0.191903% |
| 246K | 1295.820 | 1294.874 | -0.073059% | 25.5082 | 25.5590 | +0.199392% |
| 248K | 1293.927 | 1293.627 | -0.023145% | 25.4757 | 25.5289 | +0.208810% |
| 250K | 1294.626 | 1293.627 | -0.077152% | 25.4741 | 25.5193 | +0.177373% |
| 252K | 1292.584 | 1292.885 | +0.023330% | 25.4483 | 25.5052 | +0.223730% |
| 254K | 1289.496 | 1290.043 | +0.042404% | 25.4641 | 25.4988 | +0.136245% |
| 256K | 1286.432 | 1289.379 | +0.229078% | 25.4268 | 25.4758 | +0.192576% |
| Aggregate | 1398.553 | 1398.481 | -0.005144% | 26.6003 | 26.6504 | +0.188101% |

Whole-curve AR AB/BA: +0.304078% /
+0.072384%. PP AB/BA:
+0.008588% / -0.018882%.
PP is an unchanged-dispatch guard. This finite ABBA comparison does not prove
statistical significance or noninferiority in every future operating condition.

## Actual protocol and selection

Original Qwen Q2, same saved R744 captured-bench binary
`7d03d7ef86f30a40b21b8cf1b29316e70da9000dd0ca7caa68d81eedd610d167` OFF/ON; only `LIE_DIAG_Q8_CU_MODE` differs.
No numerical recompilation or new precision/quantization. Shared C17 core,
`corpus-walk-core`, C1 ordinary AR/noMTP, PP2048/chunk2048/TG128 at all128
physical frontiers2K..256K, same IDs/capacity262273/Yarn2. RAM0/liveOFF/SSD0,
restoreauto and temporary snapshots retain the exact established protocol.
Each PP cell measures one new2048-token suffix at its accumulated context.
All768 complete128-ID streams match the selected reference.

The two separate256K traces prove48 ordinary-AR target calls each:36 M16384
and12 M13312, K2560, block64/one row. OFF native48/CU0;ON native0/CU48.
Neither target runs in prefill. All128 prefill chunks and all other normalized
decode counts/geometries match. Both complete native/private loaded images
match expected bytes; this does not claim a complete runtime-module census.
Bench/server/captured linkage and13 host/sanitizer/key CTests are from R744;
this window measures the captured core client, not server concurrency.

## Diagnostic attribution, not throughput

The48 profiled target intervals total 8.817860ms
native and 8.753297ms CU. Target delta
-64563ns; other decode kernel delta
-363323ns. All per-kernel deltas and96
target intervals remain. Instrumented profile time is not an unprofiled rate
sample, achieved physical bandwidth or proof of a hardware cause.

| Phase | Kernel delta ns | Union delta ns | Span delta ns | Gap delta ns | Overlap delta ns | Closure residual ns |
|---|---:|---:|---:|---:|---:|---:|
| prefill | 5309375944 | 5309381380 | 5341696637 | 32315257 | -5436 | 0 |
| decode | -427886 | -427886 | -601130 | -173244 | 0 | 0 |

## Verification, failures and retirement

The method exercises all128 frontiers and rejects212 corrupted scope/data/trace
records;22 fresh-state refusals and24 unchanged owned lifecycle helpers pass.
Local preparation syntax/path failures remain; a stale ledger depth label was
corrected before freezing and the full CPU method rerun. No GPU work preceded
the fresh frozen plan. The actual remote masked preflights and live admission
pass; local synthetic method records are not model-performance evidence.

A read-only progress observer initially refused a log larger than its32MiB
cap; a bounded4MiB tail recovered progress without a workload restart. The
first local retention inventory included its parent's still-changing thermal
logs. Independent verification caught those two mismatches after exit;the
corrected snapshot excludes mutable parent logs. Original attempts/failures
remain. No model result,frozen reviewer or numerical source was changed.

Elapsed driver 5653.074s, sampled CPU/GPU peaks
87.375/85.000C, remote CPU bound100C.
Strong closure and release pass. Two external scans verify owned PID/start/
groups absent,KFDempty,unchanged boot/modelstat and exact registry/receipt links.
Owner-waived leases=[]/ports=[]; no waived-lock or port-scan claim. No owned
job,waiter,reservation orfuture grant remains. No model payload hash/conversion,
remote build/install/tuning,foreign cleanup,deployment ormerge.

Retain the small positive without a gain floor. Review unchanged-prefill guard and context/order evidence, then deliver the supported variant through the normal shared core when qualified; no fitted selector.

Plan `ac5f30ff4deeb759a61f78cc89cd092174136cac491e4021260bda181c030139`.
Strong `bfd75a7486cc952c70525e4eb3e40cb336b9a690702e96e837a64e44278bac28`.
Release `b5194fd2f0d357d58f039d1e4ff9adaf66dc0952cfbf314f8161c26d6781e00a` at `2026-11-05T19:00:58.116378+00:00`.

[All768 samples](Q8-CU-MODE-MODEL256K-R746-SAMPLES.CSV).
[All256 context/order cells](Q8-CU-MODE-MODEL256K-R746-ORDERS.CSV).
[Every target interval](Q8-CU-MODE-MODEL256K-R746-PROFILE-CALLS.CSV).
[Every signed kernel](Q8-CU-MODE-MODEL256K-R746-PROFILE-KERNELS.CSV).
[Earlier8K model result](Q8-CU-MODE-MODEL8K-R745.md).
[Prior operator result](Q8-CU-MODE-COMPONENT-R743.md).
