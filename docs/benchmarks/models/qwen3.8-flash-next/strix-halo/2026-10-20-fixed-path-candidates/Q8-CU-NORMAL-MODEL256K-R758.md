<!-- SPDX-License-Identifier: MIT -->
# R758: original-model Q8 CU-mode through256K

Subsequent [artifact admission](Q8-CU-NORMAL-MODEL256K-R758-ADMISSION.md) selects
normalR757 locally after this measurement. References below to R718 still
selected describe the earlier result-publication state; R718 is now retained
as the control. No measured value or frozen receipt is changed.

The full-context ordinary-AR aggregate is positive in both whole-curve orders. Retain the gain without a minimum-gain floor; normal source/build delivery is qualified by R757; artifact selection needs its separate admission receipt.

Decision: `POSITIVE_AR_NORMAL_FULL_CONTEXT_ADMISSION_READY`. All eight model commands, both masked preflights,
all case/final reviews, 148 hashes, exact CPU replay,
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
| 2K | 1710.867 | 1710.443 | -0.024766% | 27.7544 | 27.8066 | +0.188010% |
| 4K | 1601.888 | 1605.770 | +0.242347% | 27.7392 | 27.7786 | +0.142053% |
| 6K | 1577.602 | 1576.956 | -0.040950% | 27.7463 | 27.8144 | +0.245267% |
| 8K | 1574.504 | 1571.764 | -0.173986% | 27.7511 | 27.8037 | +0.189654% |
| 10K | 1559.050 | 1559.562 | +0.032863% | 27.7479 | 27.8007 | +0.190296% |
| 12K | 1546.633 | 1548.690 | +0.132979% | 27.7106 | 27.7474 | +0.132702% |
| 14K | 1538.893 | 1543.191 | +0.279274% | 27.6936 | 27.7656 | +0.260257% |
| 16K | 1532.218 | 1534.504 | +0.149223% | 27.6965 | 27.7436 | +0.170080% |
| 18K | 1530.396 | 1532.077 | +0.109823% | 27.6858 | 27.7381 | +0.188905% |
| 20K | 1524.581 | 1525.029 | +0.029446% | 27.6367 | 27.6720 | +0.127958% |
| 22K | 1517.566 | 1514.039 | -0.232425% | 27.6244 | 27.7040 | +0.288237% |
| 24K | 1512.481 | 1513.385 | +0.059783% | 27.6298 | 27.6794 | +0.179780% |
| 26K | 1510.519 | 1510.760 | +0.015937% | 27.6144 | 27.6674 | +0.191744% |
| 28K | 1506.514 | 1506.395 | -0.007925% | 27.5760 | 27.5956 | +0.071082% |
| 30K | 1500.872 | 1502.140 | +0.084499% | 27.5699 | 27.6310 | +0.221642% |
| 32K | 1493.291 | 1493.797 | +0.033864% | 27.5501 | 27.6021 | +0.188639% |
| 34K | 1499.942 | 1497.348 | -0.172952% | 27.5273 | 27.5848 | +0.208718% |
| 36K | 1493.286 | 1495.423 | +0.143131% | 27.4972 | 27.5192 | +0.080086% |
| 38K | 1488.392 | 1487.982 | -0.027549% | 27.4935 | 27.5511 | +0.209412% |
| 40K | 1485.630 | 1483.408 | -0.149541% | 27.4757 | 27.5232 | +0.172598% |
| 42K | 1483.640 | 1484.497 | +0.057763% | 27.4417 | 27.5062 | +0.235129% |
| 44K | 1479.939 | 1481.964 | +0.136837% | 27.4199 | 27.4599 | +0.146052% |
| 46K | 1479.945 | 1478.190 | -0.118571% | 27.4245 | 27.4787 | +0.197807% |
| 48K | 1472.435 | 1472.923 | +0.033114% | 27.3894 | 27.4410 | +0.188326% |
| 50K | 1477.553 | 1478.208 | +0.044328% | 27.3857 | 27.4427 | +0.208266% |
| 52K | 1471.564 | 1470.347 | -0.082698% | 27.3401 | 27.3994 | +0.216927% |
| 54K | 1467.145 | 1468.719 | +0.107250% | 27.3387 | 27.3945 | +0.204272% |
| 56K | 1464.762 | 1464.677 | -0.005835% | 27.3180 | 27.3697 | +0.189473% |
| 58K | 1465.639 | 1466.763 | +0.076669% | 27.3047 | 27.3591 | +0.199117% |
| 60K | 1463.392 | 1462.350 | -0.071193% | 27.2915 | 27.3462 | +0.200395% |
| 62K | 1458.810 | 1459.691 | +0.060401% | 27.2541 | 27.3098 | +0.204297% |
| 64K | 1453.274 | 1455.249 | +0.135856% | 27.2388 | 27.2853 | +0.170942% |
| 66K | 1449.359 | 1449.830 | +0.032457% | 27.2182 | 27.2462 | +0.102873% |
| 68K | 1444.374 | 1446.149 | +0.122900% | 27.2098 | 27.2652 | +0.203544% |
| 70K | 1439.829 | 1439.704 | -0.008673% | 27.1915 | 27.2433 | +0.190546% |
| 72K | 1440.560 | 1440.273 | -0.019924% | 27.1772 | 27.2339 | +0.208533% |
| 74K | 1438.068 | 1439.792 | +0.119931% | 27.1576 | 27.2203 | +0.231035% |
| 76K | 1436.483 | 1437.163 | +0.047341% | 27.1363 | 27.1925 | +0.206852% |
| 78K | 1433.158 | 1433.264 | +0.007372% | 27.1253 | 27.1775 | +0.192392% |
| 80K | 1429.207 | 1429.893 | +0.047948% | 27.0849 | 27.1533 | +0.252506% |
| 82K | 1431.396 | 1433.118 | +0.120246% | 27.0826 | 27.1390 | +0.208024% |
| 84K | 1429.454 | 1428.071 | -0.096741% | 27.0414 | 27.1041 | +0.231686% |
| 86K | 1425.058 | 1427.762 | +0.189699% | 27.0082 | 27.0634 | +0.204721% |
| 88K | 1421.238 | 1422.457 | +0.085776% | 26.9726 | 27.0300 | +0.212575% |
| 90K | 1424.106 | 1423.662 | -0.031176% | 26.9465 | 27.0087 | +0.230929% |
| 92K | 1420.046 | 1419.515 | -0.037347% | 26.9295 | 26.9845 | +0.204013% |
| 94K | 1420.401 | 1420.830 | +0.030180% | 26.9144 | 26.9759 | +0.228489% |
| 96K | 1416.444 | 1416.686 | +0.017097% | 26.8753 | 26.9087 | +0.124060% |
| 98K | 1415.997 | 1417.272 | +0.090102% | 26.8900 | 26.9449 | +0.204281% |
| 100K | 1418.396 | 1418.758 | +0.025580% | 26.8428 | 26.8881 | +0.168615% |
| 102K | 1408.902 | 1410.977 | +0.147230% | 26.8456 | 26.9083 | +0.233457% |
| 104K | 1410.262 | 1408.562 | -0.120549% | 26.8310 | 26.8826 | +0.192228% |
| 106K | 1408.334 | 1409.585 | +0.088835% | 26.8144 | 26.8703 | +0.208188% |
| 108K | 1405.414 | 1406.979 | +0.111400% | 26.7981 | 26.8506 | +0.195828% |
| 110K | 1405.628 | 1404.161 | -0.104381% | 26.7771 | 26.8326 | +0.206962% |
| 112K | 1400.968 | 1402.232 | +0.090243% | 26.7497 | 26.8044 | +0.204221% |
| 114K | 1401.382 | 1402.116 | +0.052348% | 26.7227 | 26.7741 | +0.192396% |
| 116K | 1402.248 | 1400.975 | -0.090825% | 26.7104 | 26.7658 | +0.207320% |
| 118K | 1396.202 | 1399.495 | +0.235853% | 26.6994 | 26.7542 | +0.205344% |
| 120K | 1396.382 | 1398.300 | +0.137373% | 26.6714 | 26.7252 | +0.201750% |
| 122K | 1395.378 | 1396.317 | +0.067337% | 26.6602 | 26.7201 | +0.224630% |
| 124K | 1393.891 | 1392.998 | -0.064062% | 26.6381 | 26.6961 | +0.217629% |
| 126K | 1389.265 | 1388.060 | -0.086706% | 26.6247 | 26.6805 | +0.209570% |
| 128K | 1388.029 | 1386.654 | -0.099058% | 26.5881 | 26.6532 | +0.244893% |
| 130K | 1387.764 | 1387.986 | +0.015936% | 26.5797 | 26.6378 | +0.218641% |
| 132K | 1384.624 | 1383.419 | -0.087028% | 26.5558 | 26.6088 | +0.199560% |
| 134K | 1384.061 | 1382.606 | -0.105140% | 26.5384 | 26.5966 | +0.219345% |
| 136K | 1382.125 | 1381.831 | -0.021261% | 26.5109 | 26.5667 | +0.210293% |
| 138K | 1381.614 | 1381.536 | -0.005611% | 26.5011 | 26.5510 | +0.188155% |
| 140K | 1378.339 | 1376.397 | -0.140867% | 26.4744 | 26.5300 | +0.209899% |
| 142K | 1374.834 | 1375.010 | +0.012756% | 26.4611 | 26.5124 | +0.193747% |
| 144K | 1372.540 | 1372.326 | -0.015607% | 26.4398 | 26.4838 | +0.166333% |
| 146K | 1374.547 | 1373.340 | -0.087814% | 26.4190 | 26.4700 | +0.192911% |
| 148K | 1375.468 | 1374.311 | -0.084164% | 26.3749 | 26.4311 | +0.213413% |
| 150K | 1366.487 | 1369.191 | +0.197856% | 26.3596 | 26.4170 | +0.217865% |
| 152K | 1367.098 | 1367.650 | +0.040387% | 26.3270 | 26.3883 | +0.232648% |
| 154K | 1367.309 | 1369.281 | +0.144278% | 26.3204 | 26.3726 | +0.198310% |
| 156K | 1365.083 | 1365.764 | +0.049900% | 26.2866 | 26.3425 | +0.212988% |
| 158K | 1362.583 | 1361.915 | -0.048972% | 26.2708 | 26.3273 | +0.214948% |
| 160K | 1361.423 | 1362.725 | +0.095634% | 26.2461 | 26.3030 | +0.216812% |
| 162K | 1357.846 | 1358.631 | +0.057824% | 26.2386 | 26.2930 | +0.207611% |
| 164K | 1361.155 | 1361.818 | +0.048744% | 26.2203 | 26.2629 | +0.162349% |
| 166K | 1359.022 | 1357.645 | -0.101360% | 26.1935 | 26.2452 | +0.197304% |
| 168K | 1354.696 | 1354.773 | +0.005705% | 26.1477 | 26.2032 | +0.212424% |
| 170K | 1353.611 | 1354.830 | +0.090087% | 26.1658 | 26.2248 | +0.225508% |
| 172K | 1354.382 | 1353.106 | -0.094218% | 26.1438 | 26.2036 | +0.228917% |
| 174K | 1350.991 | 1352.377 | +0.102595% | 26.1305 | 26.1884 | +0.221773% |
| 176K | 1348.959 | 1349.278 | +0.023675% | 26.1182 | 26.1672 | +0.187591% |
| 178K | 1350.972 | 1348.628 | -0.173474% | 26.0999 | 26.1566 | +0.217292% |
| 180K | 1347.557 | 1347.753 | +0.014576% | 26.0709 | 26.1279 | +0.218593% |
| 182K | 1344.066 | 1343.945 | -0.009032% | 26.0552 | 26.1133 | +0.222902% |
| 184K | 1345.478 | 1344.855 | -0.046300% | 26.0413 | 26.0939 | +0.201821% |
| 186K | 1347.796 | 1346.342 | -0.107886% | 26.0260 | 26.0838 | +0.221945% |
| 188K | 1342.725 | 1344.199 | +0.109763% | 26.0067 | 26.0566 | +0.191710% |
| 190K | 1340.722 | 1341.728 | +0.075029% | 25.9872 | 26.0465 | +0.227862% |
| 192K | 1340.106 | 1340.455 | +0.026065% | 25.9620 | 26.0225 | +0.232736% |
| 194K | 1337.609 | 1340.452 | +0.212545% | 25.9603 | 26.0173 | +0.219335% |
| 196K | 1335.905 | 1335.380 | -0.039343% | 25.9334 | 25.9951 | +0.237942% |
| 198K | 1331.430 | 1332.827 | +0.104955% | 25.9099 | 25.9630 | +0.205071% |
| 200K | 1334.966 | 1333.084 | -0.140982% | 25.8939 | 25.9423 | +0.186932% |
| 202K | 1331.530 | 1331.464 | -0.005000% | 25.8788 | 25.9433 | +0.249505% |
| 204K | 1330.180 | 1332.612 | +0.182823% | 25.8491 | 25.9081 | +0.228177% |
| 206K | 1327.752 | 1328.472 | +0.054228% | 25.8472 | 25.8931 | +0.177715% |
| 208K | 1328.109 | 1329.232 | +0.084540% | 25.8135 | 25.8736 | +0.232802% |
| 210K | 1326.759 | 1326.578 | -0.013619% | 25.8066 | 25.8648 | +0.225358% |
| 212K | 1325.042 | 1325.501 | +0.034683% | 25.7730 | 25.8367 | +0.246886% |
| 214K | 1321.213 | 1321.426 | +0.016136% | 25.7644 | 25.8309 | +0.258188% |
| 216K | 1320.913 | 1320.764 | -0.011213% | 25.7541 | 25.8093 | +0.214337% |
| 218K | 1320.027 | 1320.928 | +0.068322% | 25.7375 | 25.8051 | +0.262742% |
| 220K | 1318.461 | 1318.957 | +0.037597% | 25.7277 | 25.7750 | +0.183683% |
| 222K | 1316.917 | 1317.200 | +0.021437% | 25.7129 | 25.7547 | +0.162636% |
| 224K | 1316.346 | 1316.077 | -0.020421% | 25.6844 | 25.7613 | +0.299344% |
| 226K | 1313.590 | 1313.720 | +0.009903% | 25.6711 | 25.7396 | +0.266934% |
| 228K | 1309.595 | 1311.059 | +0.111840% | 25.6550 | 25.7116 | +0.220693% |
| 230K | 1305.947 | 1307.355 | +0.107747% | 25.6403 | 25.6912 | +0.198454% |
| 232K | 1307.282 | 1306.502 | -0.059711% | 25.6055 | 25.6552 | +0.194342% |
| 234K | 1307.829 | 1308.260 | +0.032902% | 25.5924 | 25.6424 | +0.195526% |
| 236K | 1304.854 | 1307.684 | +0.216863% | 25.5727 | 25.6229 | +0.196407% |
| 238K | 1303.693 | 1303.318 | -0.028751% | 25.5478 | 25.6013 | +0.209524% |
| 240K | 1301.827 | 1300.549 | -0.098207% | 25.5288 | 25.5702 | +0.162466% |
| 242K | 1300.766 | 1299.376 | -0.106828% | 25.5139 | 25.5662 | +0.204869% |
| 244K | 1297.139 | 1295.914 | -0.094444% | 25.4927 | 25.5382 | +0.178641% |
| 246K | 1293.065 | 1292.796 | -0.020827% | 25.4773 | 25.5354 | +0.227905% |
| 248K | 1291.810 | 1291.816 | +0.000466% | 25.4464 | 25.5096 | +0.248120% |
| 250K | 1292.505 | 1292.826 | +0.024821% | 25.4409 | 25.4951 | +0.212926% |
| 252K | 1291.835 | 1292.152 | +0.024549% | 25.4239 | 25.4793 | +0.218180% |
| 254K | 1287.533 | 1289.136 | +0.124457% | 25.4259 | 25.4785 | +0.206658% |
| 256K | 1287.825 | 1286.687 | -0.088311% | 25.4025 | 25.4530 | +0.198953% |
| Aggregate | 1396.401 | 1396.689 | +0.020592% | 26.5710 | 26.6254 | +0.204746% |

Whole-curve AR AB/BA: +0.116921% /
+0.292556%. PP AB/BA:
-0.182139% / +0.223729%.
PP is an unchanged-dispatch guard. This finite ABBA comparison does not prove
statistical significance or noninferiority in every future operating condition.

## Actual protocol and selection

Original Qwen Q2, selected normal R718 control
`1cbd16d96778f6d14fa31f34bb171ebf595ecb720365f24362126394a71f8bc4` versus normal R757 candidate
`be8402bb348ce016494a765a4c3269476310a727d9c663e1fe8a3e68eb4e6896`. No CU selection environment variable or
linker wrapper is used; the candidate selects the explicit automatic C17 owner.
No numerical recompilation or new precision/quantization. Shared C17 core,
`corpus-walk-core`, C1 ordinary AR/noMTP, PP2048/chunk2048/TG128 at all128
physical frontiers2K..256K, same IDs/capacity262273/Yarn2. RAM0/liveOFF/SSD0,
restoreauto and temporary snapshots retain the exact established protocol.
Each PP cell measures one new2048-token suffix at its accumulated context.
All768 complete128-ID streams match the selected reference.

The two separate256K traces prove48 ordinary-AR target calls each:36 M16384
and12 M13312, K2560, block64/one row. OFF native48/CU0;ON native0/CU48.
Neither target runs in prefill. All128 prefill chunks and all other normalized
decode counts/geometries match. The control capture roles alias its exact native image. The candidate native
and normal CU loaded images match complete expected bytes; this does not claim a complete runtime-module census.
Bench/server/captured linkage and26 host/sanitizer/key CTests are from R757;
this window measures the captured core client, not server concurrency.

## Diagnostic attribution, not throughput

The48 profiled target intervals total 8.825457ms
native and 8.720777ms CU. Target delta
-104680ns; other decode kernel delta
-202869ns. All per-kernel deltas and96
target intervals remain. Instrumented profile time is not an unprofiled rate
sample, achieved physical bandwidth or proof of a hardware cause.

| Phase | Kernel delta ns | Union delta ns | Span delta ns | Gap delta ns | Overlap delta ns | Closure residual ns |
|---|---:|---:|---:|---:|---:|---:|
| prefill | 5635311599 | 5635316787 | 5671679573 | 36362786 | -5188 | 0 |
| decode | -307549 | -307549 | 397178 | 704727 | 0 | 0 |

## Verification, failures and retirement

The CPU method exercises all128 frontiers and rejects213 corrupted scope/data/trace
records;34 fresh-state refusals and24 unchanged owned lifecycle helpers pass.
Its first local check referenced the older attention profile arithmetic rather
than the copied Q8 reader. That failure is preserved; the corrected check uses
the qualified R746 reader and the complete method passes. No GPU work preceded
the frozen plan. Actual remote masked preflights and fresh live admission pass;
synthetic local records are not model-performance evidence.

Elapsed driver 5649.158s, sampled CPU/GPU peaks
90.500/85.000C, remote CPU bound100C.
Strong closure and release pass. Two external scans verify owned PID/start/
groups absent,KFDempty,unchanged boot/modelstat and exact registry/receipt links.
Owner-waived leases=[]/ports=[]; no waived-lock or port-scan claim. No owned
job,waiter,reservation orfuture grant remains. No model payload hash/conversion,
remote build/install/tuning,foreign cleanup,deployment ormerge.

Retain the small positive without a gain floor. Complete the normal-artifact admission receipt using all guards and context/order evidence; no fitted selector, deployment or implied achievement of the broader targets.

Plan `bc04640a16b5dfe2f459dcd6041f6a5cbcf7b470197e78be0870f6e977e1acd2`.
Strong `f2b86607dc4ef3a359b8b328b210826945e50c8698e0a37774bc1afffb03faa4`.
Release `f518bc0a27c4a5731b07d9522029bdadf23f473d3217196c6e3903720c284453` at `2026-11-05T22:42:10.469075+00:00`.

[All768 samples](Q8-CU-NORMAL-MODEL256K-R758-SAMPLES.CSV).
[All256 context/order cells](Q8-CU-NORMAL-MODEL256K-R758-ORDERS.CSV).
[Every target interval](Q8-CU-NORMAL-MODEL256K-R758-PROFILE-CALLS.CSV).
[Every signed kernel](Q8-CU-NORMAL-MODEL256K-R758-PROFILE-KERNELS.CSV).
[Earlier private256K model result](Q8-CU-MODE-MODEL256K-R746.md).
[Normal build and26 tests](Q8-CU-NORMAL-TESTS.md).
[Prior operator result](Q8-CU-MODE-COMPONENT-R743.md).
