<!-- SPDX-License-Identifier: MIT -->
# Normal automatic row storage through 256K

The shared normal model owner is verified through two complete original-model corpus walks: first creation and subsequent reuse. Aggregate PP is 1209.155 and 1322.014 tokens/s; AR is 25.574 and 26.618. All 256 native output vectors and physical prefixes match the pinned R306 reference. The original encoded BF16 bytes, row reader/cache/pool, numerical decoder and complete HIP module are unchanged.

The earlier [matched R306 ABBA](EXACT-ROW-BACKING-MODEL256K.md) measures the intervention: PP 852.515 to 1274.660 tokens/s (+49.518%), AR essentially unchanged. These two normal-product runs qualify automatic integration and are not another matched before/after comparison. The original fast-history counterexamples remain in that report. Context-dependent compute costs and ordinary run variation remain; no constant-throughput or bandwidth ceiling is claimed.

Each frontier adds 2048 physical prompt tokens and generates 128 AR tokens. C1, no MTP, chunk 2048, capacity 262273, YaRN2, RAM prefix cache 0/live cache off/SSD prefix cache off, carried-prefix snapshots. K means 1024 tokens. Every 2K depth is retained. Initialization is measured separately from core phase rates.

Automatic first preparation takes 42.074 s copy and 18.683 s full byte comparison, with 2100768 bytes allocated scratch. The persistent exact backing is 102,400,491,520 bytes (95.368 GiB). Reuse copies/verifies zero payload bytes and allocates zero preparation scratch. Source model metadata and backing identity stay unchanged. The cache is independent of KV/prefix caches; it preserves BF16 values and filesystem checksums/CoW.

The normal benchmark and server binaries link the same C17 storage constructor. Actual original-model execution here uses the benchmark with unchanged post-main code-image capture; no new server HTTP/task qualification is claimed.

R311 stopped before admission because the archive receiver had the obsolete inventory. R312 completes its first model walk with exit 0 but the frozen metadata wrapper exits 1: its Python verifier appended a NUL to the ten-byte C17 key and expected a 257-byte receipt. The failure is retained. A corrected independent CPU review validates the saved 128-frontier walk, full output/image/command contract and actual immutable backing; three complete key/receipt vectors are cross-checked against the actual C17 implementation. R313 executes only the remaining reuse walk; its frozen review and exact independent CPU replay pass. No successful model walk was rerun to hide a failed check.

Collected hashes: R312 29; R313 37. Both external owned-process/KFD/model/registry checks pass. Original-five-FD waiver is recorded; no waived lock acquisition or release is claimed. No quality-suite result or MTP result is inferred.

![Complete normal-product curves](NORMAL-ROW-STORAGE-MODEL256K.svg)

| Context | Creation PP | Reuse PP | Creation AR | Reuse AR |
| --- | ---: | ---: | ---: | ---: |
| 2K | 1517.957 | 1659.691 | 22.160 | 27.775 |
| 4K | 1438.267 | 1563.702 | 22.963 | 27.816 |
| 6K | 1415.234 | 1539.961 | 24.273 | 27.777 |
| 8K | 1406.868 | 1520.150 | 23.365 | 27.807 |
| 10K | 1404.673 | 1503.508 | 22.853 | 27.791 |
| 12K | 1388.522 | 1503.543 | 22.968 | 27.797 |
| 14K | 1386.751 | 1492.997 | 24.873 | 27.773 |
| 16K | 1386.886 | 1486.143 | 24.936 | 27.742 |
| 18K | 1386.187 | 1483.726 | 22.842 | 27.748 |
| 20K | 1378.376 | 1478.172 | 23.250 | 27.715 |
| 22K | 1374.820 | 1467.275 | 23.775 | 27.496 |
| 24K | 1305.445 | 1467.393 | 24.372 | 27.692 |
| 26K | 1341.606 | 1463.412 | 25.516 | 27.659 |
| 28K | 1318.481 | 1460.997 | 26.494 | 27.615 |
| 30K | 1270.710 | 1409.702 | 26.990 | 27.626 |
| 32K | 1226.091 | 1449.112 | 24.221 | 27.605 |
| 34K | 1298.377 | 1452.959 | 25.480 | 27.397 |
| 36K | 1291.639 | 1449.835 | 26.884 | 27.526 |
| 38K | 1233.487 | 1444.652 | 26.940 | 27.551 |
| 40K | 1267.236 | 1431.824 | 26.311 | 27.314 |
| 42K | 1254.116 | 1433.278 | 26.326 | 27.512 |
| 44K | 1244.539 | 1437.709 | 25.500 | 27.486 |
| 46K | 1180.734 | 1435.540 | 26.877 | 27.280 |
| 48K | 1173.495 | 1410.821 | 26.695 | 27.452 |
| 50K | 1284.789 | 1416.261 | 26.812 | 27.452 |
| 52K | 1168.210 | 1350.045 | 24.285 | 27.414 |
| 54K | 1249.215 | 1422.087 | 23.783 | 27.396 |
| 56K | 1279.895 | 1416.615 | 24.550 | 27.126 |
| 58K | 1218.229 | 1406.196 | 26.688 | 27.369 |
| 60K | 1212.531 | 1414.903 | 26.777 | 27.350 |
| 62K | 1228.725 | 1409.804 | 25.237 | 27.115 |
| 64K | 1277.642 | 1405.706 | 26.562 | 27.289 |
| 66K | 1249.305 | 1406.111 | 26.582 | 27.267 |
| 68K | 1181.636 | 1396.704 | 26.708 | 27.274 |
| 70K | 1227.878 | 1331.455 | 24.624 | 27.242 |
| 72K | 1199.701 | 1394.699 | 26.622 | 27.235 |
| 74K | 1238.221 | 1392.291 | 26.638 | 27.223 |
| 76K | 1243.467 | 1330.521 | 26.654 | 27.197 |
| 78K | 1226.716 | 1387.196 | 26.541 | 27.178 |
| 80K | 1171.139 | 1384.245 | 26.512 | 27.159 |
| 82K | 1116.657 | 1327.440 | 26.572 | 27.142 |
| 84K | 1172.119 | 1383.105 | 26.538 | 27.112 |
| 86K | 1182.507 | 1380.619 | 26.416 | 27.070 |
| 88K | 1184.971 | 1373.915 | 26.395 | 27.029 |
| 90K | 1258.327 | 1366.480 | 26.430 | 27.006 |
| 92K | 1169.076 | 1358.071 | 26.373 | 26.986 |
| 94K | 1248.771 | 1350.952 | 26.367 | 26.977 |
| 96K | 1226.205 | 1357.658 | 25.834 | 26.945 |
| 98K | 1136.996 | 1365.128 | 26.359 | 26.943 |
| 100K | 1211.039 | 1361.362 | 25.181 | 26.900 |
| 102K | 1172.407 | 1356.797 | 26.339 | 26.909 |
| 104K | 1066.273 | 1299.851 | 26.371 | 26.894 |
| 106K | 1136.300 | 1362.257 | 26.331 | 26.874 |
| 108K | 1138.561 | 1347.978 | 26.233 | 26.841 |
| 110K | 1127.044 | 1297.538 | 26.359 | 26.834 |
| 112K | 1091.138 | 1342.187 | 26.322 | 26.808 |
| 114K | 1228.940 | 1334.418 | 26.296 | 26.773 |
| 116K | 1242.292 | 1299.160 | 26.285 | 26.770 |
| 118K | 1145.823 | 1295.498 | 26.275 | 26.754 |
| 120K | 1240.108 | 1292.798 | 26.252 | 26.728 |
| 122K | 1251.085 | 1296.284 | 26.245 | 26.712 |
| 124K | 1146.674 | 1294.077 | 26.219 | 26.699 |
| 126K | 1237.675 | 1290.719 | 26.204 | 26.678 |
| 128K | 1242.258 | 1293.659 | 26.174 | 26.647 |
| 130K | 1102.574 | 1294.340 | 26.156 | 26.634 |
| 132K | 1232.285 | 1256.745 | 26.132 | 26.617 |
| 134K | 1229.944 | 1327.016 | 26.128 | 26.597 |
| 136K | 1161.651 | 1333.413 | 26.095 | 26.571 |
| 138K | 1186.229 | 1310.634 | 26.081 | 26.551 |
| 140K | 1185.538 | 1310.542 | 26.050 | 26.521 |
| 142K | 1064.442 | 1246.268 | 26.046 | 26.510 |
| 144K | 1221.368 | 1305.733 | 26.021 | 26.487 |
| 146K | 1231.498 | 1301.323 | 25.998 | 26.465 |
| 148K | 1129.371 | 1269.349 | 25.969 | 26.434 |
| 150K | 1222.326 | 1268.451 | 25.955 | 26.417 |
| 152K | 1227.831 | 1234.978 | 25.920 | 26.386 |
| 154K | 1156.903 | 1303.211 | 25.903 | 26.377 |
| 156K | 1226.251 | 1301.999 | 25.877 | 26.357 |
| 158K | 1222.309 | 1268.159 | 25.868 | 26.327 |
| 160K | 1175.492 | 1268.209 | 25.841 | 26.310 |
| 162K | 1219.360 | 1230.330 | 25.831 | 26.299 |
| 164K | 1174.167 | 1298.856 | 25.804 | 26.267 |
| 166K | 1220.477 | 1298.092 | 25.788 | 26.250 |
| 168K | 1219.117 | 1243.669 | 25.745 | 26.216 |
| 170K | 1208.735 | 1290.601 | 25.755 | 26.216 |
| 172K | 1218.596 | 1258.659 | 25.740 | 26.197 |
| 174K | 1086.735 | 1233.263 | 25.720 | 26.177 |
| 176K | 1214.411 | 1297.116 | 25.708 | 26.162 |
| 178K | 1215.074 | 1296.691 | 25.688 | 26.145 |
| 180K | 1183.019 | 1295.618 | 25.663 | 26.132 |
| 182K | 1208.864 | 1290.579 | 25.650 | 26.113 |
| 184K | 1143.291 | 1293.622 | 25.631 | 26.099 |
| 186K | 1209.869 | 1259.868 | 25.627 | 26.070 |
| 188K | 1215.733 | 1274.558 | 25.603 | 26.065 |
| 190K | 1179.759 | 1228.183 | 25.594 | 26.054 |
| 192K | 1211.840 | 1287.732 | 25.574 | 26.028 |
| 194K | 1131.139 | 1282.317 | 25.566 | 26.013 |
| 196K | 1205.914 | 1202.154 | 25.533 | 25.998 |
| 198K | 1202.165 | 1264.805 | 25.523 | 25.978 |
| 200K | 1173.273 | 1270.392 | 25.499 | 25.941 |
| 202K | 1200.479 | 1223.143 | 25.497 | 25.935 |
| 204K | 1138.124 | 1283.728 | 25.454 | 25.913 |
| 206K | 1201.189 | 1283.266 | 25.456 | 25.893 |
| 208K | 1200.487 | 1282.257 | 25.424 | 25.877 |
| 210K | 1196.609 | 1278.042 | 25.417 | 25.864 |
| 212K | 1196.602 | 1227.035 | 24.584 | 25.836 |
| 214K | 1194.208 | 1271.109 | 25.391 | 25.829 |
| 216K | 1197.490 | 1275.932 | 25.370 | 25.806 |
| 218K | 1196.292 | 1220.480 | 25.151 | 25.794 |
| 220K | 1126.795 | 1277.459 | 25.341 | 25.786 |
| 222K | 1139.018 | 1274.485 | 25.335 | 25.767 |
| 224K | 1126.306 | 1227.200 | 25.316 | 25.745 |
| 226K | 1190.650 | 1265.766 | 25.311 | 25.736 |
| 228K | 1187.732 | 1265.278 | 25.278 | 25.705 |
| 230K | 1179.178 | 1208.101 | 25.255 | 25.682 |
| 232K | 1187.858 | 1256.606 | 25.233 | 25.672 |
| 234K | 1099.602 | 1260.860 | 25.218 | 25.649 |
| 236K | 1178.840 | 1208.360 | 25.202 | 25.631 |
| 238K | 1184.436 | 1254.824 | 25.092 | 25.599 |
| 240K | 1172.102 | 1251.419 | 25.155 | 25.568 |
| 242K | 1180.160 | 1132.189 | 25.150 | 25.567 |
| 244K | 1134.375 | 1173.816 | 25.124 | 25.550 |
| 246K | 1171.173 | 1166.765 | 25.044 | 25.384 |
| 248K | 1170.764 | 1169.054 | 24.897 | 25.517 |
| 250K | 1106.510 | 1165.286 | 25.061 | 25.495 |
| 252K | 1109.009 | 1120.813 | 25.061 | 25.484 |
| 254K | 1107.697 | 1161.795 | 25.069 | 25.489 |
| 256K | 1172.040 | 1164.443 | 25.039 | 25.463 |

[All phase durations and rates](normal-row-storage-model256k.csv).

Normal source commit: `a7b1931d1511d9852f0d6674031796c9af9010ee`.
Normal bench: `build/q2-shared-row-storage-r310/synapse-lie-bench`, SHA256 `970a6faf8ccffa6a85040bce4195c9ef24d61bbd74e2761c6140cd6ecff3cc43`.
Normal server: `build/q2-shared-row-storage-r310/synapse-lie-server`, SHA256 `89d11a2878df87aea24a8deda9132af5b361ead6cf76b6ee8aa6cf673a2201fe`.

R312 strong SHA256 `a1a10775f253f85db9e7dd8f242d376bb0cea26ffb85c613c3ad7bd897d3ecdc`; release SHA256 `90cc61995f9e13a3cbc538ee60c667d0ce881cc958ac3e5d6b7b92415e72df94`.
R313 strong SHA256 `f14596f119ce4f5507f217b243152a1c97b6406b4a4323f364bfedab09909879`; release SHA256 `f71f50df934aede41eaf4177bc69c647d96e395374f37c0c03682a3a5bd77fd0`.
