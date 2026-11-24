<!-- SPDX-License-Identifier: MIT -->
# Direct original ngram storage without duplication

The normal R310 product reads the original Qwen Q2 GGUF directly after one
owner-authorized in-place filesystem preparation. No extra ngram payload,
new weight format, numerical kernel or model-runtime source change is used.
The complete original-model corpus walk reaches256K: aggregate PP 1261.206
and ordinary AR 26.308 tokens/s. All128 physical prefixes/native
output vectors and loaded numerical images match the pinned R306 reference.
This is one integration/performance qualification, not a new matched ABBA claim.

The follow-up [six-process 2K–8K check](DIRECT-ORIGINAL-AA8K.md) repeats
the early measurements after two declared process warmups, using the same
binary and original source without duplication. R315 slow points below remain
unaltered; the follow-up is A/A and does not replace the full256K curve.

The unchanged protocol is C1 AR, PP2048/TG128, every2K frontier through262144
physical tokens, capacity262273, YaRN2, no MTP, RAM/live/SSD prefix caches off,
with carried-prefix snapshots. Snapshot capture/restore remains separate from
new-suffix PP and TG. Slow points are retained. K denotes1024 tokens.

R314 first qualifies range-only decompression on a private32MiB file: both
outside regions remain compressed and the complete logical hash is identical.
Only original GGUF range `[44806635520,147207127040)` is then prepared with
`btrfs filesystem defragment --nocomp`, in64MiB steps. This changes extent
compression/layout together; it does not isolate codec execution as the entire
earlier latency. No mount option, clock, driver or global cache policy changes.
The one-time layout operation takes 71.419s. Complete
147207127040-byte original-GGUF SHA256 before and after is
`b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9`. Inode, size, mtime and ctime also remain identical.
The ngram range changes from780865extents (780864encoded) to5424unencoded
extents, with complete byte coverage. Runtime model access remains read-only.

The shared C17 cold record verifies `status=2 selected=0 reused=0 bytes=0`,
`copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0`.
`status=2` is the expected unavailable/unneeded extra-backing route; the
original reader succeeds. Persistent row-cache inventory is unchanged by
the entire model walk. Both normal bench and server use this same owner.
No new HTTP/task-quality/MTP or concurrency qualification is inferred.

After successful model review, exact local CPU replay and external retirement,
the two redundant LIE-generated102400491520-byte payloads are removed: the
automatic backing and the earlier R303 diagnostic copy. Total removed logical
payload is190.736GiB. Small original receipts/logs/hash manifests and protected
historical1570/current binaries remain. Btrfs delayed reclamation is reported
separately from logical deleted bytes. The encoded-row cache root is empty.
The generic cold backing facility still applies to other/unprepared compressed
sources; this qualified original uses none.

R31415hashes and external checks pass. R31533CPU rejection controls and7real
archive refusals pass; all37collected hashes, frozen review, exact local CPU replay
and external owned PID/group/KFD/model/registry closure pass. Standing original-
five-FD waivers are recorded; no waived lock acquisition/release is claimed.

| Context | Direct original PP | Direct original AR |
| --- | ---: | ---: |
| 2K | 1444.170 | 27.125 |
| 4K | 1345.595 | 27.499 |
| 6K | 1403.452 | 27.506 |
| 8K | 1373.395 | 27.454 |
| 10K | 1264.232 | 27.486 |
| 12K | 1367.419 | 27.105 |
| 14K | 1308.035 | 27.416 |
| 16K | 1377.645 | 27.436 |
| 18K | 1374.811 | 27.085 |
| 20K | 1328.326 | 27.397 |
| 22K | 1360.833 | 27.384 |
| 24K | 1357.514 | 27.357 |
| 26K | 1360.122 | 27.350 |
| 28K | 1360.903 | 27.073 |
| 30K | 1332.130 | 27.314 |
| 32K | 1344.862 | 27.284 |
| 34K | 1351.753 | 27.267 |
| 36K | 1333.807 | 27.244 |
| 38K | 1330.007 | 27.234 |
| 40K | 1344.421 | 27.215 |
| 42K | 1341.725 | 27.193 |
| 44K | 1341.788 | 26.826 |
| 46K | 1317.846 | 27.168 |
| 48K | 1333.548 | 27.130 |
| 50K | 1334.913 | 27.135 |
| 52K | 1255.653 | 27.097 |
| 54K | 1332.720 | 27.078 |
| 56K | 1339.954 | 27.057 |
| 58K | 1318.452 | 27.056 |
| 60K | 1336.370 | 27.030 |
| 62K | 1319.476 | 26.999 |
| 64K | 1326.529 | 26.983 |
| 66K | 1319.118 | 26.967 |
| 68K | 1291.767 | 26.953 |
| 70K | 1306.250 | 26.933 |
| 72K | 1299.230 | 26.914 |
| 74K | 1207.646 | 26.896 |
| 76K | 1303.782 | 26.883 |
| 78K | 1300.816 | 26.868 |
| 80K | 1300.876 | 26.835 |
| 82K | 1305.762 | 26.829 |
| 84K | 1306.402 | 26.794 |
| 86K | 1278.572 | 26.749 |
| 88K | 1295.713 | 26.713 |
| 90K | 1247.313 | 26.696 |
| 92K | 1291.151 | 26.675 |
| 94K | 1288.201 | 26.669 |
| 96K | 1285.743 | 26.631 |
| 98K | 1299.344 | 26.643 |
| 100K | 1292.244 | 26.408 |
| 102K | 1282.080 | 26.591 |
| 104K | 1285.896 | 26.585 |
| 106K | 1229.533 | 26.570 |
| 108K | 1288.423 | 26.549 |
| 110K | 1287.344 | 26.533 |
| 112K | 1226.107 | 26.510 |
| 114K | 1286.986 | 26.468 |
| 116K | 1288.316 | 26.461 |
| 118K | 1281.236 | 26.455 |
| 120K | 1279.684 | 26.425 |
| 122K | 1281.477 | 26.079 |
| 124K | 1252.728 | 26.396 |
| 126K | 1265.473 | 26.379 |
| 128K | 1268.656 | 26.346 |
| 130K | 1269.233 | 26.334 |
| 132K | 1266.977 | 26.307 |
| 134K | 1213.580 | 26.301 |
| 136K | 1261.534 | 26.263 |
| 138K | 1261.661 | 26.252 |
| 140K | 1267.011 | 26.230 |
| 142K | 1258.514 | 26.219 |
| 144K | 1206.901 | 26.193 |
| 146K | 1258.592 | 26.180 |
| 148K | 1265.751 | 26.136 |
| 150K | 1206.476 | 26.125 |
| 152K | 1258.023 | 26.087 |
| 154K | 1257.666 | 26.084 |
| 156K | 1206.544 | 26.047 |
| 158K | 1243.049 | 26.036 |
| 160K | 1250.446 | 26.005 |
| 162K | 1197.946 | 26.002 |
| 164K | 1251.499 | 25.972 |
| 166K | 1246.607 | 25.969 |
| 168K | 1237.283 | 25.922 |
| 170K | 1248.574 | 25.916 |
| 172K | 1243.389 | 25.913 |
| 174K | 1239.613 | 25.891 |
| 176K | 1240.023 | 25.875 |
| 178K | 1242.104 | 25.864 |
| 180K | 1235.144 | 25.822 |
| 182K | 1239.189 | 25.834 |
| 184K | 1225.961 | 25.812 |
| 186K | 1236.344 | 25.799 |
| 188K | 1237.976 | 25.771 |
| 190K | 1229.243 | 25.763 |
| 192K | 1234.915 | 25.575 |
| 194K | 1231.247 | 25.720 |
| 196K | 1230.029 | 25.682 |
| 198K | 1164.279 | 25.681 |
| 200K | 1223.237 | 25.651 |
| 202K | 1213.609 | 25.665 |
| 204K | 1166.450 | 25.627 |
| 206K | 1215.595 | 25.622 |
| 208K | 1213.560 | 25.590 |
| 210K | 1209.756 | 25.581 |
| 212K | 1207.993 | 25.561 |
| 214K | 1203.200 | 25.378 |
| 216K | 1200.571 | 25.533 |
| 218K | 1196.918 | 25.529 |
| 220K | 1156.602 | 25.497 |
| 222K | 1198.844 | 25.499 |
| 224K | 1203.077 | 25.474 |
| 226K | 1202.094 | 25.465 |
| 228K | 1204.588 | 25.433 |
| 230K | 1151.031 | 25.418 |
| 232K | 1192.569 | 25.391 |
| 234K | 1198.288 | 25.383 |
| 236K | 1198.135 | 25.342 |
| 238K | 1196.414 | 25.325 |
| 240K | 1145.446 | 25.306 |
| 242K | 1186.459 | 25.286 |
| 244K | 1187.318 | 25.118 |
| 246K | 1150.594 | 25.265 |
| 248K | 1168.480 | 25.235 |
| 250K | 1138.733 | 25.230 |
| 252K | 1182.469 | 25.209 |
| 254K | 1171.417 | 25.057 |
| 256K | 1181.882 | 25.184 |

[All phase times](direct-original-row-storage-model256k.csv).

R314 strong `040aa907cda805a0d0da4f35e847354320ecd4a1d3ea458163cc296865965dcc`, release `e258db79f1edf67a4ef8ee31f112ee94b5f2766479e9c0aa6b516e64a18556ab`.
R315 plan `9bca1bc62c45bc70399f59a9fc51cb9a5d1d10d1c92b274371407e9d70bc2673`, strong `2736b4510840c2b5101c7031cb4c0aa4066d995104f3c4eda65892347757089d`, release `4b4df2fa8e60a9321f9eff92befab771a7f124d73361b524562180c03aed6697`.

[Filesystem operation contract](https://btrfs.readthedocs.io/en/latest/btrfs-filesystem.html).
[Earlier normal creation/reuse with extra backing](NORMAL-ROW-STORAGE-MODEL256K.md).
[Matched intervention and retained fast-history counterexamples](EXACT-ROW-BACKING-MODEL256K.md).
