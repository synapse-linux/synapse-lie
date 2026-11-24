<!-- SPDX-License-Identifier: MIT -->
# Four-query indexer delivery decision — R421

Select `build/q2-indexer-query-reuse4-model-r420` as the normal shared
bench/server reference. Keep R406 as the retained two-query reference.
R420 already uses the shared automatic entry; this decision adds no
numerical source change, rebuild, user switch, deployment or new GPU run.

The existing ordinary gfx1151 indexer guard and 8K..256K envelope stay
unchanged. Query reuse widens from two to four; F32 expressions, exactly
widened F16 keys and native rank/mark/masks remain as qualified in R419.
Native early/unsupported fallback, native HC, accepted early/native-late
IQ2, decode and MTP routes are preserved. No additional quantization.

Selected-envelope equal-token PP: 1370.781 to 1378.608 (+0.5710%).
Its paired gains are +0.3967%/+0.7455%.
All 125 selected cells have positive mean PP; 121 favor the candidate in both pairs.
The remaining paired signs/spreads are retained, not dropped or fitted
into a new context cutoff. The small positive gain is retained under
the owner instruction; no minimum percentage is imposed.

| Context | Control PP | Selected PP | PP delta | Selected AR |
|---:|---:|---:|---:|---:|
| 2048 | 1689.652 | 1693.491 | +0.2272% | 27.749 |
| 8192 | 1552.581 | 1557.923 | +0.3441% | 27.779 |
| 16384 | 1508.126 | 1515.701 | +0.5023% | 27.723 |
| 32768 | 1475.879 | 1481.283 | +0.3661% | 27.558 |
| 65536 | 1435.350 | 1444.599 | +0.6444% | 27.253 |
| 131072 | 1369.656 | 1374.380 | +0.3449% | 26.625 |
| 262144 | 1266.915 | 1276.943 | +0.7915% | 25.433 |

PP2048/chunk2048/TG128, C1 AR/noMTP, physical corpus walk through 256K,
capacity262273/YaRN2, RAM0/liveOFF/SSD0. Existing temporary capture/
restore stays outside suffix PP/TG and remains in total/counters.
The 2K..6K path is unchanged; its rate movement is a guard. Decode is
also unchanged, so its positive movement is not an isolated decode gain.

All 774 frontiers and 768 full unprofiled output vectors pass retained-route
parity. All 216 artifact hashes, exact frozen CPU replay and two external
scans pass. R420 separately proves the common C17 caller, same complete
GPU image across bench/server/captured products, 10 focused CPU tests including sanitizers,
and unchanged unrelated archives/device images. Server source/image
composition is qualified; new HTTP/concurrency behavior is not tested.

## Contrary diagnostic timing retained

The complete score+mark operator improves in all three independent
profiles. At 256K its cumulative change is -577.345 ms; other named kernels
change +3741.592 ms, gap -21.413 ms, overlap +0.000 ms,
and the full span +3142.833 ms. The signed ledger closes exactly. This contrary
profile is retained, no cause is assigned and no time is subtracted
from the unprofiled throughput observations. It is not cited as a
whole-profile speedup.

## Remaining scope

Original-F32 fidelity and task quality remain separate open gates; this
result establishes retained-route parity without further precision loss.
The broader 2300 PP/37 AR targets and serving/concurrency remain open; MTP
optimization stays paused. Next, qualify the prepared integer counters
in a separately frozen window and measure actual attention-mask overlap
before choosing a smaller query-group kernel. No future grant.

[Full 128-cell result and all samples](INDEXER-QUERY-REUSE4-MODEL256K.md).
[Delivery receipt](../../../../../development/validation/qwen-indexer-query-reuse4-delivery-2026-10-26.json).
