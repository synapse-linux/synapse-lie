<!-- SPDX-License-Identifier: MIT -->
# Row I/O policy confirmation — R135

Same binary as R134;32original-model jobs, frozen reviewer0,77verified hashes and external retirement passed. All16paired PP comparisons improve. Cache contracts remain separate; no cold-storage claim.

| Cache contract | Physical context | Direct PP t/s | Buffered PP t/s | PP change | Direct AR t/s | Buffered AR t/s | Positive PP pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| historical | 2048 | 1636.807 | 1659.742 | +1.401% | 28.078 | 28.084 | 2/2 |
| historical | 4096 | 1543.261 | 1564.379 | +1.368% | 28.079 | 28.091 | 2/2 |
| historical | 6144 | 1516.132 | 1538.745 | +1.492% | 28.085 | 28.087 | 2/2 |
| historical | 8192 | 1499.114 | 1518.074 | +1.265% | 28.075 | 28.088 | 2/2 |
| auto | 2048 | 1631.348 | 1661.152 | +1.827% | 28.011 | 28.061 | 2/2 |
| auto | 4096 | 1538.435 | 1564.459 | +1.692% | 28.065 | 28.066 | 2/2 |
| auto | 6144 | 1513.141 | 1534.091 | +1.385% | 28.076 | 28.066 | 2/2 |
| auto | 8192 | 1495.991 | 1519.042 | +1.541% | 28.079 | 28.059 | 2/2 |

The8K cell now improves in both pairs for each cache contract. The earlier R134 buffered1432.771PP tail remains in its original report and is not deleted or pooled away. This follow-up supports the measured2..8K ordinary-AR envelope, not elimination of all readiness tails. Automatic RAM uses the default with no budget argument and verifies exact prefix restore; it is not the encoded PLE row cache.

Decode guard changes range-0.071% to+0.177%, without a changed numerical kernel. Preserve their samples; claim no isolated decode kernel speedup. All input and128output IDs per point match. MTP, concurrency,256K performance, other formats/devices and task quality are not established by this screen.

Source-level I/O span analysis: buffered requests320encoded bytes per missed BF16/160 row. With a page-aligned table start, direct requests average4352bytes over64consecutive row positions. This is logical pread-span arithmetic, not physical disk traffic or a bandwidth measurement; actual filesystem/page-cache effects and scheduler stalls are not separately resolved.

Plan `035e87ac48505cc9c382968cf97fa426f86e01d8d3b28c37c158c8f8602cd994`.
Strong `187d20520b44a8385f6512bfc59bf912769c36f9eab96a0a1e7b7ac5db3cff7c`; release `7996d2456867904797fdd49559f169fb60dd5c944906175c846ef31103bc9373`.

The follow-up R136 integrates a shared C17 model policy rather than changing generic row-reader defaults. Bench/server share the same table owner. Its original-model and MTP functional qualification is recorded separately; R135 does not by itself qualify that new binary.
