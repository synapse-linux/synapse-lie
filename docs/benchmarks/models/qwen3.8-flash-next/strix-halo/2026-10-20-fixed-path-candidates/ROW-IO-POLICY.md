<!-- SPDX-License-Identifier: MIT -->
# C17 row I/O policy comparison — 2026-10-21

The current original-Qwen Q2 model comparison keeps every numerical kernel and all tensor bytes unchanged. The only runtime delta is the existing C17 encoded-row reader option: DIRECT_AUTO versus BUFFERED. A startup-only link wrapper selects it and records actual mode/readers/row width. No per-phase probes or profiler run during the timing comparison.

The historical reference protocol is preserved: shared-core `synapse-lie-bench --suite corpus-walk-core`, physical2K/4K/6K/8K, PP2048/chunk2048/TG128, C1 ordinary AR, capacity262273/YaRN2, RAM0/liveOFF/SSD0, the unchanged exact temporary core-checkpoint route, no warmups or excluded samples. Eight fresh processes use ABBA then BAAB, four samples per policy at each frontier.

| Physical context | Direct PP t/s | Buffered PP t/s | PP change | Direct AR t/s | Buffered AR t/s | Improving PP pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1633.712 | 1660.188 | +1.621% | 28.036 | 28.037 | 4/4 |
| 4096 | 1539.296 | 1562.617 | +1.515% | 28.052 | 28.052 | 4/4 |
| 6144 | 1488.177 | 1537.323 | +3.302% | 28.075 | 28.070 | 4/4 |
| 8192 | 1495.758 | 1495.979 | +0.015% | 28.060 | 28.061 | 3/4 |

Rates are total tokens divided by summed corresponding phase time within one context, not a mean across context depths.

All buffered samples at2K/4K/6K exceed every corresponding direct sample. Preserve these positive findings even though the routine gains are small. The6K aggregate includes one direct1412.379PP tail; its adjacent candidate gain8.710% must not be presented as the routine benefit. The other6K paired gains are1.178%,1.714%,1.598%.

At8K the buffered samples are1432.771,1521.215,1519.470,1514.249PP, versus direct1501.123,1495.567,1493.132,1493.236. Three pairs improve1.407–1.764%; the first is-4.553%. The positive aggregate+0.015% is not rejected for its small magnitude, but this cell is not a stable gain qualification. The tail is retained. No elimination of all readiness delays is claimed.

AR mean differences range from-0.019% to+0.006%, with overlapping samples. No new decode gain or causal decode regression is established. No MTP, concurrency, long-context or Terminal Bench qualification is implied. RAM0 describes KV snapshot retention; it does not disable the operating-system file page cache. No file-cache flush, preload or host tuning occurs, and no cold-storage claim is made.

## Raw PP samples

| Context | Direct samples t/s | Buffered samples t/s |
|---:|---|---|
| 2048 | 1637.787, 1633.393, 1634.329, 1629.359 | 1661.852, 1661.168, 1659.258, 1658.479 |
| 4096 | 1544.358, 1540.794, 1536.337, 1535.729 | 1565.999, 1561.587, 1562.122, 1560.771 |
| 6144 | 1523.893, 1511.822, 1412.379, 1510.212 | 1541.837, 1537.741, 1535.391, 1534.346 |
| 8192 | 1501.123, 1495.567, 1493.132, 1493.236 | 1432.771, 1521.215, 1519.470, 1514.249 |

## Reviewer defect and corrected offline assessment

All eight model commands exit0, but the frozen reviewer exits1: it incorrectly expected an encoded row of5120bytes. That is not the encoded PLE row. The selected model guard fixes each PLE head at160 elements; the adapter accepts BF16 or IQ4_NL and the actual320-byte row is BF16.16 heads times160F32 values form the2560-value-per-token staging output. The original assumption conflated these two geometries.

The remote runner exit1, failed review and strong/release receipts remain untouched. Only a separate CPU replay changes that single expected constant to320; all timing, input/output, feature, I/O-selection and process-order checks are identical. The corrected checker rejects13 deliberately invalid comparisons, including the incorrect5120-byte assertion. It validates every original saved job and witness without a new GPU request. This is corrected offline qualification, never a claim that the frozen remote review passed.

Ten focused row/decode/ngram/lifetime CTests pass normally and under ASan/UBSan, with leak detection. The selector fixture also passes normally and with sanitizers. The first local CTest selector matched zero tests; its failing assertion and logs are retained, and the corrected named-five-test selection passes in both modes.

Plan `0cb80419fed42e19d7c81c684c5ee9c7f240efe5806fa484537f0422181295b6`. Strong `c95b7dfa9f3d9a5056f5e4b53351b20228a4679befc69a3283dd0acd55e93c3b`; release `03714d31a27d41c402fda3e8efe33b46b89594220922087080c7f8e0cf35f929`. All77 collected hashes verify. Two external owned PID/start/group scans and KFD are empty, original model metadata and registry release match. Owner original-FD/GLM-off waivers apply, without a held/released-five-FD claim. No remote build/install/tuning/model hash/mutation/foreign cleanup or future grant.

## Decision

Retain the buffered-I/O implementation and its qualified positive2K/4K/6K PP findings. Do not change the global production default yet: confirm the8K cell and automatic RAM-cache route first. The current numerical kernels, algorithms, reactive lifetime contract and existing performance improvements remain intact. This result tests a host I/O policy, not a faster GPU kernel.

Raw local evidence: `evidence/q2-ar-prefill-recovery-20261019/r134-row-io-policy/`, including original/ corrected reviewers, all32 raw jobs, full sample arrays, CPU checks, complete frozen build/plan/input/closure inventories.
