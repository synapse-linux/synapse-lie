<!-- SPDX-License-Identifier: MIT -->
# Normal IQ2 delivery and native fallback through 16K — R394

The normal shared bench/server build executes without the private feature override.
Ten fresh original-Qwen-Q2 processes finish: four diagnostic traces, two declared
16K process warmups and four 16K ABBA walks. Canonical C1 AR/noMTP, PP2048/
chunk2048/TG128, capacity262273/YaRN2/RAM0/liveOFF/SSD0. The original shared
core corpus walk and its snapshot-auto timing semantics are unchanged.

| Context | Control PP | Normal PP | PP delta | Control AR | Normal AR | AR delta | PP favorable pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1677.477 | 1685.263 | +0.4641% | 27.715 | 27.777 | +0.2205% | 2/2 |
| 4096 | 1573.906 | 1581.982 | +0.5131% | 27.695 | 27.770 | +0.2716% | 2/2 |
| 6144 | 1549.854 | 1557.629 | +0.5016% | 27.716 | 27.794 | +0.2800% | 2/2 |
| 8192 | 1535.085 | 1538.908 | +0.2490% | 27.730 | 27.765 | +0.1261% | 1/2 |
| 10240 | 1526.657 | 1525.627 | -0.0674% | 27.726 | 27.771 | +0.1639% | 1/2 |
| 12288 | 1516.677 | 1518.266 | +0.1047% | 27.692 | 27.748 | +0.2026% | 1/2 |
| 14336 | 1509.711 | 1506.845 | -0.1899% | 27.671 | 27.738 | +0.2419% | 0/2 |
| 16384 | 1501.175 | 1502.657 | +0.0987% | 27.674 | 27.716 | +0.1519% | 2/2 |

Rates are equal-token aggregates from unprofiled measurements. All 48 warm/
measured samples remain in the sample CSV; depth points are not repetitions.
The CSV includes each cell range and both raw repetitions. No minimum gain
cutoff is applied. At8K, one of two pairs improves; both are retained.
Native late-prefill guards vary from -0.190% to +0.105%; no causal late-path
effect is established. Decode keeps its previous path; small
changes there are guard drift, not an isolated AR improvement.

The two 2K traces verify 48 native versus 48 new BN128 calls. In the full16K
normal trace, the first four2048 chunks use 192 new calls; the next four use
192 native calls. Every chunk contains exactly48 target calls; normalized
complete kernel counts and per-layer geometry match the own native control.
No feature kernel executes in decode. The actual selected whole resident
images are verified separately when both paths execute. Native BN64 remains.
Both signed per-kernel ledgers close their complete kernel/span differences;
profile timings remain separate from unprofiled throughput.

All 52 physical frontiers pass. All48 unprofiled full128-output vectors match the same-window
validated native control; the first four contexts also match the retained
native witness. The 16K profiled first token agrees with the unprofiled native
walk. No new weight quantization, activation narrowing or numerical body change.
This does not close the pre-existing F32-to-F16 precision or task-quality gate.

Plan `d0443b0a1ab37f4bf94bda45b7d70e09e25e5570db9d482b198ae0fa6690d9a0`.
Strong `9a97a65e054fe921f96e1d9757d6772ccd0e48c3f67f2ef667c5d8134e40ab3d`; release `2d8aed96fd78204e5e97248af6f07c5e9b625ed2bb6ae84d90cbc54e74ca2337`.
All 182 artifacts verify, with exact frozen CPU replay and independent external closure.
Leases=[]/owner-waived-five-fds; no lock ownership/holding/release/reacquisition claim.
No remote build/install/tuning/model mutation/hash, foreign cleanup, service or future grant.
The normal instance is admitted for its measured ordinary2K..8K envelope;
native execution after8K is verified through16K. Wider feature eligibility,
2300 PP/37 AR, original precision, serving/concurrency and task quality stay open.
MTP optimization remains paused.

[Exact source/binary/checker/closure identities](../../../../../development/validation/qwen-iq2-feature-wide-normal16k-2026-10-26.json).
