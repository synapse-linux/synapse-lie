<!-- SPDX-License-Identifier: MIT -->
# Shared attention caller: R480 native versus fixed — R481

Same shared-core R480 executable bytes; only exact-2048 attention selector OFF/ON.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
full-prefix traces are separate from throughput. Every sample is retained.

| Context | Native PP | Fixed PP | PP delta | Native AR | Fixed AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1689.783 | 1694.570 | +0.2833% | 27.780 | 27.772 | -0.0290% | 2/2 |
| 4096 | 1587.170 | 1587.759 | +0.0371% | 27.751 | 27.748 | -0.0128% | 1/2 |
| 6144 | 1561.852 | 1562.478 | +0.0400% | 27.792 | 27.785 | -0.0254% | 2/2 |
| 8192 | 1557.802 | 1560.810 | +0.1931% | 27.752 | 27.744 | -0.0289% | 2/2 |

Equal-token PP: 1597.418590 to 1599.589761 tok/s (+0.135917%).
Paired changes: +0.180856% / +0.091012%.

Equal-token AR: 27.768815 to 27.762142 tok/s (-0.024029%).
Paired changes: +0.081790% / -0.129738%.

## Separate 8K cumulative-prefill diagnostic

| Attention delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -5.866396 | +6.842585 | +0.000000 | +1.346697 | +2.322886 | 0 |

The signed ledger closes span=attention+other-overlap+gap. No profiler time is
subtracted from measured model timings. These are not sustained AR profiles.
Actual complete attention images, all12calls per chunk and unchanged other
launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 87.625/78.000C. Strong `9650b7c6b70bd1a720fc201b1f6a9f832d15b872dbdf9ed625637c405aa936e5`; release `877689c00630a5ca81a860ee84355e07c900aba0b497e328576102c9019a608e`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R463/R466; this short check does not claim a new normal256Kcurve.
