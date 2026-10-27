<!-- SPDX-License-Identifier: MIT -->
# Normal shared attention delivery: R467 versus R482 — R483

Distinct normal executables; automatic exact2048-row attention selection, no diagnostic override.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
full-prefix traces are separate from throughput. Every sample is retained.

| Context | Native PP | Fixed PP | PP delta | Native AR | Fixed AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1692.512 | 1691.384 | -0.0666% | 27.753 | 27.768 | +0.0554% | 0/2 |
| 4096 | 1588.870 | 1589.734 | +0.0544% | 27.752 | 27.786 | +0.1221% | 1/2 |
| 6144 | 1562.120 | 1561.665 | -0.0291% | 27.763 | 27.791 | +0.0982% | 0/2 |
| 8192 | 1559.224 | 1560.429 | +0.0773% | 27.776 | 27.781 | +0.0196% | 1/2 |

Equal-token PP: 1598.902405 to 1599.066432 tok/s (+0.010259%).
Paired changes: +0.035664% / -0.015134%.

Equal-token AR: 27.760920 to 27.781405 tok/s (+0.073790%).
Paired changes: +0.060321% / +0.087253%.

## Separate 8K cumulative-prefill diagnostic

| Attention delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -3.989921 | +2.624676 | +0.000000 | +0.571955 | -0.793290 | 0 |

The signed ledger closes span=attention+other-overlap+gap. No profiler time is
subtracted from measured model timings. These are not sustained AR profiles.
Actual complete attention images, all12calls per chunk and unchanged other
launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 86.875/77.000C. Strong `37ae4836e2af30e3ecd398ff52006acda428dcd67b7e947f771eb61433ae7564`; release `4628e14d07a3d5e2d24c058e26841e628efc37ee62ed9366bf789fa39b32d81d`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R463/R466; this short check does not claim a new normal256Kcurve.
