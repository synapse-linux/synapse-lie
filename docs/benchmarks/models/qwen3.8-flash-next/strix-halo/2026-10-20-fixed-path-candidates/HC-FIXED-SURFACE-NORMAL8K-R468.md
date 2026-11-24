<!-- SPDX-License-Identifier: MIT -->
# Normal shared HC delivery: R420 versus R467 — R468

Actual distinct normal executables, with no fixed-HC override in either arm.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
full-prefix traces are separate from throughput. Every sample is retained.

| Context | R420 PP | R467 PP | PP delta | R420 AR | R467 AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1690.626 | 1690.954 | +0.0194% | 27.735 | 27.740 | +0.0171% | 1/2 |
| 4096 | 1587.199 | 1588.797 | +0.1007% | 27.763 | 27.752 | -0.0404% | 2/2 |
| 6144 | 1561.546 | 1564.013 | +0.1580% | 27.783 | 27.752 | -0.1133% | 2/2 |
| 8192 | 1560.035 | 1560.796 | +0.0488% | 27.764 | 27.754 | -0.0357% | 1/2 |

Equal-token PP: 1598.120754 to 1599.444029 tok/s (+0.082802%).
Paired changes: -0.029889% / +0.195606%.

Equal-token AR: 27.761276 to 27.749322 tok/s (-0.043061%).
Paired changes: +0.099503% / -0.185165%.

## Separate 8K cumulative-prefill diagnostic

| HC delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -1.130531 | -2.048804 | +0.000000 | -1.506115 | -4.685450 | 0 |

The signed ledger closes span=HC+other-overlap+gap. No profiler time is
subtracted from measured model timings. These are not sustained AR profiles.
Actual selected whole-HC images, all96calls per chunk and unchanged other
launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 87.750/76.000C. Strong `4f89ed953a792ef2e9ee5b4e09e9368a44011a6003bd235472931be6848cedaa`; release `d5afa08c426c7f93c80b35b1ae039da4a995db73ef43e9edc0b60808fd6f8f40`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R463/R466; this short check does not claim a new normal256Kcurve.
