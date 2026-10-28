<!-- SPDX-License-Identifier: MIT -->
# Shared HC MoE model comparison: R482 versus private R502 — R503

Distinct normal control and private HC build; exact2048-row producer replacement, no runtime override.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
full-prefix traces are separate from throughput. Every sample is retained.

| Context | Control PP | Candidate PP | PP delta | Control AR | Candidate AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1693.491 | 1693.210 | -0.0166% | 27.733 | 27.721 | -0.0451% | 1/2 |
| 4096 | 1580.383 | 1530.300 | -3.1690% | 27.515 | 26.395 | -4.0718% | 1/2 |
| 6144 | 1558.020 | 1484.769 | -4.7016% | 27.776 | 27.744 | -0.1134% | 0/2 |
| 8192 | 1561.813 | 1510.945 | -3.2570% | 27.762 | 27.685 | -0.2746% | 1/2 |

Equal-token PP: 1596.566639 to 1550.745987 tok/s (-2.869949%).
Paired changes: -2.158745% / -3.574704%.

Equal-token AR: 27.696014 to 27.373990 tok/s (-1.162708%).
Paired changes: -0.078069% / -2.227362%.

## Separate 8K cumulative-prefill diagnostic

| HC MoE delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -15.200743 | -22.052653 | +0.000000 | -1.532187 | -38.785583 | 0 |

The signed ledger closes span=HC_MoE+other-overlap+gap. No profiler time is
subtracted from measured model timings. These are not sustained AR profiles.
Actual complete HC images, all46calls per chunk and unchanged other
launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 86.875/77.000C. Strong `734417f3c4df197c9b850f916b854b8fbaaad1694d56114d87711d6d9c0117bb`; release `fb042a0415ea3db96bd3c3aa490ef5fdf522629bcecc39105748a1e802b5e015`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R463/R466; this short check does not claim a new normal256Kcurve.

## Decision and timing-boundary audit

Keep selected normal R482. The observed private-build model loss is retained,
not removed as noise or attributed to the kernel without an adequate ledger.
The separate cumulative8K trace prices the target306.322297to291.121554ms
(-4.962336%); that diagnostic and R501 component gain do not override the
negative unprofiled model result. Identical outputs/launch geometry do not
prove identical physical frequency, cache or host scheduling conditions.

All24unprofiled executor/walk boundaries and checkpoint counters are audited
in the linked boundary CSV. No checkpoint replay, live/SSD reuse or MTP occurs.
Snapshots remain outside new-suffix PP/TG. Whole-process sensor samples include
load and checkpoint work; they cannot locate a phase-specific clock cause.
No samples are filtered and no hardware ceiling or causal regression is claimed.

Next isolate using a same-binary HC OFF/ON diagnostic over the shared owner,
matching module residency/host routing before another performance decision.
The long-context comparison/default promotion remains open. The independently
named post-release collector/checker binds this actual R503 root and plan;
the frozen GPU workload/reviewer and inherited historical checker remain intact.
