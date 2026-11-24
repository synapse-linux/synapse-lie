<!-- SPDX-License-Identifier: MIT -->
# Same-executable HC MoE corpus-walk isolation — R505

Same exact executable/path/module and C17 selector; private process-static HC override OFF/ON.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
actual-corpus-walk traces cover suffix PP/TG128 separately. Every sample is retained.

| Context | OFF PP | ON PP | PP delta | OFF AR | ON AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1693.096 | 1697.711 | +0.2726% | 27.760 | 27.776 | +0.0568% | 1/2 |
| 4096 | 1590.760 | 1591.819 | +0.0666% | 27.733 | 27.756 | +0.0823% | 1/2 |
| 6144 | 1564.080 | 1567.374 | +0.2106% | 27.776 | 27.797 | +0.0770% | 2/2 |
| 8192 | 1560.250 | 1565.806 | +0.3561% | 27.728 | 27.764 | +0.1290% | 2/2 |

Equal-token PP: 1600.293857 to 1603.914146 tok/s (+0.226226%).
Paired changes: -0.024374% / +0.477552%.

Equal-token AR: 27.749516 to 27.773462 tok/s (+0.086293%).
Paired changes: +0.028641% / +0.143964%.

## Separate actual-corpus-walk diagnostic (sum of frontier-local PP scopes)

| HC MoE delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -16.347906 | +8.788009 | +0.000000 | -284.034808 | -291.594705 | 0 |

The signed ledger closes span=HC_MoE+other-overlap+gap. No profiler time is
subtracted from measured model timings. Separate diagnostics include each TG128 phase;
they are not unprofiled AR throughput measurements.
Actual complete HC images, all46calls per chunk and unchanged other
launch geometry pass. All32frontiers/32full128-ID vectors pass,including24unprofiled vectors.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 88.000/78.000C. Strong `1bb7bb77c68b6cd6184d954dcacb91167f4b32c6785aeaddd8fc372b46e12728`; release `ceba65dd6e033aa253220a3025ca79792ab9ab9c728f55b26291d64b61d7762e`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R463/R466; this short check does not claim a new normal256Kcurve.

## Decision and remaining uncertainty

Retain the small matched benefit for full-context qualification. Allfour PP
cell means improve,6/8cell pairs improve,while the two aggregate PPpairs have
opposing signs(-0.024374%/+0.477552%). No all-cell non-inferiority claim or
causal ARspeedup follows. Normal R482 remains selected pending the remaining
long-context/normal-delivery gates. R503negative data are not withdrawn.

The independent residency gate verifies the same executable path and16whole
loaded HCimages across8processes;each contains both qualified functions. The
frozen generic storage helper conservatively makes no private-residency claim;
the separate read-only gate proves that narrower property from actual complete
bytes. No complete inventory of other runtime modules is claimed.

The actual-walk diagnostics localize large gaps between
HcCombineVec4Kernel<float> and NarrowKernel<__half> on the same queue: OFF
101.995/105.422/82.800ms at4K/6K/8K,far smaller in the paired ONtrace. This
is an observed boundary,not an identified CPU,driver,profiler or kernel cause.
The per-frontier PP/TG signed ledgers close,with interleaved TG/checkpoint time
excluded from PP spans. Do not subtract diagnostic gaps from unprofiled times.

Next inspect the exact caller and correlate HIP API timing at that boundary,
then complete full-context/default qualification. No unchanged blind retry,
new quantization,activation narrowing,MTP resumption or future grant.

The exact retained executor source matches its compiled-source receipt. The
following key/value GEMMs, normalization, PleGate/PleConv/PleInject sequence
identifies this as the PLE consumption boundary. WaitPle/WaitRead and the
embedding H2Dupload precede narrowing. Kernel-only traces omit memcpy-engine
intervals and cannot separate reader wait from upload. Existing C17 completion
timestamps exclude H2D/GPU work. Next correlate both through a bounded reader/
HIP API/memory-copy diagnostic; no filesystem, CPU or GPU cause is proven.
