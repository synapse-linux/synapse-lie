<!-- SPDX-License-Identifier: MIT -->
# Original-F32 PP2048/TG128 comparison — R902

2026-11-09, Strix Halo `.157`. Twelve unprofiled original-model shared-core
processes:four predeclared process warmups excluded,eight measured in ABBA
order,separately AR and embedded Qwen MTP. No benchmark/harness patch or
numerical kernel change. Same39images/frontends;only host-loader F32 stack
preparation differs. All measured samples,including slow ones,are retained.

Exactly2048 physical prompt IDs/chunk2048/TG128,C1,cache/live-cache0,Yarn2,
capacity262273,ignore-EOS. Native corpus-walk core-sync phase durations define
PP=2048e9/prefill_ns and TG=128e9/decode_ns. Each arm aggregates two measured
durations;whole-process wall and prepared-phase timing are not substituted.

| Mode | Parent PP | Original-F32 PP | Change | Parent TG | Original-F32 TG | Change |
|---|---:|---:|---:|---:|---:|---:|
| AR | 1719.687 | 1566.258 | -8.922% | 27.880 | 27.891 | +0.039% |
| MTP | 1582.203 | 1450.466 | -8.326% | 40.690 | 45.200 | +11.084% |

Rates are tok/s. This is an end-to-end representation/dispatch comparison.
Different generated tokens can change expert routing and MTP acceptance;the
table does not isolate a leaf-kernel or memory-bandwidth cause. Original-F32
task quality,long-context cost and complete BLAS/runtime byte custody remain
open. No precision/default promotion follows from these timings.

## Complete warmup and measured samples

| Mode | Sample | Role | PP | TG | MTP drafted/accepted |
|---|---|---|---:|---:|---:|
| AR | ar-control-warmup | excluded process warmup | 1722.341 | 27.921 | 0/0 |
| AR | ar-candidate-warmup | excluded process warmup | 1565.839 | 27.886 | 0/0 |
| AR | ar-control-a | measured | 1719.383 | 27.915 | 0/0 |
| AR | ar-candidate-a | measured | 1563.008 | 27.903 | 0/0 |
| AR | ar-candidate-b | measured | 1569.521 | 27.880 | 0/0 |
| AR | ar-control-b | measured | 1719.991 | 27.845 | 0/0 |
| MTP | mtp-control-warmup | excluded process warmup | 1583.016 | 38.862 | 85/60 |
| MTP | mtp-candidate-warmup | excluded process warmup | 1453.913 | 45.173 | 113/77 |
| MTP | mtp-control-a | measured | 1582.963 | 40.687 | 85/60 |
| MTP | mtp-candidate-a | measured | 1451.973 | 45.195 | 113/77 |
| MTP | mtp-candidate-b | measured | 1448.962 | 45.205 | 113/77 |
| MTP | mtp-control-b | measured | 1581.445 | 40.694 | 85/60 |

## Order pairs and spread

| Mode/phase | AB pair change | BA pair change | Parent sample range | Original-F32 range |
|---|---:|---:|---:|---:|
| AR PP | -9.095% | -8.748% | 1719.383–1719.991 | 1563.008–1569.521 |
| AR TG | -0.044% | +0.123% | 27.845–27.915 | 27.880–27.903 |
| MTP PP | -8.275% | -8.377% | 1581.445–1582.963 | 1448.962–1451.973 |
| MTP TG | +11.080% | +11.088% | 40.687–40.694 | 45.195–45.205 |

[Exact samples and sequence hashes](ORIGINAL-F32-COST-R902.csv). Physical/generated
token arrays remain private. Sequence hashes are diagnostics,not a task-quality gate.
Each measured arm reproduces its complete128-token sequence. Parent/candidate
hashes differ in both AR and MTP. Each MTP parent sample drafts85/accepts60;
each original-F32 sample drafts113/accepts77. The changed verification work and
generated routes prevent attributing the TG difference to a single GPU leaf.

## Verification and preserved failure

Workload/review/driver/collection/external checks exit0;191collected hashes verify.
Remote CPU peak74.500C<100C. Full343904-byte SmallGemm HSA
images match in every case;both role names refer to one distinct numerical
image. Original storage/cache metadata is unchanged. Two external scans find
owned PID/start/groups absent,KFD empty,and exact boot/model/registry receipts.
FDs/ports are owner-waived;no acquired locks or future grant are claimed.

R901 remains failed:its first excluded warmup model command succeeded,but
the reader incorrectly hashed JSON rather than the native uint32 little-endian
token stream. Its raw evidence/exit1/closure remain intact. R902 corrects only
that reader and the fresh run/predecessor bindings;its native-frame replay and
four corrupted-input refusals passed before admission. No R901 sample is reused
as a measured R902 point.

Plan SHA256: `14b202815512fa3300546f6716a2b522b92a982af0730ef3bf01d9aa25082653`.
Strong closure: `ece89d5b7234f6c0088df07979dbf590cf776ec45cb9755f41a0d7827bd07d2f`.
Release: `86b8d2d55faf9f580535bf4a193d1a37a05f60e657beef287d66c19a858d3a34`.
Evidence: `E/r902-original-f32-cost2k-retry/delivery.json`.
