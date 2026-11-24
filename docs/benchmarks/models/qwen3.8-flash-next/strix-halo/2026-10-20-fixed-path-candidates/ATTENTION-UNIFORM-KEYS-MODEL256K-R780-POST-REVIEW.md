<!-- SPDX-License-Identifier: MIT -->
# R780: existing early/late envelopes and delivery decision

The complete original-model comparison passes. PP aggregate is
1391.030152 to 1397.514656 tok/s, +0.466166%; AB +0.877881% and
BA +0.054633% are both positive. Retain this small positive for automatic
normal-source delivery. Normal R757 remains selected until that distinct
artifact and actual default dispatch are qualified.

The groups below come from the original traced kernel predicate, fixed
before measurement. The unchanged dense 2K point selects neither candidate.
No threshold is selected from winning context rows.

| Existing envelope | Contexts | Control PP | Candidate PP | PP change | AB | BA |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged dense | 1 | 1709.783467 | 1708.542034 | -0.072608% | +0.073589% | -0.218602% |
| Existing early, 4K–64K | 31 | 1499.503878 | 1503.898644 | +0.293081% | +0.509687% | +0.076313% |
| Existing late, 66K–256K | 96 | 1356.703283 | 1363.776178 | +0.521330% | +0.992467% | +0.050562% |

Both active envelopes improve in both orders. This supports retaining the
existing entire eligible envelope for delivery, rather than fitting a new
context cutoff. Local losses remain: 13 of 128 PP contexts lose in both
orders, 61 improve in both, and 54 have opposite order signs. At 8K the
mean is -0.234094%; the unchanged 2K mean also loses. No sample is dropped.
This result does not prove pointwise noninferiority or a hardware cause.

AR aggregate is 26.617742 to 26.622336 tok/s, +0.017259%; its whole-curve
orders are +0.023974% and +0.010545%. Actual AR dispatch is unchanged, so
this is a guard observation, not an isolated decode-kernel improvement.
All 768 full output streams match the fixed reference. Precision, physical
prefixes, cache protocol, model bytes, chunk2048 and TG128 remain unchanged.

The instrumented profile pair is unfavorable: target +0.957150477 s and
other kernels +4.655138445 s. Complete interval closure is exact. Preserve
this counterevidence separately from unprofiled throughput; neither dataset
establishes a clock, memory-cache, occupancy or physical-bandwidth cause.

The existing-envelope calculation uses integer nanoseconds and exact
fractions and partitions both phases' full-curve times exactly. Its R735
source is retained by hash; only that historical report's direction assertion
and hard-coded negative summary flag are removed. Arithmetic, original
trace grouping and all gates remain. CPU-only execution exits 0 below 98 C.
This post-review changes neither the frozen global decision nor the workload.

All eight commands, two masked preflights, independent review, 147 artifact
hashes, exact CPU replay, publication verification and external retirement
pass. Release is 2026-11-06T02:51:25.772294+00:00. Two external scans find
owned identities/groups absent and KFD empty, with unchanged boot/model stat
and exact registry links. Owner waivers remain leases=[] and ports=[];
no waived lock/port check, remaining owned GPU job or future grant is claimed.

Next: deliver the same qualified image through the shared C17 automatic
prefill path, preserving native AR/MTP, incomplete chunks and mask fallbacks.
Verify the actual normal artifact and dispatch before selecting it. MTP
optimization, task quality and the broader 2300 PP / 37 AR objective remain
open. No additional GPU scope is launched by this post-review.

[Complete 128-context table and all samples](ATTENTION-UNIFORM-KEYS-MODEL256K-R780.md).
[Current decode attribution](CURRENT-DECODE-COSTS-R780.md).
Evidence: `existing-envelope-analysis.json` and
`existing-envelope-source-composition.json` under the R780 evidence directory.
