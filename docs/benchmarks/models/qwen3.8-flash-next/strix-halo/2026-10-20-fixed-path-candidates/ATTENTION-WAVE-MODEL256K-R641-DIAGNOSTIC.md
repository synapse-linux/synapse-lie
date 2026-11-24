<!-- SPDX-License-Identifier: MIT -->
# R641: completed diagnostic profiles, throughput comparison still active

Both original-model 256K/TG1 profiles and their frozen case reviews exited 0.
ON launches the exact private late-V kernel 1,152 times; OFF launches native.
Both keep the 12 dense and 372 early calls, all unrelated launch geometry and
AR counts. Both complete attention images are resident in both arms.

These are **profiled sums**, not unprofiled PP/TG rates. The two full-process
warmups and four full 2K–256K ABBA walks follow the diagnostic profiles. Their
comparison, complete outputs, final review and closure remain pending.

| Profiled scope | Native s | Candidate s | Signed change s |
|---|---:|---:|---:|
| Late-V attention, 1,152 calls | 21.286204713 | 22.211975115 | +0.925770402 |
| All prefill kernels | 190.503601236 | 196.423783079 | +5.920181843 |

Late-attention latency increases 4.349157%.
It accounts for 15.637533% of
the signed kernel-time difference. The other, source-unchanged kernel families
account for +4.994411441s. Every signed name/group difference is retained in
the [complete ledger CSV](ATTENTION-WAVE-MODEL256K-R641-DIAGNOSTIC-KERNELS.csv); no negative entry is dropped.

The complete kernel/overlap/gap/span ledger closes with zero residual. That
closure prices the observed difference; it does not identify its cause. There
is no measured clock/bandwidth/occupancy explanation and no correction applied
to make the candidate appear faster. No model-throughput or promotion claim.
Profile inputs are hash-bound; the final collected strong inventory must still
confirm the same bytes after the active scope ends.

[Frozen scope and progress](ATTENTION-WAVE-MODEL256K-R641-PLAN.md).
