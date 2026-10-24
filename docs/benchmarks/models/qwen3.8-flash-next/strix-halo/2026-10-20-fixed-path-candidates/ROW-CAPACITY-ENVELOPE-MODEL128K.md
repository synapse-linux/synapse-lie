<!-- SPDX-License-Identifier: MIT -->
# Capacity-scoped encoded-row retention: completed 128K comparison

R282 completes eight original-model processes and 392 frontiers: two full
128K process warmups, four measured ABBA walks and two historical-capacity
8K guards. All commands, frozen review, unchanged local reviewer replay and
external closure pass; all 133 collected hashes verify. Automatic policy
selection and the loaded numerical images are verified.

The candidate does **not** restore historical prefill. Across the eligible
10K..128K interval, aggregate PP improves 0.293%, but adjacent pairs disagree
(+1.153% and -0.593%). At 128K it regresses 0.380% in both pairs. Retain every
positive cell and negative sample; do not promote this capacity policy as the
normal default. Normal R223 remains selected. R02.scope4 and the broader
16-family optimization roadmap remain open; MTP optimization is paused.

## Measurement contract

Unmodified shared-core corpus-walk, C1 AR, PP2048/chunk2048/TG128, physical
prefixes 2K..128K in 2K increments, YARN2, RAM0/liveOFF/SSD0 and carried-prefix
snapshots. Main capacity is 131201; both 8K guards preserve historical capacity
262273. The input is the exact original first 131072 physical IDs. No candidate
override, hot observer, precision change or numerical-module change is added.
Both binaries use the previously qualified post-main image observer. The normal
reference is reproduced byte-for-byte before that observer is linked.

Each arm/cell rate is total phase tokens divided by total phase nanoseconds
across its two measured processes. Warmups and guards are separate. Prefix
depths are different workloads, not repetitions; a positive aggregate is not
a claim of improvement at every depth. This is output equivalence, not model
task-quality qualification.

|Context|Normal PP t/s|Candidate PP t/s|PP delta|Normal AR t/s|Candidate AR t/s|
|---:|---:|---:|---:|---:|---:|
|2K|1029.966|1040.856|+1.057%|27.5908|27.6495|
|4K|958.747|977.380|+1.943%|27.7503|27.7452|
|8K|941.862|990.136|+5.125%|27.7422|27.7346|
|10K|954.197|974.285|+2.105%|27.7406|27.7457|
|16K|946.318|951.656|+0.564%|27.7046|27.6985|
|32K|960.114|956.307|-0.396%|27.4986|27.5593|
|64K|1014.698|1022.288|+0.748%|27.2483|27.2313|
|96K|896.101|900.092|+0.445%|26.8841|26.8907|
|128K|826.548|823.408|-0.380%|26.6002|26.5940|

PP has 43 positive and 21 negative cell means, but only four cells have both
adjacent pairs positive and six have both negative. AR has 29 positive and
35 negative means, with ten both-positive and fifteen both-negative pairs.
The policy is inactive at 2K..8K, so those timing changes are not evidence of
a benefit from limited retention. Whole-walk PP is 929.529 versus 933.481 t/s
(+0.425%, pairs +1.478/-0.660%). Whole-walk AR is 27.2021 versus 27.2062 t/s.

The historical-capacity guards are single samples, not a replicated speed
comparison. Control PP is 1119.597/1030.753/962.121/999.085 t/s at 2/4/6/8K;
candidate PP is 1649.406/1526.388/1503.025/1488.155. Candidate policy records
confirm zero limited plans and four native plans. Both guards preserve all
historical output vectors. The timing difference while the policy is inactive
requires investigation; it must not be credited to the candidate.

[All 64 comparisons and both pair signs](ROW-CAPACITY-ENVELOPE-MODEL128K.csv),
[all 392 samples, including warmups and guards](ROW-CAPACITY-ENVELOPE-MODEL128K-ALL-SAMPLES.csv),
[portable review, policy records and receipts](../../../../../development/validation/qwen-context-envelope-model128k-result-2026-10-24.json).

## Does specialization stop after 8K?

The retained fast R253 normal control measured **1342.783 PP t/s at 128K**,
PP2048/TG128 with capacity262273. The reference base is the same retained
R223 ELF. That historical result contradicts treating approximately 800 t/s
as a demonstrated hardware limit or as an unavoidable consequence of the
filesystem format. R282 differs in main capacity, observer linkage and process
history, so it is not a matched historical regression experiment.

A new read-only audit verifies the saved R222 full128K trace and its review
hashes. Its numerical module is byte-identical to normal R223. Across all
64 depths, HC keeps the same seven symbols/240 calls, routed work the same
six symbols/288 calls. Dense projection symbols/counts change only at 4K
(one Q8 entry increases 12 to 24 calls), then remain constant. No observed
transition after 8K sends these families to a generic implementation.

Attention stays on residual WMMA at every depth, twelve calls per chunk and
zero scalar-attention fallback calls. The sparse late-V variant appears after
the 64K prefix; it is an explicit specialization. In the C17 HC selector,
the 8192-row bound limits the current batch, not total context. A 2048-row
chunk stays inside that bound at 128K. The private paired-query indexer has
an explicit 8K..32K eligibility interval; it is not the selected normal path.

This rules out a blanket 8K fallback in that saved trace, not every possible
selection error in every build. It does not prove optimal long-context kernels.
At 128K, attention/indexer still costs 334.284 ms, including 217.259 ms WMMA,
85.430 ms score calculation and 31.285 ms exact marking. Its long-context
specialization work remains open. R282 is unprofiled; saved kernel times are
not subtracted from its phase times to manufacture a causal gap.

The separate [R267 dependency trace](PREFILL-PREPARED-256K.md) already locates
most measured device gaps inside row preparation waits. It does not isolate
compression from page residency, scheduling or other read-service costs.
The next causal comparison must distinguish the retained fast execution from
the slow one, including preparation, actual selection and execution setup.
Another unchanged throughput curve or an arbitrary 8K cutoff is insufficient.

The subsequent R283 saved-data audit compares both normal controls from each
run, including commands, process usage and all phase counters. All64 input
and output-ID vectors match. In the first control pair, cumulative prefill
increases50.919s while decode increases0.078s, checkpoint capture1.184s and
checkpoint restore0.079s. Whole-process CPU work changes little, but includes
loading, decode and shutdown and therefore cannot isolate prefill CPU cost.
The same capacity/observer/history confounds remain. A private CPU-file wait
observer is now qualified to test where actual model readers stop; its small
file timings are not model measurements.

[Exact dispatch-count changes, all64 attention selections and source identities](../../../../../development/validation/qwen-long-context-dispatch-audit-2026-10-24.json).

## Closure

Plan SHA256 `69fb6b87eacf85f01c4494067257517bb19d35d6d09da4f38f35abab2e54e6c4`.
Strong SHA256 `a0298118973b58c79cba8d4e8d8cb869d8af8b782acdaf0eac78910cc3c0f40c`;
release SHA256 `c03aea8dcdbcf662527215dda54a3b9b7ab28a822c1211293ccdb7a99747ba78`,
at `2026-10-23T23:27:38.924811+00:00`. Two external scans find no owned
PID/group or KFD client; boot, original model metadata and registry receipts
match. Standing owner waivers apply: no acquired/released-lock claims.
No owned GPU work remains. No new window is admitted by this report; standing
user authorization and fresh runtime gates continue to apply.
