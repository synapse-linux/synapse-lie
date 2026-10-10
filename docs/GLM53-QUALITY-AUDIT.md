<!-- SPDX-License-Identifier: MIT -->
# GLM numerical and task-quality audit — 2026-10-10

The owner explicitly directs that correctness diagnostics must not be binding
vetoes during source conversion. Numerical tolerance flags, logit drift and
greedy divergence do not prevent a performance run or automatically discard a
candidate. Record numerical and benchmark exits separately; do not schedule
the latter conditionally on the former passing. Retain the implementation
and investigate suspected oracle errors. Final integration/task evaluation
follows the coherent source imports. This policy does not rewrite historical
failures or certify quality. The [port roadmap](GLM53-KYOJIN-PORT-ROADMAP.md)
defines the current work order and reporting contract.

The existing GLM checks establish numerical differences and, for some fixtures,
operator accuracy. They do **not** establish task-quality degradation. The
earlier fast-exp rejection used a changed greedy token as sufficient evidence
against quality preservation. That conclusion was too strong and is withdrawn.
Fast-exp, BF16 matrix, router matrix and block-16 KDA remain candidates with
unassessed task quality. This does not promote them or change any recorded
measurement, command exit, tolerance, saved control or benchmark workload.

## What the checks actually establish

`synapse-lie-bench --suite glm-quality` records a full F32 frontier after
prefill and each own-greedy decode step. The analyzer verifies hashes, byte
offsets, counts, finite values and consistency between argmax and emitted IDs.
Its comparison through the first different token is correctly aligned:
frontier zero has the common prompt; frontier N has the first N common output
tokens. Subsequent logits are excluded when those histories differ.

That alignment prevents a false comparison, but also limits coverage. Fast-exp
has only **one** comparable frontier out of 129 per arm; isolated BF16 has
**20**. The other positions cannot be used to estimate accumulated numerical
error. Extending coverage needs the same externally fixed continuation in both
arms, through the same decode path. The current suite does not implement that
teacher-forced replay. Its model field is a path; model/executable identity
must also be checked against the frozen execution plan and saved receipts.

A different greedy token can come from a small change near a tie. Raw logit
RMSE also changes under a constant offset that leaves softmax probabilities
unchanged. Neither test alone is a task-quality verdict. Conversely, byte-equal
logits on one prompt preserve that control's behavior on that prompt; they do
not independently establish the control's correctness or general task quality.

The analyzer now reports temperature-one total variation, KL(control ||
candidate) and recomputed argmax margins on the same aligned frontiers. It
explicitly writes `task_quality_assessed: false` and
`task_quality_verdict: "unassessed"`, including for byte-exact witnesses.
These are diagnostic distances, with no new acceptance threshold. Exit zero
means a valid completed comparison, not a quality pass. The existing v1 report
fields remain available; the new fields are additive. It also rejects missing
execution settings and a short completion without a stop marker, and reads
the recorded little-endian F32 format explicitly on either host endianness.

## Reassessment of retained candidates

| Candidate | Existing evidence | Current interpretation |
|---|---|---|
| Paired IQ2 fast-exp | 478 legacy FP64 violations in both saved original-exp and fast-exp fixtures, split 48/430 at T8/T65; all fused-versus-original differences within the unchanged bound, maximum 3.8147e-6; greedy divergence at token 0 | No new failure is isolated by the aggregate count. Task quality unknown. One core pair at +0.228% PP does not establish a useful speedup. |
| BF16 matrix, compensated revision | 5,248 sampled FP64 output checks and complete GPU-array tolerance checks pass; isolated lossless-parent run diverges at token 19 | Reopen quality evaluation. Prior +11.789% PP belongs to an older, already divergent parent and cannot be assigned to the isolated candidate. |
| F32 router matrix | All 2,066 sampled FP64 token rows and their top-eight routes pass, with no complete-array tolerance violations; full-model continuation diverges at token 22 | Reopen quality evaluation. The old instrumented +7.996% PP makes this worth isolating on the current parent, but is not a current canonical speedup. |
| Block-16 KDA inverse | 32/8,388,608 BF16 values differ in the paired inverse; large full-KDA tolerance counts also exist in the parent; greedy divergence at token 19 | Quality unknown. Retain the patch; inverse speedup is measured, complete-prefill improvement is not established. |

BF16's first revision really had 146 sampled FP64 violations and 6,291
full-array violations under the existing operator contract; its corrected
revision passes that same contract. Those failures remain recorded. KDA has
recurrent-state differences that still need investigation. Reassessment is
not a blanket claim that every numerical flag is false.

The IQ2 reference already accounts for binary16 input and scale/weight
rounding before its FP64 dot and SwiGLU calculation. The production WMMA dot
accumulates in F32; the reference is not an emulation of its addition tree.
High-amplitude cancellation and the nonlinear output can therefore affect
this comparison. The logs retain aggregate counts and only the first few
violating values, not every failing coordinate. Equal counts **do not prove**
that the failing sets are identical or that the oracle is wrong. Establishing
that needs a failing-row replay against an independently checked arithmetic
contract, including the original kernel. No tolerance is relaxed here.

The earlier Qwen [oracle reaudit](../config/q2-rejected-test-reaudit-oracle-update.json)
confirmed a shared-Q8 reference problem. It is a reason to audit GLM's oracle,
not evidence that GLM has the same defect.

## Work that remains

Continue source imports and performance screening with numerical and
task-quality statuses reported separately. An unexpected mismatch in a change
that promises identical arithmetic still warrants an implementation check;
different arithmetic needs an appropriate operator comparison. Memory errors,
non-finite results and invalid evidence remain actionable failures.

For arithmetic alternatives, preserve the candidate and measure its benefit
without describing it as quality-approved. At the final integration stage,
compare fixed, scored tasks and reference continuations using the original
model/tokenizer, the same prompts, context/chunk settings and sampling policy.
Extend the existing bench with matched-history scoring where needed. Use saved
qualified controls wherever compatible; no full context sweep or control
rebuild is required merely to reopen these decisions.

This audit runs offline on `.155`: no GPU inference or `.157` access. Existing
fast-exp and BF16 raw witnesses are reanalyzed into new files; old evidence
and its hashes remain intact. Focused CTest passes 2/2 normally and 2/2 with
the saved ASan/UBSan C input-reader build (leak detection disabled). Python
analytic cases cover near-tied greedy flips, invariant constant offsets,
known two-category TV/KL, extreme logits and exclusion of divergent histories.
These tests validate the analyzer, not original-model quality.

[Audit record and exact file hashes](../config/glm53-quality-audit-20261010-r1.json),
[offline comparisons and actual exits](../evidence/glm53-quality-audit-20261010-r1/offline-reanalysis.json).
