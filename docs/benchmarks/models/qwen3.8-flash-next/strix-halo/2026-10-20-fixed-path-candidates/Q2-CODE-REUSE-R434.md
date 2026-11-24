<!-- SPDX-License-Identifier: MIT -->
# Temporal Q2 raw-code reuse — R434 measured negative

Decision: keep the private candidate outside normal selection. Both routing
distributions show small aggregate latency regressions; each favors the candidate
in only two of six measured pairs. Source-request reduction alone is insufficient.
Selected R420/R421 model rates, ordinary AR and paused MTP remain unchanged.
No model-performance, original-F32 fidelity or task-quality claim follows.

## Complete numerical/runtime result

The GPU fixture, frozen independent reader and foreground driver exit0.
All33 complete guarded half-output pairs are bit-identical,1,903,382,658 bytes
per arm, with1056 independent encoded-weight FP64 witnesses. Sparse/empty experts,
tile boundaries, unaligned output, non-padded descriptors and complete zero-input
outputs pass. Encoded weights, activations, maps and inverses remain unchanged.

All three changed-input graph replays pass. The actual graph binds both distinct
numerical functions,20-by657/block256 geometry and all twelve borrowed argument
values. Both complete loaded HSA storage images match the retained original
R420 parent and R433 private body, not only names or function metadata.
No new representation, precision conversion or numerical operation is added.

## Complete operator latency

Original Q2_K M2560/logicalK640/physicalK768, BM128/BN48/BK2, eight wave32 groups.
Uniform40 rows/expert and skewed/empty expert distributions use fixed synthetic
operands/maps. Eight balanced AB/BA rounds per distribution retain the first two
as declared warmups and six measured pairs. Each arm has eight complete calls
and two equal conditioning calls. Eager-stream wall timing includes enqueue and
synchronization; full copies/oracles/archive, graphs and HSA capture are outside
the timed intervals. Every slow and warm sample remains.

Positive latency delta means slower:

|Routing|Native ms|Private ms|Latency delta|Candidate-faster pairs|
|---|---:|---:|---:|---:|
|uniform|2.930275|2.947547|+0.5894%|2/6|
|skew|2.925541|2.949280|+0.8115%|2/6|

Ranges overlap and order effects remain visible. They do not support an admitted
benefit, and no context cutoff is fitted to these two distributions. This is a
synthetic complete-operator result, not model PP/TG or a permanent veto on the
broader temporal-reuse algorithm.

|Routing/order|Native ms|Private ms|Latency delta|
|---|---:|---:|---:|
|uniform/AB|2.919628|2.952551|+1.1277%|
|uniform/BA|2.940922|2.942543|+0.0551%|
|skew/AB|2.936791|2.936050|-0.0252%|
|skew/BA|2.914290|2.962510|+1.6546%|

[Every sample including warmups](Q2-CODE-REUSE-R434-SAMPLES.csv).
[Full means, ranges and order strata](Q2-CODE-REUSE-R434-TIMES.csv).

The candidate halves encoded-code source requests while retaining all original
arithmetic/staging and increasing VGPR96 to104. Native/private LDS18560 bytes,
zero scratch/spills and twelve static WMMA instructions remain. The experiment
does not isolate physical DRAM traffic, cache coalescing, achieved occupancy,
clock or CPU-entry overhead shares. Do not infer bandwidth saturation or assign
the slowdown to registers from these static facts.

## Strong closure, collection and exact replay

Run `lie-q2-code-reuse-20261027-r434`, plan `22358f467af0aa33a8b836b4acac2c1a867e11a3d66f7d47d8eadcae009c2f1c`.
Admitted `2026-10-27T02:13:44.299684+00:00`, supervisor114960/start46838133.
Released `2026-10-27T02:14:08.207967+00:00`; foreground driver41.434s, actual exit0.

Strong SHA256 `5b3884e17f67deb75b6ed8da1cf4fd76dadbfe40c17b5353cdb54e8977f2515e`.
Release SHA256 `fd569494c63a5005f04a57060a6e9930c59e67d693fd70c45c1f4441b62faa0f`.

All27 collected-inventory hashes verify:26 metadata/code artifacts locally and
the complete2,038,240,371-byte gzip array artifact remotely. Its SHA256 is
`e18fca98419842668da1e8328f424536fb8b16cfff19b0f2f1ca30316bc5340a`.
The full3,806,766,372-byte uncompressed archive is retained remotely; it is not
duplicated locally. A separate GPU-masked CPU replay verifies every artifact and
all full output bytes again, exactly reproducing the frozen review. Actual replay
and external verifier exit0. Two external scans find owned PID/start identities
and process groups absent, empty KFD, unchanged boot/model metadata and exact
registry release tail. No assigned-port/HTTP claim is part of this synthetic scope.

Observed CPU/GPU peaks are73.375/52.000C.
Standing leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.
Both native exec handles are terminal; no remaining owned GPU workload.

## Next priority

No original-model window is justified for this losing component. Keep the
accepted early IQ2/indexer reuse and normal native HC. The selected-artifact
R432 attribution still prices HC at307.937ms per final8K prefill chunk and
Q8 dense plus HC at about62% of one cold diagnostic decode step. Price one
distinct HC or ordinary-AR Q8 axis from actual tensor/caller/ISA evidence;
do not repeat the rejected byte-count-only argument. A positive component
still requires common-model integration and PP2048/TG128 corpus-walk gates.
Broader P03,2300PP/37AR, original precision/task quality and serving remain open.
MTP optimization stays paused.

[Source and static preparation](Q2-CODE-REUSE-PREPARATION.md).
[Frozen scope](Q2-CODE-REUSE-R434-PLAN.md).
[Full qualification receipt](../../../../../development/validation/qwen-q2-code-reuse-component-2026-10-27.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r434-q2-code-reuse-component`.
