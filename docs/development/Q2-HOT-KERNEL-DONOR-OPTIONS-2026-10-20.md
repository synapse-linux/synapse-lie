<!-- SPDX-License-Identifier: MIT -->

# Hot-kernel options in Gufo, HipFire and the skill's reference engine

Source review, 2026-10-20, extended with CPU selector and address checks. No model or GPU workload was run for this review. R78 is LIE's candidate trace at physical 2K, PP2048/TG128; its stage sums are profiled kernel durations, not unprofiled throughput. The other engines' source options are not LIE performance results.

## Latest implementation checkpoint — October 31

This inventory retains its original proposal IDs. Normal R627 is selected
through R628; R641 is the latest completed model experiment. Its P07 wave-owned
K staging implementation passes numerical, actual launch/residency, full
2K–256K ABBA, hash, closure and replay gates, but PP changes -0.012633% with
opposite order signs; the late-V interval also remains slightly negative.
Keep the candidate private/OFF, without discarding its positive component or
context samples and without fitting a cutoff to them. MTP stays paused.
[Current tests and complete results](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).
Later dated entries below are historical checkpoints, not new GPU admissions.

R642 now prepares a distinct original-F16 HC-up weight-panel layout within
P05. Its two C17/sanitizer tests and gfx1151 coordinate-header compilation
pass; direct-to-LDS is rejected by valid target controls. The numerical GPU
operator, model owner and performance remain pending.
[Actual preparation tests and gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DELIVERY-PANEL-INTAKE-R642.md).

## Evidence boundaries

R644 closes the actual P05 HC-up panel component gate:121full array pairs,
560FP64,38graphs,three complete loaded images,36hashes/two scans and exact
CPUreplay pass. All three resident consumers improve in both orders;keep
their6.080/3.297/8.349%latency gains for shared C17 model integration.
Preparation-plus-consumer order signs oppose;no repeated-preparation speedup,
model PP/TG or new normal/default is established. R627/MTPpause unchanged.
[Complete GPU result and all samples](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-COMPONENT-R644.md).

R643 now implements and compiles the P05 private original-F16 HC-up panel
packer and both shared-body consumers. Three CTests,three reader unit tests,
all50native full-function/metadata preservation checks and exact embedded
images pass. GPU numerics/timing and any model/default integration are still
unexecuted. This is distinct from the earlier R642 coordinate-only checkpoint.
[Actual checks and next gate](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-IMPLEMENTATION-R643.md).

Later implementation evidence is separate from this source review. The
[Q8 fixed-K and HC half-stage comparisons](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DENSE-GEOMETRY.md)
retain exact arithmetic but regress complete component timings despite lower
static register counts. They remain excluded from production. The Q8 trial
changes compile-time K knowledge, not cooperating waves along K; the HC trial
changes staging at matched output geometry, not HC projection/writeback fusion.
Those distinct untested algorithms remain separate proposals.
The
[lossless planar SSM experiment](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PLANAR.md)
adapts aligned code/scale delivery to the reached original-Q8 shape without
changing arithmetic. R106 is numerically exact but2.455% slower for the complete
synthetic operator; production excludes it. R107 verifies unchanged native
device bodies and retained HC/GDN defaults. This negative axis neither imports
a donor speed claim nor rejects other shape/format/fusion designs.

- LIE: `evidence/q2-ar-prefill-recovery-20261019/r78-planar-decode-profile/{kernel-costs.csv,STAGES.md}`. The nonrouted portion is 871.656/1273.115 ms (68.47%) in prefill and 3655.656/4227.146 ms (86.48%) in ordinary decode. Eight concrete nonrouted prefill variants cover 618.254 ms (70.93% of that portion); five decode variants cover 2832.494 ms (77.48% of that portion, 67.01% of all decode kernels). The nonrouted portion includes compute and overhead; it is not a weight-byte estimate.
- Gufo: `third_party/gufo-source.json` pins `gufo-org/gufo@f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. The retained `docs/models/qwen3.8-flash-next/EXPERIMENTS.md` in `.deps/gufo-state-access-q2-planar-decode-r77b` matches its manifest SHA256. That document concerns Gufo's Q4-family checkpoint, not LIE's original antirez IQ2/Q2/Q8 checkpoint. Its experiments are historical Gufo results, not a matched LIE comparison.
- HipFire: `warpfront/hipfire@bfb90b9c822ec58c8f2ff1a0f01c3f4f0202c86d`, audited in `/home/paperboy/.pi/skill-reviews/hipfire-qwen38-strix.TmqyaR/REPORT.md` and the skill's `references/hipfire-source-review.md` and `references/hipfire-adaptation-plan.md`. The Flash-Next XTS base has MQ6 trunk, MQ4 routed experts and BF16 fixed paths, with optional overlays and Q8 decode copies. The 55 historical modules/132 resolved symbols and 17 packaged modules/45 exports are different inventories; neither is a live launch count.
- Reference engine (REF): the skill's `references/reference-engine.md` is a retained static code-object/selector audit. Its identity and private artifact are deliberately outside this report. Its 1760 entry points/71 symbol families show specialization depth, but its selected per-token hot path and matched throughput are unmeasured here. Do not inspect the private artifact again to choose an axis.

## Options mapped to the reached LIE costs

| LIE R78 cost | Gufo at pinned source | HipFire at pinned source | REF audit | LIE decision gate |
|---|---|---|---|---|
| Prefill dense F16-compute projection: 338.042 ms; largest exact variant 147.679 ms | Q8-to-F16 WMMA for dense shapes. Gufo's own 2048-row sweep rejected hipBLASLt F16 (19–26 TFLOPS versus its custom 30–34 TFLOPS); explicit one-tile LDS double buffering also lost 3–14% with more VGPR/spills. | MQ6/QT44 trunk uses shape-eligible F16/WMMA, X-LDS, coupled projections and F32/BF16 epilogues. Default 8192-row chunk may step down on admission. Its encoded weight/rounding contract differs. | `k_lq*`/`k_lbfw` weight feeding varies row count, cooperating waves, K partition, format and epilogue. Audited wave Q8/BF16 variants use BF16 dot instructions, not automatic WMMA. | Map each reached dense symbol to stored dtype and `(M,N,K)`. Check existing Q8-to-F16 reuse/ISA and occupancy before a native same-format multirow variant. Keep PP2048 for matched qualification; a chunk8192 result is a different envelope. |
| Prefill HC 305.210 ms; decode HC 860.984 ms | Already retains private F16 shared-expert output rows and HC paths; a 64-token HC-down tile was 23% slower than its 128-token control. Gufo also retains Q8 HC prefetch for 1–8 rows on its own model. | BF16 HC uses read-gate preparation, projection/HC-write epilogues, up+mix and row-fold/norm fusion with shape guards; seven Q8 copies per layer are derived for <=8-row decode. | `k_ht` and `k_hc*` families include fused mix/norm/residual and row-shape forms; their existence does not bind a selected LIE equivalent. | List current LIE producer/consumer materializations. Preserve existing fusions, F16/F32 rounding and exact state; price any remaining buffer read/write before another HC fusion. Do not assume HipFire's BF16-to-Q8 copies are needed for LIE's F16 HC. |
| Prefill GDN PLE 122.603 ms (GdnRowSplit 83.346); decode GDN 145.905 ms | Batched GDN recurrence is retained with private state and replay; Gufo's source document says whole-model gains are modest. | Chunked GDN uses a dedicated gate/WMMA route; guarded WY and Q8-state paths differ from recurrent decode. Q8-inline chunk is opt-in. | `k_dnc` prefill scan/transform forms and `k_dn` recurrent/replay forms are separate. | Audit GdnRowSplit state layout, per-row dependence, LDS lifetime and spill before changing traversal; maintain exact chunk boundaries and rollback. |
| Decode Q8 dense 1796.729 ms (two variants 1140.528 + 549.135); Q8 vocabulary 367.425 ms | Uses Q8 vector for small-row decode, full Q8 head, and W8A8 WMMA only for sufficiently wide input-row counts. Wider Q8 decode tiles and Q8 activation reuse across output rows were rejected on its reached shapes. | Dedicated Q8 decode copies for HC/shared K320/K640/K2560, with staged/paired/multirow forms; base language head stays MQ6. One Q8 block cannot be transplanted without adapting code/scale arithmetic. | Q8 wave forms select one/eight input rows and half-wave/1/2/8 cooperating waves for output width and K; zero spills on the inspected forms. The audited BF16 dot math is not equivalent to LIE Q8_0 × Q8_1 integer-dot/FP32 contract. | Separate Q8 ahead, Q8 vector and vocabulary. Derive bytes for each real tensor; audit achieved bandwidth, lane ownership and output reduction before specializing. Preserve native Q8_0 34-byte blocks and Q8_1 dot/scale order unless a separate numerical contract is qualified. |
| Routed expert preparation/prefill 401.459 ms | Grouping and batching reuse weights for multiple active rows; its Q4/Q5 format is different. | Top-10 QT44/QT53 grouped expert GEMM and per-expert live-row lists, including an IU4 branch with separate producer/quality gates. | Grouped item lists and explicit tuning keys are present; Q4 loaders cannot be reused as Q2_K/IQ2 decoders. | Keep this material cost in the ranked queue after nonrouted work; adapt grouping to original IQ2_XXS/Q2_K and count routing/packing as part of the operator. |

At 2K, LIE attention/indexing costs 43.122 ms of prefill and 129.548 ms of decode, so it is behind the rows above for this exact trace. Re-rank at long context: this trace cannot exclude a larger sparse-attention cost there. Gufo's sparse QSA and HipFire's dense/gathered paths are separate regime/shape choices, not evidence that either wins on LIE's current context.

## Result

The engines expose useful **selection axes**, not interchangeable binaries: `(operation, phase/ready rows, shape, stored format, activation format, numeric contract, device, execution route)`. Gufo already has several failed alternatives resembling naive new LIE variants; HipFire has stronger phase/shape guards but different weights and sometimes changed precision; REF has deeper compiled variant families but no matched execution evidence. For LIE, inspect the actual hot symbols and callsites first, price bytes and audit the loaded code object, then change one axis and qualify its exact output/state and matched whole-model timing. No acceleration or donor implementation is admitted by this review.

## Follow-up: actual integration gaps, before MTP prefill work

The owner prioritizes this analysis over the MTP prefill investigation. No new
GPU run, model access, kernel import or default change was made. The unstarted
MTP attribution is paused; its local parent-relink assertion failure is retained
and must be reconciled before that diagnostic can be staged.

This follow-up verifies39 retained dossier artifact hashes,15 deeper pinned
source files and15 local implementation files. It recomputes R78's stage and
symbol aggregates from the saved CSV. The validation record is
[fixed-path donor audit](validation/q2-fixed-path-donor-audit-2026-10-20.json);
full records remain in
`evidence/q2-ar-prefill-recovery-20261019/r90-fixed-path-donor-audit/`.
These checks establish source integrity and analysis coverage, not numerical
qualification or current-build performance. R78's host binary/input and R88's
later shared-core host/input are different: do not label R78's timings R88
measurements or add them to its observed PP/TG.

### Separate storage, arithmetic and phase

Use `rows` for ready input tokens, `N` for output channels and `K` for reduction
length. Local C plans call output width `m`; this is not the donor's token-row
`M`. Confusing them selects the wrong specialization.

| Reached operation | Original stored data | Existing execution and caller | R78 diagnostic cost |
| --- | --- | --- | ---: |
| GDN stacked input | Q8_0, N16384/K2560 | `LinearAttention` -> `DenseF16SsmGemm`: half-input WMMA plus convolution;36 calls at rows2048 |147.679ms PP |
| GDN output | Q8_0, N2560/K6144 | `LinearAttention` -> `DenseF16Gemm`, consuming the existing half output;36 calls |70.133ms PP |
| Stacked QSA projection | Q8_0, N13312/K2560 | `Attention` -> projection/preparation specialization;12 calls |47.361ms PP |
| HC down | F16, N320/K10240 | native `HcDownBk256Kernel`;96 calls |82.520ms PP |
| HC combine/publication | F32 residual/controls | `HcCombineF32HalfKernel<true>` publishes F32 and half inputs with the norm;48 calls |72.066ms PP |
| MoE HC combine/norm | half routed result, F32 residual/controls | `HcCombineMoeHalfDeferredNormKernel`;47 calls |72.155ms PP |
| GDN recurrence | F32 state/history | `GdnRowSplitKernel`;36 calls |83.346ms PP |
| Fixed Q8 input projections | Q8_0 weights, Q8_1 activation | `Dense(Q8Input)` -> `mul_mat_vec_q8_ahead<10>`;6144 calls over SSM/QSA roles |1140.528ms AR |
| Other plain Q8 projections | Q8_0 weights, Q8_1 activation | native vector specialization, aggregated across its actual grids |549.135ms AR |
| HC up/mix and down | F16 weights, F32 arithmetic | scalar fused up/mix; F16 small/down projection |402.862/372.544ms AR |
| Vocabulary | Q8_0, N248320/K2560 | already-qualified ordinary-AR planar mirror |367.425ms AR |

The BF16 embedding/PLE table is a separate gather/preparation problem. It is
not a full BF16 GEMM each token. The retained catalog has337 Q8 tensors,
including10 MTP tensors,298 F16,472 F32 and2 BF16; these counts do not price
active bytes or time. Keep the routed IQ2/Q2 prefill cost401.459ms in the
overall ranking even though it is outside this fixed-path priority.

### What is already integrated

The current source has these mechanisms; proposing them again would repeat
existing work:

- `src/models/qwen_dense.c` selects Q8 vector, Q8/F16 WMMA and tiled-I8 routes
  by phase, rows and real shape. `PrepareHalfInput` and the stage cache reuse
  prepared input. `kernels/hip/qwen_flash/f16_projection.hip` reconstructs Q8
  into LDS and reuses fragments across token tiles. A full F32 weight matrix
  is not materialized for this route.
- `src/models/qwen_hc.c` already selects raw-F16 up+mix, scalar AR up+mix,
  fused injection, deferred norm and half/tiled-Q8 publication. The numerical
  boundaries live in `hc_combine.hpp`, `hc_down_f16.hip` and
  `f16_projection.hip`. The provider's `HcMix` and `Combine` actually call
  these paths; they are not just unselected library functions.
- `src/models/qwen_dense.c` and `q8_gemm.hip` already pair shared gate/up,
  include the activation epilogue and deliver the down-input layout. The
  corresponding few-row path has its own qualification; it is not evidence
  for a new C1 AR improvement.
- `GdnRowSplitKernel` already holds recurrent state in registers throughout
  the prompt, with four-token LDS windows, two LDS slots and three prefetched
  register windows. `qwen_recurrent.c` separately selects ordinary recurrence
  and state/rollback behavior. “Keep state resident” is not a missing feature.
- Ordinary-AR planar vocabulary and the qualified small HC-boundary improvement
  remain selected. Negative experiments elsewhere do not revoke them.

Source selection is not a fresh exhaustive launch proof. The table above names
only the variants backed by R78; additional current settings need their own
selected-path confirmation.

### Residual opportunities and constraints

**HC producer/consumer boundaries are the first design audit.** Hipfire's
`layer_ops.rs::project_output_into_hyper_write` writes projection results into
the HC residual using gates prepared by the paired read. TensorFold's
`cuda_prompt.zig` separately provides up+mix and writeback+norm forms. In LIE,
up+mix and combined norm already exist, but the SSM/QSA output still passes
through `s_.block_out` before `Combine`. Raw up/mix also retains a separate
`HcMixEpilogueVec4Kernel<float,false>` injection consumer.

This is an opportunity to investigate, **not an admitted fusion**. At rows2048,
`block_out[rows,2560]` is20MiB, while the four-stream F32 residual is80MiB.
Removing one materialization and a single consumer read across48 boundaries
would remove1.875GiB of logical payload. However, the current combine computes
norm from values already held in registers. A naive projection+write fusion
followed by a separate norm could add an80MiB residual reread per boundary,
or3.75GiB across48 boundaries. Removing a buffer or launch therefore does not
establish a traffic reduction. These are conditional logical byte counts,
not measured DRAM transactions.

Before implementation, settle all of these conditions:

1. Preserve the original projection accumulation and HC multiply/add rounding;
   do not contract the existing separate operations into a new FMA.
2. Preserve per-thread sum-of-squares, wave/block fold and injection-partial
   order. Arbitrary tile partials change FP32 association, even if the final
   formula is unchanged. A different arithmetic contract needs separate
   numerical/state qualification.
3. Account for the norm and both up/mix and injection consumers. Their F32
   inputs remain necessary; deleting them because a half copy exists is wrong.
4. `ForwardBody` calls steering, activation observation and trace consumers on
   `block_out` before HC combine. Keep a fallback or explicit full-value
   witness for those modes; do not erase an observable intermediate.
5. Price new partials, residual rereads and register/LDS pressure against the
   complete producer/consumer chain. No speed claim follows from the isolated
   projection's70.133ms or the combined pass's72.066ms.

**GDN pipeline depth is a distinct second investigation.** TensorFold's
`fn_gdn_prefill.cu::chain_kernel` prefetches32 steps and selects64/128 value rows.
The source-backed transfer is staged operand delivery and ownership, not its
BF16 V/output or numerical recurrence. The local four-token pipeline already
overlaps loads. Compare a specific staging change rather than simply unrolling
further; source-level register slots are not compiled VGPR counts. Hipfire's
WY/WMMA and Q8-state routes change arithmetic/state precision and stay separate
candidates. Donor key-head association and local packed head ordering must be
mapped explicitly. The deeper accounting below supersedes a generic
recommendation to copy the donor's 32-step window.

**Q8 decode geometry is later and separately gated.** REF's half-wave and
cooperating-waves-along-K forms differ from LIE's tested independent output-row
wave grouping. Those negative tests do not rule out the K axis. Conversely,
REF's BF16 dot arithmetic cannot replace Q8_0 x Q8_1 integer dots unchanged.
Any new lane/K partition needs complete outputs, asymmetric scales, reduction
and tail checks before model timing. No new AR variant is selected by this
analysis, and the prefill priority remains ahead of this experiment.

**Internal split-K removal is not currently a missing owned-Q8 stage.**
TensorFold's `_b16mm_ks`/`_fp4mm_ks` removes its external partial buffer while
preserving slice fold order. The reached LIE Q8/F16 GEMM already accumulates K
inside its CTA and stores final outputs. There is no equivalent external
`PART[SK,rows,N]` allocation in that path to remove. Audit a library-selected
route separately if a future trace shows such a reduction; do not transplant
the donor's benefit estimate onto the current owned kernel.

### Earlier trials are part of the decision

| Mechanism | Retained outcome | Consequence |
| --- | --- | --- |
| Smaller/retiled/same-area fused SSM tiles | R6/R17/R21 regress original-model PP; launch attribution retained | Do not propose the same geometry as new. |
| Prepare identical F16 SSM weights once | R57 complete operator4.443->5.253ms, +18.219% latency | A wider weight copy is not automatically faster. |
| Feature-owned sliding convolution epilogue | Corrected R67 full arrays pass;4.475->4.997ms, +11.665% latency | Static load-count reduction did not improve the full operator. |
| Q8 independent output-row waves/shared input | R9/R31 negative; R32 isolates grouping and staging penalties | These test output/input ownership, not every K-cooperation policy. |
| Q8 register output rows2/4 | R35b/R36 negative across contexts | Do not repeat as a new donor adaptation. |
| Gufo hipBLASLt F16 and naive double buffering | Negative on its pinned Q4-family experiment | Historical guidance only; neither a current LIE result nor permanent veto. |

### Deeper audit: genuinely floating-point weights and state

The audit includes **F16, BF16 and F32**, separately from Q8. It does not equate
“nonrouted,” “F16 arithmetic” and “unquantized weights.” In particular, the
338.042 ms dense F16-compute family above includes Q8-stored weights.

The retained target/shared AR catalog contains **290 F16, 461 F32 and 2 BF16
tensors**, excluding MTP-only tensors. These are storage counts, not active
parameters, bytes per token or execution-time shares. The complete grouped
inventory is retained in `r91-float-path-deep-audit/floating-weight-coverage.json`
under the evidence directory. Its input catalog hash and original metadata
hash are recorded; no large model file was read or hashed again.

| Floating-point group | Stored tensors | Actual runtime behavior checked |
| --- | ---: | --- |
| HC down/up, including output head | 194 F16 | Native F16 projection, phase-specific up/mix and F32 intermediate/control arithmetic. HC down already has a BK256 specialization. |
| Attention/FFN HC injection | 96 F16 | `device_model.cpp::Mixer` widens each matrix once to F32. Injection is not an overlooked F16 GEMM. |
| HC normalization | 97 F32 | Four-stream F32 residual, grouped norm and F16 publication; MoE boundaries can defer norm. |
| Router/shared gate and SSM alpha/beta | 96 + 72 F32 | Existing `Stack` narrows the stored F32 matrices to F16 once. Actual dispatch uses the resulting device type. This is existing behavior, not a new proposal or proof of losslessness. |
| SSM decay/time parameters, convolution and norm | 72 + 36 + 36 F32 | F32 gate/convolution/recurrence/norm operations. Recurrent state is also F32, but is runtime state rather than another weight tensor. |
| QSA/indexer norms and PLE norms/convolution | 48 + 4 F32 | Normalization and preparation leaves, distinct from their quantized projections. |
| Token embedding and per-layer embedding table | 2 BF16 | Indexed row reads and widening; not a dense read of the entire table per token. |

`DeviceTensor.lie_source_type` retains the original stack type while `type`
controls execution. Therefore a proposal based only on GGUF F32 metadata can
target a kernel that is not actually selected. The CPU audit checks the C17
HC/projection/recurrent selectors; it does not claim that every tensor has
been separately timed on the current R88 build.

The two BF16 tables also have different producers: token embedding is a GPU
gather; the large PLE table uses the bounded C17 row reader and prepared row
cache before GPU consumption. Row readiness, storage waits and GPU kernel
duration need separate attribution. R78's `EmbedKernel` costs only 0.536 ms;
that number does not include all PLE row I/O. KV `cache0` does not disable the
separate model-row cache.

### HC: exact ownership exposes both a possible fusion and a hard guard

At PP2048 the raw up/mix plan uses **three injection parts**, with 256, 256
and 128 live threads. The scalar route uses ten parts. The CPU fixture invokes
the real selectors and checks both; an AR ten-part reduction must not be used
as the prefill design.

The current materialized-norm injection sequence is:

```text
i = 4 * (part * 256 + thread)
dot = 0
for stream = 0..3:
    accumulate weight * normalized_input in the retained compiled FMA order
reduce each wave with XOR offsets 16, 8, 4, 2, 1
fold eight wave partials in ascending order
store this part
consumer folds three parts in ascending order
```

The combine/norm producer distributes its ten float4 register chunks
differently. For a float4 needed by injection thread `j` in stream `s`, the
producer thread is `(j + 128 * s) % 256`. Exhaustive integer enumeration checks
all 2,560 float4 vectors: 1,280 are in the same thread and 1,280 cross waves.
A wave shuffle alone cannot transfer the latter.

One concrete design is to **compute the next mixer's injection partials inside
the current combine/norm**, while keeping the existing F32/half publications:

1. Consume the current injection before reusing its output storage.
2. Compute the current residual and norm with the existing instruction and
   reduction order; publish each already-rounded F32 value to row LDS.
3. Synchronize, then use the exact injection mapping above for each of the
   three parts, including zero contributions from inactive tail lanes.
4. Store all wave partials, synchronize and fold each part in the original
   order. The next `HcMix` consumes those partials instead of relaunching
   the injection consumer.

The proposed staging needs 40,960 bytes for the row and 384 bytes for all
injection wave partials, in addition to producer storage, and two additional
block barriers. This may reduce occupancy or extend register lifetimes.
It removes an 80 MiB normalized-input read per eligible 2048-row boundary;
it retains injection arithmetic and weight reads. Those weights are 160 KiB
unique per matrix and represent 320 MiB of source-level load payload across
2048 rows; cache behavior must be measured.

The first candidate would cover only the materialized-norm boundaries.
R78's materialized injection family totals **20.227 ms across 50 calls**;
not all 50 calls necessarily have an eligible preceding combine. The deferred
injection family adds 18.934 ms, but requires a separate extension and is
**not** part of that first candidate's saving budget. Neither the 39.161 ms
combined family nor all 305.210 ms of HC is an expected gain.

The C17 integration needs a bound next-mixer identity, row count, residual
generation and gamma identity, plus a valid-partials state. It must invalidate
on PLE or steering edits, mismatched scope and cancellation/reuse. A distinct
partial buffer or proven consume-before-overwrite order is required. The same
stream orders numerical work; extra host callbacks do not provide a benefit.
Trace/observation modes keep their existing intermediates or use the fallback.
No new numerical kernel, readiness flag or default has been implemented.

There is also a tempting but incomplete alternative: defer norm after
attention as is already done after MoE. The actual C17 guard requires
`!produce_q8`. `ForwardBody` calls the following FFN `HcMix` with
`produce_q8=true`, so **this is not an existing toggle**. The device deferred
wrapper does not publish the required Q8 activation.

A new deferred-Q8 consumer would avoid an 80 MiB F32 norm store per boundary,
but both consumers must reconstruct normalized values. At source level that
adds 160 MiB of gamma load payload and 83,886,080 scalar multiplies per
2048-row boundary; the gamma itself is only 40 KiB and can be cached.
Furthermore, the deferred code spells `residual * (scale * gamma)` with
explicit rounded multiplies, while the materialized producer has its own
F32 rounding anchor. Algebraic equivalence is not an instruction-level
equivalence proof. This option remains behind the bounded injection design.

The projection-to-HC fusion from Hipfire has another qualification: the
current combine reads `block_out` for all four streams. Its 20 MiB unique
operand represents 80 MiB of source-level loads, potentially served by cache.
Thus “40 MiB eliminated versus 80 MiB added” is a unique-operand lower budget,
not a DRAM verdict. A separate norm would lose register reuse; an exact fused
norm needs a valid cross-tile reduction design. Retain the original
`block_out` observation/steering boundary. No cross-CTA spin barrier is admitted.

### GDN: transfer the pipeline idea, preserve the F32 recurrence

The current selected prefill structure has 48 value heads, 16 key heads,
dimension 128, two 256-thread blocks per value head and four lanes per state
row. Each thread retains 32 state scalars; each layer has 3 MiB F32 state.
It already uses a bank-conflict-aware Q/K LDS layout, two LDS slots and three
register windows in flight.

The loop executes one initial block barrier and one per four-token window.
At PP2048 this is **513 barriers per block**, not two barriers per token.
Generalized delivery windows have this source-level budget:

| Tokens/window | Status | Barriers/block at 2048 | Two-slot LDS bytes | Maximum named operand slots/thread for three windows |
| ---: | --- | ---: | ---: | ---: |
| 4 | Current | 513 | 10,400 | 18 |
| 8 | Design only | 257 | 20,800 | 36 |
| 16 | Design only | 129 | 41,600 | 72 |
| 32 | Design only | 65 | 83,200 | 144 |

These slot counts exclude state and loop temporaries; misc loads are active
only in a subset of threads. They are not compiler VGPR counts or occupancy.
The current static assertions/load ownership require four-token windows.
A larger window needs a new cooperative load mapping, not a constant edit.
Integer tail enumeration covers lengths around each boundary and 2047/2048/2049;
it does not validate device memory accesses or floating-point outputs.

TensorFold's retained `chain_kernel` uses a 32-step **single** LDS buffer with
two barriers per window: 128 barriers at 2048 tokens. Its F32-Q/K form needs
37,120 or 41,216 LDS bytes for 64/128 value rows, not the 83,200 bytes of a
direct enlargement of LIE's two-slot layout. It uses two lanes per state row,
64 state scalars per thread, BF16 V/output and a different key-head ordering
(`head / (value_heads/key_heads)` versus local packed `head % key_heads`).

Its output also dots Q with the updated state. LIE computes the old-state
dot and a precomputed Q/K correction before updating state. Different lane
folds, FMA placement and BF16 stores make a wholesale copy a numerical change.
The first bounded hypothesis is therefore an **eight-token delivery window**,
keeping the local F32 state, DPP reductions, head mapping, recurrence and
output formula. Audit generated registers, LDS, spills and waits before
comparing the complete operator. Do not assume fewer barriers means less time.

R78 separates 83.346 ms in recurrence from 21.907 ms in the GDN epilogue.
The latter consumes a 48 MiB raw buffer per layer at PP2048 and normalizes
128 outputs per head before gating/F16 publication. The two recurrence CTAs
own 64 outputs each, so `__syncthreads` cannot fuse that full norm directly.
Joining ownership would change threads/state pressure and introduce a
per-token reduction. Removing the raw buffer's 96 MiB write/read pair is a
conditional opportunity, not a free saving or part of the first staging test.

### Ranked decision and remaining evidence

| Next design | Why it is worth considering | Required evidence before promotion |
| --- | --- | --- |
| GDN eight-token delivery, prefill only | Targets the historical 83.346 ms F32 recurrence without intentionally changing its arithmetic | Compile/ISA resources; complete output and final-state comparison, tails/chunk boundaries; original-model PP2048/TG128 corpus walk and AR guard. |
| HC norm-to-next-injection, materialized path only | Exact address mapping established; avoids a separate normalized-input read | Next-mixer/state binding, unchanged three-part reduction and rounding; LDS/occupancy; complete chain timing. First-family budget is at most 20.227 ms, not all HC. |
| HC projection/writeback or deferred-Q8 norm | Donors show the mechanism, but the local norm/observation/Q8 contract differs | Full-chain traffic and a correct reduction/publication design first. No direct import or activation. |
| BF16 PLE row readiness | Potential host/storage exposure remains outside tiny embedding-kernel time | Reuse retained row-readiness evidence and correlate current waits; no whole-table GPU copy or new KV-cache assumption. |
| Small F32 norm/activation/cast fusion | Small gains are acceptable if independently positive and no regression | Preserve rounding/observable values; measure complete operator. It follows the larger reached stages. |

The 23 local source bindings and 15 retained donor bindings pass hash checks.
A small C17 executable checks actual dispatch contracts. The ownership/byte
calculations and selected R78 costs are reproducible under
`evidence/q2-ar-prefill-recovery-20261019/r91-float-path-deep-audit/`.
The portable [validation record](validation/q2-floating-path-deep-audit-2026-10-20.json)
pins the evidence. This closes the deeper source/design analysis; it does not
close current-build attribution, GPU numerical qualification or a performance
experiment. No new speed result, kernel import or precision change is claimed.

### Delivery checklist

- [x] Verify retained donor reports and relevant deeper source identities.
- [x] Map reached fixed-path costs to actual local callers, shapes and dtypes.
- [x] Separate existing fusions/reuse from residual opportunities.
- [x] Reconcile prior negative trials and logical intermediate-byte budgets.
- [x] Record phase-specific constraints and numerical/observability gates.
- [x] Complete the floating-weight/runtime-type inventory, residual HC ownership
  and reduction design, and GDN delivery/resource comparison. The viable
  hypotheses and rejected shortcuts are described above; device qualification
  remains open.
- [ ] Bind and re-attribute the selected new hypothesis on the current parent,
  then qualify complete arrays/state and matched whole-model performance.

This is the source-analysis subtask, not a replacement refactoring roadmap or
a declaration that implementation/performance work is complete. Resume the MTP
prefill diagnostic after this owner-prioritized fixed-path work.

## Implementation follow-up: operand delivery and adjacent HC handoff

The source review above is historical. The subsequent implementation keeps
storage formats and the model algorithm unchanged. No donor kernel was copied.
Both hypotheses have C17 admission and explicit HIP qualification entries.

**GDN window8:** named operand slots preserve the original four-lane F32
recurrence and head mapping. The control kernel keeps the parent's1150-instruction
sequence,120VGPR,10,400B LDS and zero scratch/spills. Window8 uses141VGPR,
20,800B LDS and zero scratch/spills; block barriers at PP2048 fall513->257.
The first array-based staging draft spilled112B and was rejected before its
GPU qualification. Complete device comparisons cover32 boundary/tail cases,
two continuations and256 full-array pairs. The independent CPU replay applies
256 single-bit negative controls; the device fixture records64 of its own
checker controls.
The synthetic latency median changes2.13562->2.10723ms (-1.33%).

The original-model R94 comparison uses the unchanged shared-core
`synapse-lie-bench --suite corpus-walk-core`, PP2048/TG128/C1,
physical2K/4K/6K/8K, context capacity262273/YaRN2, cache0 and a temporary exact
checkpoint. Seven saved-reference/warm/ABBA walks produce identical output IDs.
PP changes -0.042%/-0.108%/+0.118%/-0.039% by frontier. This is neutral;
window4 remains the default. Fewer barriers did not establish a model speedup.

**HC combine/next injection:** a stack-scoped, single-use C17 ticket binds
residual, gamma, normalized input, next weights, partial output and row count.
It is consumed on either match or mismatch; no persistent session cache or
extra synchronization is introduced. The engine's old ABI wrappers, deferred
MoE route, observation/steering boundary and decode/MTP paths remain in place.
The candidate applies only to the materialized2048-row hidden2560/streams4/
three-part prefill chain. It retains residual, F32 norm and F16 publication.

The generated parent does **not** accumulate all four outputs in source
`x,y,z,w` order under fast-math. Outputs0..2 seed stream0.y then stream0.x;
output3 uses indices `[7,3,11,15,5,1,9,13,6,2,10,14,4,0,8,12]`, with
`index=4*stream+component`. Explicit RN multiply/FMA operations preserve those
compiled graphs. Two failed component attempts are retained: the first
accidentally specialized runtime hidden/part arguments; the second fixed
normalization but exposed a one-ULP injection difference. Neither was promoted.
The corrected R93c run passes104 full-array pairs and104 negative controls,
including in-place two-step continuation. Complete-chain median is
2.199145->1.738376ms (-20.95% latency), a synthetic component result only.
The fused kernel uses73VGPR/41,472B LDS with no scratch/spill.

The compiled product's ISA audit finds both new entries and passes the skill's
extraction invariants. The source-composition check reconstructs both provider
files exactly from the pinned source and tracked edit recipe. Four host
contracts pass normally and under ASan/UBSan; the CPU accounting reviewer
accepts saved valid records and rejects six independent corruptions.
The R97 original-model traces verify36 GDN-window8 launches and, separately,
48 fused HC launches with separate materialized injection launches50->2.
All34 trace artifacts and external release checks pass. These are launch
attribution results, not profiled throughput gains. The HC unprofiled ABBA
comparison remains the gate for a default change; its result is recorded below.

The subsequent general-default experiment is **not admitted**: R98b has a6K
outlier and R99 reproduces a -2.31% PP change there, despite +0.91%/+0.92%/
+1.16% at2K/4K/8K. All outputs remain identical. All35 device text sections
match R96 exactly, so a changed instruction stream is excluded; the cause of
the later-prefix slowdown is still unproven. The proposed final admission is
restricted by a C17 contract to the **initial full2048-token chunk**; later
prefixes use the native path. Its final qualification is recorded in the
[benchmark report](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/README.md).
No all-context HC promotion or decoded-token speedup is claimed.

R100 confirms that initial-only fusion does not eliminate later-frontier
phase-time regressions. That extra selector was withdrawn. **Neither HC fusion
nor GDN window8 is automatically selected in the delivered build.** R101
verifies native defaults with an unprofiled8K walk and actual launch counts.
Both numerical implementations remain internal opt-in diagnostic variants;
performance admission stays open pending current-stage/host-wait attribution.
The actual2112-byte parent injection function in the fixture is byte-identical
to the function in the qualified product, so the oracle is bound to the real
compiled parent rather than inferred only from source or a synthetic checksum.

### Current-parent attribution follow-up

R102 reuses the delivered numerical modules. A reproduced6K delay closes to
row readiness rather than the post-copy work; four paired kernel/HIP traces
show the HC chain saving approximately14.7ms at each frontier. See the
[phase partition and evidence limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-PHASE-ATTRIBUTION.md).
The full unprofiled admission remains separate; this finding does not rewrite
unprobed historical events or promote a default by subtracting their waits.
Dense F16-compute projections still cost340.383ms in the first current2K
control trace, including Q8-stored weights, and larger paths remain open.

R103 then confirms the unprofiled production comparison with four samples per
mode and no excluded outliers. HC is admitted for gfx1151 ordinary-AR prefill;
R104 proves the automatic launch path on the final product. MTP retains native
selection and GDN8 remains OFF. The [complete admission record](validation/q2-hc-prefill-promotion-2026-10-20.json)
retains the noisy4K distribution and every earlier rejected/mixed experiment.
Larger Q8/F16 projections, HC/GDN ownership, row readiness and AR decode remain
open; the owner performance objective is not complete.


## Proposal reconciliation, including unimplemented mechanisms — October21

This is the detailed inventory behind the existing open fixed-path item in
[the canonical roadmap](REFACTORING-ROADMAP-2026-10-14.md). It does not add a
competing roadmap, renumber its phases or declare the performance goal complete.
P01–P07/N01–N03/R01–R04 refer to the kernel-specialization source-adaptation
study, not completed LIE implementations. Existing typed loaders, paired expert
projections, multi-row support, GDN state residency, mask compaction and reactive
admission are the parent; their existence must not be counted as new work.

| Proposal / phase | What remains to implement or demonstrate | Current limit and next discriminating evidence |
|---|---|---|
| P01 dense Q8/F16/BF16/F32 fragment reuse; prefill and ready-row buckets separately | Broader reached-shape reuse beyond the measured SSM instances; R492 now qualifies actual native-output BK4 execution at64KiB, but its performance remains negative | R158/R160 halve logical input loads but regress complete latency32.406%/65.024%; both excluded. These negatives test this geometry/compiler pair, not all reuse. Fixed-K, output-row grouping, planar SSM and staging also test particular axes. Compare complete operators at actual types, then matched PP2048/TG128. R489 smaller tiles lose99.737/55.952%versus native despite a favorable isolated K-stage ablation. R492native-output compact/register-scale BK2/BK4passes complete arrays/graphs/images/replay but loses10.093/15.542%;keep native,no unchanged retry. R537 separately prepares native-tile alternate-B-LDS lookahead:VGPR220to211,LDS48to64KiB,extra waits,unchanged24GPU/12hostbodies and CPU/sanitizer lifetime tests. R538/R539 complete original numerical/graph/image gates and exact CPU replay pass,but full latency5.161to7.476ms(+44.858%,0/6favorable);private OFF. Original math/barriers remain;no unchanged SSM lifetime retry or model admission for this negative. No automatic dtype conversion or unmeasured hardware ceiling. |
| P02 IQ2 decoded-fragment sharing; repeated expert rows | Reuse reconstructed grid/sign/scale fragments across rows selecting the same expert, rather than repeating decoding | Distinct from table-in-LDS and sign-arithmetic trials. Parent already reuses decoded fragments across its live token tiles. R177/R178 tests a different remaining duplicate inside each wave: exact GPU output, but complete uniform/skew latency+0.989/+1.310%,0/6favorable pairs each; diagnostic only. R534–R536 separately move identical rounded F16 reconstruction to the existing producer. Full mixed48 numerics/FP64/graphs/images and identical saved-array replay pass, but complete latency+8.099/+8.092%,0/12favorable;more LDS is charged and native stays. Fewer static instructions alone do not admit a variant. Wider grouped-vector reuse remains open. |
| P03 native expert panel lookahead | A bounded, demand-backed panel/activation delivery design that removes measured exposed work on the current parent | Raw prefetch, register staging and pingpong already have experiments. R168/R170 distinct adjacent-lane raw-code sharing is exact but slower+5.192%/+2.938%,0/6favorable each; excluded. A next design needs a different exposed dependency/layout. Charge preparation, barriers, spills and complete consumer latency together. |
| P04 routed live-row item policy | Finer selection of full/tail work using real expert-row counts and a shared gate/up/down descriptor map | Grouping, compaction and paired gate/up/SwiGLU already exist. R171–R176 prove isolated Q2 dead-activation-store suppression through actual-model shared-core integration. PP means-0.184/-0.120/+0.029/-0.065%at2/4/6/8K; retain every sample and small6Kpositive, diagnostic only. Wider descriptor policy remains open. Count routing/packing/scatter/combine; preserve weighted slot order. |
| P05 HC projection/writeback and remaining normalized consumers | Remove remaining `block_out`/injection materialization and redundant final-normalization evaluation with an ownership-compatible producer/consumer design | Adjacent norm-to-next-injection is already selected after R103/R104; it does not implement projection/writeback. R197 now qualifies the distinct deferred MoE combine-to-next-injection chain:72 exact arrays,553392 FP64 witnesses,2.217024 to1.909842ms (-13.856%),6/6 favorable. R198/R199 connect and trace the actual shared caller; R200 confirms+0.685..0.748%PP through8K,16/16favorable pairs, exact outputs and unchanged decode dispatch. R201 automatic default has the identical module; R202 normal delivery passes83hashes/26jobs,8/8positive PP pairs(+0.405..0.757%), exact outputs and46normal fused launches. R218/R219 also qualify the exact F32 normalized view. R221/R222 verify actual launches through128K, complete HC faster64/64depths. R224 admits normal automatic delivery:26jobs/83hashes,8/8PPpairs favorable(+1.218..1.510%), original IDs and native decode counts, all small AR guard changes retained. R493rehashes selected R482full8K HCcost1,232.648ms/23.992%;selected MoEproducer306.243ms/5.961%has4final-root instructions versus1in accepted Q8producer. R494shares that exact fold with a private MoEcandidate:6CPU/sanitizer tests,all23normal GPUfunctions exact,VGPR91to77/no spills. R495now passes96full array pairs/737856FP64values,actual32graph arguments,loaded images and exact saved-array CPUreplay/29hashes/external retirement. Complete latency1.815407to1.815697ms(+0.015974%),only2/6pairs improve;no measured benefit,keep selected normalR482,no unchanged retry. Model integration is intentionally not admitted for this negative candidate. R496 prices remaining selected HCdown348.333ms/384calls and prepares a distinct160feature/64token reuse tile with fixedBK128matched control:5CPU/sanitizer tests,selected body/fullmetadata exact,201VGPR/60928LDS/no spills. Logical operand rereads fall53.333%,not measured DRAM/speed. R497now passes all3complete GPU comparisons/arrays/graphs/images and exact independent saved-array replay:reuse versus selected+27.227%,reuse versus matchedBK128+0.934%,BK128 versus selected+27.079%. Keep selected;73hashes/external retirement pass,no unchanged retry or model admission. R498now prepares that diagnostic over the selected MoEproducer:all23normal HC/11parent functions exact,25legacy SSM diagnostic functions/metadata exact,13CPU/sanitizer tests pass. Six private marks retain original math/fourbarriers;R499now passes96full pairs/737856FP64values,33actual graph arguments,32stamp spans,512clock checksums,clock/instrument bounds,34hashes/exact replay/external closure. Expert preparation47.931us is the largest wave interval,not additive model latency. Instrument1.794242to1.717646ms(-4.269%)is not an admitted product gain. R500prepares that clock-free control:original112byte/16argument ABI,no timer/stamps,all11parent functions exact,12CPU/sanitizer tests,distinct ISA2947vs2945packets and no spills. R501now passes96complete arrays/737856FP64values,32actual graph arguments,loaded image,30hashes,exact replay/external closure. Complete operator1.812073to1.704926ms(-5.913%),6/6pairs favorable in both orders. R502now integrates the exact qualified body through the C17 selector and existing numerical entry;12CPU/sanitizer/entry/CMake tests,all23old HC functions/fullmetadata,other35GPU images and old C17 bodies remain exact. Shared bench/server/captured links and optimized core archive ownership verify;failures retained. R503now completes canonical2K..8Kmodel comparison:184actual replacements,26frontiers/24full128-ID vectors,148hashes/exact replay/external closure pass. Observed PP-2.870%/ARguard-1.163%keeps the private build unselected. Separate traced target-4.962%does not explain the unprofiled loss;boundary differences are at most10.330usPP,with no replay/cache/MTP. R504prepares that matched diagnostic:28CPU/sanitizer tests,all24GPUfunctions/metadata and C17archives exact,normal path override-free. R505now passes that matched actual walk:32frontiers/full128-ID vectors,148hashes/exact replay/16loaded HCimages. PP+0.226226%with4/4positive means and6/8favorable pairs,but aggregate pairs oppose;ARguard+0.086293%is not causal. Retain small benefit for full-context/delivery qualification,normalR482 unchanged,R503negatives retained. Actual trace gaps localize to PLEwait/upload before input narrowing;next readiness/HIP API/memcpy correlation before a causal/default decision. Broader projection/writeback and HC plan observability remain open. Preserve observability/steering fallbacks, original rounding/reduction, norm traffic and last readers. Deferred-Q8 norm is a distinct arithmetic/consumer contract, not a safe shortcut. |
| P06 GDN state/operand delivery | A different value/head partition or transposed operand/live-range design preserving the F32 recurrence | Window8 and full-head F16-output fusion are completed neutral/negative experiments. State residency already exists. New work must preserve every state element, continuation and rollback, with complete-chain timing. |
| P07 attention/indexer at long context | Cost-aware query ordering, helper/compute partition, LDS-bank delivery, and reuse of compact masks/keys only across actually identical consumers | Existing residual WMMA, tails/splits and mask-window compaction are retained. Several wave/BLAS/layout variants already ran. Measure preparation plus selected attention; retain exact mask, ranking/ties and empty-split behavior. Short2K attribution cannot rank deep-context work. The saved R267 dispatch audit finds the same score/mark kernels through256K and residual WMMA throughout, including existing late-V specialization; no observed generic fallback after8K. Capacity-sized score grids expose a separate unmeasured prefill-only live-grid axis. See [boundaries and actual dispatches](validation/qwen-selected-dispatch-boundaries-256k-2026-10-24.json). R637–R641 now qualify a distinct wave-owned K staging axis through actual model execution: all eight commands/review/replay pass, 147 hashes and 128 context rows/768 samples verify. Whole-curve PP -0.012633%, late-V interval -0.020709%, both with opposing order signs; private OFF. See the [complete model result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WAVE-MODEL256K-R641.md). This closes the concrete experiment, not broader P07. |
| Native Q8 decode K cooperation | R161–R167 close component,shared caller,model comparison and normal automatic-default admission | Component-1.954%/-2.194%; R164 AR+0.747..0.779%through8K,16/16pairs favorable. Normal R165/R166/R167 uses no diagnostic selector;48actual AR calls,0prefill/MTPcalls,exact outputs/shared binding and24delivery jobs pass. R166 slower timings retained; R167 normal AR28.27,small negative residual delivery cells recorded. Prefill remains native; no new gain claim. |
| Small F32 norm/activation/cast consumers | Fuse a genuinely remaining compatible pass | Existing norm/fusion paths are the baseline. Preserve rounding/observable outputs and measure the full operator; small reproducible gains count. No benefit is inferred from fewer launches. |
| Scalar SSM planar Q8 and encoded PLE cache selection | Current-parent requalification and narrow phase/context policy for retained positives | Historical scalar component has a different current body; R74 cache64K has a positive6K cell but loses other contexts. Neither is a current global default. This PLE cache is separate from automatic KV RAM retention. |
| R01 ready-row variant selection and multi-session one-row collapse | Complete the phase/row-descriptor connection where `ForwardBatch` becomes one row, then bind only qualified native variants | Core scheduling already exists. Preserve session IDs, cancellation and replay; do not make C1 wait for peers. Measure C1 latency and C2–C8 useful-token throughput separately. |
| R02 demand-driven panel readiness | Connect known routed consumers to bounded preparation/credits and reduce the observed data-readiness stalls | R213/R214 bind actual PLE reads to file-page insertion through128K: one pass returns623MiB while inserting16.647GiB cumulatively. R215 excludes the observed weight loader as an eviction source: initial PLE pages survive upload, no DONTNEED. More than99.75%of current missing-page reads were already cold after upload;14.84–18.88%of all requested pages are absent again at exit. Initial cold service and later retention need separate attribution. Runtime allocation/zone, block/blocked/decompression costs and a bounded lossless remedy remain open. Distinct from existing PLE lookahead and buffered I/O. No prediction of unknown experts, untimed future-input prewarming or unlimited expansion. Charge preparation, memory, useful/expanded bytes and cache interference. |
| R03 GPU/NPU completion banks | Generation-bound submit/collect/last-consumer retirement for an explicitly qualified partition | Proposal only; terminal errors must release waits without publishing outputs/state. Requires an actual transport/coherence contract and silicon qualification first. |
| R04 scratch lifetime and fairness | Audit remaining phase-local/panel credit return and safe reconsideration points | Resource ownership/fair scheduling already exists. Demonstrate a remaining live-range or readiness deficit before changing policy; test held outputs, cancellation and peer progress. No claim of preempting a running kernel. |
| N01 original-Q8 NPU arithmetic | Native-code group-scaled accumulation preserving scale placement | Source proposal, no admitted implementation. Include integer-range, per-group rounding and transfer/consumer cost; emulator or object compilation cannot establish silicon speed. |
| N02 IQ2/Q2 NPU adapters | Decode original grid/sign/affine values into bounded native tiles without new weight choices | Source proposal; preserve IQ2 scale boundaries and Q2 minimum correction/logical640 versus stored768. Exact-code and lossy activation alternatives are separate contracts; no silent requantization. |
| N03 disjoint GPU/NPU partition | Split independent full-reduction outputs and directly consume generation-bound banks | Source proposal. Measure GPU-only/NPU-only/co-run including fill/drain, shared DRAM contention and memory budget; neither devices' advertised bandwidth nor isolated GEMM latency predicts the result. |

Implementation priority remains the largest current reached fixed-path cost,
with dense operand work and HC projection/writeback first design candidates;
expert-chain work remains material and is not excluded by its Q2 label. This is
an ordering of investigation, not a promised speedup or permission to combine
several changes into one causal experiment. Re-price the current stage before
starting the next isolated candidate.

R213/R214 close two diagnostic windows inside R02, not the family. The current
order is bounded lossless file-read delivery/residency, dominant P01/P05 dense
and HC numerical work, current sustained ordinary-AR Q8/HC attribution, then
the P07 long-context indexer/attention partition. The latter grows45.716 to
335.822ms in the retained2K/128K profile. Readiness repair alone cannot supply
the desired numerical speedup; another broad thread/prefetch increase is not
justified by the observed cache amplification. This table still contains16open
families; native Q8 K cooperation is already admitted and does not count as
a seventeenth. R215 additionally separates initial cold pages from runtime
turnover and excludes the observed loader-eviction hypothesis. It closes no
proposal family and provides no new numerical/default gain. Do not remove
the inactive fallback or prewarm future benchmark input outside its timer.
[Actual-file attribution, all depths and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md#13-r215-separates-upload-initial-cache-state-and-later-residency-loss).

Separate open acceptance work: new-composition256K and C1–C8 qualification,
current Mini/Core-19 task behavior, remaining PP/readiness tails and MTP prompt
KV catch-up. The historical R88 AR/MTP256K curve exists; it does not qualify
later compositions automatically. MTP optimization remains paused by the owner.
Automatic C17 buffered row I/O is already promoted by R135/R136, while the
underlying filesystem/scheduling contribution to all readiness tails is not
fully explained.

R138/R140 now requalify the historical SSM group4 candidate on the current
parent: exact component arrays, component aggregate-1.942% with3/6wins and
strong order interaction; matched original-model PP changes
-0.118/+0.040/-0.101/+0.037% at2/4/6/8K. It remains a retained diagnostic,
not an unimplemented proposal or an admitted speedup. Native default unchanged.
[Full evidence and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID-ORDER.md).


R141/R142 add and qualify one concrete P01 load-layout axis: eight original
Q8blocks grouped as a272-byte local scale/code panel, unchanged total bytes,
geometry and arithmetic. Exhaustive bit packing, complete arrays and FP64 pass;
complete SSM latency increases2.205% with3/6order-dependent positive pairs.
The diagnostic is retained, without a model mirror or default change. This is
now a measured experiment, not an unimplemented panel8 proposal; broader
multirow/fragment reuse and HC consumer-boundary work remain open.
[Detailed result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PANEL8.md).


R143–R145 implement a distinct remaining HC producer boundary: the original
F16 down epilogue now has a diagnostic SiLU/narrow publication variant, keeping
activatedF32 and exact RN-half output. Explicit register rounds prevent a
compiler mixed-half FMA from bypassing the original F32 boundary; the initial
failure is retained.120fullarray pairs,216FP64 witnesses,6.79M independent half
rounds and actual3-vs1graph selection pass. Complete synthetic operator latency
improves1.861%,11/12pairs favorable. This positive component is retained for
actual-caller integration and whole-model qualification, not rejected as too
small and not claimed as a1.861% PP gain. R146/R147 subsequently implement the
diagnostic actual caller with C17 semantic gating:32model jobs,exact output
IDs,384correct API calls per walk and77hashes pass. Large intermittent PP
stalls in both modes leave its whole-model gain inconclusive. Keep the positive
component and diagnostic; device-launch attribution and production admission
remain open. It does not implement the larger HC
projection/writeback fusion or alter scalar decode/MTP. [Evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-CHAIN.md).


### Current phase re-attribution and actual HC launch — R149/R150

A link-only C17 probe build preserves the full qualified GPU module. Four
host-probed walks and two separate original-model2K/PP2048/TG1 rocprof traces
pass18jobs, exact witnesses,66hashes and independent replay. The candidate
actually replaces96native down+96SiLU+96half-narrow launches with96fused calls;
all other prefill counts are unchanged. Its complete chain is82.271->81.582ms
in this single diagnostic pair, not a reliable whole-model throughput delta.

The control's current GPU sums are routed/preparation377.482ms,denseF16compute
340.501ms,HC289.195ms,GDN123.667ms,attention/indexer43.475ms andnarrowQ8dense
42.592ms. Stored formats remain distinct from compute types. Largest exact
variants are stackedQ8/F16 SSM148.997ms/36calls,Q2down147.747ms/48calls and
wideIQ2136.769ms/48calls. These new numbers belong to this current diagnostic,
not a retrospective rewrite of R78. No measured bandwidth/occupancy ceiling.

One same-frontier4K+472.128ms host episode localizes to+482.216ms row readiness,
with+660.359MiB owned-process physical reads; after-copy work is9.994ms shorter.
This identifies that waiting interval, not the exact file/syscall or every past
stall. At8K,a74.217ms late-ready event accompanies only0.914MiB extra reads, so
physical-read count alone is not a universal cause. Host partitions and GPU
union/gap sums close independently with no cross-clock alignment assumption.

This closes the actual HC launch gate and updates the next cost ranking. Keep
component/actual-chain savings for final admission; broader dense/expert work,
current readiness-tail resource policy and the overall targets remain open.
[Full report](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LAUNCH-READINESS.md).


### Normal producer-epilogue admission — R151–R154

The HC-down/SiLU/half proposal is now implemented and qualified in the normal
shared executor, scoped to gfx1151 ordinary2048-row prefill. Decode and MTP
remain native.38model jobs,116hashes, exact output/cache witnesses, actual
default AR/MTP launch/exclusion traces and independent replay/retirement pass.
Observed PP+0.109%at6K/+0.251%at8K has4/4favorable adjacent pairs at both;
2K is inconclusive. The small positive is retained without a minimum-gain veto.
R152's stale copied C17 observer object is preserved as a failed qualification;
R153 verifies the corrected actual archive order and linker selection before
R154. This closes this producer epilogue, not larger HC writeback/projection,
dense/expert delivery, long-context/HTTP composition or readiness-tail policy.
[Product evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PRODUCT.md).


### Current-input delivery lifetime — R155/R156

A distinct P01 delivery-budget trial preserves native weight lookahead but
moves B input loads from next-stage register lookahead to current LDS commit.
It does not increase tile reuse or change format/geometry/math. VGPR220->212
and fewer static instructions do not translate to speed: complete SSM latency
4.418->4.984ms(+12.810%),0/6favorable pairs. Exact full arrays,FP64,graph/tail
checks,21hashes and independent full CPU replay/external retirement pass.
The diagnostic remains excluded;22ordinary device and9public host functions
are byte-identical, with no model selector. The current reached symbol is
matched in full against R154 to avoid a sliding-epilogue sibling collision.
Broader useful-output/fragment reuse was still unimplemented at R156;
R157–R160 below measure one such design with native input lookahead.
This is not a veto on every pipeline,
phase or model, and adds no PP/TG claim.
[Evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-LIFETIME.md).

### Larger useful-feature reuse — R157–R160

The reached stacked SSM candidate doubles useful features per input tile at
unchanged per-thread logical accumulators and original ordered K16 arithmetic.
Source input-load payload halves; weight payload remains equal. BM512/BK1 and
sixteen waves use40KiB LDS, two output cohorts and more K-loop barriers. These
are source budgets, not measured DRAM traffic, occupancy or a bandwidth ceiling.

R158's compiler scheduling anchor removes initial private scratch but increases
complete latency32.406%,0/6favorable pairs. R159/R160 separately bind the exact
original unfenced numerical image with a bounded32B/thread private frame;
complete latency increases65.024%,0/6. Both pass full numerical/FP64/graph/tail
checks,21hashes, full independent CPU replay and external closure. The normal
22device/9public host functions are exact and no model selector is added.

This implementation is measured negative, not an unimplemented proposal.
Broader fragment reuse, actual device/compiler support for an81920-byte LDS
larger-stage alternative, Q2-down/IQ2 decoded delivery and HC projection remain
open. The chosen64KiB design budget does not establish a hardware limit.
Selected R153 and MTP pause are unchanged.
[Evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-FEATURE-REUSE.md).

### Two-wave original Q8 product transport — R161/R162

The current paired-IQ2 body already reuses decoded A fragments across its live
token tiles; that baseline mechanism must not be counted as a new P02 proposal.
Broader cross-CTA reuse still needs a distinct lifetime/traffic design.
R161/R162 instead implement the open decode K-cooperation axis: producer waves
split individual original products, then wave zero preserves each original
ten-step FMA chain and32lane butterfly. No partial-sum reassociation or new
encoding. Both exact reached shapes improve complete operator latency by
1.954%/2.194%,12/12pairs each; full arrays/FP64/graph/refusal checks,20hashes,
independent full CPU replay and external retirement pass.

Retain this small positive. No actual model selector is added yet: the current
ordinary_decode argument reaches the output head but not the stacked-input
Dense calls. Session semantics must reach both LinearAttention and Attention;
otherwise an apparently connected candidate remains unused. Actual launch,
prefill/MTP exclusion, shared-core binding and canonical AR PP2048/TG128 guards
are next, before automatic admission. No model tok/s gain is claimed.
[Evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-COOPERATIVE.md).

R163/R164 subsequently close that actual-caller gap. Explicit ordinary,
non-MTP/non-speculative semantics reach both stacked inputs; C17 observes
route10 only for the exact decode roles. Base/native-MTP source variants and
the rebuilt batch caller retain their existing behavior. All1233parent GPU
bodies remain exact,plus the qualified new body. Bench/server share common
archives/module.39model jobs,126hashes,13host snapshots,identical CPU replay
and external release pass; actual48AR launches replace48native calls, with
zero new prefill/MTP calls. Canonical PP2048/TG128 walks improve AR0.747–0.779%
at2/4/6/8K,16/16pairs favorable; PP-0.065..+0.062% overlaps. This closes the
diagnostic actual-model qualification,not the normal-default delivery gate.
The full decode trace delta closes across target,other kernels and gaps with
zero residual. Keep the small positive; do not call the remaining default
merely compiled or repeat the full comparison for unchanged code.
[Actual-model evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-MODEL.md).


R165/R166/R167 subsequently close the normal-default delivery gate for this
Q8 route. The normal gfx1151 compile enables the qualified capability with the
diagnostic option OFF. All1234GPU bodies and1037kernel metadata dictionaries
match; C17 ownership and common bench/server archives/module match. R166
passes8selection/output/MTP jobs but records lower unprofiled AR22.40..26.43.
Promotion was withheld until a fresh R167 ABBA compared the qualified diagnostic
and normal builds. Its16jobs/review/hash replay/external closure pass; normal
AR is28.27through8K. Diagnostic PP also suffers intermittent delays, while small
negative normal-versus-diagnostic6K/8K AR and8K PP cells remain recorded. This
supports delivery of the prior positive,not a second speedup or a cause claim
for the readiness tails. Larger P01/P02/P03 mechanisms remain open.
[Normal-default evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-PRODUCT.md).


R168/R170 close one additional P03 code-delivery experiment without closing P03.
The current reached Q2-down profile is146.037ms/48calls. Adjacent lanes load the
same original32code bytes; disjoint16byte fetch plus DPP exchange halves the
source code requests,with unchanged scales/affine/WMMA/outputs. Hardware duplicate
coalescing/cache traffic is unmeasured. Exact outputs/graphs pass,all42selected
parent GPU bodies/metadata remain identical,VGPR96->97/no private storage.
Complete operator latency increases5.192%uniform and2.938%skew,0/6favorable each.
The isolated candidate remains unselected; no original-model run or throughput
promotion follows.20hashes,full local array/witness replay and external closure
pass. Source-load reduction is not a sufficient optimization verdict.
A separate P04 dead-activation-fragment staging gap was still unimplemented at
R170; the later qualification below keeps it separate from this rejected
raw-code transport.
[Q2 delivery evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PAIR-LOAD.md).

R333 prepares a separate current scaled-Q2 palette-fragment comparison, not
another paired raw-code fetch. The actual R329 parent costs151.556532ms/48calls.
Each half-wave reconstructs one K16 palette fragment and exchanges its rounded
bits. All42parent bodies/ABI/resources stay exact; six normal/sanitizer CPU
checks pass. Static2641->2660packets,96->97VGPR,38->40SGPR and0private expose
the exchange/register cost despite v_perm64->32. The prepared independent
array/FP64/function/image reviewer rejects47CPU injected faults and preserves
all six retained numerical helper bodies. The later R333 scope passes33full
bit-identical arrays/1056FP64/three changed-input graphs/112refusals and actual
function/grid/HSA-image checks,27hashes/exact CPU replay/external closure.
Complete operator latency+0.297%uniform/+0.159%skew with order interaction;
source-level reconstruction reduction is not a measured speedup. This exact
instance stays private without a model caller, not a broader P03 veto. The
IQ2 R178 negative and historical packed-Q2 per-value-FMA mechanism remain
recorded as different contracts.
[Preparation and complete result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-HALF-FRAGMENT.md).


R171–R174 implement that separate P04 staging-only mechanism.2993CPU liveness
configurations bind all retained readers/writers and disjoint reached epilogue
scratch. Common C17 eligibility preserves the older paired-code entry. Candidate
retains96VGPR/38SGPR/18560LDS/0private and all42selected parent device bodies.
33fullarraypairs/1056FP64/3graphs/112refusals/nonpadded/zero checks pass in both
8call and64call windows,20hashes perrun/full local replay/external closure.
All43GPU bodies/ABI metadata are identical between measurement cohorts.
Uniform means+0.066%/+0.029%,skew-0.172%/-0.068%; pair-position effects remain
larger than the means. No model/default selector yet. The small signal is
retained for explicit ordinary non-MTP shared-caller and actual-model canonical
comparison,not discarded for magnitude or promoted from component timing.
[Q2 store-liveness evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-LIVE-ACT.md).


R175 closes the source/build part of P04 ordinary non-MTP prefill integration:
explicit session semantics, common C17 exact2048row/shape gate, preserved native
MTP/batch/decode defaults across four signatures,normal/sanitizer checks,1234
intact parent GPU bodies plus the qualified component,identical shared bench/
server fatbin. Diagnostic disabled by default; actual-model corpus comparison
and launch/MTP-exclusion proof remain open before normal admission.
[Integration evidence](validation/qwen-q2-live-act-model-integration-2026-10-21.json).


R176 completes the isolated P04 store-only model gate:8matched walks through8K,
39total jobs,48actual prefill launches,48native/0candidate MTP calls,exact IDs,
126hashes/local replay/external release. PP means-0.184/-0.120/+0.029/-0.065%
at2/4/6/8K. The small6K positive and allpairs remain retained; no stable
full-envelope benefit established,so no normal promotion or artificial context
selector. Selected R165 remains unchanged. This closes the isolated mechanism,
not broader P04 grouping/descriptor design or other pending proposals.
[Model comparison](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-LIVE-ACT-MODEL.md).


The unchanged R176 control trace re-attributes100%of current2K kernel time:
routed/preparation378.530ms(30.549%),denseF16compute over original stored
formats341.367ms(27.550%),HC290.924ms(23.479%),GDN123.726ms(9.985%).
Concrete Q8/F16SSMin149.279,Q2down147.699,wideIQ2136.803ms remain top variants.
P01 prepared expanded-F16 SSM operand is already the R57 negative(+18.219%);
it is not a new open implementation. A next decoded-fragment or writeback
proposal must name a different actual-reader/consumer mechanism. No achieved
DRAM/occupancy ceiling is inferred from logical source loads or these traces.


R177 implements a separate within-wave IQ2 F16-replica delivery diagnostic,
not new reuse across live prefill token tiles (already in the parent) or
separate waves (their rows differ). Half-waves reconstruct opposite K16 halves
and exchange rounded words at unchanged compact LDS and accumulation. CPU
source/grid/sign/C17 checks and linked42parent-body preservation pass. F16FMA
32->16,but total instructions1686->1718. Subsequent R178 device qualification
passes30full logical pairs,960FP64witnesses,3graph replays,110refusals and exact
local replay. Complete uniform/skew latency+0.989/+1.310%,0/6favorable pairs
each; no model selector/default promotion. Original P02
repeated-expert grouped-vector reuse remains distinct and open.
[Diagnostic report](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-HALFWAVE.md).

### Direction audit — October21

The latest negative IQ2 result is useful qualification,not evidence that the
overall optimization strategy is sufficient. The current R176 retained-parent
PP2048 trace classifies100%of summed kernel time: routed/preparation30.549%,
dense F16-compute27.550%,HC23.479%,GDN9.985%,attention/indexer3.475%,narrow
Q8dense3.442%,remaining families1.519%. F16 compute does not identify stored
weight type. These are attribution shares,not roofline or attainable savings.

Concrete gaps in the optimization process and acceptance remain:

- **Resource cause:** current-family DRAM/cache transactions,issue/wait behavior
  and achieved residency are not established by the existing trace. Static
  VGPR/LDS or fewer source loads are insufficient. Validate available .157
  profiler counters with a known-work control before interpreting them. If
  counters are unavailable/invalid, retain that failure and design a controlled
  reuse/dependency discriminator; do not turn missing data into a bandwidth
  ceiling. The existing legacy calibration source is reference only: no remote
  compilation/installation or uncalibrated all-zero counter acceptance.
  The later selected-AR audit now prices the large prepared projection
  operands: 5.254 GB fixed and 0.715 GB routed at ten active expert slots, covering
  88.385% of cold-step kernel time. It confirms existing HC four-stream input
  reuse and GDN state residency; these must not be proposed as new work.
  Actual traffic, remaining intermediates and steady replay are still open.
- **Critical-path scope:** whole producer/preparation/consumer chains and exposed
  host readiness still matter. Existing fused MoE and norm/injection paths are
  already the baseline. F32 normalized values have real raw mix/inject readers.
  A naive block-output writeback can add a residual reread. Preserve the actual
  observation/steering boundary and close per-stage deltas against total time.
- **Search breadth:** P01–P07 remain larger mechanisms,not a series of closed
  families because individual layout/staging variants failed. Preserve stored
  values and algorithm requirements; require exact bits where the contract
  requires them. A separately specified accumulation contract needs numerical,
  state and task-quality assessment rather than automatic rejection or silent
  relaxation. No such arithmetic change is admitted by this audit.
- **Delivery coverage:** the selected composition still needs its own256K,
  C1–C8 and current task-quality qualification. Old curves and component arrays
  do not establish these. Ordinary AR and prefill select independently; MTP
  optimization remains paused. Historical readiness outliers stay retained.
- **Precision baseline:** source inspection confirms that the selected loader
  already narrows original F32 router/shared-gate and SSM alpha/beta stacks to
  F16. This was counted in the operand budget, not newly introduced or proved
  lossless. R187/R188 now establish that CPU F16 round-trip changes 24,873 of
  71,884,800 original values; 734 become zero. All original weights in these
  168 tensors are exactly BF16-representable, giving a lossless storage
  possibility without granting BF16 activation/arithmetic changes. Actual
  device consumption and model-quality impact remain open. F32 accumulation
  and equality against an already narrowed parent cannot
  establish original-F32 equivalence. Optimize layout/reuse/delivery while
  preserving the declared arithmetic contract; introduce no further narrowing.
  R189 evaluates the owner's exponent-packing proposal on the original values:
  base plus integer differences, no reordering or fraction rounding. All words
  reconstruct exactly; 256-value blocks cost 113,572,608 bytes with offsets,
  descriptors and 16-byte alignment, 21.004% below exact BF16 for this subset.
  No GPU reader or timing is qualified. The existing BF16 matrix route narrows
  activations as well, so storage and compute contracts must be separated.
  [Precision boundary](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/RESOURCE-DIAGNOSIS.md#precision-boundary-existing-preparation-is-not-a-losslessness-proof).

The latest matched R1762K control1665.401PP would need about27.59%less phase
time to reach2300PP at the same physical2048tokens. This is arithmetic on that
measurement,not a proven hardware ceiling. Removing two terminal HC barriers
does not plausibly close the broad target by itself. R179 therefore prepares
only a bounded [HC stage-retirement diagnostic](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-RETIRE.md),
with source/CPU/static gates and no GPU/default admission. It stays behind the
dominant-family resource diagnosis rather than becoming the next GPU run just
because it compiles. Small genuine gains still count after matched qualification.

Next work is to establish target counter availability/validity and bind the
chosen discriminator to the actual reached high-cost shapes. Keep source,
built,selected,launched and measured states distinct. This audit changes the
ordering of remaining work; it closes no P01–P07/R01–R04/N01–N03 family.

R180 reads the actual .157 installed counter definitions without a GPU context,
stage or model read. The YAML has64explicit gfx1151 metric names and80generic
gfx11 names; these counts do not prove live collection support. Two concrete
instrumentation contracts matter: `FETCH_SIZE` is expressed in KiB, and the
gfx1151 `LDSBankConflict` definition uses `SQC_LDS_BANK_CONFLICT` divided by
`SQC_LDS_IDX_ACTIVE`,not the older `SQ_LDS_BANK_CONFLICT` spelling. The generic
`ALUStalledByLDS` entry lacks an explicit gfx1151 definition. Do not assume its
availability. The known-wave source control produces512waves per dispatch;
the next runtime check must validate actual counts,not merely CSV existence.
This read-only intake identifies no bottleneck or speed gain. Registry still
shows the R178 release and empty KFD at this point; no future admission follows.
[Direction/capability record](validation/qwen-resource-direction-audit-2026-10-21.json).

R181/R183 now separate successful known-work calibration from an unsuccessful
model-resource diagnosis. R181 verifies the scalar LDS discriminator, complete
outputs and expected wave counts; its original remote reviewer failure is
preserved alongside the corrected CPU replay. The unchanged selected model
then produces 312 counter records covering 54.898% of prior traced prefill
time. Collection, loaded-module identity and exact local replay pass.

The raw-instance audit finds 305 consecutive records with identical LDS
numerator/denominator in one of 20 serialized components, following seven
records with 20 nonzero active components. Two wave counts violate launch
geometry. Model LDS interpretation is therefore unqualified for all six
instances despite successful CSV/JSON aggregate checks. The actual resource
cause remains open; neither the ratio nor the calibrated scalar controls prove
a model bank-conflict bottleneck. No new throughput claim or product change.
[Resource diagnosis](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/RESOURCE-DIAGNOSIS.md).

The next discriminator must address this observation or use fixed-operand,
complete-operator dependency/reuse evidence independent of these counters.
Do not spend the next window on the small pending HC variant or an undirected
geometry sweep. This leaves P01–P07 and the broader acceptance gates open,
without discarding qualified small gains already selected.

The October21 owner direction check keeps the following order within these
existing items:

1. The bounded counter discriminator prepared as R184 now runs as R191:
   full outputs pass but both controls lose LDS counts immediately after an
   idle gap. Retain this instrument limitation. R192 then qualifies the
   independent SSM timer/output/marker-cost instrument. Repairing the profiler
   indefinitely is not the optimization objective.
2. Select one distinct complete-operator mechanism in the dominant reached
   dense/expert/HC paths. Price stored weights, reconstructed fragments,
   intermediate traffic and repeated reads at the actual shape. Use fixed
   operands to distinguish the proposed cause. Existing negative tile/staging
   results constrain that design; they do not close P01/P02/P05.
3. Reconcile component and phase time before promotion. Keep prefill and
   ordinary AR selection independent, including their different active-row
   envelopes. Preserve small demonstrated gains and every slower sample.
4. Qualify the resulting composition through the unchanged shared-core
   PP2048/TG128 corpus walk, then the already-open long-context, cache,
   C1–C8, HTTP and task-quality boundaries. A cache hit that avoids prefill
   work is a serving result, not faster evaluation of the same prompt tokens.

The main outstanding omission is causal resource attribution, followed by
current-composition acceptance coverage. Kernel-name counts, static register
counts and a completed experiment ledger do not close either gap. Ordinary
AR needs its own causal diagnosis; the short-prefill table cannot
be reused to rank decode or deep-context attention. MTP optimization remains
paused. [R184 preparation](validation/qwen-lds-gap-preparation-2026-10-21.json).

The saved selected-R165 ordinary-AR trace is now independently classified:
Q8 dense/vocabulary50.622%, HC20.368%, routed experts14.004%, small F16-compute
projections5.454%. All1,473dispatches/36names and phase totals reconcile with
the frozen R166 review. This is one profiled step at2K, not sustained TG128 or
long-context evidence. A9.554121ms trace gap remains unattributed; it is not
automatically removable reactive latency. Exact-source/neighborhood/host-count
replay now resolves the Q8 role aliases and prices all327 target Q8 tensors:
3,822,796,800 logical encoded weight bytes per step, not DRAM transactions.
The generic output kernel costs2.665693ms for SSM,0.887738ms for attention,
0.459593ms for shared down and0.039999ms for PLE value. Other Q8 roles remain
separate in the record. The cold first step is not steady graph replay:
two gaps around the first routed-input preparation and IQ2 call contribute
5.908136ms. Their cause remains unproven. Distinguish eager/capture/replay before
changing sustained reactive policy. This closes cost/payload attribution,
not resource causality or a performance family.
[AR attribution](validation/qwen-selected-ar-attribution-2026-10-21.json).

R185 advances the second item locally while .157 is unreachable. The native
SSM projection contains both matrix work and a convolution/store epilogue;
its 12.0475% kernel-time share does not attribute those internal costs. A private
three-marker instance now reuses the actual body and full-array qualification
harness. All normal parent bodies, metadata and public entries remain exact.
The markers add registers and store waits, so independent clock calibration,
full device outputs and matched complete-operator perturbation are still
required. No latency, resource cause or default change is claimed. This is
preparation inside the existing diagnosis item, not another completed family
or a new performance variant.
[R185 preparation](validation/qwen-ssm-stage-preparation-2026-10-21.json).

R192 now closes those device gates: clock slope error at most0.443%,22 exact
full-array pairs,44 FP64 witnesses,48 timed-array comparisons and three graph
replays pass. Markers add2.071% mean complete-operator time, within frozen
instrument limits; every individual delta is retained. The observed loop
interval is longer than issued epilogue work, without resolving memory/stall
causality. The next isolated comparison reduces simultaneous A-row fragments
at the native shape/global lookahead, explicitly pricing repeated B LDS reads.
This remains an unselected hypothesis until code, output and complete-operator
qualification. [R192 result](validation/qwen-ssm-stage-qualification-2026-10-21.json).

R194 now measures that specific tradeoff. The native GPU bodies remain exact;
the private candidate lowers VGPR220 to216 but adds64 static LDS vector loads.
Full-array/FP64/graph qualification passes, while complete-operator time rises
4.774652 to5.115276ms (+7.134%), with0/6 improving pairs. It stays unselected.
This rules out this row-serial fragment policy at the tested shape; it does
not establish an occupancy/bandwidth ceiling or close the broader P01/P02/P05
mechanisms. R193's invalid-binding fault and its corrected pre-launch CPU gate
are retained. [Result](validation/qwen-ssm-row-serial-qualification-2026-10-21.json).

R203/R204 test a distinct remaining P05 HC up/mix cooperation boundary. The
two K16 chains now publish to separate LDS planes before a single barrier;
consumers retain the native rounded sum. Global traffic and242VGPR stay
unchanged; static barriers26->18,LDS24576->33280bytes,zero scratch. All42native
bodies/metadata remain exact. Each window preserves108full-array pairs,
576FP64witnesses,16captured kernel bindings,six graph replays and96timed checks.
The first timing has a sign-changing order interaction; R204 warms each arm
equally and lengthens the event window with the identical numerical module.
Complete raw-Q8 latency0.953432->0.937063ms(-1.717%),deferred-F16
0.933150->0.919434ms(-1.470%),6/6favorable pairs each. The positive component
is retained for actual shared-caller integration and model qualification,
without a new default or PP/TG claim. Projection/writeback, broader descriptors,
remaining dense/routed work and the overall targets remain open.
[Samples and next gate](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MIX-PARALLEL.md).


R205 completes the shared bench/server diagnostic caller for those two qualified
HC publication modes, with unchanged injection reuse and C17 stage identities.
All1235parent GPU bodies/1233metadata stay exact; two added body/ABI pairs match
R204. Default remains OFF. R207 performs the original-model path comparison at
64depths2K..128K in2Ksteps using canonical PP2048/chunk2048/TG128,C1AR: two
predeclared full-walk warmups,four measured ABBA walks,two separate TG1 traces.
R206 stopped before admission/GPU on a fixture-only timing macro; its preserved
failure does not change model binaries. The complete R207 result follows;
the16open proposal rows above remain.

R207 now completes that128K experiment:512jobs,94hashes,all output IDs and exact
per-depth launch/delta checks pass. The target HC chain is faster at all64depths
(1.773–3.471ms saved), but E2E PP has37positive/27negative cells;55observed
ranges overlap. Default remains OFF; the positive component is retained.
At16–32K,1.3–1.9seconds of trace span are not kernel intervals. Their largest
gap consistently brackets HC combine and PLE narrowing; the source caller waits
for rows and uploads them there. Existing R02/readiness/P05 delivery is now the
next discriminator: C17 submitted/ready/read/cache data plus wait/upload/API
intervals before assigning a CPU/I/O/DMA cause. Attention compute alone does not
explain the low-throughput cells. No new variant or phase is invented, and the
16proposal rows stay open. [All64cells and receipts](validation/qwen-hc-mix-parallel-128k-2026-10-21.json).


R208 now localizes the exposed PLE interval on the unchanged current module.
Across32 diagnostic points2K..32K,99.4521% of the sum of the measured dependency
gaps precedes row readiness. CPU memcpy0.9466–1.2548ms and GPU-copy0.3162–1.1509ms
are much smaller; reader service5.207–1270.300ms varies between identical-input
processes. This refines existing R02/readiness work; the next discriminator is
reader I/O/conversion/scheduling, not a new upload or attention variant. Preserve
all slow samples. Same native output IDs and launch counts,38hashes and external
closure pass. The frozen reviewer/launcher1 remains retained; corrected offline
actual-symbol/async-copy association closes all32 gap partitions. No throughput,
quality,default or phase-wide claim, and the16 open proposal rows stay open.
[Full evidence](validation/qwen-ple-dependency-2026-10-21.json).

R209 completes the next attribution subtask with32 original-model jobs and
unchanged numerical modules: actual read-interval union covers99.9703% of
summed reader service,while BF16 conversion overlaps reads and accounts for
only a few ms of union per point. Frozen review,CPU replay,42hashes and external
retirement pass. Sampled PLE extents remain compressed128KiB regions; exact
row-address planning through128K shows roughly32K distinct rows across31K
geometric regions per2K chunk. Source/history audit retains the old RANDOM
negative and its distinct DIRECT/synthetic scope; no removed enabled fix is
demonstrated. Existing row-cache hits are~0.3%,but most rows are first-in-prompt,
so retention alone cannot cure cold reads. Filesystem service,asynchronous
decompression and scheduling remain distinct unmeasured components inside the
read path. Existing R02/P05 continues with bounded cache/issue/readiness work
and matched PP2048/TG128 checks; no new family,default or throughput claim.
The16proposal rows remain open. [Deep audit and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-SERVICE.md).


R210 now implements the bounded cache-first hypothesis in the existing R02/PLE
reader scope. Existing BF16/160 hits are decoded before sorted misses publish;
capacity, output bits and complete numerical module stay identical. Six focused
CPU checks plus six sanitizer checks, shared bench/server binding and frozen
runner/checker controls pass. The canonical all64-depth128K PP2048/TG128 ABBA
comparison now completes512jobs,80hashes,exact native IDs,independent review/
CPU replay and external retirement. Separate observers count submission cost.
Hits increase0.347->0.588%,but PP37positive/27negative and AR18positive/46negative
depth cells retain default OFF. All samples stay; no fitted context selector
or proposal-family closure. [Complete record](validation/qwen-row-cache-first-2026-10-22.json).

The October22 offline deep audit narrows the next design: all32 readers are
inside `pread` for92.559%of summed service, so increasing worker count is not
justified as a cure for an unfilled queue. The exact address replay suggests
sorted replacement favors later3-gram tables although89.813%of128K prior-prompt
reuse belongs to2-gram tables. This is a serial policy model, not observed live
cache residency. Same-budget cache-first saves only0.242percentage points of
reads in that model; R210 measures complete PP/AR and submission separately,
corroborating small hit reuse without qualifying a global throughput benefit.
Resolve device/filesystem/decompression service and price retention policy in
existing R02/PLE scope. Keep large GPU families and growing long-context
attention/indexer as distinct P01/P02/P05/P07 priorities; no new family or
hardware ceiling is claimed. [Complete analysis and all per-depth data](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md).

The same audit now checks2048 historical TG128 AR steps plus128 current-module
TG1 steps through128K. Established historical replay is dominated by Q8
dense/vocabulary16.912ms and HC6.703ms at2K;99.824%of internal gap time is
between nodes sharing one graph launch. Repeated per-kernel C callbacks are
therefore not a supported explanation for that trace structure. After-token
runtime buffers remain accounted separately, not attributed to model math.
The current module confirms Q8/HC dominance and attention growth1.123->2.532ms
from2K to128K, but TG1 cannot qualify sustained replay. Refine existing
P01/P05/P07 and R02 priorities; do not add another proposal family, relabel
historical negatives as universal vetoes, or claim a DRAM ceiling. All16open
families and separate current-composition/task-quality gates remain.

R211 completes the direct file-page residency discriminator in the same R02
item. Two identical original-Qwen-Q2 diagnostic walks cover all 64 depths to
128K: 128 jobs, native IDs, frozen review/CPU replay, 34 hashes and external
closure pass. Of 4,082,350 reads, 1,309,591 of the 1,309,593 calls lasting at
least 1 ms observe a missing page immediately before the read. At 128K,
resident median reads take 0.320–0.330 us versus 2.477–2.686 ms for absent pages;
the actual consumer waits 1.548–1.580 s for readiness. Mean reads in flight is
31.814 of the existing 32-worker pool. All 128 service partitions close.

This measures the filesystem page cache, not the encoded-row cache or KV RAM
policy. No payload is prefaulted or evicted; production objects and HIP module
stay unchanged. Sampling is a racy observation and changes scheduling; TG1
rates, resource counters and parallel call-time sums are not qualified PP/AR
or physical-bandwidth measurements. Device, decompression, page-lock and
readahead work inside slow reads remain unresolved. The next bounded R02
intervention is current-parent buffered NORMAL versus RANDOM advice with full
consumer accounting and matched PP2048/TG128. Historical DIRECT/synthetic
negatives cannot replace that comparison. No family closes; all 16 open rows,
independent Q8/HC/attention priorities and composition/task gates remain.
[R211 report, all depths and receipts](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-RESIDENCY-128K.md).

R212 completes that buffered NORMAL/RANDOM intervention, with actual startup
advice/descriptor verification and identical full numerical modules. All512jobs,
85hashes, frozen/replayed review and external closure pass. PP27positive/
37negative and AR8positive/56negative cells retain NORMAL as default. The26
entirely favorable PP ranges are retained, including32K+51.994% and64K+37.594%;
128K regresses32.493%. No threshold is fitted to this single corpus/history.
Separate observers have almost identical row-cache hits but very different
readiness histories. They do not causally explain another pass's timings.

The source/frontier audit confirms all512jobs add one2048-token chunk. Existing
core lookahead cannot prepare a later request before it is submitted. Useful
PLE payload stays about10.25MB at both2K and128K; at128K it touches33,993pages
and31,458geometric128KiB bins. Those spans are not measured device bytes.
Only18.694%of128K rows appeared in earlier prompt chunks, so unlimited prior
retention would not remove most first reads. Next R02 work must discriminate
actual missing-page service before another retention/issue-width intervention.
Keep independent numerical Q8/HC and deep attention priorities. All16families
remain open; this one experiment is closed. [R212 full analysis and results](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-RANDOM-BUFFERED-128K.md).

R216 tests a concrete R02 delivery candidate after R215 separates initial cold
pages from loader effects. The existing bounded C17 pool changes32to64 only
for the private BF16/160 default-reader qualification; decode-sized16-row
requests do not become64reads. A full32-worker software queue does not prove
SSD bandwidth saturation. Same executable and numerical module, full128K
PP2048/TG128 ABBA, separate observation and explicit lifecycle/resource checks.
R216 completes all 512 jobs, independent review/replay, 85 hashes and external
retirement. PP means improve 61/64 contexts, including +27.712% at 128K;
2/4/6K means regress and the 2K pairs reverse sharply. All favorable cells,
small AR guard losses and slow samples remain retained. Default stays at 32
readers until a service-aware policy is qualified; an 8K threshold fitted to
this corpus is not justified. Reader-owned cost is +262,912 bytes, excluding
thread stacks. This closes one comparison, not R02 or any of the 16 proposal
families, and does not replace P01/P05/P07 numerical priorities.
[Full results](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PARALLELISM-128K.md).

R217 advances existing P05 with an exact F32 normalized-view producer/consumer
prototype. It keeps the existing F16 down input and native down/SiLU while
removing only the intermediate F32 normalization store at the 48 Q8-publishing
boundaries. The consumer reconstructs the original F32 multiply tree from
residual, gamma and stored scales. All 44 native device functions/resources
remain identical; three local CTests, sanitizer binding checks and 20 review
negative controls pass. Synthetic GPU numerical and complete three-kernel
timing gates are pending. No model selection, reduced precision, default
promotion or family closure is implied. Tracing and stale-view lifetime
fallbacks remain mandatory for any later actual-model integration. R217 then
fails at the first up/mix output despite exact producer/down publications;
its failed numerical gate and independent release remain retained. R218 tests
explicit reconstructed F32 round boundaries under fast-math, with a concrete
reassociation-discriminating CPU fixture and improved unequal-array retention.
No timing or model promotion is inferred from that local correction.

R218 then passes the complete numerical gate: 120 GPU-output pairs and 15
separately labelled CPU normalized reconstructions, 2.59 GB compared, five
graph replays and 462,900 independent F32 witnesses. Complete-chain PP2048
latency is 3.644056 to 3.300989 ms (−9.414%), 6/6 favorable measured pairs;
all 20 hashes, saved-array CPU replay and external retirement pass. This
qualifies the component, not the model selector. Shared C17 view/half-cache
ownership, tracing/steering fallbacks, actual bench/server integration and
matched model PP/AR remain required. No precision reduction or family closure.
[Full component record](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW.md).

R219 moves those exact bodies into production numerical entries and qualifies
the actual shared F16 scratch alias: 120 exact pairs, 20 hashes, independent
replay/release and −12.073% complete-chain latency, 6/6 favorable. R220 builds
the shared C17 one-use lifetime gate and bench/server caller, with native
decode/MTP/batch/trace/steering fallbacks. Eight normal/sanitized CTests and four
source signatures pass; all 32 original loaded modules retain body/ABI/resource
multisets and only the two qualified bodies are added. Full original-model
PP2048/TG128 and launch proof are the next gate; default remains OFF. This
advances P05, without replacing its remaining observability work or closing
any of the 16 families. Long-context attention and reader-service policy remain
independent priorities.

R221 verifies the actual original-model P05 consumer: +1.165..1.490% PP at
2/4/6/8K, 8/8 favorable pairs, exact native output IDs and unchanged decode
dispatch. All 26 jobs, 83 hashes, frozen/local CPU review and external release
pass. The 48 actual producer/down/mixer triplets improve −8.980%; they explain
85.354% of the total profiled kernel delta, whose complete named ledger closes.
Retain this positive phase-specific result. Full 128K comparison against the
unchanged R201 host executable and normal automatic delivery remain required;
no context threshold or new task family is introduced. Other P05 work and all
16 broader families stay open.
[Actual-model table and proof](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-MODEL8K.md).

### P05 normalized-view delivery checkpoint — October22

This checklist tracks the current P05 slice without renumbering or closing the
broader proposal families:

- [x] Exact complete producer/down/mix arrays, corner cases and graph reuse;
  preserve the failed R217 rounding gate and corrected R218/R219 evidence.
- [x] Production numerical entries, shared C17 one-use/half-stage ownership,
  actual shared bench/server caller and all loaded native-body invariants.
- [x] R221 original-model PP2048/TG128 through8K:8/8 favorable pairs, native
  output IDs,48actual new triplets and a closed profile-delta ledger.
- [x] R223 normal automatic caller built locally; no private environment lookup,
  identical entire numerical module, normal/sanitized and source gates passed.
- [x] R222 full128K original R201 versus R220 comparison:512jobs,83hashes,
  identical replay/release; complete target faster64/64depths. All51positive/
  13negative PP and48positive/16negative AR cells remain retained.
- [x] R224 normal-build actual model launch/guard and automatic delivery admitted:
  26jobs,83hashes,8/8favorable PPpairs, exact outputs and48actual new prefill
  triplets. The normal shared caller uses no private HC environment selector.
- [ ] Remaining P05 projection/writeback and shared plan observability work.
  R02 service-aware readers, dominant P01 dense paths and P07 long attention
  remain separate existing priorities; no family is closed by this slice.

R324 prepares a separate normalized-row ownership experiment over the selected
MoE-to-next-injection fusion. The current R322 profile attributes83.213280ms
to46 actual parent calls. Even streams retain rounded F32 values in registers;
odd streams still publish through LDS. The locally compiled private candidate
uses20992 versus41472 LDS bytes,91 versus92 VGPR, zero scratch and the same
four barriers, but2945 versus2833 static instruction packets. All21 native HC bodies
remain exact, and seven focused CPU checks pass including sanitizers, full
coordinate/tail mapping and rejecting reviewer controls. Numerical GPU gates,
changed-input graph/module binding, component timing and any model admission
remain pending after R323. This is a data-delivery hypothesis, not an occupancy
or speed result. The prepared fixture now uses actual router513 stride and
rejects257 substitution, retaining the historical257 default in old fixtures;
the entire numerical image is unchanged. Global boundary payload is336068608
bytes/call at2048rows, unchanged by register-even delivery. The vocabulary
weight-payload proxy is not a measured DRAM ceiling or an HC speed limit.
[Private preparation and remaining gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-REGISTER-EVEN-PREPARATION.md).

R325 subsequently completes the numerical/component gate:96 exact full-array
pairs,737856FP64 values, three changed-input graphs, actual function/HSA binding,
27hashes and independent full raw-array CPU replay pass. Complete operator
1.934437->1.797384ms(-7.084919%),6/6favorable pairs, no discarded samples.
Independent external retirement passes. This positive remains a component
result; shared original-model caller/launch and matched model performance are
next, with the normal model selector still unchanged.
[Component measurements and raw timings](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-REGISTER-EVEN.md).

R328/R329 subsequently bind the identical body to one shared model caller.
All1238 existing device bodies/resources remain exact. Actual46new HC calls,
all other dispatches/native outputs/HSA images,26frontiers/148hashes, exact CPU
replay and external closure pass. PP means+0.612/+0.373/+0.334/+0.452%at2/4/6/8K;
five favorable pairs and three negatives retained. The target diagnostic
83.039686->76.433652ms is separate from throughput. AR guard means are all
-0.085..-0.122%, with five negative/three positive adjacent pairs. R330 shows
the host caller ABI/code differs, so unchanged GPU dispatch cannot establish
zero CPU cost. Causality is unproven; keep HC private OFF pending balanced
native/private-OFF/private-ON confirmation and envelope/default admission.
[Model timings and retained guards](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EVEN-MODEL8K.md).

Current register-even delivery gates within the existing P05 item:

- [x] R325 complete numerical arrays/FP64, changed-input graphs and component timing.
- [x] R328 shared model binding, exact native/new device bodies and caller-scope checks.
- [x] R329 actual normal/ON launch, physical/output/image witnesses and matched8K PP/TG.
- [x] R330 read-only host-code difference audit; no direct CPU timing conclusion.
- [x] R331 balanced normal/private-OFF/private-ON comparison: all22commands/
  85frontiers/357hashes, frozen review/exact CPU replay/external closure pass.
  Same-artifact HC PP+0.166..0.379%; total PP+0.010..0.203%,14positive/10negative
  blocks retained. R329's uniform negative AR pattern is not reproduced:
  total-0.0377..+0.0322%,12positive/12negative blocks. This is no direct CPU
  timing proof. [All arms and contrasts](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-THREE-ARM8K.md).
- [x] Complete the supported-context PP/AR measurement, R332:768frontiers,
  114hashes, frozen review/exact CPU replay/external retirement pass. PP
  1356.167to1358.255(+0.154%),AR guard+0.045%.117positive/11negative means;
  first adjacent pair127/128positive, second122/128negative. Retain the128K
  loss-0.882% and every raw observation; depths are not independent repeats.
  [Every context and both process pairs](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EVEN-MODEL256K.md).
- [ ] Connect the useful HC component/small model mean to the normal shared
  caller with explicit measured-context eligibility, then verify actual
  normal module/launch/model/AR delivery. No threshold is fitted around a
  slower cell. Keep private OFF until that gate; normal IQ2 wide remains ON.

R222 closes the full128K comparison above. The complete HC target reduces
10.844884to9.786310s across64separate TG1depths(-9.761%), and all64per-depth
kernel-delta ledgers close. Large unprofiled PP means are confounded by process/
page history: the2Kcontrol itself ranges796.366to1633.784t/s. This is not a
24–34%kernel gain or a context threshold. Small AR losses, including-0.0374%
at8K, are kept for the normal R224 guard. Normal automatic delivery, broader
P05 observability/writeback, R02service policy and all16families remain open.
[Full128K result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-128K.md).

R224 closes the normalized-view delivery checklist above. Normal automatic
selection improves PP1633.644to1658.307t/s at2K and1496.051to1516.999at8K;
all8pairs are favorable, with disjoint observed PP ranges. AR stays around
27.7t/s with mixed-sign adjacent pairs and overlapping ranges; the small6K
negative mean remains visible. All26jobs,83hashes, identical replay and external
closure pass. Actual48new prefill triplets and zero new decode launches prove
normal selection, without a private environment override. The selected normal
R223 retains the identical qualified numerical module and all earlier admitted
compatible optimizations. The original R201 reference is preserved. This closes
one P05 slice, not the16family objective, and supplies the new control for the
next R02/P01/P07work. No new precision conversion or fabricated bandwidth limit.
[Normal admission and raw data](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-NORMAL.md).

R225 prepares the next service-aware candidate inside the existing R02 scope.
A whole-pool 32/64 credit limit reacts to a slow completed eight-read batch with
eligible backlog; only the exact32768-row gather may expand, once per ticket.
No context threshold is fitted to R216. Demand wins queued priority before
credit checking, and cancellation returns only actually issued credits. Small
nonmatching requests retain the32initial ceiling. Resident64thread stacks are
additional resources, not hidden by the allocation budget. Clock failure alone
cannot trigger expansion. Wall time includes read/decode/scheduling and is not
an isolated device-service measurement or a justified optimal1ms threshold.
22normal+22sanitized CPU checks pass; normal flag-zero code/relocations, ABI2,
all numerical bodies/module and retained R223 products are unchanged. Private
bench/server and separate readiness-observer clients are prepared. R226 has
subsequently admitted the frozen full128K comparison with normal R223 as its
immutable control; performance/review/closure are pending. No production default
change or performance admission yet. All16families remain open.
[Preparation, failures and selected-stage attribution](validation/qwen-row-service-credits-preparation-2026-10-22.json).

R227 refreshes the existing P01/P05/P07 attribution without another GPU run.
All327original Q8descriptors, actual normal R224 shapes/calls and hardware wave
geometry reconcile to the entire reached Q8stage. Current stacked inputs already
use the admitted2-wave Kcooperation; HC has97down/up pairs, not48. Logical
payload rates are not physical traffic/saturation/ceilings or candidate vetoes.
The hash-bound same-module R222 trace is kept distinct from normal-host rates:
at128Kattention/indexer334.284ms comprises217.259WMMA,85.430F32/F16scores,
31.285exactmark and0.309identifiedother leaves. All64depths and signed deltas
close. Static exact-body metadata for15hot entries shows no reported spills or
private scratch; large VGPR/LDSalone does not identify the latency cause.
This closes one saved-data audit, not an optimization family, a new algorithm
or the separately running R226 service-credit comparison. The16rows above,
independent numerical/readiness priorities and all task/composition gates stay.
[Current ledger and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-STAGE-LEDGER.md).

R226 closes the service-triggered R02candidate with512jobs,89hashes, identical
frozen/replayed review and external strong retirement/release. Policy expands
64/64gathers in all candidate processes; global peak64, returned credits0and
clock failures0are verified. PP29positive/35negative means and AR49positive/
15negative means all remain, including12both-pair PPwins and38ARwins. Broad
prefill losses include21entirely lower ranges;128K+12.141%has crossingpairs.
The private experiment is retained without automatic promotion or a fitted
context threshold. A separately qualified AR/service policy may retain a real
benefit; this is no permanent algorithm veto and no minimum-gain cutoff.
Normal R223/32readers remains selected, with its exact numerical module intact.
Independent numerical P01/P05and P07long-context work remains next; all16families
stay open. [Full results/limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-SERVICE-CREDITS-128K.md).

### P05 balanced HC-down tile checkpoint — October 22

- [x] Bind the current native HC-down object; preserve its two GPU functions and resources.
- [x] Prove feature/token tile ownership, source bounds and tail stores on CPU.
- [x] Qualify private 32-feature/64-token tile with full F32/F16 arrays, FP64 witnesses, negative controls and changed-input graph replays.
- [x] Measure the complete operator at PP2048: 0.760351 → 0.833165 ms (+9.576%), 0/12 favorable pairs; retain all samples.
- [x] Replay saved arrays independently, verify 20 artifact hashes and strong closure/release.
- [ ] Qualify another numerical/delivery improvement in P01/P05; do not promote this losing tile.
- [ ] Complete remaining long-context P07 and qualified R02 service policy work.

This closes one private experiment. All 16 original proposal families remain
open, MTP optimization stays paused, and the normal R223 product is unchanged.
[Exact scope and evidence](validation/qwen-hc-down-balanced-tile-2026-10-22.json).

### P05 stage-width result and P07 next boundary — October 22

- [x] R229 private BK128/one-buffer instance preserves exact native arithmetic, output tile and graph route.
- [x] Full numerical review, independent saved-array replay, 20 hashes and external release pass.
- [x] Retain all 12 negative timing pairs: 0.745701 → 0.911832 ms (+22.279%). Keep selected normal R223.
- [x] Reconcile actual indexer score grids: 512 query rows in 3024 prefill calls, one query in 768 decode calls, not 131072/256 query rows from raw work-item counts.
- [x] Confirm scorer types and existing reuse: F32 queries/scores, F16 pooled keys, one key reused over four heads. Q8 is a separate projection.
- [x] Implement one private P07 key-reuse instance across two adjacent queries, preserving each native F32 tree and causal boundary; native singleton decode stays separate.
- [x] Audit actual code objects/resources and prove pair/row/key ownership; R232 captures the actual loaded images and matches frozen hashes.
- [x] Qualify full score arrays and stable top-k masks, odd/tail/budget/empty boundaries, changed-input graph replay, rejecting oracles and complete score+mark latency. R231 fixture stream race is fixed in R232 with identical device function bytes. Independent replay/25hashes/external closure pass.
- [x] R233 integrates one owned HIP/C17 implementation shared by component fixture, diagnostic bench and diagnostic server; all1237native device occurrences remain intact. Nine CPU/source/sanitizer checks pass.
- [x] R234 requalifies the exact model object with full arrays, independent replay,25hashes and external closure. Benefits remain at8K/32K;128K stays negative.
- [x] Collect original-model PP2048/TG128 through128K and qualify actual new/native launches, exact output witnesses, unchanged decode counts and loaded images. R236 retains its thermal failure; separately closed R238 completes attribution without repeating throughput. End-to-end performance admission is not implied.
- [ ] Resolve current delivery/readiness variability and the retained ordinary-AR timing losses with a matched model comparison; native dispatch counts do not establish unchanged throughput.
- [ ] Promote only the accepted model envelope into normal delivery and verify it against the selected R223 product; retain the original path elsewhere.

This is the next mechanism in existing P07, not an added roadmap family or
performance claim. Remaining P01/P05/R02 and all16families stay open; MTPpaused.
[HC stage result](validation/qwen-hc-down-stage128-2026-10-22.json).
[Indexer source/trace preparation](validation/qwen-indexer-query-pair-preparation-2026-10-22.json).

R232 closes the component qualification only: complete score+mark latency
improves33.571%at8K and12.449%at32K(12/12favorable pairs each), but loses
5.211%at128K(0/12). Preserve the positive contexts and the native long-context
path. A shared C17 phase/position selector and actual-model PP2048/TG128
qualification remain unchecked above; no unmeasured crossover, model gain,
global default or family completion follows.
[Full arrays/timing validation](validation/qwen-indexer-query-pair-2026-10-22.json).

R233/R234 extend implementation and component evidence to the exact shared
model object without admitting the model hypothesis. Its internal selector
tests ordinary2048-row prefill at8K..32K and keeps all unqualified routes
native; the interval remains an actual-model hypothesis. A separately frozen
128K comparison is still required. The original R231 failure, rebuilt batch
consumer after the C++ signature change, native functions and both component
timing histories remain retained.
[Shared-owner component](validation/qwen-indexer-query-pair-shared-2026-10-22.json).

R236 is the active same-binary original-model comparison for that unchecked
gate: two full128K warmups, four PP2048/TG128 ABBA walks and two separate TG1
profiles. It does not promote the8K..32K hypothesis before complete review,
actual module/launch evidence and independent closure. R235 was withdrawn
before admission after its local stage-inventory check failed.

R237 prepares a distinct register-representation axis locally: original F16
keys become exact F32 register values once, while uniform query delivery,
F32 arithmetic/tree and native mark remain unchanged. Against the qualified
paired-query control, VGPR180to164,0LDS/private/spills, identical16wide key
loads/64uniform query loads and768fused+256initial-product terms are static
observations only. The original singleton scorer is not this control. Exact
linked-body binding and masked fixture preflight pass; full numerical and
timing qualification remain unrun. No model default or family is closed.
[Private static preparation](validation/qwen-indexer-float-carry-static-2026-10-22.json).

R294 closes the local qualification-preparation gap for that same R237 axis.
The old static comparison was correctly paired-versus-carry, but its prepared
GPU executable compared native-versus-carry; timing that pair alone would mix
query reuse and conversion. The shared fixture now retains three distinct
scorers and the same original mark function. It reports native/paired/carry
comparisons separately, with balanced execution order and full output arrays
through256K. The native complete image matches the current full numerical
module; renamed carry instructions/resources match R237 exactly. Ten focused
CPU/source/sanitizer checks pass. The initial sandbox LSan failure is retained
and its three tests pass outside ptrace without disabling leak detection.
No GPU run/default/admission follows from this local preparation; R293 remains
the only active window. Full numerical/timing qualification and model-envelope
acceptance above are still open.
[Three-arm preparation and logical byte accounting](validation/qwen-indexer-float-carry256k-preparation-2026-10-24.json).

R295's execution method is now locally checked against that unchanged fixture:
the exact stage bundle, masked identity and staged independent-review imports
pass with 29 negative controls; 18 non-scope keeper functions remain identical to
R234. This is an unadmitted scope template. Its freezer requires R293's final
strong/release/external receipts and exact CPU replay before binding the new
predecessor. Full arrays remain hash-bound remotely and receive complete CPU
replay; all 56 timing rounds are retained separately for the three comparisons.
GPU numerical/timing qualification and model admission remain open.
[Pending execution method](validation/qwen-indexer-float-carry-window-preparation-2026-10-24.json).

R295 now closes that component gate, after R293 release. All three arms,
24 numeric cases,3 graph replays,1008 timed full-array comparisons and exact
CPU replay pass;29artifact hashes and external retirement verify. Exact carry
beats native in12/12rounds at each depth: complete score+mark latency changes
-36.320%at8K,-20.332%at32K,-6.172%at128K,-2.579%at256K. Paired-only remains
+4.926%/+8.891%slower at128K/256K, so those controls are retained separately.
- [x] Qualify the exact carry axis with native and paired controls through256K.
- [x] R296 binds the tested carry body to the shared C17 selector and both clients; exact instructions/resources, native module preservation, source/binding/sanitizer checks pass.
- [ ] Measure original-model PP2048/TG128 and actual dispatch through256K before normal admission.
No lossy key/query conversion, model speedup or family closure is inferred.
[Three-arm result and all56rounds](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-FLOAT-CARRY256K.md).
[Shared C17/HIP integration and private OFF/ON products](validation/qwen-indexer-carry-shared-integration-2026-10-24.json).

R297 freezes the remaining model comparison with the same qualified binary
OFF/ON and unchanged normal row reader: two full256K warmups, four canonical
PP2048/TG128 ABBA walks and two separate TG1 full256K traces. All eight synthetic
CPU parser cases and64 negative controls pass; no model result follows from
that preparation. Actual loaded images, native output vectors, selected
score/mark launch geometry and complete kernel delta closure are required.
The model-measurement/admission checkbox above remains open until this window
and its independent review and external retirement complete.
[Frozen scope and method checks](validation/qwen-indexer-carry-model256k-plan-2026-10-24.json).

R297 subsequently stops after its complete native256K warmup: the post-main
checker wrongly requires the disabled carry module. The failed exit1 and all26
verified artifacts remain; external retirement passes. No candidate or ABBA
result exists. R298 corrects only the host image scope, native for OFF and
native+carry for ON, with four normal/sanitized CTests and byte-identical whole
numerical fatbins for both clients. The actual-model comparison checkbox stays
open. No unused kernel is preloaded to satisfy the checker, no old result is
converted to PASS, and no phase or context is promoted from this host fix.
[Failure and correction](validation/qwen-indexer-image-scope-fix-2026-10-24.json).

R299 freezes the corrected complete model comparison against R297's exact
retirement receipts, without changing the numerical fatbin or C17 owner. The
complete eight-case CPU method fixture and72 rejection controls pass, including
required native/carry image checks for each arm. Two full256K warmups, four
PP2048/TG128 ABBA walks and two separate TG1 profiles remain required; previous
throughput is not reused. The model-measurement and normal-admission boxes stay
open pending actual execution, independent review and external retirement.
[R299 exact scope and method checks](validation/qwen-indexer-carry-model256k-r299-plan-2026-10-24.json).

R236/R238 now close the model numerical/launch evidence in that checklist.
R236 all six unprofiled walks pass their complete validation, but its candidate
profile stops at98.125Cagainst frozen98C; actual exit1and79verified artifacts
remain. R238's two new profiles use the standing100Cowner bound and pass128jobs,
43hashes, identical CPU replay, exact loaded images and external release.
No throughput is repeated or discarded. All624selected launches and64count/
delta ledgers verify; complete score+mark is faster13/13selected contexts,
-35.044..-14.043%,summed-21.563%. NormalR223 is not replaced: selected PP
2positive/11negative and AR0positive/13negative cells remain, with large
unselected-path changes and inter-kernel intervals not explained by scorer
compute. Readiness/copy/host attribution and a controlled model/AR delivery
gate remain open. This closes no family or objective and does not make the
unmeasured R237carry a promoted variant.
[All samples, profile ledgers and scope statuses](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-PAIR-MODEL128K.md).

The October24 saved-data extension now verifies P07's cost at eight native
R267 regions through256K:13,236 raw dispatches,56 artifact hashes,complete
symbol/stage sums and six rejection controls. At the observed192K..256K depths,
attention/indexer is the largest GPU family. Residual-WMMA remains near217ms
from128Kto256K; score+mark grows117.464to231.386ms. Its depth-dependent work
remains after a readiness remedy, and is not a blanket generic-kernel fallback.
The current paired-query128K negative and unmeasured R237 register-carry option
retain their original statuses. Closing R293's R02 comparison comes first;
subsequent P07 work must price and qualify the long-context score+mark path,
not transfer the positive8K/32K component envelope. No checklist item above or
proposal family is closed by this attribution.
[Eight regions and exact signed-cost closure](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-STAGE-LEDGER.md#native-module-diagnostic-extension-through256k--october24).

### R02 decompression discriminator checkpoint — October22

- [x] Reuse existing copy/read-service/filemap evidence; do not repeat the already qualified copy-versus-readiness diagnosis.
- [x] Discover the actual same-boot kernel callback signature and metadata layout without attachment or model payload access.
- [x] Build a separate bounded C17/CO-RE observer with identity/range filtering, scheduled-CPU accounting, root drop and FD-only lifetime.
- [x] Pass focused CTest, independent malformed/empty/foreign-identity controls, actual CLI refusals and ASan/UBSan/LSan. Retain the sandbox LSan failure.
- [x] Qualify private compressed target/decoy files, full byte reads, cold/warm and wrong-device controls, independent saved-data replay and external PID/group/program/link retirement. Retain r1's pre-collector filename failure; r3 drains every frame before teardown.
- [x] R240 qualifies the Btrfs root identity gate before model use: v2 records/filter require the actual root object ID; wrong-root and wrong-device captures remain empty and exit1. Twelve full private byte reads, independent replay and nine owned-link/program retirements pass; r1 CLI refusal remains retained.
- [x] R242 binds the root-qualified observer to current R223 numerical-module read-service frames through128K:192jobs, exact frozen/local review,58hashes and external owned-process/BPF retirement pass. Original first attempts remain failed; private-file timings are not substituted for model measurements.
- [ ] Separate callback CPU/off-CPU from initial I/O, workspace and memory-reclaim waits. Keep activity without a measured causal association unassigned.
- [ ] Implement and admit a bounded lossless remedy with preparation/memory/interference costs and matched PP2048/TG128/ordinary-AR checks.

R283 adds a privately qualified pread64/scheduler observer to the still-open
wait-attribution item. It records one owned TGID/file/root/range, complete CPU/
off-CPU accounting and observed wakeup/blocking stacks. Four private CPU-file
captures, exact replay,24hashes and external16link/program retirement pass.
The original vfs_read zero-entry failure stays retained. This is instrument
qualification only; model association and the lossless remedy remain open.
The saved fast/slow controls have identical64input/output vectors but50.919s
more prefill, with0.078s decode delta. Capacity, observer and file history
still confound that historical comparison; Btrfs-only causation is unproven.
[Scope and source identities](validation/qwen-read-wait-private-2026-10-24.json).

R283's subsequent32-reader qualification corrects observer preemption and
stack-ID collisions; all five wire-v3 private captures pass, with29 verified
hashes. R284's first-model observer failure remains retained. R285 then
completes64 original-model frontiers, but the full frozen review exits1 on
hidden symbols. Strict offline replay also rejects13 unmatched wrapper reads
at6K/10K. A separate partial analysis verifies62 complete associations and
keeps those two contexts incomplete. No full qualification is promoted.

- [x] R285 associates the read/wait records completely at62 frontiers, including8K,16K,32K,64K and128K; retain13 unmatched calls at6K/10K and both failed reviews.
- [x] Localize the observed8K-to10K step in the same instrumented run: prefill+681.618ms, explicit core wait+676.206ms, PLE service+675.611ms. This is diagnostic timing, not an uninstrumented gain or proof of a compression-only cause.
- [ ] Resolve the13-call capture discrepancy and obtain trustworthy symbols before claiming full model wait-attribution qualification.
- [ ] Attribute the dominant pre-wakeup suspension to its upstream completion/residency mechanism; preserve initial I/O, compressed-page completion and reclaim as distinct hypotheses.

The saved-data burst audit excludes service-boundary clipping for all13 calls.
Their missing wrapper FD/offset/CPU identities prevent independent filter
reconstruction; preserve this observation debt without changing inference or
the failed reviews. The R287 remedy comparison proceeds without this observer.
[CPU audit](validation/qwen-read-wait-missing-bursts-2026-10-24.json).

- [x] R288 adds explicit entry-selection outcomes, per-program pre-filter recursion-miss accounting and FD/offset/CPU identities to the private observers, with backward v3/R209 decoding. Four normal/four sanitizer CTests pass. Five same-boot private-file captures reconcile all 16,387 concurrent reads and 3 single-reader reads; 34 hashes, independent replay and external retirement of 20 programs/links pass. Registry unchanged; no model/GPU work or speed claim. [Source and qualification](validation/qwen-read-wait-accounting-2026-10-24.json).
- [x] R289 recovers bounded main-kernel symbols from the matching installed ELF, GNU build ID/BTF and all 53,846 ftrace/mcount relocation witnesses; independent binutils verifies 131 names/137 ranges. All 31 original hashes and raw stack identities reverify. The dominant stack is a `PG_locked` page wait in `filemap_read.cold`: 99.996274% of summed read suspension, not a prefill wall-time share. Forty outside-kernel PCs remain explicitly unresolved, totaling 9.901 ms of summed suspension; no module/JIT name is guessed. Sixteen parser cases and five normal/five sanitizer CTests pass. [Saved-data attribution, all 64 rows and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-SYMBOLS-128K.md).
- [x] R290 binds the v4 observer and full-identity wrapper to the actual normal reader worker and its pthread_create caller; all79 parent link inputs and the complete GPU module match. Eight original-model frontiers and native output witnesses pass. The observer fails with1,507 pre-filter missed invocations,46,544 nested-entry errors and7 unclosed selected frames; full review does not run. All28 hashes and external retirement pass. [Failure, independent native checks and all8 instrumented rows](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-MODEL16K.md).
- [x] R291 privately qualifies the actual x86 syscall-function entry/return boundary and raw wakeup callback with both program and kernel-hook miss counters. All262,150 selected calls independently match; five captures,34hashes,20CTests and external retirement pass. R1/r2 failed wakeup counts1,952/158 remain retained. [Exact source/products, replay and failures](validation/qwen-read-wait-function-2026-10-24.json).
- [x] R292 establishes complete actual-read association with the R291 observer for eight original-model frontiers2K..16K:255,240 prefill calls,270,387 total captured calls, zero program/hook misses or recorder errors,34 verified hashes, unchanged native output witnesses, independent chronological replay and external retirement. This execution has11.912–14.398ms row service and no observed page-lock stack; it does not reproduce or explain the historical long stall. [All rows and exact limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-QUALIFIED16K.md). R285's13 unrecorded calls cannot be recovered retrospectively; upstream completion/history attribution and remedy admission remain open.

At128K, all wrapper/syscall reads match and the core waits1520.558ms for
PLE within3029.459ms instrumented prefill. Post-wakeup dispatch is small in
the matched reader-duration sums; sums overlap across32 readers and are not
wall-time shares. The existing dense/HC/routed/WMMA dispatch audit rules out
a blanket8K fallback in the saved same-module trace. R02's lossless remedy,
normal model comparison and P07 long-context specialization remain open.
All31 R285 hashes and independent external retirement pass; normalR223 stays
selected. No new model run is needed to reanalyze this saved capture.
[All64 points, failures and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-MODEL128K.md).

R286 advances the existing bounded lossless remedy instead of repeating the
reader-count/cache-size/RANDOM comparisons. The private C17 reader issues the
existing eight-row group together through io_uring, preserving32 userspace
readers, exact conversion and single-row dispatch. Maximum logical issue width
is256 across32 rings; each ring limits its bounded kernel fallback pool to1.
This adds kernel worker and ring costs; it is not a free concurrency claim.

- [x] Implement the private current-request batch and checked buffer retirement;22normal/22ASan-UBSan-LSan cases pass, including reverse completions, short reads, faults, cancellation and failed-close retry.
- [x] Verify the actual `.157` buffered compressed-file path: four CPU cases pass,8encoded extents/file,0/241resident pages before reading,32-ring selection and349184additional accounted bytes. Retain the first fixture failure and both empty owned-process scans.
- [x] Preserve all six complete disabled reader objects byte-for-byte; normalR223 and numerical kernels are unchanged.
- [x] Link both private bench/server clients through the shared reader. Reproduce bare R223 products exactly; keep every other archive member and the whole GPU module identical. Cold create/close probe passes the22normal/22sanitizer cases; candidate accounting includes349184ring bytes plus304structure bytes. [Binding receipt](validation/qwen-row-async-binding-2026-10-24.json).
- [x] R287 verifies actual model selection/loaded images and completes canonical PP2048/TG128 C1 AR through128K:384points,256measured/128warmup,103hashes, unchanged review/exact CPUreplay, native output equality and external release. Full-curve PP1108.701→1183.555t/s (+6.752%), both paired aggregates positive; AR27.225017→27.218111 (-0.025367%). All64depths, raw phases, checkpoint and sampled resource costs are retained. [Complete measurement](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL128K.md).
- [ ] Assess long-context/cache-history interference before normal admission, including the later256K envelope and kernel-worker/resource limits. R287 retains60positive PPdepths and four negatives (2K,116K,122K,124K); the long-band second pair regresses1.191% despite a positive aggregate. Large history changes remain in both arms; no cutoff is fitted and normalR223 is unchanged.
  R293 now completes that same-pair 256K envelope: all six walks, 768 actual points, 103 hashes, unchanged frozen review/exact CPU replay and external retirement pass. PP809.894 to867.703t/s (+7.138%), paired+8.509/+5.737%;124/128 depths improve, none regress in both PP pairs. The four aggregate PP losses at112K/122K/238K/254K remain. AR+0.226% does not erase the first candidate's2K/4K losses. All512 measured and256 separately declared warmup points, phase/snapshot times and sampled resource costs are published. This closes the missing measurement envelope, not the unchecked history/AR assessment or normal admission. [Complete256K measurement](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL256K.md).

The saved R287/R293 history audit verifies identical binaries, numerical images,
capacity and384 common physical/output vectors. PP over the first128K falls
19.575%for control and19.674%for candidate between windows; within-window gains
remain6.752%and6.619%. This rules out a source change between these two runs,
not a particular storage/clock cause. Snapshot payloads match378/384points:
R287 stops at128K and captures nothing there, while R293 continues and captures
4248848476bytes outside PP/TG timing. The initial equality assertion failure is
retained, with the corrected audit recording all six terminal differences.
No context cutoff or AR causality follows from these history-sensitive samples.
[Exact history audit](validation/qwen-row-async-history-audit-2026-10-24.json).


These are substeps of R02's existing open remedy, not another family or a closed
optimization objective. [Qualification and exact source identities](validation/qwen-row-async-batch-2026-10-24.json).

R242 observes callback interval coverage74.170/70.827%of reader-service time,
but not a pure-codec critical-path fraction. Scheduled callback CPU overlap is
about1.5CPU-seconds per callback-union second; this is not a verified kernel
worker limit or tuning authorization. The2Kcounterexample and outside-callback
waits remain. NormalR223 stays selected. Next distinguish initial cold work
from avoidable repeated encoded-row work and qualify a bounded lossless remedy;
do not repeat the old small-capacity/cache-first experiment or warm future
benchmark input outside measured work. [Every192point and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DECOMPRESSION-SERVICE-128K.md).

This closes the private instrument prerequisite only. NormalR223, original
model files, benchmark, cache policy and all16proposal families remain intact;
MTP optimization stays paused. [Private qualification and preserved failures](validation/qwen-decompression-private-qualification-2026-10-22.json).

### R02 encoded-row history checkpoint — October22

- [x] Reproduce all64current C17 prompt vectors with an independent Python oracle and incorporate all128committed ARanchors per depth; preserve the original127-step assumption and small-request harvesting omission with their corrections.
- [x] Audit native16Kslots and old64Kslots against256K/1M/2Mcapacity hypotheses, preserving all640depth/scenario/capacity cells and distinguishing simulation from runtime hits.
- [x] Implement a private capacity-only cold-create wrapper with charged metadata/planning allowance, unchanged numerical module, byte-identical parent reconstruction, real model callsite binding and normal/sanitizer lifetime/bit tests.
- [x] Reject malformed stage/choice/binding/64-depth result controls before any new model admission.
- [x] R244 completes matched PP2048/TG128C1ABBA through128K, actual selection/counters, allocation/creation/memory costs, separate readiness diagnostics and independent closure/replay:512points,84hashes, actual commands/review/replay/external closure pass.
- [ ] Admit only useful qualified phase/context envelopes through a shared normal bench/server policy; retain regressions and first-cold-row/outside-callback limitations.

R243 closes CPU preparation; R244 closes its model comparison. Neither closes
the production policy or the family.
[Capacity rationale and gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-HISTORY-CAPACITY.md).

R244 runtime counters correct R243's127-step assumption: this AR caller forwards
all128sampled anchors before publication. Both64-depth warmups close2,179,311
row jobs; corrected serial/runtime hits differ by+10/-3. Calls fall11.656%
with326.8125MiBextra ownership. Exact-row
history opportunity14.3324%concentrates in order2(26.7708%versus2.4500%order3);
this is not a physical/time ceiling or a veto on other algorithms. Original
CPU records remain; all active frozen commands and the benchmark are unchanged.

The completed ABBA has30positive/34negative PPdepths and12positive/52negative
ARdepths. At128K PP improves7.408%with both adjacent pairs positive; at2K/64K
it loses2.412%/3.206%with both pairs negative. Keep all useful contexts and the
private variant, but do not promote the global capacity policy or fit a context
cutoff. The normal R223 product remains unchanged. Phase/layout follow-up and
ordinaryAR interference remain within the existing R02item; the immediate next
priority returns to dominant reached P01/P05operators, with P07long contexts
still open. [All64cells and512raw points](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-HISTORY-MODEL128K.md).

### P01 SSM token-reuse checkpoint — October23

- [x] Price the selected normal154.209ms exact SSM Q8_0/F16 entry and compare prior negatives by their actual geometry and K-stage scope.
- [x] Implement BM256/BN256/BK2/WM8/WN2: halve repeated logical weight payload, preserve K order and the original convolution/history epilogue, reuse eight retired scratch slices.
- [x] Preserve initial spills/link failure; qualify zero-scratch221VGPR/65536LDS image, byte-identical23native bodies/11host entries, actual fixture binding, C17 ownership/refusal and ASan/UBSan/LSan checks, discriminating full-array/FP64/launch reviewer controls.
- [x] R246 qualifies full GPU outputs, tails, changed-input graphs and complete projection-plus-boundary timing with all slow samples:11cases/22arraypairs/44FP64witnesses,21hashes, exact independent replay and external closure. Complete latency4.809343to5.289488ms(+9.9836%),0/6favorable pairs; this candidate's normal admission is resolved negatively.
- [ ] Deliver another useful P01 implementation through the actual shared model selector and qualify historical PP2048/TG128 through128K with ordinaryAR guards; admit only its measured envelope. R246 does not satisfy this family-level gate.

This is the existing P01 family, not another completed family or an extra
proposal. The normal product remains R223; logical payload/static resources did
not predict this measured loss. Useful operand/fragment delivery remains open,
without repeating this wider-token geometry as a new hypothesis.
[Candidate and complete evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TOKEN-REUSE.md).

### P01 SSM register-delivery checkpoint — October23

- [x] Price the actual normal SSM and prove native-geometry A fetch/fragment ownership, unchanged Q8 decode count/global payload and ordered K16 products.
- [x] Implement register-owned A with the original B lookahead/LDS, matrix geometry and output convolution; qualify byte-identical23normal bodies/11host entries, actual fixture binding, zero-scratch234VGPR/36864LDS image and all five normal/three sanitizer CTests. Share the private C17 binding without changing the old qualifier contracts.
- [x] R248 qualifies complete GPU arrays/FP64/graphs/tails, all48timed outputs and complete projection-plus-boundary timing:11cases/22arraypairs/44FP64witnesses,21hashes and identical independent replay/external closure. Latency4.749428to5.153593ms(+8.5098%),0/6favorable pairs; this candidate's normal admission is resolved negatively.
- [ ] Deliver a useful broader P01/P02 operand/fragment mechanism through actual shared model selection and historical PP2048/TG128 through128K qualification with ordinaryAR guards. This exact register-A implementation does not satisfy the gate; next prioritize reached routed experts rather than another small SSM retile.

This retains the existing P01 family and ordinaryAR/MTP boundaries. Logical
LDS-byte removal does not predict speed; register exchanges and live ranges
are explicit costs. [Implementation and gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-REGISTER-A.md).

### P02 actual-entry intake — October23

- [x] Rehash both retained R224normal-profile CSVs and bind the actual routed entries:48wide IQ2,48narrow IQ2 and48Q2-down calls per profile. The selected R223 routed object is identical to the earlier R178control object; no new GPU run is needed for intake.
- [x] Price original IQ2_XXS640x2560at660bytes/row:422400bytes/expert/projection,432537600bytes for paired gate/up over512experts. Verify that both reached IQ2 entries use `RoutedIq2FixedBoundsKernel`, not the general sibling. Preserve the actual seven-argument parent symbols; the current header's additional private half-wave parameter is not evidence of binary identity.
- [x] R250 implements the fixed-bounds IQ2 commit-ownership comparison: direct original-group decode/store versus existing four-peer transpose, preserving ten-byte prefetch, compact LDS bytes/scales, matrix order and output math. Verify priced shuffle/store changes and bank/register costs in the emitted code.
- [x] R251 passes full-array/FP64/graph/tail/refusal and complete uniform/skew timing gates before shared-model PP2048/TG128 qualification. Do not repeat the R178within-wave half-conversion negative as this hypothesis.

Observed wide/narrow IQ2 durations in the selected normal candidate profile
are137.596/85.217ms; Q2-down is153.090ms. Actual expert-row distributions are
not inferable from these kernel counts. This is source/artifact intake, not
implementation, a performance gain or a new admitted window.
[Exact intake and object/trace hashes](validation/qwen-iq2-commit-intake-2026-10-23.json).

R250 reuses the retained historical group-owned store; it is not a newly invented
algorithm. The old four-lane component loses0.61..2.41% against that store, while
its old unmatched model median is nominally+0.312%; neither decides this current
matched fixed-entry comparison. Actual new ISA removes8ds_bpermute operations,
replaces4ds_store_b64 with2ds_store_b128,1686to1662instructions and150to142VGPR;
LDS25728,SGPR34,18barriers,32WMMA and zero scratch/spills remain. All42selected
parent bodies/metadata are unchanged in the linked qualifier. Two CPU and two
ASan/UBSan/LSan checks, complete ownership/LUT proof and whole-array reviewer
with20rejecting controls pass. Initial CPU source-delimiter failure remains.
No GPU result, model selector or normal promotion is inferred.
[CPU/static qualification](validation/qwen-iq2-direct-commit-build-2026-10-23.json).

R251 component positive: uniform5.670134to5.448245ms(-3.9133%),skew4.979402to
4.779745ms(-4.0097%),6/6favorable each.30complete pairs/960FP64witnesses/
3changed-inputgraphs/110refusals,22hashes,exact CPUreplay/external closure pass.
- [x] R252 connects the exact BN128body to one shared C17ordinary C1PP2048
  caller and compiles both bench/server. Three normal and three sanitizer CPU
  checks plus actual source-recipe isolation pass. All1237native device occurrences
  remain identical; the sole new body/metadata match the R251qualified object.
  Initial private batch-consumer link failure is retained and fixed by compiling
  that real header dependency. No legacy wrapper or arithmetic change.
- [x] R253 verifies actual original-model launches/fallbacks and completes the
  matched historical PP2048/TG128 comparison through128K plus ordinaryAR:
  386jobs/95hashes/frozen review/exact independent replay/external closure pass.
- [ ] Attribute and correct the repeated candidate first-point penalty before
  normal admission. PP49positive/15negative depths,44with both pairs positive;
  retain these gains and every slowdown. At2K1657.593to1123.776(-32.204%),
  at128K1342.783to1349.352(+0.489%). No proven module-load/readiness cause and
  no arbitrary post-hoc context cutoff. R223 stays selected.
[Full scope/samples](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-DIRECT-COMMIT.md).

R253 actual shared-model launch gate passes before the long comparison:
48nativewide IQ2calls become48newcalls with identical geometry,allotherprefill
and ordinaryARcounts unchanged. Actual HSAloaded native/candidate codeobjects
match frozen fullbytes. Target137.369668to134.296071ms(-2.237%),other kernels
+3.424634ms,total kernel+0.351037ms closes exactly. This pair is diagnostic,
not a throughput claim. The two fullwarmups/fourABBA128Kwalks are active;
model performance/default admission remains unchecked.
[Actual launch/loaded-image checkpoint](validation/qwen-iq2-direct-commit-model-launch-2026-10-23.json).

R254read-only intake keeps BN64separate from the admitted-component BN128scope.
The actual selected narrow body has1005instructions,104VGPR/26SGPR/17536LDS,
16WMMA/8ds_bpermute/zero scratch; wide1686/150/34/25728,32WMMA/8ds_bpermute.
Its64-token tile descriptor, multi-tile97/129expert cases and invalid-width
refusals need their own qualifier. Existing BN128numerics or timing cannot admit
it. This is a priced conditional follow-up inside P02, not another family,
implementation, performance result or GPU window. R253128K comparison remains
the only active numerical work and normalR223 remains selected.
[Selected-entry/resource intake](validation/qwen-iq2-narrow-intake-2026-10-23.json).

- [x] R255 prepares the separate private BN64 numerical qualifier, preserving
  the public shared BN128 model selector. Three normal/three sanitizer checks,
  22CPU tile-map bijections and whole-protocol reviewer/20rejecting controls
  pass. All42selected parent GPU bodies/metadata stay intact; rebuilding the
  default128 qualifier retains the exact R252wide GPU body/ABI. Narrow ISA
  removes8ds_bpermute,1005to976instructions and104to96VGPR,with unchanged
  LDS17536/26SGPR/10barriers/16WMMA/zero scratch. No timing inference.
- [x] R319 qualifies BN64 complete GPU arrays/FP64/graphs/nonpadded tails/
  refusals and complete uniform/skew operator timing against the actual current
  R310 selected parent: 30 full pairs, 960 FP64, three graph replays, 110 refusals,
  exact HSA images, 29 artifact hashes, independent full-array CPU replay and
  external closure. Uniform -0.551% (4/6 favorable); skew -2.662% (6/6).
  Every warmup/slower pair remains; no model PP/TG claim.
- [x] R320 builds separate shared C17 BN64 opt-in selection, preserving BN128
  rejection and native decode/MTP/batch/vision paths. Ten focused host/source/
  sanitizer checks pass; corrected build matches R319 body/ABI/resources and
  retains all 1,237 native function occurrences. Initial missing compile flag
  and ISA refusal are preserved. No default is changed.
- [x] R321 verifies actual original-model BN64 launches, physical/output IDs,
  HSA images and matched current-original PP2048/TG128 corpus walk through8K:
  26jobs/148hashes/exact CPU replay/external closure pass. All eight adjacent
  context/pair PP deltas regress, means -0.590/-0.654/-0.828/-0.701%at2/4/6/8K.
  BN64 stays OFF. Target diagnostic84.399255->93.588980ms; per-kernel delta
  closes. Reached grid-Y84..354 differs from uniform synthetic512; no resource
  cause or general algorithm veto follows. Every slow/warm sample remains.
  [Whole-model result and48-call ledger](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-NARROW-MODEL8K.md).
- [x] R322 rechecks wide first-use on the current-original owner:26jobs,
  148hashes/exact CPU replay/external closure, native output128IDs/HSA bytes and
  all48wide actual launches pass. PP+0.205/+0.177/-0.070/+0.290%at2/4/6/8K;
  six favorable pairs, both6K pairs negative. The historical first2K collapse
  is not reproduced; retain small gains and both negatives without fitting a
  cutoff. Decode dispatch stays native; small AR guard losses remain.
  [Current wide screen](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-WIDE-CURRENT8K.md).
- [x] R323 completes current-original full256K performance/AR guards:
  768frontiers/112hashes/exact CPU replay/external closure;128/128positive PP
  mean cells and247/256favorable adjacent pairs. All nine negative pairs remain.
  OverallPP+0.309%, AR guard-0.019%; at128K PP1343.414->1349.663 and256K
  PP1248.035->1252.845. Same source/output vectors/HSA images, no guessed cutoff.
  [Every cell and all768 samples](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-WIDE-CURRENT256K.md).
- [x] Deliver accepted small wide-prefill gain through the normal shared
  bench/server owner and verify normal launch/guards with the identical
  numerical body. Historical R253 causality and broader P02 operand/fragment
  work remain open; BN64 stays OFF, no arbitrary context cutoff.
  R326 now compiles normal optimized-gfx1151 automatic selection: ten focused
  CPU CTests/sanitizers pass, all1237 native device functions/ABI/resources
  remain exact, the added wide body matches R323, BN64 is not linked and
  bench/server/captured share identical HIP bytes. R327 subsequently confirms normal automatic delivery with26frontiers/148hashes,
  exact independent CPU replay and external closure. PP means+0.531/+0.140/
  +0.143/+0.152%at2/4/6/8K, seven favorable pairs and one8K-0.0158% retained.
  Actual48new launches, native outputs and all other dispatches/HSA bytes pass.
[BN64 component scope and every sample](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-NARROW-COMMIT.md).
[Private narrow preparation](validation/qwen-iq2-narrow-commit-build-2026-10-23.json).

R253final model result supersedes the active checkpoint above. All64depths and
all386jobs remain. Candidate first2K PP1077.044/1174.746 versus native
1657.088/1658.097 blocks global admission; candidate process warmup935.867
reinforces the initial-use question,but does not identify its cause. Small
stable positive envelopes remain:16K+0.357%,128K+0.489%,both adjacent pairs
positive. ARsmall mixed changes remain guards,not a causal decode gain. No new
GPU window is frozen; BN64 GPU follow-up stays pending behind that diagnosis.
[Every depth,adjacent pair,process cost and closure](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-DIRECT-COMMIT-MODEL128K.md).

- [x] R256 prepares a link-only C17 host launch/sync recorder with exact PIE
  registration offsets and unchanged whole R252numerical fatbin. Normal and
  ASan/UBSan/LSan ABI/lifetime/overflow mocks plus15reviewer bad controls pass.
- [ ] Attribute the repeated first-point penalty using the bounded host probe
  before changing normal selection. Context-specific selection remains a valid
  phase/shape policy,with stable intervals and threshold checks; it must not
  merely move an unresolved first-use delay to the first selected context.
[Host observer preparation](validation/qwen-iq2-first-use-host-build-2026-10-23.json).

- [x] R257actual original-model host diagnostic completes6jobs,68hashes,
  frozen review/exact CPU replay/external closure. First new API0.235/0.179ms;
  historical hundreds-of-ms penalty not reproduced. Same numerical module and
  actual48replacements/allother normalized host counts. Host-region ledgers
  close; library internals/device durations remain unobserved. TG1/singlepoint
  omits R253first checkpoint capture/fullwalk history; original cause stays open.
- [x] R258 prepares C17 total-physical-frontier interval eligibility in the
  shared bench/server executor. Normal/sanitizer checks and the actual composed
  caller pass; all1237native device occurrences and the qualified new entry
  remain identical. No numerical object or normal default changes.
- [x] R259 qualifies actual context/first-use selection:65frontier launch
  traces through130K,then historical PP2048/TG128 warmups/ABBA through128K.
  514jobs,95hashes,unchanged frozen review/CPUreplay/external release pass.
  Local launcher143and initial collector1remain; no model rerun was used.
- [ ] Normal interval performance admission. Selected target is faster33/33
  eligible profiled frontiers(-2.411%),but only9/33eligible PPcells have both
  adjacent pairs positive; large changes also occur on native paths below64K.
  Preserve the positive component and selector. Attribute canonical TG128
  native preparation/readiness variability rather than fitting isolated cells
  or repeating another unchanged full128Kcurve. No small-gain veto,normal
  promotion,new family or futuregrant. MTPpaused.
  [Result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-CONTEXT-COMMIT-MODEL128K.md),
  [build](validation/qwen-iq2-context-policy-build-2026-10-23.json),
  [frozen qualification](validation/qwen-iq2-context-model128k-plan-2026-10-23.json).
[Host diagnostic result](validation/qwen-iq2-first-use-host-2026-10-23.json).

### P02 / R02 same-history critical-path checkpoint through256K — October23

This extends the existing selector/readiness blocks; it adds no family or new
roadmap identifier. The earlier full256K ABBA table remains the throughput
reference. R267 is a two-walk diagnostic with eight profiled regions per arm,
PP2048/chunk2048/TG128 and unchanged original physical/output IDs.

- [x] Extend actual shared-context/loaded-image selection and same-history dependency frames to all128frontiers through256K; preserve native below64K and the private interval through256K.
- [x] Qualify the selected-region C17/ROCtx method on actual GPU,then observe actual model host/reader/stage/upload/kernel/DMA intervals. All256frames,16device ledgers and eight signed delta ledgers close.
- [x] Distinguish actual reader wait from CPUcopy and H2D transport on the current walk. Wait overlaps98.345/98.938%of device gaps; CPUcopy medians1.133/1.139ms and all16actual20MiB DMA operations0.828–1.150ms. Do not substitute an old embedding-to-embedding window.
- [x] Retain both successful model commands and the frozen reviewer/launcher/collector failure1. Correct only the stage-priority label in a separate read-only CPU replay:43rejecting controls,56hashes before/after,all native outputs and external retirement pass;no inference rerun or saved-evidence rewrite.
- [ ] Reconcile R209/R213/R214/R242 current-file read/decompression evidence and R244 capacity interference with this256K critical-path ledger. The coarse process-I/O monitor is not per-file attribution or a bandwidth ceiling. Identify an actual remaining service mechanism before another intervention.
- [ ] Qualify a bounded lossless R02 service remedy by phase/context,including CPU/memory/preparation and ordinaryAR interference. More readers,cache-first and RANDOM advice are prior mixed experiments,not missing implementations to retry globally.
- [ ] Admit useful reproducible context intervals through the existing shared bench/server selector. Preserve every small positive component; do not promote isolated posthoc winning cells or the entire64K..256Kinterval from one instrumented pair.

The six selected IQ2 target sums fall821.390to798.802ms(-2.750%); this useful
component remains retained. At256K whole kernel union saves5.006ms but gaps
grow390.835ms. Native2K/8K also have different waits,so a timing difference
does not establish that IQ2 changed the storage algorithm. The reached blocker
is readiness; its current per-file physical/decompression/scheduling breakdown
is still not completely measured. NormalR223 stays selected;no new GPU window,
family closure,overall target completion or MTP work is implied.
[Actual256K attribution and complete tables](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PREFILL-PREPARED-256K.md).

### R02 phase-aware encoded-row admission checkpoint — October23

- [x] Reconcile retained address/history/decompression results with R267critical waiting. Avoid repeating global capacity/cache-first/RANDOM/read-width trials; preserve initial-cold and outside-callback limits.
- [x] Price a different same-capacity admission axis using exact current C17and independent Python vectors at all128depths2K..256K,including all128ARanchors. Preserve all256policy/depth cells and the first-point ARloss.
- [x] Implement the private C17cold policy:matching32768-row large prefill publishes2gram-range misses only;lookups accept every row and small/nonmatching work admits normally. No float format,output order,I/O mode,cache capacity,pool size or public ABI change.
- [x] Pass32normal/32ASanUBSanLSan CTests,actual original-geometry private constructor binding,normal flag0machine-code/relocation neutrality,byte-identical R223parent reconstruction,shared bench/server callsites and unchanged complete HIPmodule.
- [x] Complete and verify the actual OFF/ON comparison data:two declared full warmups/four ABBA PP2048/TG128walks through256K with exact saved physical/output IDs and cache/snapshot protocol. R269validates both warmups/control-a before observer BrokenPipe;original failed strong/release and unknown local exits remain. R270completes candidate-a/candidate-b/control-b,all model/wrapper/per-case reviews0. Combined frozen review,launcher,driver and exact two-root CPU replay0;67new/55prior hashes and external retirement pass. All768actual points/128comparison rows are retained. The2837.350212s observer gap remains explicit;this is not one uninterrupted window or a normal-product promotion.
- [ ] Admit only the useful measured normal phase/context/resource envelope through the shared owner,including ordinaryAR and unchanged baseline guards. A serial address improvement is not automatic model performance eligibility.

The address model has0.712%fewer PPmisses and8.203%fewer ARmisses with unchanged
5MiBencoded payload;prefill publications fall52.040%. No minimum-gain veto,
but no t/s prediction. The private constructor adds40bytes for policy/counters,
not another payload budget. First-seen reads and the rest ofR02remain open.
This is a new admission axis,not a declaration that all preparation is fixed.
[Qualified source and complete counts](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PHASE-ADMISSION.md).

R269actual whole-walk warmup counters agree with the intended retention effect:
hits212295to246683,readcalls-0.82949%,publications-51.35194%,identicalowned/
peak5703976/6490408B. No t/s or separate actual phase-hit claim follows. Two
external own-group/PID scans and KFD are empty;exact release is verified.
Eight CPU observer-journal checks pass without changing the benchmark or
numerical module. R270integrates the journal in its frozen continuation keeper;
actual lost-observer/child7/timeout/journal-fault CPUfixtures pass. This closes
the CPU prerequisite,not the unchecked GPUcomparison/admission items.
[Preserved failure and recovery](validation/qwen-row-phase-admission-model256k-partial-2026-10-23.json),
[frozen continuation](validation/qwen-row-phase-admission-model256k-continuation-plan-2026-10-23.json).

R271adds a separate CPU-only slot-address audit within R02. The native odd
multiply/low14bit mask cannot mix upper row bits; changing only the odd constant
just permutes collisions. Three genuinely different mappings are simulated
through256K with both retention rules,exactly reproducing256original cells.
All1024cells are retained. The high-bit mapping has small mixed favorable
counts,not a demonstrated dominant readiness remedy or live speed gain.
No product source/default,cache capacity,actual GPUrun or checklist closure
follows. Retain small positives for a distinct instruction/ownership/timing
qualification rather than reject their magnitude or rerun odd constants.
[Full source,address counts and limitations](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CACHE-SLOT.md).

R270's completed comparison does not admit the global policy:whole-curve
PP-1.403%/AR-0.279%. Retain all71PP/30ARaggregate-positive cells and both
pair signs. The descriptive10K..128KPPcohort gains4.858%,both aggregate pairs
positive;AR-0.012308%has opposite pair signs. At256K,PPregresses in both pairs.
This supports a distinct prospective bounded phase/context hypothesis,not
discarding small gains or declaring a winner-only gate qualified. Shared
immutable model-layout/per-request context binding and normal-product
whole-history/boundary/ARqualification remain the unchecked admission item.
[Complete model tables and decision](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PHASE-ADMISSION-MODEL256K.md).

### R02 bounded phase/context follow-up — existing admission item remains open

- [x] R02.scope1: implement immutable per-request retention delivery through the C17reader/staging owner. R272passes42normal/42sanitizer checks;all six normal/cold/service complete-object pairs are identical with the new flag0. No model selector or default is inferred.
- [x] R02.scope2: R273 binds actual immutable model head offsets and authoritative prefill/frontier/configured width/registered preparation cohort in the shared C17owner. Native AR/MTP-admitted/vision/legacy/unsupported fallbacks, all128depth boundaries, lookahead crossing/scope mismatch, restore, cancellation and EIO pass69normal/69sanitizer checks. This is source/CPU qualification, not concurrent original-model performance admission.
- [x] R02.scope3: R273 links both actual private model clients and verifies machine-code calls through shared C17configuration/scoped submission/staging/reader, unchanged complete HIPmodules and every unaffected archive member. Nine full C17object pairs and one full C++20provider pair are identical with flag0. Masked build-info/help pass. R275 additionally verifies actual model selection:60limited/68native plans and60effective reader limits in both measured ON arms,with original loaded images/output vectors.
- [ ] R02.scope4: R275 completes the fresh bounded original-model whole256K comparison,including activation/deactivation and later ARcache effects:768points/104hashes,all commands/reviews/exact CPUreplay and external closure pass. The predeclared10K..128K PPgain2.449%has both pairs positive and is retained;256K PPregresses10.239%in both pairs. Attribute the later-history regression and qualify separate normal-product admission against the retained reference;this parent admission item remains open.

These are substeps of the existing unchecked R02admission requirement,not new
families or a renumbering of the16family roadmap. R272reads only owned CPU
fixture files;its successful lifetimes and byte neutrality are not inference
or performance evidence. All prior favorable and regressing model cells remain.
[Delivery primitive and exact evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-REQUEST-RETENTION.md).

R273completes scope2/scope3 only. Its private10K..128Kpolicy is derived from
the retained R270descriptive cohort and actual GGUFoffset160000374,not half
the padded table. Reader minimum1024distinct rows preserves repeated small
work. No new model timing/default,altered numerical kernel or MTPwork follows.
R275retains the complete256Khistory and ordinaryARguard. Its wholePP+2.318%
has opposite pair signs,while later-native ARregresses0.053298%in both
aggregate pairs. No cause is assigned from whole-reader counters,no context
is dropped or fitted after observing this result,and normalR223stays selected.
The existing R02admission checkbox stays open;the next discriminator is
actual readiness/service and later cache history,not another unchanged curve.
R276 audits all768saved snapshots:256K between-snapshot read/byte/hit counts
match within each pair,while the observed preparation span nearly equals PP
and cannot isolate I/O. Snapshot freshness also excludes final decode work.
The C17post-job observer now has22normal/sanitizer contract checks and actual
private-client/ABI2 binding with identical numerical bytes. This is a CPU/
static observation prerequisite,not actual model timing or normal admission.
The next original-model diagnostic must expose the existing ready/owner clocks
without enabling numerical GPU diagnostics;missing/stale/invalid records must
fail qualification. No new family,context-fit or numerical selector is added.
R277 now freezes exactly two fresh complete2K..256Kdiagnostic walks using the
qualified observer,with76negative method controls,55scope/stage controls and
five actual-keeper CPUmocks passing. All ownership functions and eight original
input/output/policy/image review functions remain AST-identical. Actual model
clock observations are pending;no two-walk speed or normal-promotion claim.
[Frozen readiness diagnostic](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-READINESS-MODEL256K.md).
R277 now completes actual model observation:256validsnapshotpackets,48hashes,
all native physical/output vectors/images and exact saved-review CPUreplay.
Later-native mean PP+558.035ms tracks reader-ready+558.990ms; maximum owner
resume36.829us. The observed delay is within readservice,not seconds of stage
owner resumption. PhysicalIO/codec/workspace/reclaim/scheduling and retention
versus process/file-history causality remain unproved. Do not repeat an
unchanged curve or promote the private256Kcapacitypolicy. A prospective normal
resource/phase/context envelope remains inside existingR02.scope4; full256K
service work and all16families/targets stay open. MTPpaused.
[Actual clock curves and complete data](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-READINESS-MODEL256K-RESULT.md).
R279 implements the prospective capacity-scoped profile inside existingR02.scope4:
exactctx131201,automatic matching-resource admission,no frontier/caller fitting;
larger capacities remain native from creation. All63normal/63sanitizer CPU
contracts and both old-profile whole-object neutrality pairs pass. Actual
bench/server links select the common C17builder/chooser; numerical modules
are unchanged and currentHTTPdeadline/autoKVparsing fixes remain. No original
model selection/performance/default claim. Fresh actual eligible-model and
retained-normal/out-of-envelope guards remain before normal admission.
[Capacity-profile source and exact remaining work](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CAPACITY-ENVELOPE.md).
R280now freezes the prospective128Kcomparison against the actual normalR223
reference,whose complete ELF is reproduced exactly before unchanged post-main
image observation. Two full warmups and four ABBAwalks use capacity131201;
two8Kguards keep the historical262273capacity. Automatic override is absent;
new-capacity output equivalence comes from the first validated normal walk,
not a golden stream from another allocation.43reviewer and57scope controls,
five CPUkeeper modes,driver tests and real masked preflights pass. No GPU
admission or speed/default claim yet;this parent stays unchecked.
[Frozen source,reference provenance and actual CPUexits](validation/qwen-context-envelope-model128k-plan-2026-10-24.json).
Before the October24 owner-requested coordination clarification, automatic
execution review rejected the direct R280 command despite explicit user
authorization. At that historical point no launcher/model stage existed and
no indirect execution was attempted. Unaffected R281extends the original address
audit through256K:within actual eight-job batches,8KiBspan grouping removes
only0.213436%of cold planned calls while returning2.445022%more bytes.
Consecutive-only grouping saves0.009229%;all tiny positives remain recorded,
not silently rejected or promoted. This is not physical I/O or speed evidence.
At256K,26.688255%ofrows were requested in prior prompt chunks;first logical
requests remain the majority. R02.scope4and physical read-service work stay
open. [All128depths,exact arithmetic and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-READ-GROUPING.md).

The approval block is now resolved. Commit175c3b718 separates dated execution
state from standing authorization. R280 then passed ordinary execution review
and live admission, but its first warmup exited2 before inference because the
262144-ID input exceeded capacity131201 minus TG128. All 25 collected hashes and
external retirement pass; the failed input and exact exits remain preserved.
R282, method commit7a3dc92e5 and plan69fb6b87eacf85f01c4494067257517bb19d35d6d09da4f38f35abab2e54e6c4,
uses the exact original first131072 IDs. Every measured prefix and executable
stage input remains unchanged. Both actual binaries pass the corrected-input
parser checks; 43 reviewer and 57 scope controls pass. R282 was admitted at
2026-10-23T22:38:40.180792+00:00, supervisor43905/start19628813, and is now
strongly closed/released. All eight processes,392frontiers,133hashes, frozen
review, unchanged CPU replay and external verification pass. Automatic model
selection and unsupported historical-capacity guards are verified. The eligible
10K..128K PP gain0.293%has opposing pairs;128K loses0.380%in both pairs. Retain
all positive cells and every regression; the candidate stays private.
R02.scope4 remains unchecked for normal non-regressing admission and first-cold
service. The saved full128Ktrace audit finds no dense/HC/routed switch to generic
kernels after8K; attention stays residual WMMA. Historical R253 normal1342.783PP
at128K and the inactive-policy8Kguard variability require a causal fast/slow
execution comparison. No compression-only cause, whole256Kremedy or achieved
2300PP/37ARtarget is inferred. MTP remains paused.
[All392samples, results and exact remaining limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CAPACITY-ENVELOPE-MODEL128K.md).
[Input correction and preserved prior failure](validation/qwen-context-envelope-input-correction-2026-10-24.json).

[Saved-data audit and qualified observation method](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PREPARATION-SNAPSHOT-OBSERVER.md).
[Complete prospective result and limits](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-RETENTION-MODEL256K.md).
[Shared owner,actual client bindings and exact remaining gate](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-RETENTION.md).


### R02 exact cold-storage remedy qualified — October24

R306 reproduces the control read-service decline through256K and the byte-exact
backing improves matched PP852.515to1274.660t/s(+49.518%), AR essentially
unchanged, with all768frontiers and native output vectors verified. R312/R313
now qualify automatic creation and metadata-only reuse in the normal shared
bench/server C17 owner, all256normal-model frontiers, original numerical images
and external retirement. The first creation model succeeds while its frozen
Python metadata checker fails; the exact failure and corrected CPU review are
retained. The missing reuse walk succeeds under its corrected frozen checker.

This closes the measured post8K read-service remedy. It does not promote the
older phase-retention/async-reader alternatives or close unrelated P01/P07
families and concurrency/task/MTP targets. The actual original GGUF/encoded
BF16 data, precision, row reader/cache/pool and GPU arithmetic are unchanged.
A source extent check admits only the measured compressed gfx1151 table.
Preparation consumes95.368GiB persistent disk and is reported separately;
first-load AR variation is preserved, not discarded as warmup.
[Complete normal curves and costs](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/NORMAL-ROW-STORAGE-MODEL256K.md).

R506 PLE diagnostic preparation: private C17 wait/upload observer, ten cases
in three normal/sanitizer/CPU-marker tests, original return/loan contracts
and all36GPUimages unchanged. Actual-model HIP/memory-copy correlation remains
open; no speed or GPU qualification claim. NormalR482 remains selected. See
`docs/development/validation/qwen-ple-wait-diagnostic-preparation-2026-10-28.json`.

R507 actual PLE correlation passes8frontiers/69hashes/exact review replay.
All eight20MiB transfers bound through real HIP→HSA ancestry, pointers/stream
and25rejecting controls. Owner waits are hidden before preceding GPU completion;
observed0.328–0.335ms gap mostly H2Dcopy,12–15us residual. Historical long gaps
not reproduced/cause open. No throughput/default change;normalR482selected.
Receipt: `docs/development/validation/qwen-ple-wait-profile8k-2026-10-28.json`.

R508full256K HCqualification method prepared:166CPUrefusals,19fresh-state
controls,24unchanged ownerhelpers. Exact R504binary/pathOFF/ON,no PLEobserver.
Two fullwarmups/fourABBA walks PP2048/TG128 atall128frontiers,plus separate
continuous256K/TG1 profiles. No new performance/default result yet. See
`docs/development/validation/qwen-hc-moe-matched-model256k-method-2026-10-28.json`.

R509normal HCdelivery prepared only:39CPU tests,actual C17/16argument entry,
normal policy independent of diagnostic environment;24numerical bodies/metadata,
35other images and core/matrix unchanged. Shared bench/server/capture built.
No root CMake activation or normal-default/new GPU result;R508full256K and
normal delivery qualification remain. Receipt:
`docs/development/validation/qwen-hc-moe-normal-delivery-preparation-2026-10-28.json`.


R510 prepares an exact2048-token SSM projection variant without changing the
normal selector or numerical formats. Six CPU tests (normal and ASan/UBSan/LSan)
pass. All24 existing device functions/full metadata and12 native host entries
are byte-identical. The private variant keeps48 KiB LDS/220 VGPR/no spills after
correcting an initially observed compiler promotion to64 KiB LDS. Complete GPU
arrays/FP64/graph/image and matched operator/model timing remain pending; fewer
static instructions are not a measured speedup. R482 remains selected and the
active R508 benchmark is unchanged. Receipt:
`docs/development/validation/qwen-ssm-full-token-preparation-2026-10-28.json`.


R511 prepares the complete SSM verifier over the exact R510 image:15 CPU CTests
pass, including full-ABI graph/refusal parsers and ASan/UBSan/LSan. The shared
complete-array/FP64/timing oracles and GPU helper source remain exact. Five
private2048 cases and six native-only tail controls are distinguished; all25
invalid bindings will be checked on poisoned output buffers before timing.
No GPU numeric/timing qualification or normal selection is claimed. Receipt:
`docs/development/validation/qwen-ssm-full-token-qualifier-2026-10-28.json`.

R512 prepares one SSM component method:51 CPU scope refusals,16 fresh-state
refusals and18 owner helpers exact to R508. Actual GPU arrays, graph/image and
matched operator timings remain unchecked. R508 closure/replay/external scans
are mandatory before fresh admission. Method receipt:
`docs/development/validation/qwen-ssm-full-token-component-method-2026-10-28.json`.


R508 full256K is closed and verified:PP+0.130773% mean, paired signs oppose;
retain for normal HC delivery, keep R482 selected. Indexer reaches13.19% of the
last256K chunk. R512 SSM is a verified negative under independent CPU analysis:
+4.833714% latency/0of6 favorable, OFF; original metadata-review1 retained.
Normal HC delivery and long-context indexer analysis remain. Results:
`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-MATCHED-MODEL256K-R508-DECISION.md`;
`docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json`.

### P05 low-chain register epilogue preparation — R540

The selected deferred HC mixer has46calls/40.796161ms in retained first2K
attribution;the distinct48call normalized Q8-view route is unchanged. R540 keeps
original low K16 gates in their owning wave registers,publishes only high to
existing LDS,and exchanges the four streams within wave32 before native rounded
low+high/F32 mix/F16 publication. This is not the old doubled-LDS R204/R436,
fixed-ABI R530 or BM128 R533 mechanism. Numerical body/control remain shared;
24native full functions/metadata and20host entries exact,full11ABI preserved.

Four CPU/sanitizer tests pass,including all5242880output owners and deliberate
wrong chain/stream/index/writer controls. Static barriers26to18,LDS24576stable,
VGPR242to250/no spills,but static packets3817to6883 and fewer active writer
lanes are material costs. Logical LDS gate requests halve;no physical traffic,
occupancy,bandwidth ceiling or speed gain is measured. First CPU missing-owner
link failure is retained;existing C17sources fix it without new HIP compilation.
R509/MTPpause stay;next gate is exact-object complete arrays/FP64/actual graphs/
loaded images and producer/down/mix/injection timing,before any model admission.
[Full preparation and tradeoffs](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EPILOGUE-PREPARATION-R540.md).

R541 completes the exact-object complete-chain client for the existing P05
register-epilogue instance. It uses the selected MoE issue-fence producer with
in-place injection,original down and native/private mixer. Both actual half and
HC-gate low/scales arenas are preserved;the whole unused gap is checked. Four
linked images/37functions remain exact,no numerical rebuild. Five final CPU/
sanitizer/reader tests and five wrong CMake configurations pass;all local initial
failures and the initial separate-arena specification remain. Actual272GPU
pairs/3128FP64/296arguments/24nodes/21edges and balanced complete-chain timing
are pending;R542fresh admission/retirement/replay comes next. R509 and MTPpause
unchanged;no PP/TG/default or family closure inferred.
[Complete qualifier](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-CHAIN-QUALIFIER-R541.md).

R542 now closes this specific P05 instance:actual complete-chain GPU numerics,
272 full pairs/3128 FP64 summaries/24 nodes/296 arguments/21 edges,28 hashes,
identical saved-array CPU replay and two frozen external release scans pass.
Complete producer/injection/down/mix latency3.384701to4.146767ms(+22.515006%),
0/6measured pairs favorable;both AB/BA regress. Every warm/slow sample remains.
The fewer static barriers do not establish a useful variant;no internal profile
isolates a dynamic resource cause. Keep private OFF/R509 selected;no unchanged
retry or model/default caller. Broader P05 and other families stay open,MTPpaused.
[Complete result and samples](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-CHAIN-R542.md).

R543 prepares a distinct same-wave K16-chain instance within P05,using native
cooperative writeback rather than R540's register epilogue. Original separate
low/high WMMA orders and rounded final sum stay. Initial BM128/BN128 designs
spill88then76scratch bytes;all source/objects/ISA are retained. Final matched
BM128/BN64 split/local arms compile114/181VGPR,512/256threads,18KiBLDS,no spills.
All24native full functions/metadata,20host entries and old R531tile remain exact;
four normal/sanitizer checks and three expected global-flag refusals pass.
Final retile doubles source-requested A+Bbytes versus native and halves gate-LDS
requests in local;these budgets are not measured traffic or a speedup. Complete
three-arm producer/injection/down/mix GPU arrays/FP64/graphs/images/timing remain
open. R509/R520 unchanged,MTPpaused,no new model/default or family closure.
[Resources and exact next gates](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAINS-PREPARATION-R543.md).

R544 links both complete native/local and matched/local clients over those exact
objects:four images/39functions in each,ten original numerical/array/timing helper
ASTs unchanged. Ten CPU/sanitizer/reader CTests and six invalid builds pass.
Actual GPU544pairs/6256FP64/48nodes/592args/42edges,loaded images and balanced
complete timing remain unverified;no native/matched cross-process timing edge
is implied. R509/R520/MTPpause remain. This closes the qualifier build boundary,
not the P05 numerical/performance or model integration gate.
[Complete clients](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAIN-QUALIFIER-R544.md).

R545 closes both actual GPU comparisons:544full pairs/6256FP64/48nodes/592args/
42edges/cross-client full hashes pass;50artifact hashes,exact saved-array CPU
replay and two frozen external release scans verify. At matched BM128/BN64,
local chains improve3.823118to3.778427ms(-1.168966%),6/6favorable,both orders.
This positive edge is retained despite its size. Against selected native,
the whole candidate loses3.380164to3.719865ms(+10.049846%),0/6faster. Keep this
retile OFF;no model caller,unchanged retry or native/matched cross-process edge.
No internal profile identifies a resource/traffic cause. The next existing P05
gate is a priced native-footprint owner layout/register budget that can retain
the matched signal without the losing geometry. R509/R520/MTPpause stay;broader
P05/2300PP/37AR remain open.
[All samples and exact closure](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAIN-R545.md).

### P05 native-footprint same-wave ownership — R546/R547

The R545 matched -1.169% mechanism is retained at native tile/traffic in three
private layouts. Only16x1 is spill-free. [Source/CPU/ISA and exact-object
qualifier](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NATIVE-CHAINS-R546-R547.md)
pass;actual GPU numerical/complete timing and model/default admission remain
open. R509/R520 and MTPpause stay. Smaller ISA is not speed evidence.

### P05 native-footprint ownership result — R548

[Complete chain](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NATIVE-CHAIN-R548.md)
passes original272pairs/3128FP64/actual graphs and loaded images,29hashes and
identical independent CPU replay/external closure. Native3.369332ms versus
row16 3.392798ms(+0.696445%),0/6faster,both orders regress;privateOFF. The
R545 matched gain remains scoped to that geometry. No new model/default
caller or unchanged repeat. Return to larger paid HC/Q8/routed families;
static barriers and instruction counts do not identify the remaining cause.

### P03 original global weight-panel preparation — R549

[Private source/CPU/ISA record](validation/qwen-q2-weight-panel-preparation-2026-10-29.json)
changes only global original Q2 byte layout,not arithmetic/LDS/precision.
All42native complete functions/metadata stay exact;four normal/sanitizer
tests and five bad-build refusals pass. The315MiB/layer mirror and at least
660602880logical cold-pack bytes are charged. Logical64-byte address bins
are not actual transactions or a speed claim. Next full GPU integrity/FP64/
graph/image gate must measure cold pack+operator and resident consumer
separately;shared bounded mirror lifetime/model PP2048/TG128/AR gates remain.
This is distinct from earlier temporal/compact-LDS/fixed-argument experiments;
R509/R520/MTPpause remain.

### P03 complete pack/resident/cold qualifier — R550

[Local qualifier](validation/qwen-q2-weight-panel-qualifier-2026-10-29.json)
reuses both R549 numerical objects/two whole images. The original complete
33pair/1056FP64 oracle is shared with16additional cold pairs/512FP64. Three
full byte-pack source/mirror states,actual pack/consumer graph arguments and
charged pack-only/cold/resident timings stay required GPU gates. Five reader
CTest groups/five bad builds/fresh legacy client pass locally;no GPU admission,
numeric or performance claim. R509/R520/MTPpause remain.

### P03 original-byte panel full result — R551

[Full component](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-WEIGHT-PANEL-R551.md)
passes49output pairs/1568FP64/3whole pack pairs,actual graphs/images/args,
32hashes and identical independent replay/external retirement. Resident
consumer uniform-10.193449%/sparse-11.363584%,all12pairs faster;retain the
positive. Full cold pack+consumer+122.250/+126.418%,0/12faster,pack about4.16ms;
no free preparation or cold-path admission. Normal model caller/mirror memory
and lifetime remain open,not a fitted context cutoff. Next shared C17 bounded
view and canonical whole-model PP2048/TG128/AR through256K. R509/R520/MTPpause
stay;source address bins are not a proven hardware cause.

### P03 bounded shared model-mirror owner — R552

The [C17 lifetime receipt](validation/qwen-q2-panel-owner-2026-10-29.json)
closes the host ownership prerequisite. A separately owned mirror resource root
pins the original model root;48 fixed slots and an explicit byte budget bound
preparation. Source spans must belong to that root. Publish only after pack
and drain,seal before capture,and retain generation-bound tickets for the entire
executor/graph lifetime. Failed preparation publishes nothing;failed drain/free
retains the exact resources for close-only retry. Unprepared slots report an
unsupported view for native fallback;backend failure is not hidden as fallback.

Seven focused normal/sanitizer/build-contract checks pass,including the original
GPU and planar-Q8 owner regressions. No model caller is bound yet,no numerical
object rebuilt and no new GPU/model/performance evidence is inferred. The R551
resident benefit remains retained. Next bind actual load/retirement and the
qualified saved consumer,charge model memory/load,and qualify original-model
PP2048/chunk2048/TG128 through256K with ordinary AR guards. R509/R520/MTPpause
remain;this does not close the broader P03 family.

### P03 shared original-model caller preparation — R553

The [private model binding](validation/qwen-q2-panel-model-preparation-2026-10-29.json)
now connects the C17 owner to load,forward and retirement in the same provider
archive used by bench/server/captured. Prepare after normal executor allocations,
reserve complete requested-context sessions plus deferred scratch and the shared
host reserve,then seal all48views before any inference. One executor ticket lasts
until successful execution-resource retirement. The original model live-session
guard and executor-before-model close order stay. Native paths remain for
unsupported target/shape/phase or unavailable budget;an accepted failed panel
consumer is never retried natively.

The stored down width is768 while logical FF is640. A dedicated C17 source-plan
validator prevents their conflation;the original unqualified draft was corrected
before any GPU/model request. Both actual-body CPU/sanitizer checks pass,
including all48pack bindings,the complete consumer binding,immutable choice,
fallbacks and partial-close/failure retention. All five C++ class users were
compiled consistently,207project dependencies pinned and14static call edges
verified,including the compiler's resolved close-tail clone. Three clients share
all36old whole GPU images plus the exact R551 saved numerical image;zero shader
compiles. Normal R509/R520 remains selected,MTP stays paused. Actual GPU model
launch/fit/load/peak-memory and PP2048/TG128 through256K remain mandatory before
normal admission. Static symbols and a model-ready host fixture are not launch
or throughput evidence.

### R554 native256K diagnostic cost boundary — 2026-10-29

The saved full native trace prices Q2-down at18.665757s/6144calls out of
192.127843s summed prefill kernel time,9.715279%. All128physical2048row chunks
and complete native consumer geometry pass the partial CPU trace oracle. The
overall R554 scope failed its unused-OFF-image capture expectation;this is
retained diagnostic evidence,not a successful comparison or unprofiled PP.
The resident component gain cannot be copied to whole-model throughput. R555
retains actual load/memory charges and canonical through256K OFF/ON gates.
Other paid families remain open;no achieved-bandwidth ceiling is established.
[Hash-bound cost rows](validation/qwen-q2-panel-native256k-cost-2026-10-29.json).

### P03 matched residency result — R555–R557

R555actual full256Kmodel qualification passes148hashes/complete vectors and
retirement,but aggregatePP-1.669%and opposite paired signs prevent whole-model
promotion. Actual down trace-6.034%is retained;other kernels+7.647340s do not
identify a cause. R556prepares an exact same-binary three-state memory/consumer
control without numerical rebuild. R557closes that bounded2K..8Kdiagnostic:
24cases/390hashes/exact CPUreplay/external retirement pass,sixsamples/state.
Baseline1603.686549,resident-native1601.851276,resident-panel1617.891837PP;
net+0.885790%,all6pairs/all4cells positive in all6pairs. Resident consumer edge
+1.001376%,all6pairs;short residency control-0.114441%. Retain the positive
component/private model envelope. Normal shared phase/context/resource/lifetime
policy is still open;the short scope does not resolve R555long-context cause
or admit the full256Kpanel path. No unchangedcurve retry,fittedposthoccutoff,
newprecision/default,MTPresumption or hardware-ceiling claim.
[Allstates and complete samples](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PANEL-RESIDENCY8K-R557.md).

### P03 shared bounded consumer policy preparation — R558

The retained six-pair-positive R557short delivery now has an actual C17context
selector using existing prefix/chunk/capacity/ordinary facts. A private candidate
uses automatic short default;native remains beyond8K and for unsupported or
nonordinary paths. Model preparation/graph loans retain their original complete
lifetime,so this does not remove15.854GBresidency from long sessions. Actual-body
normal/sanitizer/restore/overflow/fault tests pass;three clients/207dependencies/
16staticedges verify,all37GPUimages unchanged with no shader compile. This closes
the host/client boundary,not original-model whole256K/AR or normal-plan admission.
[Receipt](validation/qwen-q2-panel-short-policy-2026-10-29.json).

The [normal-admission source/cost audit](validation/qwen-q2-panel-normal-admission-audit-2026-10-29.json)
now bounds the remaining catalog work without editing the live R559inputs.
`lie_model_kernel_plan_snapshot` exports the existing dense-only observer;
`LieQ2PanelDown` calls the qualified consumer but does not publish successful
host dispatches there. Keep the dense validator and immutable indices;compose
a bounded C17 routed entry with stable policy/fingerprint and explicit native
fallback through the same core/bench/actuator projection. Host launcher returns
remain distinct from actual graph-replayed GPU calls. No new registry or normal
default is implemented by this audit. Separately,R557saved means show439.936ms
one-time preparation and44.851ms PP saved per four-frontier walk;ratio9.809is
not a measured server break-even. Preserve the positive consumer and full
15.854GBmemory charge. Whole-context R559/AR/resource guards and normal source/
sanitizer/client/affected-model acceptance remain open;MTP stays paused.

### P03 complete short-policy context comparison — R559

The [full comparison](validation/qwen-q2-panel-short-model256k-result-2026-10-29.json)
now closes8case exits/review/148hashes/exact CPUreplay/external retirement and
independent all128cell/768sample publication. Short2K..8KPP+0.840904%,allfour
cells and both pairs positive. FullcurvePP-0.024972%,native-late-0.048839%with
both aggregate pairs slightly negative;ARguard-0.164657%has opposite paired
signs on unchanged decode dispatch. Actual48packs/192early panel/5952later
native calls and selected images/fullvectors pass. Full mirror15.854GBand
447.067/448.595mspreparation remain;the context gate does not free residency.
[Decision](validation/qwen-q2-panel-short-model256k-decision-2026-10-29.json):
retain the reproducible short gain,keep R509/R520normal pending shared-plan/
lifetime/resource/AR acceptance,no fitted winning-cell cutoff or unchanged
fullcurve retry. This is not a small-gain veto.

The [saved actual attribution](validation/qwen-q2-panel-short-profile-attribution-2026-10-29.json)
classifies all256profiled chunks. Controlprefill191.596356ssum:routed24.993%,
HC20.476%,attentionWMMA13.973%,Q8SSM10.579%,GDN8.118%,indexer6.959%.
Candidate full kernel delta+5.343175scloses exactly;targetdown+0.448970son the
mostly native long path. These sequential profile times are not the separate
unprofiled PPresult or evidence of a hardware ceiling/residency cause. Preserve
the existing P01/P02/P05/P07 priorities and price actual operators before a
distinct next design;no new proposal family or MTPresumption.

### P03 single-layout compatibility boundary — R560

[Native address adapter](validation/qwen-q2-panel-native-layout-2026-10-29.json)
reuses the existing original-byte permutation for the scalar Q2dot's code,
affine-scale and half2loads. Two C17normal/sanitizer tests cover4.423680million
fields,all512expert boundaries and allphysicalKpadding;old decoder/packer/
arithmetic bodies remain untouched. Current saved cold-decode target is48calls/
2.248583ms (6.032847%);the309.657600MBten-slot requested source span is logical,
not a measured DRAMcounter or a new ceiling. This is a P03compatibility enabler,
not an independent claim of ARdominance or speed. Actual GPUloader adaptation,
allother reached Q2consumers,full numerical/graph/failure/timing gates and
single-copy model upload/ownership/shared-plan admission remain. No extra
allocation is removed by the CPUmap;normalR509/R520 and MTPpause stay.

### P03 actual scalar native loader preparation — R561

[Matched loader preparation](validation/qwen-q2-panel-native-decode-preparation-2026-10-29.json)
reuses the unchanged original Rows4/Q2-Q8 dot/reduction source and real C17
planner,adapting only four weight-field loads. Four normal/sanitizer tests pass
70,778,880full-tensor address checks,737280actual loader input pairs/three
mutants and48entry refusals/14actual arguments per binding test. This is host
transport testing,not CPU inference or GPU numerics. Both private HIP objects
compile;control scalar body/fullmetadata and measured-parent image are exact.
Same integer/floating arithmetic operation counts include both VOPD slots.
The initial generic map costs1742static packets;the exhaustively equivalent
bounded u32map costs527versus473native,79versus78VGPR,zero LDS/scratch/spills.
These are compile-level costs,not observed speed or effective bandwidth.
Full GPU numerical/graph/failure/timing checks and allother reached consumers
remain necessary before a single-copy upload. No model memory was removed,
normal selection changed or MTPoptimization resumed.

R562 now links a [complete scalar qualifier](validation/qwen-q2-panel-native-qualifier-2026-10-29.json)
to those exact two objects and the existing qualified integer pack. Allthree
images match;2normal/sanitizer graph CTests,5independent rejecting-reader tests
and3wrongbuild refusals pass with GPUmasked. Planned729full output pairs,
4560FP64,changed input/routes/weight graph refreshes and balanced48bank graph
timings remain unexecuted. This closes qualifier preparation only,not P03,
scalar GPU parity,normal-default admission or removal of resident duplication.

R563 [actual scalar qualification](validation/qwen-q2-panel-native-component-2026-10-29.json)
now passes729full bit-identical pairs/4560FP64,three changed graph refreshes,
99nodes/1374arguments and allthree loaded images;30hashes/exact CPUreplay/
external closure pass. Resident native44.245852us versus panel47.004061us,
candidate+6.233826%latency,all12measured pairs slower. Retain compatibility,
keep native default and normal uploader. Static extra instructions and changed
address delivery remain hypotheses,not measured causal counters. No new model
run,precision change,memory saving or MTPresumption. Resolve this transport
penalty before single-layout admission;the short-prefill gain remains retained.


### P03 scalar row-coordinate addressing — R564

R563's correct panel scalar consumer costs+6.234% versus original row-major.
R564 changes only address preparation:encode expert/row before the original K
loop and recover row/superblock with shifts. Full tensor address checks and the
actual three-loader argument recorder pass;original mathematical operations,
loops,tails and inactive slots remain. Static instructions527to515 but VGPR79to83;
zero LDS/scratch/spills/barriers. The exact-object complete GPU qualifier is
linked;GPU outputs and performance remain unverified. This is single-layout
compatibility work,not a claim that this roughly6% cold-decode component is the
largest current cost. Current stage priorities and R559 short-prefill benefit
remain;normalR509/R520/MTPpause unchanged.
[Receipt](validation/qwen-q2-panel-row-coordinate-preparation-2026-10-29.json).


### P03 row-coordinate component result — R565

Full729GPU pairs/4560FP64/3changed graphs/99nodes/1374arguments/3images,
30hashes,exact CPUreplay and external closure pass. Matched native44.225359us
versus row-coordinate panel45.766708us,+3.485216%latency,0/12favorable pairs.
The correct private address variant is retained;normal decode/uploader remain
native. R563's old panel numbers are a separate window,not a matched third arm
or causal attribution. Static instruction savings do not establish a complete
consumer gain. No unchanged model retry;R559short-prefill positive and broader
P03single-layout work remain. Revisit current dominant P01/P02/P05/P07 priced
costs before further transport variants. R509/R520/MTPpause preserved.
[Receipt](validation/qwen-q2-panel-row-component-2026-10-29.json).


### P05 within-CTA expert-value balance — R566

Current R559source-bound full-phase HCshare20.476%;the selected issue-fence MoE
producer is4.852%of all prefill kernel time. Its first preparation assigns512
values to waves0/1 and256to the other six. The new private hypothesis balances
this to320per wave by retaining eight main values and two final-row values per
thread. Original expert/shared FMA order per value and all later norm/half/
injection/barrier math stay. Logical tensor footprints stay unchanged;this is
not a compression or Q2decoder proposal. Eight normal/sanitizer plus four reader
CTests pass,all12oldfunctions and the selectedR509body/fullmetadata are exact,
VGPR91/LDS20992/scratch0/fourbarriers unchanged. Complete GPU numerical/graph/
image and whole-operator timing remain pending;no gain/default/occupancy claim.
[Receipt](validation/qwen-hc-moe-balanced-preparation-2026-10-29.json).

The balance has a charged cost:per expert/token,source typed loads change from
320x16B to256x16B+256x4B;shared reads and MoE stores from640x16B to512x16B+
256x8B. Bytes are identical,but narrower request counts increase. These are
source budgets,not issued instructions/DRAMtransactions or a predicted gain.


### P05 balanced HC complete-operator result — R567

Numerics/graphs/images pass96full pairs/737856FP64/three changed-input replays/
32actual arguments/22pointers;31hashes/exact CPUreplay/external closure pass.
The current issue-fence control1.704276ms improves to1.675687ms(-1.677495%),
6/6favorable pairs,both orders,with nonoverlapping measured ranges. All eight
warm/measured pairs retained. Original per-value FMA and later norm/half/
injection/barriers remain;91VGPR/20992LDS/no scratch unchanged. Extra narrower
source requests are charged. This qualifies the component,not physical bandwidth,
occupancy or model PP/TG. Retain the reproducible small positive and connect
shared C17 bench/server model admission next;normalR509/R520/MTPpause stay until
canonical model/phase/fallback guards pass. No minimum-gain cutoff.
[Result](validation/qwen-hc-moe-balanced-component-2026-10-29.json).


R568 connects the positive R567HC producer to shared C17 model selection and the
common bench/server numerical entry. One canonical body retains original FMA/
rounding/order/storage;complete qualified candidate machine bytes/metadata,
24native HC functions and35other images stay exact. All51host/sanitizer/entry/
CMake checks pass. Original-model actual launch,PP2048/TG128 and normal delivery
remain open;no another marginal kernel variant before this positive's model
gate. [Receipt](validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json).

### P02 original-IQ2 address-reader qualifier preparation — R583

R581/R582 identify and compile one distinct address-delivery hypothesis over
the selected paired numerical body. R583 now links both exact private objects
with native BN128control/BN64tails and the unchanged complete mixed-route
numerical/FP64/graph/timing oracle. Nine CPU CTests including sanitizers pass;
all4608single graph-argument mutations refuse. Six complete linked numerical
image roles/functions/metadata and four previous preprocessed host modes verify;
seven invalid link scopes refuse. The separate integer raw client and full
reader cover every scale/code group,all65536scale bit patterns,eight alignment
phases/three arms. CPU archives do not establish GPU numerics or loaded modules.
Retain interpreter8and base64-record-key1failures plus corrected passing checks.
No numerical object rebuild,precision change,normal selection or speed claim.
Actual raw/complete mixed GPUarrays,FP64,graphs,loadedimages and operator timing
remain before a model gate. Active R580unchanged;no concurrent second GPU scope.
[Preparation](validation/qwen-iq2-weight-address-qualifier-2026-10-29.json).

### P01 original-Q8 SSM full-model result — R580

The retained R578component benefit now survives the complete model comparison
against saved selected R509,including integration overhead. Whole-curve
PP+0.132272%,both pairs+0.146249/+0.118298%,85/128cells favorable in both;
6both-negative and37mixed cells remain. All768warm/measured samples,770output/
input frontiers,actual SSM selection/other geometry,148hashes,exact CPUreplay
and owned external release pass. Retain the small positive for automatic normal
prefill delivery;native AR/shape/alignment fallback and product/caller proof
remain before default selection. No minimum-gain cutoff,post-hoc context fit
or unchanged full256Kretry. Separate instrumented SSM/unchanged families slow,
with exact signed closure;not throughput,physical-bandwidth or occupancy proof.
Ordinary AR dispatch unchanged;guard+0.035896%is not causal decode acceleration.
P01broader fragment reuse and R583IQ2GPU gates remain;MTPpaused.
[Complete curve/decision](validation/qwen-ssm-q8-buffer-model256k-2026-10-29.json).

### P02 original-IQ2 address delivery result — R587

Actual exact-object qualification now closes:24raw records/all65536scale bits/
eight phases;1740complete numerical pairs/6528FP64witnesses,12changed graph
replays/9216actual arguments,whole loaded images/four exact profile ledgers,
360hashes and identical saved-array CPUreplay/external retirement pass.
Global32complete gather latencies-0.149798/-0.061703%,9/12favorable;gather1AB
+0.047742%and every slower sample remain. Retain this small positive for actual
shared-model overhead/guard admission;do not veto by an arbitrary gain floor or
claim all-order/model speed. Buffer32+1.492768/+1.629171%,0/12favorable,and both
order strata slower remains privateOFF. Fewer static packets do not admit it.
Profiles also shift unchanged tail time and establish no resource/DRAM cause.
Original66-byte data/rounding/WMMA/SwiGLU/barriers/native tails stay. NormalR584
and MTPpause stay. Next exact global32C17caller/CPU-sanitizer/ISA integration,
then fresh actual-model images/launches/output/PP2048-TG128;no unchanged
component retry or broader P02/2300PP/37AR closure.
[Qualified result/decision](validation/qwen-iq2-weight-address-decision-2026-10-30.json).

### P01 dominant fixed-path intake — R595

- [x] Reuse R593native-control trace with actual CSV/archive/executable hashes;
  classify56names/13families and close all phase time with zero residual.
- [x] Price reached original-Q8 M2560/K6144recurrent output from36tensor
  descriptors and288actual grid bindings;561.015ms/5.353%prefill.
- [x] Bind exact complete native image/function/metadata in actual control;
  packed-half already exists,221VGPR/49,152LDS/zero scratch.
- [x] R596builds same-ABI/tile/rounding private buffer32weight-address controls;
  matched native/25old GPUfunctions/12host entries exact,four CPU/sanitizer tests pass.
- [x] R598qualifies full numerics/FP64/graphs/operator timing; actual model
  admission remains open below.
  No new quantization or unchanged IQ2retry. Broader P01/P05remain open;R584
  selected,MTPpaused,no E/Fclosure.
[Receipt](validation/qwen-dominant-fixed-path-intake-2026-10-30.json).

### P01 private recurrent-output Q8 control — R596

Source/host/ISA preparation closes. Original34byte Q8data and packed F16operand
rounding,ordered K16matrix products,tails,LDS/barriers,F32output stay. Buffer32
has214versus221VGPR but3218versus3198static packets;no speed/occupancy verdict.
All25old functions/metadata and matched native full instructions are exact.
Four focused normal/sanitizer tests pass;initial reader1and exact correction
remain. Actual GPUarrays,FP64,alignment,graph/image and full-operator timing
are the next gate,not a default/model promotion. Broader P01/P05remain open;
R584selected,MTPpaused,no E/Fclosure.
[Receipt](validation/qwen-output-q8-address-preparation-2026-10-30.json).

### P01 Q8 output qualifier preparation — R597

- [x] Link immutable R596numerical object;complete27-function image exact.
- [x] Prepare integer transport/all scale encodings and full operator/FP64/
  graph/timing reader;41rejecting controls,189bad ABIcontracts per normal/sanitized
  run and complete84pair CPU-synthetic protocol pass. Not GPUevidence.
- [x] R598executes actual raw/numerical/FP64/changed-graph/loaded-image and
  complete operator comparison. All warmups,orders and negative samples remain.
  Actual model/default admission stays open below;R584selected,MTPpaused.
[Receipt](validation/qwen-output-q8-address-qualifier-2026-10-30.json).

### P01 actual Q8 output component — R598

- [x] Execute the frozen raw/full numerical/FP64/graph/loaded-image scope:
  two commands/review/driver0,84 full array pairs,1344 witnesses;52 hashes,
  exact saved full-array CPU replay and two external retirement scans pass.
- [x] Retain all14 rounds/two warmups. Complete operator3.126191403 to
  3.117162757ms (-0.288807%);6/12 favorable, native-first+0.270339%,
  candidate-first-0.843274%. Small positive retained,stable gain unproven.
- [x] R599binds the actual shared C17exact2048-row prefill caller and
  same-composition OFF/ON products;actual model qualification remains below.
  No unchanged component retry or unmeasured shape expansion.
  R584selected,MTPpaused;broader P01/P05 and E/F remain open.
[Receipt](validation/qwen-output-q8-address-component-2026-10-30.json).

### P01 Q8 output actual-model preparation — R599

- [x] Centralize the original bounded address arithmetic unchanged;C17 owns
  exact2048-row/M2560/K6144 selection,nonoverlap,span and native fallback.
- [x] Link real dense C ABI in bench/server/captured with one qualified27-function
  GPU image,no numerical compilation;all25native functions/12host entries,
  other35whole images and all existing core/matrix/provider members stay exact.
- [x]14normal/sanitizer tests pass,including actual entry forwarding,sticky
  failures and the retained491520offset oracle. No actual model launch yet.
- [x] R600executes same-binary OFF/ON C1AR PP2048/chunk2048/TG128;actual
  selected kernels/full outputs/loaded image and separate PP/AR timing pass.
  All negative samples/order strata retained;normal acceptance remains below.
  R584selected,MTPpaused;latest actual releaseR598,no futuregrant,E/Funchanged.
[Receipt](validation/qwen-output-q8-address-model-preparation-2026-10-30.json).

### P01 Q8 output actual-model8K result — R600

- [x] Same binary/path OFF/ON canonical C1AR PP2048/chunk2048/TG128 ABBA;
  two8K/TG1profiles,two warmups,four walks,all commands/review/driver0.
- [x] Actual144candidate versus144native output launches,identical complete
  module/full output IDs and other dispatch geometry;148hashes/exact saved CPU
  replay/two external retirement scans pass. Signed profile closure residual0.
- [x] Retain small PP+0.191332%,all four context means positive,7/8pairs.
  Complete-curve AB-0.007356%/BA+0.390264%;ordinary AR-0.034683% has opposite
  pair signs. No gain floor,causal AR loss or strict noninferiority claim.
- [ ] Qualify the retained private output-Q8 candidate across the full256K
  curve and ordinary-AR/normal delivery guard. No post-hoc context cutoff or
  unchanged component/short-curve retry. R584selected,MTPpaused,E/Funchanged.
[Receipt](validation/qwen-output-q8-address-model8k-2026-10-30.json).

### P01 Q8 output full-context method — R601

- [x] Reuse exact R599binary/R600same-path protocol;no numerical compilation.
  Freeze all128frontiers through256K,PP2048/chunk2048/TG128,C1AR,noMTP;
  two full diagnostic traces,two warmups,four full ABBA walks,CPU100C/whole12000s.
- [x]206CPU method refusals/full eight-case synthetic oracle and21fresh-state
  controls pass;all24owner helpers/main unchanged. R600closure/148hash/replay
  and fresh registry/KFD/model/storage/resources verified;actual admission passed.
- [ ] Complete the live comparison,all770model frontiers/4608target calls per
  profile,collection/hash/exact CPUreplay,strong/release/external scans and full
  signed PP/AR/context decision. Results pending;no promotion or E/Fclosure.
  R584selected,MTPpaused,no second GPU scope or futuregrant.
[Method](validation/qwen-output-q8-address-model256k-method-2026-10-30.json).
