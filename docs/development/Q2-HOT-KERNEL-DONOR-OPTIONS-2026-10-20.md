# Hot-kernel options in Gufo, HipFire and the skill's reference engine

Source-only review, 2026-10-20. No model, GPU, build or benchmark was run for this review. R78 is LIE's candidate trace at physical 2K, PP2048/TG128; its stage sums are profiled kernel durations, not unprofiled throughput. The three other engines' source options are not LIE performance results.

## Evidence boundaries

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
overlaps loads; a previous full-window draft increased VGPR120->157 and code
size without a runtime qualification. Compare a specific staging change rather
than simply unrolling further. Hipfire's WY/WMMA and Q8-state routes change
arithmetic/state precision and stay separate candidates. Donor key-head
association and local packed head ordering must be mapped explicitly.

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

### Delivery checklist

- [x] Verify retained donor reports and relevant deeper source identities.
- [x] Map reached fixed-path costs to actual local callers, shapes and dtypes.
- [x] Separate existing fusions/reuse from residual opportunities.
- [x] Reconcile prior negative trials and logical intermediate-byte budgets.
- [x] Record phase-specific constraints and numerical/observability gates.
- [ ] Complete the residual HC producer/consumer ownership and reduction design;
  reject it if the full-chain byte/work budget grows.
- [ ] Bind and re-attribute the selected new hypothesis on the current parent,
  then qualify complete arrays/state and matched whole-model performance.

This is the source-analysis subtask, not a replacement refactoring roadmap or
a declaration that implementation/performance work is complete. Resume the MTP
prefill diagnostic after this owner-prioritized fixed-path work.
