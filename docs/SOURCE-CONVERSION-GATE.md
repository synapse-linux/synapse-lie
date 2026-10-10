<!-- SPDX-License-Identifier: MIT -->
# Patched TensorFold source-conversion gate

The target here is the pinned, recipe-patched TensorFold MLX Qwen Flash Next
five-stream, one-GPU, physical-token-ID AR path with affine4/group32 weights,
SSD PLE and KV8. MTP and vision are owned by separate worktrees. Optional
ModelOpt/TP2 branches are recorded separately and do not substitute for this
baseline. The `40 checked, 21 open` count in `ALGORITHM-PARITY.md` mixes source
and runtime acceptance: it is **not** a conversion percentage.

**Owner gate (2026-10-10): no build, CTest, sanitizer run, GPU run or benchmark
until every selected-path source-conversion item below is closed.** Reading
source, editing C/CUDA and recording a source correspondence ledger are the
current work. Closing this gate requires operation, precision, dispatch,
State/cache and caller-order correspondence against the exact patched source;
matching token IDs or timings cannot close it. Keep C17 reactive ownership and
resource policy as explicit LIE additions. The later numerical, fault,
generated-code and performance acceptance remains in `ALGORITHM-PARITY.md`.

The current source contains the main inference path, but the complete
operation-by-operation ledger has not been signed off. These are the remaining
source tasks; mark each box only when the named mapping and any correction are
recorded. Update `ALGORITHM-PARITY.md` and `PROGRESS.md` whenever a box changes.
The historical source-file correspondence ledger reached **48/48** after its
earlier 44/48 checkpoint. The later reviews of `kvcache.py`, `state.py`,
`forward.py`, `multi.py`, `kvquant.py`, `attention.py`, `attn_multi.py`,
`gdn_multi.py`, `decode.py`, `gdn_io.py`, `gdn.py` and `glue.py` were reviews of
already-mapped selected paths, not twelve newly converted files. Do not use
those reviews as a second file-count metric. The remaining work is the open
operation-level source gate below; optional MTP, vision and other excluded
branches remain separately scoped.

- [x] Cold load: compare original read-run grouping, layer order, affine4
  group32 packing, per-plane scale/bias offsets, calibration and resident HC
  preparation with the selected native callers; correct any differing
  operation or order. The selected MLX world-one loader is source-mapped;
  installed bytes and peak memory remain later acceptance.
- [x] Startup: map original allocation, graph warm/capture, synthetic request,
  reset and ready-state order to the native startup path; correct omitted
  selected actions. SDK allocation behavior is later acceptance. In the
  selected five-stream SSD route, capacity admission and weight loading precede
  collective/scheduler creation; whole-table PLE prefetch/locking and graph
  capture are skipped; the synthetic warm and State retirement precede request
  admission. The serial facade orders page readiness, optional graph warm,
  synthetic warm/reset and request creation before `READY`.
  - [x] Five-stream `MultiDecoder.warm` prompt length is
    `min(prefill_rows+WARM_TAIL+1, capacity-depth-2)`; C now retains the final
    row and follows the same clipped length. Other startup operations remain
    open.
  - [x] One-stream `decode.warm` uses `min(prefill_rows+WARM_TAIL+1,capacity)`
    and `keep_at=entry_end(prompt)=max(1,rows-1)`; the serial warm owner now
    applies that cut and retires it before reset. Other startup operations
    remain open.
- [x] Admission: map `MultiDecoder.admit/_make_room` and prefix slot selection
  to C17 policy, including growth, newest-request termination, kept eviction,
  waiting and error retirement; correct source mismatches. The C policy keeps
  the original output clipping, LIFO slot choice, growth/alone behavior,
  oldest-kept eviction and oldest-first room pass. Newest-stream termination
  publishes the ended slot; the selected caller now marks its `Stream` failed
  before retiring that slot's State. Prompt/compute/grammar/GPU failure details
  remain under the separate Failure path.
- [x] Prompt scheduling: map `_fill/_pieces/_pass_rows/_order/_note_passed`
  and foreground arrival to actual C17 collective and client decisions under
  competing streams; correct source mismatches. `prompt_policy.c` preserves the
  live/idle row cap, 128-row minimum, truncation to 64-row multiples,
  overdue/background/remaining-row order, stable arrival ties and 16-ending
  cap. Collective `begin` updates starvation credits only for an actual prompt
  pass. The benchmark client continues a prompt fill only while no live decode
  or queued foreground arrival requires yielding; a held NoRoom request remains
  distinct from the foreground queue. Its no-grammar timing sample now starts
  before decode-window construction and selection/forecast, matching
  `MultiDecoder.round`; grammar filtering stays outside timing when enabled.
  Background scheduling is outside this all-foreground profile.
- [x] Prompt preparation: map original read-ahead, per-segment SSD PLE gathers,
  HOST plane fills, DEVICE copies, IDs upload, cuts and ending-row selection
  to the native mixed and prompt-only paths; correct source mismatches. The
  selected no-draft path matches read-ahead order, segment offsets, SSD PLE
  gathers, HOST/DEVICE plane order, ID lifetime and ending-row projection.
  `MultiDecoder._point/_cuts` produce no cut when drafting is disabled, so the
  native path correctly omits MTP absorption and kept-point snapshots; those
  remain outside this profile.
  - [x] Before a new cohort overwrites pinned token/PLE/last staging, observe
    the prior event of each selected role. The C17 owner now refuses
    `begin` without mutation while a selected copy is pending; benchmark clients
    and warmup retry through the reactive wait. Source-only
    [lifetime ledger](STAGING-LIFETIME-SOURCE.md); unbuilt and untested.
  - [x] In a prompt-only selected AR pass, derive future n-gram keys from
    committed history plus the current piece, submit read-ahead before the
    pinned staging wait and consume its result once at matching `begin`.
    Source-only [ordering ledger](STAGING-LIFETIME-SOURCE.md); unbuilt and
    untested.
  - [x] Keep the synthetic warmup's selected window and forecast in its C17
    owner across reactive staging retries; start read-ahead before that wait
    and consume it in the matching prompt begin. Source-only
    [ordering ledger](STAGING-LIFETIME-SOURCE.md); unbuilt and untested.
  - [x] For admitted immutable-text mixed rounds, stage decode first, then
    submit each selected prompt's read-ahead, then await prompt staging reuse
    before copying prompt IDs and gathering PLE rows. Source-only
    [ordering ledger](STAGING-LIFETIME-SOURCE.md); unbuilt and untested.
  - [x] Map selected segment offsets, SSD affine4 PLE gather and HOST/DEVICE
    plane order, and ending-row selection to the pinned source. Record the
    earlier native integer-index upload as a lifetime difference in the
    [stage ledger](PROMPT-STAGE-SOURCE.md); unbuilt and untested.
  - [x] Interior/boundary cut and kept-point State snapshot correspondence:
    the selected no-draft caller has no cut because `_point/_cuts` return
    `None`; no suffix GDN execution or MTP kept-point snapshot is selected.
    Drafting-specific cuts remain in the separate MTP worktree.
- [x] GDN: map the selected no-draft decode chain/replay, intermediate
  precision, scratch/state-bank order, accepted-prefix publication and queued
  successor to native kernels and State; correct source mismatches. The
  selected `MultiDecoder` has drafting disabled, so `_point/_cuts` return no
  prompt cut and the MTP kept-point snapshot branch is unreachable. This
  closes source correspondence only; queued-fault handling remains under the
  separate Failure path.
  - [x] `qwen4_exp/cuda/gdn.py` wrapper: scratch K/V/G/beta shapes and dtypes,
    derived C/PW widths, chain argument order and accepted-prefix replay map to
    the C17 serial GDN ABI.
- [x] Attention and QSA: the selected text path maps the `attention.py` and
  `attn_multi.py` operation order to native owners. `attn_prep.cu` publishes
  the normalized/rotated Q and index query plus KV8 codes/scales; `qsa_score.cu`
  pools complete four-key blocks and scores each sparse row; `qsa_select.cu`
  emits the top 512 blocks with lower-ID ties and the unfinished tail;
  `attention.cu` consumes 64-key tiles inside 512-key chunks, applies the
  online softmax/rescale and BF16 probability boundary, then merges chunk
  partials in order and restores H32. The multistream caller uses each
  stream's absolute end for its dense/sparse decision and chunk bound. The
  selected BITS8/ratio4/top512 geometry and the source operand/layout
  corrections are recorded in [attention source](CUDA-ATTENTION-MATRIX-SOURCE.md),
  [merge source](CUDA-ATTENTION-MERGE-SOURCE.md), [QSA source](CUDA-QSA.md),
  and the existing per-file entries in `PROGRESS.md`. LIE's status/finiteness
  guards, alias checks and safe aligned4 fallbacks are explicit ownership
  additions. Source-operation correspondence is closed; compiled layout,
  numerical, fault and performance qualification remain deferred. No build or
  test was run.
- [x] RoPE: the selected text path uses MODE0 absolute token positions.
  `glue.py::_prep_row` and `attention.py::_pool_block` map to
  `attn_prep.cu::prep_row`, `qsa_score.cu::pool_block` and
  `rope_math.cuh`: each normalized partner is reread and independently
  rounded to BF16, the angle is position times the selected inverse frequency,
  the signed partner/sine product is combined with value/cosine, and the
  result crosses the same BF16 boundary before KV8 H32/quantization or QSA
  storage. Only the first 64 channels rotate for the selected D256/half32
  geometry. Image MODE1/MODE2 are outside this text-only profile. The C guard
  on positions beyond exact FP32 integer range cannot trigger under the
  selected 262144-token context. No source-level mathematical difference
  remains; CUDA trig lowering, FTZ and output values remain later acceptance.
- [x] HC prefill: the selected `forward.py` path matches the native dispatch:
  write/norm fusion is considered for prompt batches above 16 rows and enabled
  only after its per-device byte check; tiled up/mix is considered only for
  eligible 4-stream D2560/LOW320 batches at 512+ rows and its own byte check;
  otherwise the released fragment down/activation/up/mix path runs. The
  `hc_fused.py` writeback and norm boundaries, `hc_upmix.py` ordered group32
  BF16-weight MMA, rounded projection conversion, gate/product BF16 boundaries,
  ascending stream accumulation, mixed output and group32 sums map to
  `hc_write_norm.cu`, `hc.cu` and `hc_prefill_upmix.cu`. The selected source
  dispatch/arithmetic mappings are recorded in `ALGORITHM-PARITY.md` and
  `CUDA-HC-FUSED-SOURCE.md`. Generated arithmetic, current-build values and
  performance are later acceptance; no build or test was run.
- [x] HC decode: selected D2560/S4/LOW320 down/up paths preserve the pinned
  SK32/GPI2 down and GPI2 up group order, PSS/inverse and BF16-normalized A
  producers, tiled group32 word/scale/bias coordinates, ordered MMA/scale/bias
  accumulation, BF16 activation/injection and stream mix. The native paired
  async ring uses four group entries, commits down H/SCALE/words and up
  words/ACT in the recorded original order, waits with the selected 6/4
  allowances and refills retired groups in place. The prior register-only B
  path was corrected to the original
  shared `ldmatrix.x4` operand coordinates; the source coordinate proofs and
  current source maps are in [HC decode](CUDA-HC-DECODE-TILED-SOURCE.md),
  [producer mapping](CUDA-HC-DECODE-PRODUCERS-SOURCE.md) and
  [async mapping](CUDA-HC-DECODE-STAGING-SOURCE.md). Source-operation
  correspondence is closed. Generated register payload, full schedule,
  numerical/fault and performance acceptance remain later gates; no build or
  test was run.
- [x] MoE/QMM: `tensorfold/cuda/moe.py` maps the selected row-wise BF16 router
  projection, FP32 top-k with lower-ID ties, renormalized BF16 routed weights,
  BF16 shared-gate sigmoid, and shared expert in the final slot to the native
  router/selector and grouped-expert path. Stable expert/pair grouping,
  gate/up then down, selected decode/prefill tiles, ordered group32 affine
  accumulation, and deferred slot combination at HC writeback retain the
  pinned order and rounding boundaries. `qmm.py` and the numerical QMM/expert
  bodies are covered by the existing [source audit](CUDA-QMM-EXPERT-SOURCE-AUDIT.md);
  the serving binding keeps the original expert prefill mode for decode and
  uses the separate prompt mode. LIE's invalid-ID/finiteness guards remain
  explicit safety additions. Source correspondence only; no build or test was
  run.
- [x] KV/PLE State transaction: close the cross-file accepted-state path for
  the selected no-MTP/no-vision baseline. The three child files below are
  already source-mapped; the remaining work is the transaction across a whole
  prompt, decode and mixed round.
  - [x] `qwen4_exp/cuda/kvcache.py` serving operations: dtype admission, KV
    row geometry, zero-initialized K/V and scale storage, and prefix-preserving
    resize map to the C state allocator and ordered cache storage. Fixed C
    state now zeros its KV planes and owns the original one-element F16 scale
    buffers for BF16 while hiding them from numerical views; dynamic storage
    already zeroed new planes and retained the requested prefix. `clone` and
    reference-quantizer helpers in this module are test utilities, not serving
    operations. This closes only this file's serving operations; State
    transitions and commit/rollback remain open.
  - [x] `qwen4_exp/cuda/state.py` selected no-draft lifecycle: construction,
    position publication, cache byte geometry, 8192-row ensure/resize and
    reset map to the C17 State, cache-policy and ordered cache-storage owners.
    Base KV/index rows retain `pos`, pooled rows retain `ceil(pos/ratio)`,
    reset keeps cache allocations while clearing recurrent/conv/PLE State, and
    EOS history is restored. `snapshot/restore/copy_prefix` require draft or
    prefix reuse and remain in the separate MTP slice. This closes this file's
    selected operations; cross-file accepted commit/rollback and PLE-history
    ordering remain open.
  - [x] `qwen4_exp/cuda/forward.py` selected no-MTP/no-vision text path:
    staging/read-ahead, per-layer forward order, final-row/logit publication
    and accepted-prefix commit map to the native collective/serial owners.
    `commit` requires `1..R` rows and a full prompt chunk; C now enforces the
    same prompt rule, and PLE tail shifting uses only the accepted prefix.
    `cut_snapshot` is draft-only and excluded. Cross-file rollback/fault and
    end-to-end ordering remain open.
  - [x] `decode.py::round` accepted decode rows: `cuda.streams.accept` and
    `lie_draft_accept` both build first-child parent/token links, stop before
    extending an EOS path, and cap the path at remaining output room. C's
    `verify_plan` emits `tokens[path[1:]] + terminal`, commits exactly the
    first `kept` input rows, counts the full executed window, and exposes only
    `base_pos + kept`; KV8 K/V/index proposal suffixes remain beyond that
    accepted frontier just as in Python. `committed` matches grammar advance,
    last/EOS detection, draft suppression and output `take` order. Static
    comparison: `multi.py::round`, `streams.py::accept`, `draft_accept.c`,
    `cuda_qwen_collective_verify.c`, `cuda_qwen_requests.c` and
    `cuda_qwen_collective_forward.c`.
  - [x] `gdn_multi.py::keep` accepted recurrent rows: Python toggles the
    scratch parity and retains each accepted segment's first `kept` row IDs;
    C publishes the same segment base/count and parity through
    `lie_pending_rows_publish_queued_accept`, binds those prior rows as the
    next tree's pending fold, and shifts convolution windows by the same
    counts. Host frontiers publish after ordered DEVICE work is queued, while
    the GPU ticket/table loans remain until the reactive completion boundary.
    Terminal-stream removal remains in the separate State-reuse task.
  - [x] `forward.py::commit` PLE tail prefix: C shifts PLE history by `keep`,
    not by the full candidate segment, and rejects partial prompt-chunk commit
    before any mutation. Source correction is recorded in `PROGRESS.md`; no
    runtime claim is made.
  - [x] Per-slot position/history publication in prompt-only, decode-only and
    mixed rounds: compare Python commit timing with device position writes,
    pending GDN acceptance, PLE tail movement and the host `positions[]`
    frontier. Preserve the source's publish-after-enqueue boundary and resolve
    any ordering mismatch before slot reuse.
  - [x] Terminal State reuse after accepted work: trace request completion,
    queued-work retirement, cache-policy slot release and State reset so a
    new request cannot observe stale KV, GDN or PLE state. MTP snapshots and
    prefix-fork restore stay out of this baseline and in their owning worktree.
- [x] Final projection: final pending writeback, norm/mixer/head selection,
  ending-row gather, BF16/F32 boundaries and logits publication map to the
  patched source for selected prompt/decode/mixed callers. The
  [operation ledger](FINAL-PROJECTION-SOURCE.md) records the exact order and
  separate HC/QMM numerical-body gates; no build or test is claimed.
- [x] TensorFold sampling: map greedy/stochastic candidate selection, keyed
  draw, EOS/count ordering and prompt/decode publication to the selected C17
  callers. The selected world-one path uses the pinned top-k candidate set and
  `choose_rows` order. Grammar masks and raw logprob capture are LIE-only
  additions, not missing TensorFold sampling operations; their error and
  retirement correspondence remains under the failure-path item.
- [x] Failure path: map original per-request prompt/grammar errors and shared
  GPU faults to native cancellation, other-request continuation and exact
  resource retirement; document deliberate stronger C17 guards separately.
  The [selected prompt-stage ledger](PROMPT-FAILURE-SOURCE-DELTA.md) separates
  implemented request-local prompt recovery from the still-open grammar and
  shared-GPU fault branches:
  - [x] Selected no-MTP HOST PLE read/prefetch failure: C17 owner marks every
    selected prompt piece, drains the loan and queued copies, keeps the mixed
    decode batch; both benchmark clients retire failed slots. Source only,
    unbuilt and untested under the owner's conversion freeze.
  - [x] Selected no-MTP prompt compute/absorb and mixed prompt-stage errors:
    C routes request-local failures through cancellation and an ordered queue
    drain, then exposes the failed slots for client retirement/reset. Mixed
    forward errors and structural/shared CUDA faults retain the poisoned-owner
    boundary.
  - [x] `multi.py::round` grammar-window rejection: TensorFold wraps matcher
    failures as request-local `GrammarError` before staging. C's
    `lie_grammar_stream_prepare` marks only that Stream failed; its caller
    drops the retained GDN rows, resets the slot and continues preparing the
    other live windows. The all-filtered case returns before prompt selection,
    matching Python's early return.
  - [x] `multi.py::round` grammar-mask failure: `constraint.mask` is after
    forward and uncaught in the pinned source, so it aborts the whole round
    before acceptance or output. C's async mask failure likewise poisons the
    collective without publishing an accepted token/position; owner poisoning
    is the deliberate safety guard because the completed forward may already
    have mutated recurrent device State.
  - [x] `multi.py::round` grammar-advance failure: TensorFold catches matcher
    exceptions after `forward.commit`, preserves the accepted prefix, marks
    only that Stream done/error and skips `take(new)`. C commits/counts the
    same prefix, fails only that Stream and suppresses its output while other
    verified Streams continue.
  - [x] Shared CUDA/device failure mapping: classify failures before enqueue,
    after partial enqueue, at completion observation and during GDN acceptance.
    Match Python propagation where recoverable; keep C owner-fatal only where
    queued device state makes rollback unsafe, and record each boundary.
  - [x] Cancellation and close after partial work: trace prompt I/O loans,
    grammar-mask tickets, sampler tickets and GDN pending rows through cancel,
    drain and retirement. Ensure State/cache/grammar resources are released
    once, only after their last asynchronous user has retired.
- [x] End-to-end ledger: record every selected branch/caller in execution
  order with pinned original and native source anchors, explicit BF16/F32
  conversions and intentional reactive additions. Resolve every concrete
  mismatch found in the preceding items and sign off the fixed baseline.
  - [x] Prompt-only flow: `MultiDecoder._fill/_pass` through read-ahead,
    `stage`, forward, final-row projection, prompt commit, sample and `_joined`;
    record each C owner and each host/device boundary in the same order.
  - [x] Decode-only flow: `MultiDecoder.round` through grammar window,
    `stage`, GDN/attention/HC/MoE, grammar mask, sampling/acceptance,
    recurrent/cache commit and Stream output; record the exact selected calls.
  - [x] Mixed flow: decode stage first, prompt read-ahead and staging reuse,
    `compute_mixed`, per-role commit and prompt join; prove the C reactive
    waits preserve the source's data dependencies and commit order.
  - [x] Crosswalk completion: every selected source operation has a pinned
    TensorFold anchor, a C/CUDA owner and the exact conversion/rounding point;
    mark MTP, vision and LIE-only behavior explicitly so no selected operation
    is hidden inside a broad “parity complete” item.

After all boxes are checked, resume one coherent build and focused correctness
qualification under `COORDINATION.md`, then compare numerical State/logits and
only afterward run the requested performance campaign. No standing GPU lease
or future test admission is implied by this document.
