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

- [ ] Cold load: compare original read-run grouping, layer order, affine4
  group32 packing, per-plane scale/bias offsets, calibration and resident HC
  preparation with the selected native callers; correct any differing
  operation or order. Installed bytes and peak memory are later acceptance.
- [ ] Startup: map original allocation, graph warm/capture, synthetic request,
  reset and ready-state order to the native startup path; correct omitted
  selected actions. SDK allocation behavior is later acceptance.
- [ ] Admission: map `MultiDecoder.admit/_make_room` and prefix slot selection
  to C17 policy, including growth, newest-request termination, kept eviction,
  waiting and error retirement; correct source mismatches.
- [ ] Prompt scheduling: map `_fill/_pieces/_pass_rows/_order/_note_passed`
  and foreground arrival to actual C17 collective and client decisions under
  competing streams; correct source mismatches.
- [ ] Prompt preparation: map original read-ahead, per-segment SSD PLE gathers,
  HOST plane fills, DEVICE copies, IDs upload, cuts and ending-row selection
  to the native mixed and prompt-only paths; correct source mismatches.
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
  - [ ] Finish interior/boundary cut and State snapshot correspondence,
    including the GDN suffix; resolve any remaining selected-path mismatch.
- [ ] GDN: map decode chain/replay and prompt cuts, intermediate precision,
  bank/snapshot order and queued successor to native kernels and State
  publication; correct source mismatches.
- [ ] Attention and QSA: map BF16/KV8 Q/K/V producers, matrix operand/layout
  transformations, softmax/rescale, sparse block selection and merge order
  at every selected shape; correct operation or launch differences.
- [ ] RoPE: map position/frequency preparation, partner reductions, trig
  semantics, rounding and storage boundaries at selected dispatches; resolve
  any source-level mathematical difference. Compiler evidence comes later.
- [ ] HC prefill: map ordinary, fused and tiled mode dispatch, F32/BF16
  boundaries, gate/mix/order and writeback to the patched Triton bodies;
  correct source mismatches.
- [ ] HC decode: map direct-load ring, asynchronous waits, normalized/B/A
  producers, down/up-mix MMA operand and result layout to the patched selected
  specializations; correct source mismatches.
- [ ] MoE/QMM: map router, group sums, expert selection and shared/routed
  projection dispatch, all selected tile/reduction/rounding boundaries and
  weight consumption order; correct source mismatches.
- [ ] KV/PLE State: map every selected position increment, cache encoding,
  accepted-prefix commit, rollback, kept-point restore and PLE history update
  across prompt-only, decode-only and mixed rounds; correct source mismatches.
- [x] Final projection: final pending writeback, norm/mixer/head selection,
  ending-row gather, BF16/F32 boundaries and logits publication map to the
  patched source for selected prompt/decode/mixed callers. The
  [operation ledger](FINAL-PROJECTION-SOURCE.md) records the exact order and
  separate HC/QMM numerical-body gates; no build or test is claimed.
- [ ] Sampling: map original greedy/stochastic selection, grammar masking,
  raw logprob capture, EOS/count ordering and prompt/decode publication to
  the selected native callers; correct source mismatches.
- [ ] Failure path: map original per-request prompt/grammar errors and shared
  GPU faults to native cancellation, other-request continuation and exact
  resource retirement; document deliberate stronger C17 guards separately.
  The [selected prompt-stage ledger](PROMPT-FAILURE-SOURCE-DELTA.md) separates
  the implemented HOST PLE recovery from the still-open compute, grammar and
  shared-GPU fault branches:
  - [x] Selected no-MTP HOST PLE read/prefetch failure: C17 owner marks every
    selected prompt piece, drains the loan and queued copies, keeps the mixed
    decode batch; both benchmark clients retire failed slots. Source only,
    unbuilt and untested under the owner's conversion freeze.
  - [ ] Complete selected prompt compute/absorb failure correspondence and
    exact State rollback/resource retirement across every branch.
  - [ ] Complete per-request grammar failure and shared GPU fault mapping;
    record where the C17 safety boundary deliberately differs.
- [ ] End-to-end ledger: record every selected branch/caller in execution
  order with pinned original and native source anchors, explicit BF16/F32
  conversions and intentional reactive additions. Resolve every concrete
  mismatch found in the preceding items and sign off the fixed baseline.

After all boxes are checked, resume one coherent build and focused correctness
qualification under `COORDINATION.md`, then compare numerical State/logits and
only afterward run the requested performance campaign. No standing GPU lease
or future test admission is implied by this document.
