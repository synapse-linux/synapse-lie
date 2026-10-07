<!-- SPDX-License-Identifier: MIT -->
# Original serial kept State — source WIP

Shared C17 source now binds original Cut/snapshot/restore/cache-prefix copy to
the dedicated serial State. This is the primitive needed by full prefill and
request prefix reuse. The full request path, synthetic prompt warm/reset and
client selection remain incomplete. All new/inherited serial additions are
uncompiled/unrun; no installed SDK, GPU, original-weight or performance claim.

## Provenance and numerical boundary

The frozen independent reference is TensorFold v0.6.1 at
17c73e189f5e6a5304cda7ea37f086f9c49b4788, with recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. This increment follows `State.snapshot`,
`State.restore`, `State.copy_prefix` in original `state.py`, `cut_snapshot` and
the order in `decode.prefill_chunk`, plus Cut consumption in `forward.py`.
Vendor source and numerical CUDA bodies remain unchanged with their licenses
and notices. First-party controller/contracts are MIT.

No MultiDecoder, pending tree or collective cache policy is constructed. The
existing private Cut descriptor and original shared numerical forward helpers
are reused inside the dedicated serial owner. No queue, inference worker,
completion event or intermediate HOST completion is introduced.

## Cut and snapshot order

`cuda_qwen_serial_kept.h` supplies typed ABI1 plan/begin/prepare/finalize,
queued view/ordered retirement, restore/copy/status/checked-close contracts.
Parent serial status adds kept-handle and active-point counts; main options,
window and ticket layouts remain unchanged.

1. Bind one point, 1..R, before prompt embed/layers. An interior point enables
   original prefix chain/back, then lazy whole rec-bank/conv allocation,
   per-layer prefix copies and prefix conv shift, then suffix chain/back and
   cur fix. The original full conv shift still follows. Numerical bodies
   are unchanged in this increment.
2. After forward, the caller clones final logits and last residual as required
   by original prefill. Prepare clones optional point residual, then interior
   PLE tail/history and shifts only that prefix. Boundary State copies defer.
3. Run shifted prompt MTP and append its length, then commit the entire main
   piece. Active points refuse MTP before prepare, wrong MTP mode and partial
   main commits. These refusals preserve original snapshot buffer lifetimes.
4. Finalize the interior snapshot, or clone boundary current rec bank/conv/PLE
   after commit. The kept MTP length is its precomputed prefix length, not the
   final piece's MTP length. Detach Cut only after finalization.

Views describe queued DEVICE data. Same-queue consumers release eligibility
only after all reads/copies are queued. An actual later original sampler or
final completion qualifies the work; READY does not mean GPU completion.

## State restore and prefix copy

Restore copies rec to bank0, sets every cur to0, restores conv/PLE/history and
main/MTP positions, and clears rope delta, drafted count and pending window
metadata. It does not clear or clone KV payload. The caller must ensure that
the retained prefix still resides in this State.

Copy to a distinct matching State uses the same weights/allocator/queue and
copies only accepted main/MTP prefixes: K/V, scales, index keys and FLOOR
complete pooled blocks. It then restores the snapshot. Shared scratch is not
used and no HOST wait is added. LIE separately propagates the existing sticky
asynchronous fault guard before copied State can be qualified; that accounting
launch is distinct from the original numerical payload copies.

These primitives do not yet implement Engine's longest-prefix lookup,
four-entry request cache, branch invalidation or resume-tail MTP. SSD save/load
also remains separate and optional/default-off.

## Admission and cleanup

Plan reserves exactly one rec bank, conv, PLE tail, optional residual tail and
finite handle metadata; no KV clone. Delta admission includes the complete
controller baseline and runtime remaining whole-family budgets before numerical
work. Lazy/partial allocations retain their owner and reservation on failure.

Parent close refuses remaining kept handles. Bound/borrowed points require
checked parent failure/drain before exceptional cleanup. Close also refuses a
live MTP source anywhere in the family. Ordered allocator retirement releases
reservations only after all spans retire successfully; failed cleanup retains
the handle and blocks new family work until retry succeeds.

Prepared config-only admission controls cover 45 valid combinations of depth,
KV metadata format, model MTP presence, primary/twin and optional residual tail,
plus finite-budget/refusal checks. They have not been compiled or run and cannot
qualify Cut arithmetic, runtime lifetimes, prefix copying or performance. KV4
remains metadata-only; selected real baseline is affine4/world1/BF16 text.

## Remaining acceptance

Finish full prefill/stops/kept-cache/resume orchestration, actual request sampler/
grammar/logprob adoption, synthetic warm and real client/default selection.
Then run one grouped coherent build, focused lifetime/fault/order/alias/partial
close controls, CTest and ASan/UBSan; qualify installed original SDK/tokenizer
and graph differences; check actual original-weight full State/logit/token/
grammar/failure parity and matched repeated performance. Fresh global ownership
and original leases precede remote work. Terminal Bench remains last.

Source receipt: `benchmarks/2026-10-07/serial-kept-source/verification.json`.
Exact commands, read failures, source byte archive and commit receipts remain
locally in `evidence/serial-kept-dev-r1/`. Source sealing is metadata only.
