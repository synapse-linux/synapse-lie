<!-- SPDX-License-Identifier: MIT -->
# Original serial prefill orchestration — source WIP

Shared C17 source now drives original `prefill_begin`, prompt chunk/stops and
kept-state loop through the dedicated serial Engine. It stops with the original
cloned logits and last residual before grammar mask/first sampling/capture/
grammar advance. Request-cache lookup/invalidation, those consumers, synthetic
startup warm and real client/default selection remain. All new/inherited serial
source is uncompiled/unrun; whole-path parity/performance is not accepted.

## Reference and ownership

The unchanged independent reference is TensorFold v0.6.1
17c73e189f5e6a5304cda7ea37f086f9c49b4788, with recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. This controller follows original
`cuda/decode.py` and the snapshot operations in `state.py`, reusing the existing
serial forward/MTP/Cut numerical helpers. No vendor or numerical CUDA body is
changed. Their licenses/notices remain; first-party controller/contracts are MIT.

This is a shared engine component, with no HTTP types or MultiDecoder/cache
policy construction. Typed ABI1 `cuda_qwen_serial_prefill.h` owns immutable full
prompt IDs, sorted unique stops, prompt-loop state, original clones and snapshot
loans. It advances the existing serial reactor, PLE wakes, staging event and
model queue. No new inference worker/queue/event or intermediate HOST frontier.
Raw family numerical calls refuse while prefill owns advancement. Parent close
refuses the retained handle. Additive serial status reports prefill retention/
activity; kept status reports resume/final-State pins.

## Original sequence

1. Fresh input resets State, without clearing KV. A same-State resume restores
   its kept snapshot and requires 0<pos<prompt length. If original MTP absorbs
   and a tail exists, process prompt[pos] with that residual using pbuf and
   logits=False, then append one MTP cache row before any new main piece.
2. Normalize stops to sorted unique start<p<len. Each end is min(start+prefill
   rows,next stop). Shorten to an interior keep_at only when that end is a stop.
   Otherwise keep_at can remain an interior Cut. Keep-at-start retains resume.
3. Read ahead up to prefill_rows after the entire current chunk, using history
   after all current IDs. The final chunk alone projects the head. Every chunk
   clones the last main residual; final logits clone precedes that clone.
4. Prepare point residual/interior PLE snapshot before pbuf reuse. Shifted MTP
   IDs are prompt[start+1:end+1]: all R rows on intermediate pieces, R-1 on
   final pieces. Skip empty MTP on a one-row final piece. MTP appends its length
   before the complete R-row main commit.
5. Finalize Cut or the post-commit boundary snapshot. Optional kept events pause
   at the original callback positions; transfer into caller-owned prefix cache
   before the next piece. Final e.kept preserves the designated keep_at, or the
   last point when no designated point is present.
6. Return queued cloned logits/last residual. The caller next masks grammar,
   samples keyed at prompt length, captures original logprobs and advances the
   grammar. Those consumers are not yet wired into this serial controller.

The actual original synthetic warm formula is min(prefill_rows+18+1,capacity).
At prefill_rows2048/capacity>=2067, it is a full2048 plus final19 rows, Cut18
and shifted MTP18. Prepared decisions preserve the code, not its stale comment
about a partial18/MTP17. The full warm/sample/kept-clear/reset sequence remains.

## Lifetimes, admission and failure

Metadata admission covers copied prompt/stops and the controller. DEVICE delta
is final vocabulary BF16 clone plus the two-last-residual peak while replacing
the old clone. It is checked against controller baseline and actual whole-family
remaining reservations before linking/allocating. Kept snapshots have their own
exact admission at each point; request-cache eviction/budget policy stays with
the future request owner. Complete LIE input/admission validation precedes State
changes, an explicit control boundary distinct from Python's exception order.

Resume and final kept-State pins prevent close while referenced. Callback handles
transfer ownership without retaining all past snapshots; a finite request cache
can retire old non-final handles during prefill. Internal final ownership is
transferable at READY. A borrowed final handle remains pinned until close.

Clones are queued DEVICE values. Before first-token consumers, one final guard
readback covers main/MTP/commit; the existing actual sampler's latest checked
later completion qualifies it. The earlier primitive final-forward diagnostic
is skipped for this owner, and no extra event is armed. Foreign completions are
observed, never retired here. DONE releases numerical eligibility but keeps
clones/snapshot pins until checked close; callers retain residual storage through
every initial draft reader. Close refuses live kept views/reference pins and
family MTP sources using clones or owned snapshots before latching cleanup,
so the actual consumer can still progress and retire.

External mask/sampler/capture borrowers abort first. Own serial abort cancels/
observes I/O and drains the same queue; failures retain handles and reservations.
Partial clone/kept/retirement failures poison or block future family work until
checked cleanup. Normal close requires DONE. Pins and finite reservations release
only with corresponding successful cleanup; no parent storage is destroyed here.

## Prepared controls and remaining gates

Config-only admission controls cover36 primary/twin/depth/KV-metadata/MTP-model
shapes, one-byte-below budgets and unchanged destinations on refusal. Seven
literal original piece traces cover actual warm tail, clipping/one-row cases,
interior Cut, shortening at a stop, callbacks and keep-at-resume. The same private
piece-decision function is selected by the real controller. Controls remain
uncompiled/unrun and are not runtime lifetime, GPU, arithmetic or speed evidence.
KV4 is still metadata-only; selected real baseline is affine4/world1/BF16 text.

Finish original longest-prefix/cache invalidation and actual request sampler/
grammar/logprob/draft/decode orchestration, synthetic warm and client selection.
Then one grouped coherent build, focused controller lifetime/fault/order/alias/
partial-close controls, CTest/ASan/UBSan; installed original SDK/tokenizer/graph
qualification; actual original-weight full State/logit/token/grammar/failure
parity; matched repeated performance. Fresh global coordination/original leases
precede remote activity. Terminal Bench remains last.

Source receipt: `benchmarks/2026-10-07/serial-prefill-source/verification.json`.
Local commands/actual exits/read observations/source archive and commit receipts:
`evidence/serial-prefill-dev-r1/`. Sealing verifies source metadata only.
