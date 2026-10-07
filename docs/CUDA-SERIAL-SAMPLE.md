<!-- SPDX-License-Identifier: MIT -->
# Original serial first-token and main-round consumers — source WIP

Shared C17 source now connects actual serial prefill/cache and main forward to
original main sampler, optional CUDA grammar mask, raw capture, accepted-prefix
commit and grammar advance. Functional source only, uncompiled/unrun. Complete
draft/decode/last-absorb/timing, independent no-draft twin, synthetic startup warm
and real client/default selection remain; no whole-path parity/performance claim.

## Provenance and shared ownership

Independent frozen TensorFold v0.6.1 source
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, supplies `cuda/decode.py`
Engine.sample, prefill and serial_decode/mtp_decode consumer order. Existing
sample_rows, Torch masks and raw capture numerical ports retain their separate
licenses/provenance. Vendor/numerical bodies are unchanged. First-party C17
control/contracts are MIT; no peer/DS4 artifact import.

`cuda_qwen_serial_sample.h` adds typed ABI1 core control, without HTTP, Stream,
MultiDecoder constructor or collective request policy. Existing model queue,
stage event/polling, PLE wake and completion only; no new worker/queue/event.

## Original execution order selected in source

First-token entry borrows exactly one READY prefill/cache output, then mask(None),
sample keyed at len(prompt), direct raw capture, grammar advance and final cache
same-object remember. Prefill clones remain owned for original initial draft.

Serial main rounds use one pending input and mask(None) AFTER forward.
Speculative rounds prepare Constraint._window with parents[-1,0,...] and trim
BEFORE forward, then mask the exact prepared generation. ALL main windows use
sample_rows single1, absolute State.pos+1+r and VALUES-before-IDs HOST transfer
order, including multi-row verification. Grouped MultiDecoder ordering is not
substituted. Concrete numerical samplers retain their original branch/order.

Physical HOST picks appear only after actual sampler completion. Mask loans
retire through that newer checked generation with no additional tail event.
The producer's earlier diagnostic readback is checked before capture. Keep starts
at one and accepts consecutive matched drafts until mismatch or requested EOS.

Capture uses DIRECT contiguous logits[:min(keep,remaining)], with no index_select,
and the original separate chosen/scores/IDs HOST frontiers. Main producer
retirement uses the latest actual sampler/capture point; accepted-prefix commit
precedes grammar advance of ALL sampled[:keep], including original overshoot.
Main commit is queued; the result point is not an end-of-generation fence.

Result exposes completed HOST picks, verified width, keep and emitted counts.
It does not emit client tokens, define decode timing or perform final absorption.
No residual DEVICE loan is published: the future request/draft owner must retain
its actual prefill/main producer through original readers before scratch reuse.

## Reservations, lifetimes and failure

Creation needs an idle bridge and no other State's scratch owner. It holds a
fresh exclusive original grammar or probability collector; original generate
rejects both together. Caller supplies original compiler/tokenizer/EOS and an
immutable original LSE artifact outliving close; SDK qualification remains.

Every private profile is charged to the serial family before construction.
Mask geometry is planned first. SDK-dependent sampler/capture temporarily reserve
the remaining startup ceiling, shrinking only on success to actual queried
private sizes. Partial failure retains that ceiling until checked close. These
are reservation bytes, not CUDA segments, opaque XGrammar/runtime bytes or fit.
Profiles are created once per component with no hot C allocation/query. Real
startup/request reuse and its cost still require client integration/measurement.

Active consumers gate unrelated family advancement. Public destinations cannot
alias copied chain, picks or positions; only the bounded owner transition may
supply its chain as primitive input. Parent close refuses the consumer handle;
HOST result loans refuse next begin/close until release. Abort retires only these
actual consumers before serial queue drain. Failures retain exact handles, holds,
partial collector effects and reservations. No foreign frontier/process is retired.

## Grouped acceptance gates

All new/inherited serial source remains uncompiled/unrun. Finish source blocks,
then ONE coherent build and meaningful real-controller lifetime/alias/partial-
construction/cancellation/fault/close CTest and ASan/UBSan campaign, as requested.
Do not use tests that merely mirror implementation decisions as acceptance.

Fresh coordination/original leases then precede installed original SDK/tokenizer/
LSE and Torch graph barrier/pool/capture-stream qualification, real-weight full
State/logit/token/grammar/failure parity and matched repeated performance.
Full request/startup/client must exist first. Historical GPU evidence does not
qualify this checkpoint. Terminal Bench remains last.
