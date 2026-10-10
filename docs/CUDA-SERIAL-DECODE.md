<!-- SPDX-License-Identifier: MIT -->
# Original serial and MTP decode — source WIP

Shared C17 now connects the actual first/main sampler, original absorb/chained
draft and original serial_decode/mtp_decode outer loop. This is functional source,
uncompiled/unrun. Whole-engine parity and performance remain unproven. Actual
startup/warm/fallback/request source is now connected in
[CUDA-SERIAL-REQUEST.md](CUDA-SERIAL-REQUEST.md). Real client selection and the
grouped acceptance campaign remain.

## Provenance and shared core

Independent frozen TensorFold v0.6.1 source
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, supplies `cuda/decode.py`
Engine.sample/sample_draft, absorb/draft, serial_decode and mtp_decode. Existing
isolated numerical ports keep their original licenses/provenance. Vendor/CUDA
numerical bodies are unchanged; first-party control/contracts are C17/MIT.
No peer/DS4 artifact or qualification is imported.

`cuda_qwen_serial_decode.h` is a typed ABI1 shared core API, independent of HTTP,
bench/eval/chat and MultiDecoder policy. Creation retains this State's concrete
main consumer and, for MTP, concrete draft owner. Existing queue, stage event,
PLE wake and completion bridge are reused. No inference worker/queue/event is
created; no CPU neural forward is supplied.

Output/counter storage is bounded and family-admitted before request timing.
`maximum_tokens` reserves output slack and per-round keeps/widths. This C storage
policy differs from Python's growing lists and needs measured startup accounting;
it is not evidence of memory fit or installed SDK overhead parity.

## Original outer order

Begin takes the current completed first physical token and State position.
Public first-result borrowers can return the HOST loan with `sample_unborrow`
while retaining the DONE producer; `sample_release` also rearms it to IDLE.

Both decode modes perform the original device synchronization, then read the
monotonic start clock. MTP performs initial absorb/draft BEFORE checking the
loop condition, even for an EOS pending token or count1. Count0 runs the original
unused head. A request depth0 with a resident MTP engine still follows MTP's
window/absorb ordering; no premature EOS/depth shortcut is added.

Each main round receives pending plus actual proposals. Grammar pruning changes
the verification width before forward. The actual single main sampler uses
absolute positions, matches consecutive drafts and stops acceptance at mismatch
or requested EOS. Direct raw logprob capture precedes full-R/keep commit.

Original serial bookkeeping appends its one new token BEFORE grammar.advance.
Original MTP records rounds, verified width, trimmed drafted count, accepted
keep-1 and unabsorbed rows BEFORE full grammar.advance, then extends internal
output with ALL kept samples. Callback emission is limited to the remaining
requested prefix. It sees neither the initial pending token nor hidden overshoot.
Returning stop1 ends the already committed/advanced round.

An additional draft consumes the previous DONE producer before that main
consumer rearms. It absorbs all kept rows, replaces proposals and clears the
unabsorbed marker. No Multi _picks/_draft_all policy or different keyed sample
rule is substituted.

At normal stop, both modes perform the original device synchronization and read
the end clock immediately after it. The existing completion bridge covers LIE's
queued final guard/commit readback at that same end boundary. Observing/retiring
that checked bridge and finishing HOST ownership happen after the recorded clock.
The extra guard/bridge work is LIE validation overhead and requires measurement;
source alone does not establish identical transfer cost or performance.

MTP's final unabsorbed keep is absorbed with the original unused last head AFTER
the end clock. No sampler/HOST readback/extra synchronization is added to that
post-timer absorb. Complete State-position delta determines the committed prefix;
returned output is separately truncated to the requested count. Result stores
its committed count so later prefill cannot alter an already completed result.
`tokens_per_second` follows original `(returned_tokens-1)/seconds`.

## Reactive control and pending work

One step advances bounded control, actual producer/consumer work, or a callback.
Stage polling, PLE waits and actual sampler/capture completion use the existing
wakes. The two original cudaDeviceSynchronize HOST boundaries are blocking;
moving them to C does not remove their cost. No new thread is introduced and no
reactive or single-request throughput gain is claimed.

Final unused absorption retains its actual source/model allocation until a
strictly later checked original consumer point or cold queue drain. Once all
post-timer readers are queued, only HOST scratch eligibility retires by SAME-queue
order. Buffers/State/source remain owned, enabling a future independent twin to
enqueue afterward without an extra hot fence. `source_pending` can therefore be
true with no active scratch loan; neither flag proves GPU completion. A later
actual first/main sampler frontier may retire the source without another event.

Whole-request activity gates unrelated family advancement. All model/consumer
APIs refuse callback reentry, including failed-state release/teardown calls.
Private output/counter arrays and metadata cannot alias public destinations.
Main/draft close refuse retained decode holds; parent close refuses the decoder.
Completed HOST result loans prevent decoder reuse/close until release.

Abort preflights foreign main/draft/prefill/cache/warm/output/scratch work, retires
only this decoder's concrete consumer/end frontier, then drains its model queue.
Partial/failing abort retains handles, holds and family reservations. Normal
metadata close leaves final unused absorption owned by the surviving draft/model;
it does not add a post-timer wait. Actual guard/fault/cancel/close qualification
still remains; historical results do not qualify these paths.

## Remaining acceptance

Complete independent serial fallback, original synthetic warm/reset and actual
constructor/request/client selection before ONE coherent build and meaningful
actual-controller CTest/ASan/UBSan for lifetimes, parser/metrics, aliasing, original
ordering, callback stop/reentry, partial failure and pending-source teardown.
Fresh global coordination/original leases precede installed original SDK/tokenizer/
LSE/graph artifacts, real-weight full State/logit/token/grammar/failure parity and
matched repeated original/native performance. Terminal Bench remains last.
