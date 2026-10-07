<!-- SPDX-License-Identifier: MIT -->
# Original serial absorb and chained draft — source WIP

Shared C17 source now connects actual original absorb/draft to the completed
first/main consumer and resident MTP engine. Confidence0 mapped/unmapped and
confidence>0 greedy/top-k/full-width branches are selected without MultiDecoder
_picks/_draft_all policy. All new serial source remains uncompiled/unrun. Outer
decode/last-absorb timing source is connected in [CUDA-SERIAL-DECODE.md](CUDA-SERIAL-DECODE.md).
Lazy independent serial fallback, synthetic warm and
real client/default selection remain; no whole-path parity/performance claim.

## Provenance and original algorithm

Independent frozen TensorFold v0.6.1
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, supplies Engine.sample/sample_draft
and decode.absorb/draft. Existing original numerical ports retain their separate
licenses/provenance; vendor/CUDA numerical bodies are unchanged. Shared C17
control/contracts are MIT; no peer/DS4 code/artifact import.

`cuda_qwen_serial_draft.h` is typed ABI1 core control, without HTTP/client policy.
It borrows the same model queue/stage/completion and holds the current immutable
main sampling profile. No new inference worker/queue/event or CPU neural forward.

The current DONE first/main result provides actual physical kept IDs and residual
source. Initial absorb uses the retained prefill last residual; subsequent absorb
uses main streams[:keep]. Original prior drafted rows rewind before staging, then
kept rows append after MTP submission. Proposal positions are State.pos+1+j,
independent of MTP cache length.

Confidence0 mapped uses original DEVICE I64 mapping and VALUES-before-physical-ID
readback. ALL/unmapped reuses the actual main sample_rows single1 profile, with
no duplicate sampling workspace. Confidence>0 uses Engine.sample_draft's F32,
original LSE/first-max or unsorted top-k, exact one packet/readback and raw-logit
probability. Positive top_k0 uses the FULL draft vocabulary; Multi _picks's
top_k0 convenience width is not substituted.

Mapped confidence preserves original lazy draft_ids.cpu().numpy() once per
engine, before first packet conversion/sampling. An actual DEVICE I64 readback
and its original HOST frontier verify the persistent catalogue's physical HOST
map. Only then is the parent cache marked ready; confidence0 never adds this
readback. This explicit LIE identity check is additional validation overhead;
installed SDK/transfer-scope equality and cold cost still need qualification.

Each selected draft retires the actual MTP output through its completed sampler
point. First low-confidence proposal is appended, then stops; later low proposal
stops BEFORE append. Further MTP uses the last kept head residual for j0 and
head streams[:1] afterward, appending one MTP row/drafted count before sampling.
No grammar mask or EOS shortcut is inserted into the original draft chain.

## Zero-count/final absorb and retained source

Original draft(count0) still runs absorb and the last head, then returns no
proposal. Original final absorb also discards that head and occurs after decode
timing ends. Private MTP unused-output control suppresses the sampler diagnostic
and releases HOST eligibility by same-queue order, with NO added hot sampler,
HOST readback or completion fence. It still performs the original numerical head.

Actual source/allocation ownership remains retained. A prefill pin prevents
closing its residual before a strictly later actual original frontier. The
source-retire API observes but never arms/steals the caller's completion. Its
baseline is recorded AFTER unused MTP submission, so an earlier graph-warm point
cannot qualify that source. Cold close may drain the same queue. This primitive
does not choose the outer decode clock/end point; the new shared decode owner does.

## Lifetime and resource contract

The owner holds main consumer/profile lifetime and pins an initial prefill source
until actual sampling/frontier or checked drain. Whole-chain capacity/counters
and concrete producer identity are checked before absorption. Active draft gates
family numerical advancement; parent/main-consumer/prefill close refuse live
handles/holds/pins. Public destinations cannot alias private owners/readback.

Concrete packet/mapped profiles and lazy-map pinned storage are startup charged
to the serial family. SDK-dependent ceilings shrink only on successful exact
private size queries; partial failure retains its full reservation. Main ALL
confidence0 incurs no duplicate profile. Reservations are not actual segments,
opaque SDK bytes or physical memory fit. Startup/request profile reuse and its
cost still need real client integration and measurement.

Fault abort retires only the exact own map/packet/mapped/plain consumer point,
then drains the original model queue. Foreign main/prefill/cache/warm/scratch/
MTP work refuses teardown before mutation. Failed close preserves exact handles,
holds and reservations. HOST proposals/pick counters are not model-output
acceptance, final State completion, decode timing or performance evidence.

## Remaining grouped acceptance

Finish fallback/startup/client first; outer serial/mtp decode source is connected
but remains uncompiled/unrun. Then ONE coherent build and focused actual-controller
lifetime/fault/order/alias/cancel/partial-close CTest and ASan/UBSan campaign.
Fresh global coordination/original leases precede installed original SDK/tokenizer/
LSE/graph qualification and real-weight full State/logit/token/grammar/failure
parity plus matched repeated performance. Historical results do not qualify this
source. Terminal Bench remains last.
