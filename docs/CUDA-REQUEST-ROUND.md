<!-- SPDX-License-Identifier: MIT -->
# Original decode request completion in the shared core

Current source also binds the concrete grammar and raw-logprob owners in the
collective request controller and uses it from `cuda-bench-original.h` for
selected text requests. Both binder orders and the collective benchmark now
refuse a structured grammar together with logprobs, matching pinned
`FlashNextEngine.generate`. This source correction is unbuilt/unrun; the
historical qualification and unfinished-work section below retain their
recorded checkpoint scope. [Active roadmap](ALGORITHM-PARITY.md).

`lie/cuda_qwen_requests.h` now connects original completed main sampling to
request bookkeeping, chosen-logit capture, partial State acceptance, grammar
advance, chained MTP and emission in shared C17 source. The controller uses the
existing completion/queue and actual collective numerical owners. It is
independent of HTTP and clients. The benchmark still uses its earlier AR
completion loop; adoption of this full request controller and prompt initial
draft orchestration remain open. [Source-bound receipt](benchmarks/2026-10-07/request-round/verification.json).

## Corrected MTP operands

The preceding binding incorrectly passed absolute row indices to MTP as token
IDs. Original `MultiDecoder.round` first stores `gdn_multi.keep` row indices in
`held` for recurrent-state folding. A later loop separately zips `sampled`
rows into `kept`, then calls `_draft_all` with `rows[:len(path)]`. These are
physical sampled tokens, not the held row indices.

The corrected `draft_begin` requires a checked original verification commit
and copies its completed physical tokens. For the original linear accepted
path, verified new tokens equal `sampled[:keep]`. Corresponding original main
`STREAMS` slices still supply residuals; held row indices still supply GDN.
Public draft request layouts remain unchanged. Calling draft after plain AR
acceptance without verified producer tokens now refuses instead of inventing
operands. This is a functional algorithm correction, not a measured speedup.

The earlier standalone `_draft_all` checker had asserted that its supplied
tokens equal `gdn_multi.keep` indices. That assertion was wrong: it tested a
fabricated caller binding while the method itself matched. The checker now
validates held row indices separately, and a new unchanged full `round` AST
control establishes the sampled-token caller binding. Earlier receipts and
source/binaries remain preserved; no historical evidence is rewritten. Recorded
AR GPU rates did not select this speculative path and retain their source scope.

## Request and accepted State order

Begin requires a completed `SAMPLED` decode cohort. All stream/window/count/
copy bindings are validated in original segment order. Every stream is retained
through DONE or checked close. Acceptance planning uses the existing original
linear-tree verifier; optional C capture runs on chosen rows and absolute
positions before submitting the existing partial State commit. Capture failure
poisons the owner, keeps loans and emits no tokens.

Step observes the same nonblocking completion until commit retires. It then
appends the actual input prefix to each stream's committed list, counts the
original full verified window and calls optional grammar advance with the
accepted new tokens. A grammar error marks that request done/error and excludes
it from drafting/emission; peers continue.

For eligible requests, original remaining room is computed before this round's
new tokens enter `out`. Completed sampled tokens feed the existing `_draft_all`
controller, MTP stage/compute and original candidate packet producer. All
eligible streams finish drafting before ANY `Stream.take` emission. A later
client stop therefore retains the original already-computed drafts. Count/EOS
completion skips drafting but still takes its accepted new tokens. Snapshot
exposes request phase, cohort count, draft count, round and physical done/error
masks; callers finish/reset done slots after completing prompt joining.

Begin adds no allocation/query/event/queue/worker. Existing MTP staging/table
resource behavior remains: this is not a blanket no-allocation assertion about
the entire executor. A retained request blocks a new forward, reset, admission
and make_room even at intermediate IDLE. Callback reentry into the collective
is refused. Failed close drains owned work before releasing borrowed streams.

## Shared stream metadata

`lie/stream.h` ABI1 owns bounded copied prompt, out/context/committed/owed,
proposals/window and fresh-emission metadata. Admission touches no model or
GPU. Original take order is preserved: append out/context, count accepted
drafts, check/consume owed prefix, emit only fresh tokens, then apply error/
stop/count/EOS completion. Replay mismatch still emits the unowed suffix before
marking done, as original. Counted records rounds, drafted rows and minimum
window; continued creates an empty-output request with old out+remaining owed
and carried counters. All take/count/window/commit operations allocate nothing.
Callback and retained-close protections prevent premature destruction.

Timestamps are explicit monotonic nanoseconds supplied by the client. Current
HOST controls qualify token/counter/replay state, not original four-decimal
rounded clock presentation or accumulated rounded timing/cached/prefill fields.
Those bindings remain required for whole-engine observability acceptance.

## Qualification and remaining work

Seven unaffected collective Debug suites plus the two new current-source suites
pass. Nine focused suites pass ASan/UBSan/LeakSanitizer; the two changed suites
pass again after alias/error-mask hardening. Actual shared sampling, verification,
partial State/MTP owners and request control execute over inert CUDA numerical
endpoints and explicit synthetic packets; no CPU neural forward occurs.

Unchanged original `Stream` methods match8 cases/17 snapshots, including replay,
fresh-only emission, stop/EOS/error and carried counters. Unchanged
`MultiDecoder.round` matches6 scenarios/12 stream outcomes, capture/advance/
emission order and actual initial MTP token operands. Its stage/compute/grammar/
sampling providers are explicit inert boundaries; `_draft_all` is a recorded
endpoint in this caller check. Its unchanged internal AST separately matches
16 updated BF16/KV8 chain traces, including copy/confidence/depth/room branches.
The new fixture retains both initial failures (stale RMS instrumentation and
checking unused proposals of done streams); the old checker failure is retained
with its actual exit and source. No CUDA SDK/GPU/model/performance run occurs.
All65 recorded numerical files remain unchanged.

Full requests still need pre-forward grammar window/mask providers and actual
logprob capture, serial prompt `_joined` with first emission before initial
draft, the distinct `sample_draft`/mapped/single-engine branches, per-request
sampling reconfiguration and real copy-index production. Then constructor
synthetic warmup/partial cuts, remembered-prefix capture/restore, waiting-stream
suspension/resumption, coherent source/SDK review and integrated equal-input
GPU State/logit/token/fault/pressure and matched repeated performance remain.
Vision remains with its other fork. Whole algorithm/performance parity is open.
