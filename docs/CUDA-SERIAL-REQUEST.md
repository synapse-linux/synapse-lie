<!-- SPDX-License-Identifier: MIT -->
# Original serial engine startup and requests — source WIP

The actual serial bench client is now connected. Strict Clang compilation and
18 focused local HOST CTests/ASan/UBSan pass with the scope recorded in
[CUDA-SERIAL-BENCH.md](CUDA-SERIAL-BENCH.md). Installed SDK/GPU, broader hot
controller qualification, whole-model parity and matched performance remain.
The source-only checkpoint text below describes its earlier acceptance state.

Shared C17 source now connects complete serial State construction, optional
graphs, actual synthetic prompt warm/reset, primary cached prefill/first token,
AR/MTP decode and the lazy independent no-draft twin. These are executable
controller bodies, not fixture predictions. All new serial source is still
uncompiled/unrun. Actual bench/client selection, installed SDK/artifacts and the
grouped original-weight parity/performance campaign remain. No full-engine
qualification or new throughput result is claimed.

## Provenance and scope

Frozen independent TensorFold v0.6.1 source
17c73e189f5e6a5304cda7ea37f086f9c49b4788 and recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362 supply world1 MLX text
FlashNextEngine.generate/_decode/_serial, Engine.twin, Graphs.warm and decode.warm.
Vendor/numerical bodies and their licenses remain unchanged. Shared C17 controls
are MIT. No DS4, sibling-workspace or peer source/artifact import occurs.

Public typed ABI1 interfaces are `cuda_qwen_serial_engine.h`,
`cuda_qwen_serial_request.h`, `cuda_qwen_serial_prompt_warm.h` and
`cuda_qwen_serial_fallback.h`. All reside in the shared core and use the existing
model queue, stage polling deadline, PLE wakes and sampling completion bridge.
They add no inference worker, queue, event or CPU neural forward. HTTP, bench,
chat and eval policy remains outside them. Vision, TP>1 and MultiDecoder are
separate scopes; this source does not imply their acceptance.

## Startup

The engine facade borrows already resident original weights, allocator, I/O,
pipeline and completion. It admits its exact marker/wrapper metadata outside the
model family by subtracting those bytes from the family ceiling before complete
State construction. Cache/request/snapshot envelopes are checked in advance;
runtime sampling/graph SDK overhead still requires exact startup admission and
measurement. Existing weight/PLE loading and whole-table prefetch policies must
be connected and qualified by the actual client; the facade does not reload
weights or invent a second allocator.

Startup attaches optional original graphs, warms main windows at both cur
parities and MTP windows, then performs actual greedy synthetic prefill. Tokens
are zeros, rows=min(prefill_rows+18+1,capacity), keep=max(1,rows-1). There is no
reply grammar, collector, draft or decode in synthetic warm. It drops the kept
point and sampler/prefill controls, queues original State reset, and releases
only same-queue HOST scratch eligibility. No extra final reset synchronization
is added. Actual model allocations remain owned. The request cache is created
after warm/reset. Partial construction preserves exact concrete owners.

## Primary and fallback requests

Begin validates physical IDs, mutual exclusion of grammar/logprobs, fresh reply
constraints and original room=capacity-prompt_rows-depth-1. It clamps nonpositive
maximum output to1 and caps it at room. Separate admitted output/point ceilings
refuse oversized metadata, never silently shorten output. Prompt/points are
copied; waiting replies hold grammar/collector until a concrete sampler takes
their hold on the creator's bounded step. Userdata and SDK LSE bundles outlive
release/checked close.

The primary path selects the longest strict physical-token prefix BEFORE the
prefill clock. The exclusive selected request then runs _start_from branch
invalidation BEFORE marker filtering, original MIN_GAP stops, fresh reset or
restore, full prefill and first mask/sample/direct capture/grammar advance/final
same-object remember. Original device synchronization precedes the end prefill
clock. The first callback runs next. Callback stop, requested EOS or count1
return before invoking any decoder. Otherwise depth>0 selects original MTP;
depth0 selects original serial decode on the primary. Prefix cache remains four
entries after reply release; cached rows are exposed explicitly.

draft=False creates the full independent Engine.twin lazily before the prefill
clock, retains it between requests and uses fresh prefill with mtp=False and no
resume/keep/stops/cache. Primary State and cache remain independent. The original
_limit still reserves the primary depth even on this AR route. First-token early
return and actual serial decode retain original ordering and stats shape.

## Final tail, faults and lifetimes

The original final unused MTP absorb is submitted after the decode clock.
Reply release closes decoder metadata, transfers this fully submitted
main-buffer-only tail to the model allocation owner, and releases reply-specific
draft/main profiles. Transfer refuses any prefill source, active consumer,
foreign scratch/frontier or incomplete MTP window. It adds no explicit
synchronization. Actual model State/main/MTP allocations survive through the
next same-queue request or checked cold drain.

One same-queue LIE numerical-guard readback preserves tail faults for the next
actual sampler, including a request on the lazy twin. This is additional LIE
diagnostic work, not original Python arithmetic. No new event/fence is armed.
Neural State reset no longer clears the lifetime-sticky LIE guard: queued faults
cannot disappear on a fresh prompt. A strictly later actual original consumer
point observes the retained guard/source. Pending tail and HOST eligibility do
not assert GPU completion. SDK/private profile destruction may still affect
allocator timing; its cost needs matched measurement.

Completed HOST result loans prevent reply reuse/close. First and subsequent
callbacks refuse mutable family reentry, including failure-release/abort APIs.
Abort retires exact active first/prefill producers before an idle draft profile;
foreign owners are refused. Failed close preserves remaining concrete handles,
holds, partial reservations and facade metadata. Normal engine close destroys
request/cache/twin controls before model/graphs/State and borrowed pins.

## Metrics and remaining acceptance

Results retain unrounded prefill seconds, cached rows, actual drafts flag and
whether decode ran. Early returns have no invented decode metrics. Decode
results retain original rounds/keeps/widths, drafted/accepted, returned/internal/
committed counts and TPS. Serial/engine status exposes warm/request/fallback,
lazy twin, tail pending, polling/I/O/completion and exact owned/family metadata.
Reservation bytes are not physical fit. Startup READY means controllers were
created, not real model serving or numerical qualification.

Next is actual benchmark/client selection and original tokenizer/LSE/XGrammar
artifacts, followed by ONE coherent grouped compile, focused actual-controller
lifetime/order/fault/alias/cancellation/partial-close CTest and ASan/UBSan, then
installed SDK and original-weight full State/logit/token/grammar/failure parity
and repeated matched original/native performance. Fresh global coordination and
original host lease precede GPU/remote work. C itself guarantees no GPU speedup;
reactive responsiveness and C1 numerical throughput are separate hypotheses.

Source-only receipt:
`docs/benchmarks/2026-10-07/serial-engine-request-source/verification.json`.
