<!-- SPDX-License-Identifier: MIT -->
# Flash decode experts with original Qwen vectors

The default-OFF BATCH_PREFILL composition now also connects device-selected
experts to the decode vector path. This is a source/host-qualified candidate,
not a GPU numerical, model-quality or performance result. The owner hold
remains active; no remote machine or original model is accessed.

Previously each of42 MoE layers downloaded eight IDs and eight weights, then
submitted eight host-selected gate/up/down groups. The candidate keeps the
original sigmoid/bias/top8/normalization router and retains those arrays on GPU.
It prepares one shared4096-wide Q8_1 input for all IQ2_XXS gate/up experts.
The exact selected one-row vector kernel consumes eight expert channels.
Original clamp10 SwiGLU evaluates each of the16384 independent components.
The original Q8_1 quantizer prepares eight distinct2048-wide down inputs in one
launch. The exact selected Q2_K four-output-row kernel treats these as eight
distinct columns, each with its own expert ID. Their outputs remain [slot,4096].
The existing ordered combination sums slots0..7, then the shared expert.

No new stored format, activation encoding, gated Qwen epilogue, MMQ decode,
weight conversion or expert cache is introduced. Source packing launches change
16→2 and projection launches24→3 per MoE layer;84 route-array downloads per
token disappear. These are source dispatch counts, not measured costs or speed.
The saved Qwen vector activation arithmetic still differs from the original
F32 baseline, so its earlier partial quality limits remain applicable.

C17 validates actual rank3 role/type/shape bindings: IQ2 gate/up4096→2048
and Q2 down2048→4096,288 banks/top8. The private wrapper validates all15 buffer
owners, extents, natural alignments and mutable aliases before mutation.
A device guard copies valid IDs into existing map scratch; invalid/out-of-range
IDs or non-finite route weights produce inactive -1 IDs and a sticky fault.
The original vector kernel writes zero for inactive IDs without weight reads.
Faulted provisional state is drained and poisoned, never published or reused.

All buffers are existing session-owned batch allocations. The44-buffer plan,
descriptor count, persistent state, payload and public ABI remain unchanged.
FIFO ordering makes both gate/up consumers complete before packed scratch
is replaced by down inputs. No active prepared map ticket may be overwritten.
No descriptor or allocation is created during token execution.

The C17 decode path initializes the existing fault word by device copy, queues
all45 layers in its existing submission scope, drains, then reads the fault.
Logits download into existing owned staging; finite checks, payload identity
and cancellation precede publication of caller output and position.
Launch, completion, transfer, finite/fault and cancellation failures drain and
poison without partial publication. Other phases retain their prior dispatch;
a one-token prefill tail remains prefill. Genuine layer-wise prefill is unchanged.

This extends the inference submission hypothesis rather than adding threads
or callbacks: device results feed dependent kernels in the same owned FIFO
scope without intermediate route transfers. Fewer host completion boundaries
can help C1 decode and GPU continuity. Actual cancellation latency, device
occupancy, serving concurrency and completed-token speed remain separate
unmeasured questions; this source mechanism proves none of them.

Offline candidate/default CLI, existing numerical/DSA fixtures and candidate
benchmark link. Focused candidate/default CTest2/2 and native ASan/UBSan/LSan2/2
pass with leak detection and no suppressions. The existing host graph adds eight
decode cases: success, admitted expert failure, sticky fault, non-finite logits,
late/inside-graph cancellation, a failed transfer after staging writes, and
completion failure. Full caller output sentinels, frontier, scope drain, no route
D2H and constant handles are checked. These mocks evaluate no model arithmetic.
At the device-decode checkpoint the graph reports1297368 checks; lifetime45.
Six other unchanged native executables retain their hash-verified saved receipts.
The subsequent final-publication review adds four native concurrent-cancellation/
identity-failure cases in decode and three-block prefill. Decode already has
the final check; prefill now matches it after an actual failing regression.
That checkpoint reports graph1953558/lifetime45; focused candidate/default and native
sanitizers2/2 pass. This changes no selected decode numerical body or dispatch.
[Current publication evidence](../config/glm53-publication-qualification.json).
The subsequent graph coverage preserves34 KDA and11 DSA state bindings across
mixed prefill/decode public calls rather than resetting saved references.
All101 mock handles are distinct/fixed through the2048 boundary, one-token
prefill and context-full refusal. The graph reports3073391 checks; focused
candidate/default and native sanitizer1/1 pass. Production source is unchanged;
this qualifies no actual state values or decode speed.
[Phase/shared-frontier evidence](../config/glm53-phase-state-qualification.json).

Isolated original/candidate compiler output contains the same nine selected
vector/quantizer kernels. All kernel LLVM bodies match after only attribute/
metadata ID normalization and verified-equivalent HIP vector type names.
Their recursively expanded type definitions are equal. All nine static
LDS/private/VGPR/SGPR/wave resources match.540672 independent tensor-address
checks cover shared gate/up, distinct down rows, bank287 and output/packing bounds.
Neither compiler equality nor address checks establish actual GPU launch
addressing, numerical parity, quality, cache traffic or performance.

The existing GPU numerical fixture now prepares a dedicated
--decode-experts-only mode. It compiles in the candidate and default builds,
but execution requires the candidate MMQ build for the active-map refusal case.
It is not registered as an automatic GPU CTest. None of its seven cases has run.
Production source, older fixture modes and the333 benchmark files are unchanged.
Eight unchanged native sanitizer executables retain their hash-verified results
without replay. No new build directory or model/remote access is involved.

The prepared cases cover eight distinct banks including287, repeated IDs,
signed-zero input, near-zero input, original clamp10 saturation, four invalid
IDs with an existing sticky fault, and non-finite routing weights. Separate
original vector launches provide full gate/up/SwiGLU/down output-byte controls;
each down row's packed activation bytes are compared before ordered slot0..7
and shared sums. Sampled FP64 dots independently decode synthetic weight rows
and the actual Q8_1 scale/code bytes. These MMVQ IQ2/Q2 bodies do not use the
MMQ affine-half-product reference; agreement is conditional on the supplied
packing and qualifies no independent activation quantizer or model quality.
The existing8e-5 +5e-5*abs tolerance is unchanged.

Out-of-scope submission, fifteen unaligned and fifteen insufficient views,
three mutable aliases and an active prepared-map ticket must refuse before
mutable payload writes. The map short-view check uses31 bytes, below decode's
eight-ID minimum, rather than shortening the larger map workspace by one byte.
Input/route bytes, inactive outputs, sticky faults, map remainder and redzones
are checked. Non-finite routing weights require inactive safe IDs, sticky fault
and non-finite final classification; NaN payload equality is not an acceptance
criterion and faulted output is never valid model publication.

Each synthetic case requests2038431744 bytes of device weight storage for actual
288-bank extents, plus less than1MiB of other fixture allocations and guards.
Only eight banks are populated; host bank staging is bounded to2752512 bytes.
No whole model, huge host weight mirror or whole-bank download/hash is used.
Cases close the owned context before the next allocation. These are planned
buffer sizes, not measured GPU memory fit or an admission reservation.

Saved controls are retained; earlier vector qualification does not qualify new
grid/stride/state wiring. Actual operator output, model/state/quality and the
unchanged canonical benchmark remain open after implementation alignment and
permitted coordinated admission. The owner GPU hold remains active.

[Exact source, commands, compiler evidence and retained failures](../config/glm53-device-decode-qualification.json).
[Prepared comparisons and offline compile-only evidence](../config/glm53-decode-fixture-qualification.json).
