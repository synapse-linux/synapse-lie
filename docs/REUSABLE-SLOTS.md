<!-- SPDX-License-Identifier: MIT -->
# Retired text slot lifecycle

The dynamic original-profile C17 state now supports reset and recycle, and
the shared CUDA session/execution expose a reusable binding. HTTP does not
own this lifecycle. Resident `synapse-lie-cuda-bench --gdn-flow original`
trials retain one slot per user; legacy eager trials retain their existing
fresh-session policy. CLI warmup trials still run the supplied prompt. They
do not implement the original startup synthetic/MTP warmup.

`lie_cuda_qwen_state_reset` requires retired IDLE text state without external
holds. It submits accepted recurrent/convolution/PLE zeroing on the existing
compute queue, resets accepted position/history and explicitly abandons that
retired context's final pending decode row. Cache planes/capacity/version are
unchanged. The pending scratch parity, accepted-round history and all ticket
generations remain monotonic. Reset adds no allocation, drain, worker, event
or polling loop. Queued reset operations precede the next request on the same
compute queue. A CUDA submission failure poisons the state and requires checked
drain/close; it must never be rebound as a healthy request slot.

`lie_cuda_qwen_state_recycle` follows original `MultiDecoder._shrink`: reset
first, then reduce dynamic cache capacity to min(256,physical limit) only if
it exceeds256. Ordered byte ownership resizes main layers and the dormant
head with zero accepted frontiers. An actual resize increments the existing
cache version; repeated recycle at the initial capacity does not. It retains
idle allocator segments, as original shrink does; growth remains the separate
operation that calls empty-cache. Physical recurrent/convolution/PLE bank
layout parity remains open: resetting current owned banks does not qualify
their aggregate shape against the original shared buffers.

The reusable execution constructor retains session graph/state/completion,
weight and shared pipeline loans after successful or cancelled request
retirement. Failed slots close and cannot rebind. `rebind` requires actual
retirement and closing all old generators/descriptor borrowers before it
returns fresh execution/window/admission descriptors. Refused rebinding leaves
all outputs unchanged. Whole-prompt admission becomes once per new request;
the lifetime's ticket/cache counters are never set to synthetic baseline
values. A successful generator intentionally leaves its execution idle, so
the client explicitly retires that request before rebinding. Cancellation
already uses the common reactive retirement path.

GCC Debug, Clang Release and GCC ASan/UBSan/LSan pass45 focused CTest executions,
with leak detection enabled. Tests cover repeated request outputs, one actual
state creator per user across resident trials, active/no-credit cancellation,
monotonic tickets, stale-context removal, no-op recycle and reset submission
faults. The unchanged Python `State.reset` and `MultiDecoder._shrink` bodies
execute against explicit HOST byte-array replacements in12 controls (KV8/BF16,
with/without the physically owned head, across three configurations). Existing
72 original State/KV byte/operation comparisons and three original round
controls also pass. Failed preparation/build2 and CTest8 evidence is preserved,
including exact changed failed sources; final commands return0.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/reusable-slot-host-qualified.json).

This is local HOST qualification and actual resident-client source selection,
not fresh CUDA/model/performance qualification. The prior GPU SDK/model remains
bound to source44ca1a18. Its R3 diagnostic matches2102 fields and all256 outputs,
but retains strict gate125 for native cache version1 versus original3 after
warmup. R3 reruns only original, reusing unchanged actual native R2 evidence;
independent full-binary postflight remains pending.
[Retained diagnostic and exact limits](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-model-diagnostic.json).

The next integration gates remain original startup warmup, the complete
five-slot/shared35/7/2083 buffer owner, global live MemoryGate/kept-slot
eviction, output clipping, physical banks/transfers and converged batching.
Fresh source-bound GPU model comparisons and uninstrumented matched PP/TG
are required after runtime integration. No whole-engine or throughput parity
is inferred from reset counters, byte fixtures or a reusable API alone.

The newer [shared CUDA resource owner](CUDA-MEMORY.md) is selected by original
bench source and passes its HOST ownership controls. It provides one native
pool/queue for all major C-owned device arenas without closing a peer slot's
queue. Existing buffer layouts and the open gates above remain separate.
