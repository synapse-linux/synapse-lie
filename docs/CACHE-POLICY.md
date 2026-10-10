<!-- SPDX-License-Identifier: MIT -->
# Shared C17 cache resource policy

`lie_cache_policy` owns bounded slot metadata and a MemoryGate in the shared
C17 core. Model and platform owners provide byte geometry, allocation, reset
and available-memory callbacks. There is no HTTP dependency, Python/Torch
dependency, inference worker, wait, polling loop or numerical model forward.
The same contract is available to inference, bench and future clients through
`lie_core`. The current five-slot MLX collective owner selects it through
`cuda_qwen_collective_policy.c`; actual GPU pressure and request-lifetime
qualification remain open.

The resource reference is unchanged TensorFold `qwen4_exp/cuda/multi.py` at
official pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788`, with the complete
recorded default recipe. Its patched source SHA256 is
`843ef7122094733abbb1c759324e400319cda4dddb6b61ee489630bdb28a4f5b`.
The upstream licenses/notices remain under `third_party/tensorfold-v061-path`.
The independent bounded C17 implementation and fixtures are first-party MIT.

## Policy and accounting

Options, backend operations and context are copied/borrowed at construction.
Plan reports the exact sum of both owned metadata allocations, including the
MemoryGate, excluding allocator bookkeeping. Construction uses that bounded
budget, allocates no backend resource and invokes no callback. A caller must
create all backend buffers/slots and capture initial room before constructing
the policy, in original order. Initial slot caches are not gate-held. The
reference's mapped n-gram tables are not deducted from that gate.

The Qwen profile uses five slots, first capacity256, growth step8192 and depth6.
Options expose those values instead of embedding model/platform types in the
core. Slots start at `min(first, limit)` with a positive immutable limit.
`observe.accounted_bytes` is the complete original `State.cache_bytes()`
geometry, including a present model head. It is distinct from payload,
allocator-reserved memory and whole-device residency. `bytes` returns the
total cache geometry and one layer's geometry at a proposed capacity.

Growth reproduces original `_grow`: a satisfied capacity or full limit is a
successful no-op; otherwise round up by the step and clip to the limit. Fit
includes the growth delta plus one new layer's bytes while its old cache
survives the copy. If admission fails, evict the oldest eligible kept slot
until fit succeeds or none is left. The growing/protected slot and every
LIVE/FILLING slot remain excluded, including done streams still attached.
Repeated kept references to one slot are removed together. Only an explicitly
alone request bypasses a remaining failed fit, after eligible eviction.

Successful resize accounts its observed delta and then invokes optional
allocator empty. Resize errors account the currently published byte delta
before returning the callback error. They preserve the accepted output; there
is no automatic retry. Shrink resets the state first, resizes to the initial
capacity when grown or explicitly forced, and returns freed bytes to the gate
with zero clamping. Forced same-size resize remains an actual callback and
cache-version operation. Shrink never calls allocator empty.

Between retired rounds, `make_room` examines non-done LIVE slots by increasing
stream ID, including ID0. Need is `max(position, mtp_length)+drafts+depth+2`.
After one slot waits, newer slots only compare need with capacity. If the
oldest waits and several remain, the newest receives a memory-pressure
termination, is removed, has kept entries dropped and is reset/shrunk/freed.
The surviving cohort is reconsidered. Ends count each actual termination;
waits increments once only if the final cohort still has a waiting stream.
The returned borrowed index list follows actual termination order.

Finish retains kept slots; otherwise it resets/shrinks and appends free once.
Free acquisition uses the original LIFO order. The separate pure output-limit
operation reproduces original admission clipping for nonnegative requests,
including an empty prompt at this arithmetic boundary. It clips to at least1
and at most `capacity-prompt-depth-1`; no output room is an invalid admission.
This arithmetic does not claim that later model prefill accepts an empty prompt.

## Ownership and failures

One creator owns all operations. Callbacks may take snapshots, but recursive
mutation/close and wrong-thread calls are refused. Public shrink refuses busy
slot metadata; backend reset/resize must additionally enforce real GPU/I/O
loan retirement. `make_room` belongs between completed cohort rounds. Putting
it in an arbitrary callback of independently running private streams would
change the source algorithm and violate peer lifetime requirements.

Prefix content, longest-prefix lookup, snapshots and numerical state remain
model-owned. The core copies ordered kept-slot references. `drop_kept` updates
the corresponding model prefix metadata. `ended` must publish a memory-pressure
terminal and remove external stream/held metadata without waiting; callback
arguments identify the actual slot and SID. Caller-owned backend buffers,
request consumers and prefix loans are not retired by metadata close.

Callback errors preserve explicit result outputs while completed mutations
remain authoritative, including eviction and newest-stream termination before
a reset/resize failure. They are not rolled back. Byte/counter arguments have
a nonnegative uint64_t domain. Unrepresentable admission/accounting is refused;
the gate performs no wrapping arithmetic. Close releases only policy/gate
metadata and never calls reset, resize, drain or a backend destructor.

## HOST qualification and remaining runtime work

GCC Debug, Clang Release and GCC ASan/UBSan/LSan pass12 focused CTests with
leak detection enabled. Eight original MultiDecoder methods compile with
unchanged bodies/decorators, including `admit` stopped immediately after its
count decision. Original MemoryGate imports unchanged. Across three modes,
17 explicit callback scenarios compare447 complete resource records and6144
gate operations. They compare capacity/version/position, byte accounting,
request phases, waiting, free/kept counts, callback order and termination order.
Failures cover resize before/after published geometry, reset, live observation,
allocator empty and termination followed by reset failure. Separate C controls
cover allocation failure at both creation sites, exact budgets, copied inputs,
wrong-owner/refused loans, reentrancy and unchanged error outputs.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/cache-policy-host-qualified.json).

The fixtures use explicit linear cache byte geometry and callback metadata,
without Torch/tensors or a CPU/GPU model forward. They qualify the policy, not
real State buffers, CUDA allocator or memory fit. The first completed HOST
campaign is retained separately with its frozen source snapshot; it is not
substituted for the newer fault-qualified source.

The original-profile bench selects [live memory observation](MEMORY-LIVE.md)
and a [global native allocator and ordered queue](CUDA-MEMORY.md) for weights,
graphs, state/cache, pending scratch and sampling. The current collective
captures initial live room after its buffers and slots, binds the cache policy
to model cache geometry, actual resize/reset, prefix eviction and ended-mask
callbacks, and the bench retires slots reported as ended. The source/metadata
decisions now correspond to the original five-stream policy. GPU pressure,
waiting-stream resumption, complete request-consumer retirement and matched
PP/TG remain separate current-build acceptance gates.
