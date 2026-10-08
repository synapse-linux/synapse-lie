<!-- SPDX-License-Identifier: MIT -->
# Shared CUDA memory and ordered compute queue

Current unqualified source adds native graph-private domains and a lazy capture
queue to the admitted compute/upload profile. Context/main/MTP wiring selects
original barriers, cached routing and graph lifetime. Creator retirement now
resolves actual allocation origin, including persistent transferred upload
cuts; existing explicit queue APIs remain. No worker is added. Sources remain
uncompiled/untested by the owner's instruction. [Current scope](CUDA-GRAPH-CONTEXT.md).

The newer [available/live memory component](MEMORY-LIVE.md) now observes
selected system availability plus this pool's reserved-minus-allocated bytes.
Its HOST qualification and bench selection extend the resource work below;
original collective round and cache-policy selection remain open.

`lie_cuda_memory` is an additive C17 resource owner shared by model/platform
adapters. It creates one nonblocking compute stream and bounded native
cache-pool metadata. Device segments are allocated only on demand. The
existing pool retains the default PyTorch9186a08b2c request rounding,
small/large segment selection, best fit, split/coalesce and one-OOM retry.
Production does not import Torch or execute a Python model.

The creator thread and current CUDA device must match every operation.
`pin` lends the same queue to each consumer; `unpin` releases only that queue
reference. Allocation loans independently retain their exact requested sizes.
Close refuses either live queue pins or allocated blocks. Drain, release and
stream-destruction failures retain a retryable owner, including after the
pool has closed but stream destruction fails. Recoverable device OOM creates
no output loan and does not poison the owner; other backend failures do.

Retirement allows subsequent work on this same queue to reuse a block before
prior device work has completed. Queue order protects the old reader and
new writer. Empty-cache releases only wholly idle segments; native CUDA free
supplies deallocation safety. No per-layer wait, extra completion event,
inference worker or cross-queue event recording is added. Borrowers must
retire actual device work and external I/O/descriptor loans before unpinning.

The original-profile CUDA bench selects this owner before loading weights.
Additive constructors connect weight groups and loader temporary buffers,
graph arenas and startup preparation, fixed state and dynamic main/head
caches, pending-cycle scratch and sampling storage to the shared pool/queue.
Session/execution constructors propagate the resource owner. A shared graph
refuses a state with another queue before taking a hold or uploading tables.
Closing one consumer returns its loans and pin without destroying the queue
used by the remaining consumers. Eager constructors retain their existing
resource selection. HTTP has no ownership of this component.

State additionally exposes original cache byte geometry and explicit resize.
Resize requires IDLE state without holds and capacity at least the initial
extent and accepted frontier. Explicit same-capacity resize advances the
actual cache epoch; ensure within the current extent remains a no-op. Main
frontiers preserve accepted text, while the owned dormant head retains zero
rows. Explicit resize does not reset accepted context, empty the pool or add
a drain. These APIs prepare backend callbacks for the shared cache policy;
the complete request-cohort policy is not yet selected by the runtime.

GCC Debug, Clang Release and GCC ASan/UBSan/LSan pass 16 focused HOST tests each:
48 executions, with leak detection enabled. Deferred-byte controls cover
ordered reuse, pins, exact metadata budgets, wrong thread/device, OOM retry,
eight resource-owner creation/retirement faults, four groups of five state
slots across KV8/BF16 and head presence, 57 partial-cycle faults, 46 shared
weight-load faults, four graph PP/decode cases and 64 graph failure boundaries.
Resident/nonresident C1/C2 bench controls verify one queue per campaign,
complete output sequences and zero remaining pins/allocated blocks.
Existing unchanged-original comparisons also pass 72 cache byte/operation
cases and three admission/round controls. The compilation failures and their
exact changed sources remain local evidence.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/shared-cuda-memory-host-qualified.json).

This qualifies C17 resource ownership and HOST byte/metadata/control behavior.
The numerical CUDA kernels remain unchanged. There is no fresh CUDA SDK,
original-weight model, physical memory-fit or PP/TG qualification for this
source. The old GPU receipts retain their original source identities.
Per-graph/state arenas still have their existing layouts and conservative
private-resource upper-bound planners. Sharing an allocator/queue does not
establish original shared35/7/2083 buffers, physical banks/transfers, five-slot
startup, converged batching or synthetic/MTP warmup. Global live-memory query,
initial room after all original buffers/slots, whole-cohort pressure handling,
prefix retention and output clipping remain integration work. These gates
and fresh matched GPU measurements are required for full algorithm and
performance parity.
