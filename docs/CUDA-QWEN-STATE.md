# C17 CUDA text-session state

The original-GGUF Qwen4Exp runtime now accepts explicit execution mode through
`runtime_begin_window` and the additive compute/decoder `bind_state_mode`
entries. Binding stages and validates the mode with all48 layer descriptors,
PLE and the sliced final head before publication. A one-row prefill stays
PREFILL, with or without logits, and never enters decode capture. State-bank
ownership, tickets, asynchronous accept/discard and retirement are unchanged;
mode controls the numerical dispatch without adding a thread or synchronization.
CPU/ASan binding checks and the `.158`2048+1/TG4 functional transition pass.
This does not qualify original-reference output or performance.
The binder also stages grouped HC `expert_output_f32` with that mode: DECODE
retains F32 routed/shared down scratch and selects source CUDA eleven-slot
combination/residual FMA; PREFILL retains BF16 scratch and its preceding
combination. The MoE/arena plans account four versus two bytes per down value
before binding. FFN validation rejects a phase/precision mismatch. The42-case
GPU comparison and2048+1/TG4 model transition pass; state-bank publication and
loan retirement semantics remain unchanged.

The additive [original physical State/five-slot owner](CUDA-QWEN-SLOTS.md)
now provides the actual original single CONV/double REC/global PLE layout and
complete shared startup. It remains separate from the legacy state/session
owner described below; the collective graph/bench has not selected it yet.

The [deferred-flow graph candidate](DGX-DEFERRED-FLOW.md) keeps its pending
MoE metadata/activation loans separate from this owner's committed state. A
PLE I/O wait retains the graph arena, weight pin and state hold. Cancellation
seals/discards further work; it releases neither outstanding GPU operands nor
caller I/O staging before completion and explicit retirement. State layouts,
accept/discard, token-frontier and committed bank semantics remain unchanged.
Local CPU fixtures qualify these lifetimes only; new GPU controls remain open.

`lie_cuda_qwen_state` owns one sequence's CUDA state independently of HTTP,
benchmark clients and numerical kernels. It copies model geometry, owns one
device arena, one pinned control/token allocation, a private nondefault compute
stream and a completion event. All operations belong to the creator thread and
current CUDA device. It creates no inference or completion thread.

The owner/planner are first-party MIT C17 code. State geometry follows the
existing model contracts and the pinned TensorFold `qwen4_exp/cuda/state.py`
reference at `191188075bca56a7c71074a79375eb4c1cb22e1c`. Existing TensorFold
notices remain in `third_party/TensorFold-LICENSE`; no numerical source or
dependency is added by this increment.

## Storage and accounting

The pure C17 planner admits bounded geometry and calculates requested bytes
before creating resources. Device and pinned budgets are checked before the
metadata allocation or any CUDA resource creation. The metadata size is reported
separately; CUDA context/runtime, allocator overhead, model weights, scratch and
I/O staging are excluded. Sizes are not reservations or whole-model-fit claims.

Every linear layer has two F32 recurrent-state banks and two BF16 convolution
tails. Each attention layer has K/V, optional F16 int8 scales, BF16 index keys
and pooled keys. Each PLE insertion has two normalized BF16 tails. Control
storage contains the staged device frontier, token IDs and optional rotary axes.
Initial recurrent/convolution/PLE banks are zeroed and drained. Unused cache,
token and rotary rows are deliberately uninitialized; producers must initialize
every consumed candidate row. No checkpoint payload is read.

The accounting fixture uses 48-layer geometry, a 33-token window and rotary-axis
storage. These are **calculated device-state bytes**, not allocations or context
inference tests:

| Capacity | BF16 KV | Int8 KV |
| ---: | ---: | ---: |
| 131072 | 3957399712 | 2447450272 |
| 262144 | 7683514528 | 4663615648 |
| 1048576 | 30040203424 | 17960607904 |

Both formats retain BF16 index/pooled keys and double recurrent/PLE banks.
Accounting through 1M tokens does not establish RoPE extrapolation quality,
working context support, throughput or fit with full weights and scratch.

## Transaction and completion

`begin` validates/copies token IDs and forms private raw PLE history, then stages
IDs and the accepted frontier asynchronously. It returns a monotonically
generated ticket. The caller's full graph uses the borrowed compute stream,
reads bank `current` and writes bank `1-current`. KV/index writes must append
above the accepted token frontier; pooled writes start at its complete-block
frontier. Existing accepted rows remain immutable. Append-only enforcement is
a producer contract, not protection against arbitrary writes through raw spans.

Mutable candidate work is permitted only during ACTIVE. `seal` follows all
candidate producers, including PLE tail materialization, copies the final
propagated U32 status to pinned memory and records completion. An empty status
explicitly seals an aborted submission without reading a numerical status.
The external scalar remains borrowed through completion. Enqueueing additional
candidate writes after sealing violates the contract.

`poll` observes the event without waiting. A completed event produces READY;
it never commits state. The model owner must ensure the final scalar covers
every candidate producer. A zero scalar alone cannot prove an entire graph was
run. A CUDA API/completion failure poisons the owner and retains its allocations.
Numerical failure leaves a discardable READY candidate, allowing recovery from
the unchanged accepted state.

`resolve(accept=1)` requires READY, no cancellation, zero numerical status and
no external holds. It changes the common bank index, raw token history and host
frontier together on the sole owner. The device position remains the completed
window's start until the next `begin` stages the new frontier. `accept=0`
discards the candidate; dirty append rows remain outside the accepted prefix.
Raw PLE history retains EOS tokens, matching the existing n-gram indexer.

Whole-window acceptance is implemented. Partial MTP acceptance needs explicit
replay/tail materialization and its own checked operation; it cannot be emulated
by publishing the full candidate with a shorter host position.

## Loans, cancellation and retirement

Views borrow allocations and descriptors; clients never free their spans.
External readers such as PLE I/O, or consumers on another CUDA stream, require
an explicit hold until completion. Holds prevent another window, resolution
and destruction. All external callers remain quiescent at destruction; tickets
and views from a destroyed owner are invalid. Cancellation is delivered on the
owner thread, latches the current ticket and does not free resources or preempt
GPU execution. Late completion remains necessary before discard.

Close admits IDLE or FAILED without external holds, drains the owned stream,
then releases the arena, pinned memory, event and stream. A failed drain or
release retains the poisoned handle and remaining resources for retirement.
It never abandons live I/O, resets the device or silently retries inference.
Partial creation failure also returns a retained handle when resources exist.

Begin, seal and event observation are asynchronous. The separate reusable
[CUDA completion bridge](CUDA-COMPLETION.md) now supplies notice/watchdog FDs
and device-error observation; the graph fixture uses it on this state's stream.
The bridge must close before that stream is destroyed. Production model/core
integration remains work. Initialization/retirement drains are explicit.
Executor ABI 2 still promises completed calls and is unchanged.

## Qualification and remaining work

On `.158`, **33/33 native Debug and ASan/UBSan CTests** pass with leak detection.
A deferred-operation CPU runtime injects **30 failure boundaries**, including
metadata/resource creation, all initial zero operations, copies, event record/
query and every retirement call. It checks retained resources, creator/device
rejection, stale tickets, external holds and pending-completion refusal.

The same lifecycle fixture passes real CUDA and memcheck with zero errors.
It uses three synthetic layers (two linear, one attention), two PLE tails,
capacity 64, window capacity 33 and int8 KV. Byte-pattern candidates check bank
selection, cancellation, numerical-fault discard, accepted-cache-prefix
preservation and recovery. These are GPU ownership checks, not numerical model
execution. No new numerical kernel or original-weight forward is introduced.

The [receipt](benchmarks/2026-10-03/dgx-session-state/verification.json) retains
**15 native attempts (13 pass)**, three immutable capsules and **67 hash-verified
files**. Two failures are preserved: fixture indentation rejected by the compiler
and an accounting assertion, corrected by charging control padding to control
bytes. At **2026-10-02 23:13:58.606210 UTC**, all 30 recorded owned identities
are absent and the same lease is free. Reference identity and checkpoint
metadata/shard stats are unchanged.

The [staged graph](CUDA-QWEN-GRAPH.md) now attaches these transactions, holds
state through graph/output use and seals after the complete text head. Its
synthetic GPU fixture schedules bounded PLE reads and checks exact failure/
recovery across accepted windows. The additive configuration getter borrows
immutable geometry/options under the same owner/lifetime rules.

The [shared session](CUDA-QWEN-SESSION.md) now constructs state from its exact
weight-store catalogue, owns graph/PLE/completion lifetimes, and returns pinned
last-row logits before explicit whole-window resolution. It closes the
completion bridge before destroying this state's stream. Accepted input position
and sampled/published tokens remain distinct.

Remaining: production core reactor integration, portable checkpoint identity,
next-chunk PLE read-ahead, tokenizer/sampling, MTP replay and caches, vision,
RAM prefix reuse and optional SSD persistence, original whole-model quality/
context tests and matched C1/concurrent performance. This owner adds no
advertised model capability, persistence format or throughput result.
