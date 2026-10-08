<!-- SPDX-License-Identifier: MIT -->
# Shared kernel setup ownership — unqualified source

Following `02b961bd`, the same registry also retains grouped decode launch
capacity. Shared C17 query ownership replaces repeated occupancy queries during
new owner preparations. The selected numerical kernels and grid formula stay;
source/SDK/numerical acceptance remains deferred and no speedup is measured.

Following `6a81cbd8`, grouped-expert preparation also borrows this registry.
The SDK shared-memory setter is now one common C17 binding, used by QMM,
router and grouped prefill. Grouped-expert preparation/admission/device checks
and dispatch move from `experts_api.cu` into `src/cuda_experts.c`; numerical
bodies remain isolated CUDA ports. This increment is uncompiled/unrun.

The subsequent router increment after `4b2b95a6` also borrows this registry for
the guarded/unguarded BM16 dynamic shared-memory opt-in. Actual serial/collective
MoE and graph constructors propagate the same parent loan; no owner or thread
is added. This is uncompiled/unrun source. [Mapping and ABI](CUDA-ROUTER-PIPELINE.md).

Following `683e314c`, the group32 QMM source uses a bounded C17 registry to
configure dynamic shared memory once per numerical kernel and memory-parent
lifetime. Frozen TensorFold v0.6.1 `qmm.cu` and `qmm_prefill.cu` perform this
configuration once per template with a static boolean. The previous native
wrappers performed it on every launch. This source increment removes repeated
SDK setup from matching calls in the selected model paths. No configuration,
compilation, preparation or test has been executed; builds and tests remain
postponed by the owner's explicit instruction.

## Core and numerical boundary

`kernel_setup.h` and `src/kernel_setup.c` belong to a shared C17 library with
no HTTP, model, tensor, CUDA or C++ dependency. The registry admits an immutable
opaque symbol/property/value and a synchronous backend callback. Properties
cover a shared-memory limit and a queried launch capacity. Symbols are keys,
never dereferenced by the core. Callback/context are borrowed only for the call.
A successful matching hit performs neither a callback nor an SDK setup call;
the bounded C lookup and creator checks remain HOST work.

The shared `src/cuda_kernel_setup.c` binding translates this property to
`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
Its public C ABI contains no CUDA types. Numerical wrappers lend their exact
kernel symbol and shared-byte value; the binding owns no SDK handle or module.
Numerical prefill/decode bodies, tile geometry, input-band grouping, split-K,
output rounding and selected tile0 are unchanged by this increment. Standalone
QMM/HC arguments with a NULL registry retain their preceding per-call behavior.
Real serial primary/twin, collective and shared-memory graph constructors borrow
the memory parent's registry. Common projection/HC builders propagate it to
GDN, attention, PLE, mixer and head; MTP's two FC inputs explicitly receive the
same registry before enqueue. Existing eager warm/capture/replay sequencing stays.

Grouped preparation uses the additive `lie_cuda_experts_prepare_shared` API.
Collective/serial and pinned graph constructors borrow the existing parent
registry before preparation; direct graphs without that parent and the legacy
`lie_cuda_experts_prepare` function retain NULL/per-call setup. All three
group32 prefill symbols remain eagerly prepared in the preceding order:

| Template M/EPI | Stages | Dynamic shared bytes |
|---|---:|---:|
| 1/0 | 3 | 39936 |
| 1/3 | 3 | 39936 |
| 2/2 | 2 | 36864 |

The original grouped launcher sets the attribute once per template on first
use, even below 48 KiB. Native repeated preparations on the same parent now
skip those setters, without changing the prepared descriptor. Native eager
preparation still differs from original lazy first use. Decode preparation now
queries each symbol's capacity only on the first matching parent request:

| Decode template GS/M/EPI/D/WARPS | Block threads | Dynamic shared bytes | Retained result |
|---|---:|---:|---|
| 32/1/0/2/4 | 128 | 0 | max(1,active blocks/SM) * SM count |
| 32/2/2/2/4 | 128 | 0 | max(1,active blocks/SM) * SM count |

`lie_kernel_setup_query` stores a positive immutable result together with the
opaque launch parameter. A changed parameter refuses reuse; a hit invokes no
callback or SDK query. The CUDA C17 binding packs block threads and shared
bytes in that parameter, queries the exact kernel occupancy and current-device
SM count on a miss, clamps occupancy at one as upstream does, and checks U32
representability. The grouped launch still takes `min(need,capacity)`. Current
device checking remains in every preparation. Direct NULL preparations perform
fresh queries and retain no global cache. No occupancy query is moved into
enqueue or graph replay.

GDN tree configuration remains per call: the frozen original also calls its
setter for each launch above48KiB, with bytes dependent on `max_rows`. It is
not admitted into this immutable setup envelope.

## Lifetime and failure

The CUDA memory parent owns one registry of 128 entries. A model borrows it only
while its compute pin is held and must never close the loan. Parent close refuses
live compute/upload/graph consumers and drains/closes its pool before registry
retirement. Partial registry allocation retains a closable parent. A new parent
creates a new registry; no global or thread-local static configuration state is
introduced. Distinct parents can therefore configure the same kernel separately.

The parent and all borrowers must preserve their current CUDA context and loaded
numerical module for the whole loan lifetime. Device/thread checks and parent
scoping do not verify a unique CUcontext identifier. Context switching, resetting
the device or unloading/replacing the module while the parent remains live violates
this contract. The registry is not a process-wide cache of all CUDA contexts.

The creator executes setup synchronously. Wrong-thread calls, reentry, changed
values/query parameters and entry/counter exhaustion refuse admission. A callback
failure retains the exact attempted entry/status, poisons further setup and permits checked
snapshot/close. Upstream QMM has an unchecked static setter; grouped prefill
checks the SDK result before setting its static ready flag. Native code retains
failure in the parent rather than marking success or automatically retrying.
Error/output destinations must be aligned and disjoint from owner metadata and
each other; a rejected error alias is not written. Borrow destinations must be
empty. Query results change only on success, including after a partial callback;
zero successful results are retained as failed attempts. Close destroys metadata
only; it never destroys a module or CUDA context.

Setup success is neither enqueue completion nor a State/graph publication.
An unsummed decode can have submitted its existing sum kernel before a later
setup refusal. Callers retain operands/stream and use the existing drain/error
frontier after every partial enqueue. No thread, event, fence or reactive
completion is added. Callback reentry also refuses snapshot/close.

## Admission, ABI and observation

Generic admission charges `sizeof(owner) + max_entries * sizeof(entry)` upfront
with a supported maximum of 4096 entries. CUDA memory plans include the fixed
128-entry registry beside parent, pool and queued-event metadata. The selected
group32 family has at most 72 prefill/decode kernel identities across twelve
tiles, output types, guards and cluster choices; partials reuse the corresponding
F32 noncluster identity. The MoE BM16 opt-in adds at most four symbols: guarded
and unguarded selected D2560/NE513 specializations and their generic fallbacks.
The three grouped-prefill setter symbols and two grouped-decode query keys
bring the audited envelope to 81 of 128 entries. Each private entry now also
retains a U64 query parameter; `lie_kernel_setup_plan` and both CUDA memory
planners charge the changed `sizeof(entry)` upfront. Capacity remains 128;
reserved HOST metadata grows with the entry size (1024 bytes for 128 entries on
the intended 64-bit layout). Tight ceilings may now refuse admission rather
than hide those bytes. Other numerical families need their own audit/bindings.

QMM, HC and MoE ABI1 argument layouts append an opaque registry pointer; nested
containing structures consequently grow. Memory status appends its registry
snapshot. Every consumer must rebuild from the same headers: old binary objects
are incompatible. Existing version/size validation remains; HTTP and persisted
State formats are unchanged.

This increment adds C functions and a private pointer-based C numerical bridge,
without changing existing public structure layouts, version/size checks or
persisted formats. Coherent source rebuilds are still required for its new
symbols. Shared-memory SDK errors now use the common deterministic
`CUDA kernel setup failed` prefix; enqueue diagnostics keep their prior scope.
The query API and CUDA capacity helper are also additive C functions; public
structures/layouts remain unchanged, but private allocation size and prepared
SDK diagnostic prefixes change. Rebuild core, binding and consumers coherently.

Snapshots report capacity, occupied/configured entries, failed/busy state,
last callback result, admitted requests/hits/attempts and actual/reserved metadata
bytes. Rejected admission does not increment these counters. An attempt includes
a failed callback; configured entries now include successful setter and query
entries. A hit is metadata reuse, not a GPU performance observation.
These counters are not exported as new HTTP metrics or PP/TG timing fields.

## Deferred acceptance

The current binding and once-per-key source behavior are implemented, not
qualified. Deferred grouped checks must cover creator/reentry/alias/failure
lifetime, bounded metadata and partial allocation, C17/SDK linkage, extended
consumers, installed SDK function identity, actual warm/capture paths and
multiple parent lifetimes.
Query gates additionally cover immutable parameters, output/error/metadata
aliases, partial/zero/error callbacks, reentry/counter limits and exact retained
capacity under SDK capture/context lifetimes. No query fixture has been run.
Original model intermediate/token identity and repeated matched cold/warm,
long-context PP/TG comparisons remain mandatory. Historical measurements do not
cover this source. No prefill/decode gain or whole-engine 1:1 parity is claimed.

[Original prefill derivation](CUDA-QMM-PREFILL-V061.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
