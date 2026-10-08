<!-- SPDX-License-Identifier: MIT -->
# Shared kernel setup ownership — unqualified source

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
opaque symbol/property/value and a synchronous backend callback. Its current
property is the dynamic shared-memory limit. Symbols are keys, never dereferenced
by the core. The callback/context are borrowed for that call and are not stored.
A successful matching hit performs neither a callback nor an SDK setup call;
the bounded C lookup and creator checks remain HOST work.

The isolated `qmm_api.cu` and MoE router wrappers translate this property to
`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
Numerical prefill/decode bodies, tile geometry, input-band grouping, split-K,
output rounding and selected tile0 are unchanged by this increment. Standalone
QMM/HC arguments with a NULL registry retain their preceding per-call behavior.
Real serial primary/twin, collective and shared-memory graph constructors borrow
the memory parent's registry. Common projection/HC builders propagate it to
GDN, attention, PLE, mixer and head; MTP's two FC inputs explicitly receive the
same registry before enqueue. Existing eager warm/capture/replay sequencing stays.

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
values and entry/counter exhaustion refuse admission. A callback failure retains
the exact attempted entry/status, poisons further setup and permits checked
snapshot/close. This differs from the upstream unchecked static setter: native
code does not mark a failed SDK call configured or automatically retry it.
Error/output destinations must be aligned and disjoint from owner metadata and
each other; a rejected error alias is not written. Borrow destinations must be
empty. Close destroys metadata only; it never destroys a module or CUDA context.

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
This brings the audited envelope to 76 of 128 entries. Other numerical families
need their own source audit and bindings before sharing this envelope.

QMM, HC and MoE ABI1 argument layouts append an opaque registry pointer; nested
containing structures consequently grow. Memory status appends its registry
snapshot. Every consumer must rebuild from the same headers: old binary objects
are incompatible. Existing version/size validation remains; HTTP and persisted
State formats are unchanged.

Snapshots report capacity, occupied/configured entries, failed/busy state,
last callback result, admitted requests/hits/attempts and actual/reserved metadata
bytes. Rejected admission does not increment these counters. An attempt includes
a failed callback; a hit is metadata reuse, not a GPU performance observation.
These counters are not exported as new HTTP metrics or PP/TG timing fields.

## Deferred acceptance

The current binding and once-per-key source behavior are implemented, not
qualified. Deferred grouped checks must cover creator/reentry/alias/failure
lifetime, bounded metadata and partial allocation, extended consumers, installed
SDK function identity, actual warm/capture paths and multiple parent lifetimes.
Original model intermediate/token identity and repeated matched cold/warm,
long-context PP/TG comparisons remain mandatory. Historical measurements do not
cover this source. No prefill/decode gain or whole-engine 1:1 parity is claimed.

[Original prefill derivation](CUDA-QMM-PREFILL-V061.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
