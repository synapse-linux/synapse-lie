<!-- SPDX-License-Identifier: MIT -->
# Shared C17 accepted-row replay owner

The generic `lie_pending_rows` component owns immutable round cohorts, stable
stream identities, accepted prefixes and scratch parity independently of HTTP,
the model family and device platform. `lie_core` publicly links this component
for future engine clients. The separate C17 `lie_cuda_gdn_pending` boundary maps
those prefixes to the exact original TensorFold Tables representation. Neither
component is used by the selected collective CUDA model path.

The additive [C17 CUDA cycle](CUDA-GDN-CYCLE.md) now retains both original
scratch banks, performs actual table uploads and manages two completion frontiers
in sequence using one event handle. Its CUDA SDK link and host lifetime fixtures
pass; real GPU cycle execution and selected-model integration remain open.

## Original acceptance frontier

A successful round does not eagerly copy its current recurrent result into
the committed state. Original `gdn_multi.keep` retains each accepted prefix in
the current K/V/G/B bank, flips scratch parity `1-cur`, and returns global row
indices for the next round. That next numerical tree folds the preceding
accepted rows into each selected recurrent state before computing new rows.
The selected recurrent bank belongs to each model layer independently of the
shared scratch parity. The complete numerical round and original provenance
are documented in [GDN multi](DGX-GDN-MULTI.md).

The core copies each nonempty segment's stable ID, row count and global base.
Following acceptance, it stores the accepted count and that base by ID. A
later cohort can change order without losing its preceding pending prefix.
Zero accepted counts still flip parity, matching the original `keep` function.
Two scratch banks cannot retain an omitted live stream's old operands
indefinitely: admission refuses such a cohort with `LIE_RESOURCE_LIMIT`.
The caller must first complete that stream's replay or explicitly abandon its
entire retired context. It must never delete accepted rows just to admit peers.

## Completion and failure

The phases are IDLE → ACTIVE → SEALED → READY → IDLE, with optional
READY → COMMITTING → IDLE for in-place acceptance and a terminal FAILED
state for uncertain numerical work. Layer attempts are strictly ordered and
counted immediately before actual validated submission, including partial
enqueue failures. Host cancellation stops future attempts and accepts no
output; it cannot free submitted loans or undo preceding in-place folds.

The numerical owner must retain all host/device loans and prove actual event
completion or successful drain of every producer and consumer before calling
`complete`. This core does not generate or observe CUDA events. Completion has
three distinct outcomes:

- EXECUTED requires all layers attempted and successful numerical/model-frontier
  completion. Acceptance publishes validated prefixes and flips scratch parity.
  A cancelled/discarded current output instead clears the preceding rows whose
  folds completed, preserving parity and accepting no new rows.
- SUPPRESSED requires proof that no layer accessed any numerical operand/state.
  Discard retains every preceding accepted prefix and preserves parity. An
  immutable nonzero guard can provide this proof; host cancellation alone cannot.
- UNCERTAIN poisons the owner after completion/drain and retains pending metadata.
  A partial in-place fold is not rolled back or automatically retried.

Each component allocates once at creation and reuses bounded storage per round.
The core enforces its metadata budget; the CUDA boundary separately admits its
worst-case padded table storage. Creation includes no device allocations.
Creator-thread checks introduce no thread, mutex, worker or wait. Metadata holds
pin the core allocation; they do not prove completion or authorize bank publication.
Close refuses active work, unsettled queued acceptance and outstanding
metadata holds.

`prepare_accept` freezes validated prefix counts in private bounded storage
before admitting an irreversible in-place acceptance commit. COMMITTING rejects
cancellation/discard/another preparation/close and keeps the preceding accepted
labels/parity unchanged. For callers that wait at this frontier,
`finish_accept(1)` publishes after actual completion; `finish_accept(0)`
poisons without publishing. The selected GDN cycle instead calls
`publish_queued_accept` after queuing the complete commit and event. This
publishes the frozen prefixes/parity, including all-zero counts, for the next
ordered GPU round while retaining one unsettled generation. The next cohort
may begin, but another acceptance and close refuse until
`settle_queued_accept` observes the prior GPU result. A failed result poisons
all dependent work without rollback. `queued_generation` exposes the pending
receipt separately from the current cohort phase. Direct `accept` is for a
frontier already proved complete. Output cancellation remains independent.

## Numerical-boundary tables

The boundary copies stable-ID convolution/selected recurrent HOST descriptors
into retained immutable stream-major and layer-major arrays. It expands preceding
prefixes and calls the existing original-attributed C17 table packer for exact
SID/WIN/PLAN/STARTS/HELD/COUNTS and I64 selected-pointer bytes. Backend descriptors
may arrive in a different order from the cohort. Output loans remain unchanged
on refusal; the core owner is never modified by binding.

The caller still owns actual device state/scratch allocations, uploads and seals
these tables, submits the full qualified front/tree/back round on the same
stream, and proves numerical/model acceptance completion. Bind does not execute
or validate a device pointer table, launch a kernel, mutate state or flip parity.
Retained views last through completion and acceptance/discard, then become invalid.

## Qualification and remaining gates

Five focused CTests pass in GCC Debug, Clang Release and ASan/UBSan. Local leak
detection is disabled for the editing environment; this is not ARM64 LSan or
GPU fault qualification. Core fixtures cover stable cohorts, reordered prefixes,
guards, partial-fold poison, holds and refusal preservation. Boundary fixtures
cover both numerical geometries, copied HOST descriptors, selected layer pointers,
budget/identity/loan refusals and completion-bound retirement. Public C17 and
C++17 headers compile with strict warnings.

The source-bound CPU comparator executes unchanged original `Tables`/`keep`
AST functions at pin17c73e189f5e6a5304cda7ea37f086f9c49b4788, including the
unchanged original planner. Each GCC/Clang control compares786 consecutive
rounds,11,865,546 fields and48,071,528 complete table/pointer bytes. There are
696 accepted frontiers,48 suppressed discards,42 executed cancelled discards,
and696 invalid-accept refusal controls per compiler. This covers NK8/NV24 and
NK16/NV48, one/three/eight streams, one/two/36 layers and independent per-layer
recurrent selections. Larger8192/65536/131072-row cases are HOST metadata,
**not model contexts, GPU runs or throughput measurements**.
[Source-bound receipt](benchmarks/2026-10-05/pending-owner/qualification.json).

The additive two-phase API and CUDA cycle have fresh six-test and unchanged
786-round oracle controls, plus actual CUDA SDK linking and ten ARM64 CPU
fixture arms with LSan on `.158`. Those event simulations are not numerical
GPU or model evidence. [Current scoped receipt](CUDA-GDN-CYCLE.md).

The generic component, host binding and separate CUDA cycle are implemented; the actual selected
model still uses eager global state-bank publication. Required next gates are
GPU execution of the device table/scratch/stream owner, original accepted convolution/PLE/KV/history
commit, per-layer recurrent selection through prefill/decode transitions,
multi-round cancellation/drain on GPU and complete model state/logit comparisons
including the last original pending row. Attention multi/tree, batching/context
growth, remaining execution differences and full-model performance acceptance
remain separate open requirements. This metadata proof does not close them or
extend the preceding128K equivalent-frontier qualification.
