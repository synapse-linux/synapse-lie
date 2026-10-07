<!-- SPDX-License-Identifier: MIT -->
# Original main sampling in the shared C17 core

The later shared decode request controller now binds completed producer picks
to capture, checked commit, grammar advance, original MTP chains and emission.
It corrects sampled-token MTP operands. This advances the earlier request gap
below; benchmark/prompt/provider/whole-engine acceptance remains separate.
[Current request boundary](CUDA-REQUEST-ROUND.md).

The frozen TensorFold17c73e18 `sample_streams` and `sample_rows` paths now
have an actual GPU/HOST controller in `lie/cuda_sampling_streams.h` ABI1.
It composes the original numerical ports, nucleus controller and complete-order
HOST picker. The collective binds its BF16 head logits and absolute State
positions to this producer. The collective benchmark selects it by default
in source. No Python/Torch production runtime or HTTP layer participates.
This closes a functional source boundary; current CUDA/model/performance
acceptance remains open. [Source-bound receipt](benchmarks/2026-10-07/sampling-streams/verification.json).

## Preserved algorithm and ordering

Nucleus streams complete first in original stream order. Each uses original
mass, sorted1024 shares, both checked transfer frontiers and HOST `_draw`.
Uncovered mass triggers the original whole-stream fallback using retained mass.
The same idle nucleus owner rebinds to admitted row counts; it allocates no
replacement owner. The one-rank physical-ID mapping remains unmapped here.

Other groups retain candidate-count insertion and member order. A single member
borrows its original BF16 slice; multiple members use the separate original
BF16 concatenation. Greedy uses original BF16 argmax, including I64 fill0 for
vocabulary1. Positive sampling casts BF16 to F32 and uses the unsorted original
whole-group top-k; full vocabulary uses cast values and implicit HOST arange IDs.
Every group launches before the first group readback. Group outputs stay live
independently while queue-ordered cast and numerical scratch storage is reused.

`sample_streams` reads and retires IDs before values, then invokes original
`choose_rows` separately for each member at its copied absolute positions.
`single=1` requires one stream and preserves `sample_rows` values-before-IDs
order, used by prompt joining. Full I64/F32 stable lexsort, keyed Gumbel scoring
before masks and first-index argmax remain in the existing C17 picker.
Source-row gaps receive -1. No mutable RNG is advanced.

The typed reduction input contract now admits scalar-aligned sliced inputs
where the preserved original ReduceOp handles vector heads. Output-vector
paths still require their actual vector alignment. Numerical bodies are
unchanged. This is necessary for borrowed BF16 greedy rows at odd vocabulary
widths; dedicated tests cover both allowed slices and refused vector alignment.
Positive finite min_p values above1 reach the original downstream draw behavior;
the nucleus controller no longer invents an upper1 restriction.

## Resource, lifetime and reactive contract

Creation copies immutable per-physical-slot settings, queries actual device
attributes and preadmits every reachable top-k scan and nucleus sort row shape.
It owns a256-aligned DEVICE arena through the shared allocator, a pinned HOST
arena, original contiguous nucleus HOST values and bounded sort/draw/pick and
SDK metadata. Separate DEVICE/pinned/metadata ceilings include those owners.
Settings cannot be reconfigured without a new admitted owner in this slice.

The caller lends an existing idle completion and its ordered compute queue
exclusively. No new stream, event or worker is created. Begin copies HOST frame
metadata and validates all group/nucleus/SDK loans before submission. Borrowed
logits and uniform guard remain immutable through take or checked abort.
Observe is nonblocking; HOST packets are consumed only after their event ticket
has been checked and retired. Generation/owner tickets reject stale results.
Take copies staged picks atomically, without accepted State, grammar updates or
client emission. The status exposes phase, rows, current group/nucleus indices,
cohorts, checked retired frontiers and drain ownership.

Fault/cancellation may perform a checked drain of this owner's queue. Failed
retirement retains handles and loans; close cannot free outstanding storage.
Normal sampling adds no allocation, device attribute/SDK query or blocking
queue wait. CUDA current-device/creator checks remain ownership checks.
The additive `nucleus_flow_bind_idle` entry permits only a fully retired flow,
the same borrowed completion/device/queue and shapes within creation capacity.

## Collective State and client binding

ABI2 structure layouts remain unchanged; phase values `SAMPLING` and `SAMPLED`
are appended. Startup `sample_prepare` admits resources before any request and
recaptures policy room after shared allocation. Decode sampling starts at
`READY`; ordinary `step` advances it through existing completion notifications.
Positions are original State position+row+1. `SAMPLED` permits AR acceptance or
`verify_sampled`, which binds completed producer rows to the existing original
partial verification/State commit rather than accepting caller replacement IDs.

Prompt `_joined` sampling starts only after the checked main commit, with
committed State positions. Prompt endings are sampled serially using the
single-row rule; completion returns to `IDLE`. Borrowed result records contain
slot, role, row, physical token and position; they expire at the next
begin/reset/make_room/close. Clients copy them before resetting any slot.
Full request grammar/probability/capture/emission/done integration remains open.

The collective bench's default uses these core entries; explicit
`--sampling host` retains the earlier full-row HOST comparison. Reports add
`sampling_rule` (`original-streams` or `host-comparison`) and actual admitted
`sampling_device_bytes`, `sampling_pinned_bytes`, `sampling_metadata_bytes`.
The pure client plan still reports base model/State resources; exact SDK sampling
storage is admitted at startup within runtime ceilings and shared allocator room.
Bench requests remain AR. Client-object compilation is HOST-only evidence.

## Qualification and remaining work

Ten focused Debug CTests pass. The same ten ownership/control suites pass
ASan/UBSan/LeakSanitizer; after extending only the standalone fixture to nucleus
rows3→2→1, that changed suite is rebuilt and passes sanitizers again. The native
controller uses actual C17 storage, numerical control and completion code with
inert CUDA numerical endpoints and explicit synthetic readbacks. Collective
fixtures bind actual producer results to absolute positions and partial State
acceptance; they do not execute a CPU neural forward.

Unchanged original `sample_streams`, `sample_rows`, `nucleus_rows`, `_draw` and
`choose_rows` AST methods match24 cohorts,102 tokens and182 logical operations
over vocabulary1/32/1030/5001/79591/248320. Original NumPy HOST consumers run
against synthetic packets; local NumPy2.5.3 is recorded, not installed original
vendor acceptance. Empty ordinary groups, changed member order, nucleus row
rebinding, retry and near1M keyed positions are covered. Near1M positions are
not a1M model-context run. Generic empty nucleus and mapped-ID GPU branches
remain unqualified; actual decode/prompt integration uses nonempty rows.

No CUDA SDK rebuild, GPU arithmetic, original-weight inference, remote action or
new performance measurement occurs in this increment. All65 previously recorded
numerical files remain byte-identical. Failures from initial CUB arena alignment,
inert SDK metadata, sliced input contract and oracle trace setup are retained
with their actual exits and initial source/binaries. No acceptance record is
overwritten.

Remaining functional work is full request/draft orchestration and sampling
reconfiguration/mapped/copy-index/single-engine branches; original constructor
synthetic warmup/partial cut; remembered-prefix snapshot/restore; and suspension/
resumption with pending State under memory pressure. A coherent installed SDK
and source/branch audit, equal-input GPU State/logit/stochastic/mixed/long/fault
qualification and matched repeated performance follow functional completion.
These HOST controls establish neither whole-engine parity nor measured speedup.
