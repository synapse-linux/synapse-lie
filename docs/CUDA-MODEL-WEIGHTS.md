<!-- SPDX-License-Identifier: MIT -->
# Shared C17 Qwen weight catalogue and CUDA loading owner

The current native source selection uses independent persistent GPU arrays,
raw source-cut transfer and one global shared frequency allocation instead of
the historical per-group arenas described below. Actual inference parameter
bindings select these arrays; the catalogue layouts remain metadata plans.
This source is uncompiled/untested and does not inherit historical qualification.
[Native array ownership](CUDA-RESIDENT-ARRAYS.md).

The additive `bind_load` catalogue entry now selects actual MTP presence while
preserving copied checkpoint capability separately. The serial benchmark uses
the shared whole `load_text` operation: embedding, decoder with attached PLE,
final mixer, head and optional MTP. Existing groups, arena layouts and requested
accounting stay compatible. Seven focused HOST controls pass, also with
ASan/UBSan. Original reader/staging/GPU overlap and complete cold-table startup
remain pending. [Current order and remaining scope](CUDA-SERIAL-LOADING.md).

`lie_qwen_model_weights` owns the complete text-backbone catalogue: independent
embedding/head, final HC mixer, both HCs and GDN/attention plus MoE for every
decoder layer, and each configured PLE branch. Binding reads no tensor payload.
It borrows the pinned index, copies model configuration and owns its component
bindings. Configured one-layer affine4 MTP now binds the complete original MLX
module by default: two FCs and BF16-to-F32 norms, attention, both inject HCs,
routed/shared MoE and final non-inject mixer. Missing configured tensors refuse.
The exact original default reduced draft head now binds/loads in the same final
group before MTPW, with separate I64 ID mapping and bounded gather staging.
Numerical MTP forward remains open; vision is separate.
[Current default-head contract](CUDA-DRAFT-HEAD.md).

Four focused HOST catalogue/byte/lifetime controls pass with ASan/UBSan/
LeakSanitizer, and the actual client object compiles. The queue fixture models
shared-gate expansion followed by upload in FIFO order; production adds no
extra drain. Seven MTP failure/retirement controls qualify partial publication,
pins and checked close. No new remote SDK/GPU/model/performance result follows.
[Commands and receipt](benchmarks/2026-10-06/mtp-weights/verification.json).

Verification reads the bounded normalization vectors and shipped PLE constants;
only complete success publishes a usable norm convention. Failure revokes it.
Do not reverify or close the catalogue while a loader/session borrows it. Close
device users first, then catalogue, then index. Returned component pointers are
loans; callers must not close them individually.

Each group has an overflow-checked plan for source payload, packed arena,
peak host staging and extra temporary device storage. Arena accounting includes
16-byte alignment between objects. Group 0 holds global weights; groups 1 through
`layers` hold decoder layers; subsequent groups hold PLE by ordinal. The total
declared table extent and hash constants are reported separately. A final group
owns configured MTP; earlier main group IDs/plans are unchanged. The additive
`lie_qwen_model_weights_groups` returns the actual count. PLE table rows
remain on disk and are read through the previously qualified sparse gather.

`lie_cuda_qwen_weights` is a C17 loading owner with one private nondefault
transfer stream. Creation requires verified constants and explicit device/host
staging budgets. Calls and queries belong to the creating thread and current
device. Loading is blocking initialization: every upload drains before reusing
staging, and a whole group is published only after its final completion. No HTTP
types, new inference threads or CPU model forward are introduced.

Quantized matrices are read and packed without requantization. MoE staging holds
one raw matrix and one packed expert plane, rather than all experts on the host.
The shared router row expands only on the GPU using the qualified affine4 port.
Device admission includes that temporary allocation as well as retained arenas.
Norm/gate metadata conversion follows the existing component readers.

One or more explicit consumer pins prevent load, unload and close. A pin also
permits immutable typed weight loans. The caller releases its pin only after
every consuming stream/event has completed, including cancelled or failed work.
Graphs borrow pointers and do not own allocations. Pin bookkeeping creates no
device completion guarantee on its own; the consuming owner must enforce
the completion contract. The [shared session](CUDA-QWEN-SESSION.md) does so for
its graph/I/O/readback consumers. Partial residency supports preparation and bounded
qualification; `ready` means all configured groups are resident, including MTP.
This loading flag does not qualify a complete executor, tokenizer, MTP execution
or vision.

Budget, already-loaded, invalid-group and pinned-user refusals happen before
source access or allocation. Source/CUDA failures poison the store and prevent
retry or further publication. Storage, including host staging, remains retained
until close proves the transfer stream drained. Failed drain/free/destroy retains
the handle and remaining allocations for retirement; it does not retry inference.
Successful partial frees are recorded so retirement cannot double-free them.

Snapshot counters describe requested allocations, not CUDA context/process memory
or the operating-system page cache. `device_bytes` includes retained arenas and
any live temporary allocation. Peaks cover requested device/host staging bytes.
`source_bytes` counts successfully loaded group payload cumulatively, including
reloads, excluding metadata, calibration/constants and failed partial attempts.
These are loading diagnostics; no served-token, PP/TG or reactive speedup metric
is added.

The CPU fixture creates a small complete two-layer checkpoint with GDN, attention
and PLE, checks metadata-only binding, exact source accounting, failed verification
revocation and cleanup after late missing tensors. The private CUDA runtime stub
defers copies until drain and injects failures at every observed load boundary.
It tests budgets, thread/device ownership, pins, poisoning and retained retirement
under ASan/UBSan. It is not GPU qualification or numerical inference.

The GPU fixture compares every exposed weight byte for selected original groups
against the existing component readers/packers. Its shared router row is checked
against an independent GPU FP64 expansion. Original groups are loaded/unloaded
serially to coexist with the unchanged reference service. A synthetic full small
catalogue exercises the resident-ready state. `test-cuda-linear-layer ... core`
additionally executes the original complete layer using this shared owner and
retains its existing decomposed, chunk, graph and fault checks. Qualification
results are recorded separately in the campaign receipt.

Native qualification on **2026-10-02** passes all 17 attempts. Both Debug and
ASan/UBSan/leak suites pass 30/30 CTests; the deferred-runtime fixture injects
42 failure boundaries. Original groups 0, 1, 2, 4, 48 and 49 compare 7307456000
bytes exactly, reading 7303608448 payload bytes per pass (two passes), plus
983040 norm-calibration and 280 constant bytes. Original loading passes CUDA
memcheck/racecheck/initcheck; complete layer-zero PP/TG with 33 rows and shared
weights also passes memcheck. The layer's existing numerical/chunk/graph/fault
checks pass without changing tolerances. See the
[source-bound receipt](benchmarks/2026-10-02/dgx-model-weights/verification.json).

The original text-backbone plan is 78679806720 source payload bytes and
78721167360 packed resident bytes, excluding the 32000153600-byte table. Peak
requested loader allocations during selected-group qualification are 1623989440
device bytes and 794624000 host staging bytes. These are not total model/session
memory or a full-residency result. All 34 recorded owned process identities are
absent at postflight, the lease is free, two source capsules and 74 collected
files verify, and reference identity/checkpoint metadata/shard stats are unchanged.

Provenance: the new C catalogue, budgets, pin ownership and retirement logic are
first-party MIT code composing existing qualified bindings. Tensor names/layouts
and the selected CUDA numerical expansion retain their existing TensorFold pin
and attribution in `third_party/tensorfold-audit.json`, `TensorFold-LICENSE` and
the component documentation. No new upstream numerical port or dependency is
introduced here.

The [session-state owner](CUDA-QWEN-STATE.md) now owns text state banks/cache,
transaction tickets and explicit whole-window frontier publication after event
completion. The [staged text graph](CUDA-QWEN-GRAPH.md) now pins this weight
store and composes all text stages with shared scratch. Its complete synthetic
GPU checkpoint passes; original full-model generation remains pending. The
additive catalogue getter returns an immutable host metadata loan until store
close, without requiring a device-allocation pin.

The [shared session owner](CUDA-QWEN-SESSION.md) now pins this exact store and
constructs its graph/state from the same immutable catalogue. It retains the
pin through I/O/GPU completion and checked close, including partial failures.
Catalogue/index lifetime remains the caller's responsibility.

Remaining integration: production core dispatch, portable checkpoint identity,
next-chunk PLE read-ahead, tokenizer/sampling, MTP, vision,
RAM/optional SSD model state and matched quality/context/performance tests.
This loading boundary does not alter executor ABI 2's completed-call semantics.
