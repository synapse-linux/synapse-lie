<!-- SPDX-License-Identifier: MIT -->
# Shared C17 memory admission gate

The newer [original capacity/live memory observation](MEMORY-LIVE.md) supplies
integrated MemAvailable/discrete availability plus shared idle pool bytes.
It is selected for bench startup/diagnostics and HOST-qualified. Attaching it
to the original collective round and initial buffer/slot room remains open.

`lie_memory_gate` is a model/platform-neutral core component, linked publicly
through `lie_core`. It owns the original admission arithmetic and counters;
it does not own allocations or slots. HTTP and client adapters are not part
of this component. Its ABI1 header is `include/lie/memory_gate.h`.

The reference is the unchanged `tensorfold/cuda/memory_gate.py` at official
TensorFold pin17c73e189f5e6a5304cda7ea37f086f9c49b4788. Its actual SHA256 is
9cbf96a789498aef35882bd1fe87d23ea643db8518c7cb9b5153e98c003a2dbd.
Existing upstream licenses and notices remain in `third_party/`; the bounded
independent C17 policy and its fixtures are first-party MIT. No Python/Torch
dependency is introduced into production.

`fits(extra)` first checks `held + extra <= room - reserve`. A failed budget
check returns false without querying available memory. Only a successful
first check invokes the optional live callback, then tests
`available >= extra + reserve`. No callback means that the first check is
sufficient. Construction never queries the callback. Room below reserve is
valid and makes every fit false, including a zero-byte fit.

The additive `lie_memory_gate_metadata_bytes()` reports its exact owned
allocation, excluding allocator bookkeeping. Shared cache-policy planning
includes this second allocation in the policy's bounded total.

`take(extra)` adds accounting without an implicit fit check: the original
alone-growth policy may proceed despite a failed fit. `give(freed)` clamps
held to zero. Wait/end increments are explicit owner operations, corresponding
to scheduler accounting rather than fit calls. Bytes and counters have a
nonnegative uint64_t domain. Intermediate comparisons preserve Python integer
arithmetic over that domain without wrap; an unrepresentable cumulative take
or counter increment returns a resource error with all old values retained.

The creator owns all operations. Options are copied, while callback/context
remain borrowed until close. A live query may inspect a snapshot, but recursive
fit, accounting mutations and close are refused during that observation.
Query errors preserve the fit output and gate state; they do not allocate or
poison a resource owner. Close frees metadata only, including when held is
nonzero: this counter is not an allocation loan. The gate adds no worker,
wait, fence, timer or polling loop to inference.

## Qualification and remaining integration

GCC Debug, Clang Release and GCC ASan/UBSan/LSan pass the focused owner and
unchanged-original tests: six CTest executions. The original Python module
executes unchanged against2048 C-emitted metadata operations across eight
cases per configuration:6144 comparisons. They cover budget/live ordering,
callback call counts, held/take/give/wait/end state, room below reserve and
uint64_t boundaries. Separate ownership controls cover copied options,
wrong-thread access, callback errors, reentrancy and overflow preservation.
Leak detection remains enabled. The shared C core builds in every mode.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/memory-gate-host-qualified.json).

This qualifies the primitive's HOST metadata/lifetime semantics. The selected
CUDA model SDK at44ca1a18 does not contain or select this newer module. Global
CUDA allocation ownership, live available-memory calculation, initial room
capture after all original buffers/slots, kept-slot eviction, alone-growth,
resize/failure accounting, empty-cache ordering, newest-stream termination
and actual runtime selection still require integration and qualification.
Shared35/7/2083 buffers, physical recurrent/convolution/PLE banks, original
startup warmup, full reusable-slot/shared-buffer lifecycle, converged batching and matched PP/TG remain
separate open requirements. No whole-engine or performance parity follows
from these arithmetic fixtures.
The additive retired text slot reset/recycle/rebind now separately passes
its HOST controls and is selected by resident original-profile bench trials.
[Exact reusable scope](REUSABLE-SLOTS.md).

The newer shared C17 [cache resource policy](CACHE-POLICY.md) now separately
qualifies kept eviction, alone growth, resize/failure accounting, empty ordering,
newest-stream termination, finish and output clipping on HOST. Its current
campaigns also rerun the modified gate source in three modes:6144 unchanged-
original gate operations. These extend the HOST policy boundary; neither
component is yet selected by the global CUDA model runtime. The earlier gate
receipt remains bound to its frozen source.

The original-profile bench now selects a separate C17 [global native allocator
and ordered queue](CUDA-MEMORY.md). Shared state cache byte geometry and
explicit retired resize are available for callbacks. This resource increment
is HOST-qualified; global live calculation, initial room and whole-cohort
MemoryGate/cache-policy selection remain open. There is no new GPU or matched
performance qualification.
