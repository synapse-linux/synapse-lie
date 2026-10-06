<!-- SPDX-License-Identifier: MIT -->
# Original available and live memory

The shared C17 `lie_memory_live` component reproduces the original capacity
and `torch_live` byte arithmetic. It has no HTTP, tensor-library, model,
allocation-owner or worker dependency. `lie_memory_live_linux` supplies the
bounded Linux host observation; `lie_cuda_memory_live` combines CUDA queries
with the already shared native allocator. Production remains C17 and does
not execute the Python model.

The original observation first reads current CUDA free/total bytes and
calculates the discrete reserve. It then reads host meminfo. Only valid
MemTotal/MemAvailable data triggers the logical-device 0 integrated property
query, matching the reference. On integrated hardware the selected available
bytes are `max(0, MemAvailable - host_reserve)`; otherwise they are
`max(0, cuda_free - device_reserve)`. Missing/unreadable/malformed meminfo and
failed integrated-property queries use the discrete fallback. Other query
errors preserve outputs and do not poison an otherwise healthy allocator.

The default reserve is at least 4 GiB. Host reserve uses integer `total // 10`;
discrete reserve follows `ceil(total / 10)` after original binary64 rounding.
The C implementation uses integer quotient/remainder to reproduce that
rounding over the uint64 domain; casting the numerator to double first would
double-round large values. The independent 10,000-value HOST audit retained
2,486 differences in that earlier calculation, together with its exact source.
Explicit ASCII decimal/exponent GiB values, including valid underscore
separators, are locale-neutral and must be from 2 GiB to each selected domain's
total. Multiplication/truncation preserves the original binary64 override.
The CLI copies `TENSORFOLD_MEMORY_RESERVE_GIB` once at run setup; adapters can
supply the typed options directly. Options longer than 256 bytes and results
outside uint64 refuse without changing outputs. These are explicit bounded
representation contracts, not a claim to Python's arbitrary-precision or
Unicode numeric-input domain.

The Linux adapter reads at most 65,536 bytes and closes every acquired file.
Missing keys or malformed rows yield unknown host data. Kernel counters are
nonnegative ASCII decimal kB values; units/additional columns are ignored,
and the last duplicate key wins as in the original dictionary. Byte counts
outside uint64 refuse instead of silently switching memory domains.

After observing available bytes, the creator/device CUDA owner observes its
global native pool and reports:

`live_bytes = available_bytes + reserved_bytes - allocated_bytes`

Allocated bytes include rounding and consumed split remainders. Reserved
bytes include retained raw segments, so this exposes unused reusable pool
blocks without treating allocated blocks as free. The owner enforces current
device/thread identity and excludes poisoned/partially closed pools. No
allocation, queue drain, event, extra inference thread or tuning is added by
the live probe. The separate MemoryGate reserve, at least 2 GiB in the original
decoder, remains a separate deduction; this component does not combine it
with the capacity reserve.

The original-profile bench uses selected available bytes for its existing
startup accounted-plan guard. The plan remains a conservative arena bound,
not the original startup geometry. After creating/rebinding every current
request slot, and before starting generation timing, it emits
`native_memory_live` with `scope=current-owned-arenas`, available/live bytes,
device/selected reserves and `uses_host_memavailable`. Resident trials repeat
this observation; it is a diagnostic, not original decoder room construction
or a selected whole-cohort policy. Eager startup retains its existing query.

GCC Debug, Clang Release and GCC ASan/UBSan/LSan pass 19 focused CTests each:
57 executions, with leak detection enabled. Preserved original comparisons
contain 640 cases/mode, 1,920 total, including unified/discrete data, default/
explicit reserves, malformed/missing host data, near-binary64 and wide uint64
rounding, 194 invalid-option and eight bounded-overflow refusals per mode.
Four original capacity method bodies and actual `torch_live` execute unchanged.
The full existing cache/owner/session/bench controls also pass, including 72
original cache byte/operation and three admission controls. Native probe
tests cover observation order, idle global blocks, query errors without
poison/drain, current-device/thread refusal, and checked final close. Actual
Linux reader code is tested through private open/read/close fault fixtures.
Bench controls verify probing only after all current slots have been created.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/memory-live-host-qualified.json).

There is no new SDK, GPU model, physical memory-fit, numerical or timing
qualification. Original per-window buffers/banks/transfers, five-slot startup,
converged mixed-round scheduling, prefix/request policy and output clipping,
and synthetic/MTP warmup remain open. The current client still advances
independent executors; original cohort decisions must be attached to the
collective round owner after actual GPU/I/O retirement. They cannot be
qualified by observing memory between arbitrary per-request callbacks.
Fresh source-bound GPU/full-algorithm and matched PP/TG gates remain required.
