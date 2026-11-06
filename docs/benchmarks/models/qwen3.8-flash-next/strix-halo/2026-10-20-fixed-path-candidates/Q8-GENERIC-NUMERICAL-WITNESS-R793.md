<!-- SPDX-License-Identifier: MIT -->
# R793: complete-row encoded Q8 numerical witness, CPU qualification

The existing shared synthetic Q8 helper compares complete parent/candidate
arrays bitwise, but its separate FP64 witness samples only rows 0, 1, M/2
and M-1. Those are different evidence scopes. Old complete-array bit checks
retain their original scope; the sampled witness is not an independent FP64
check of every output.

New qualification-only `q8-encoded-reference.h` supports the private R786
generic-Q8 CU candidate's forthcoming operator gate. It decodes original
little-endian Q8_0/Q8_1 bytes in C17 and evaluates every logical K scalar
product and every output row in FP64. It does not reproduce kernel lanes,
integer dot instructions, FMA chains or wave reduction. Q8_1 auxiliary sums
and padded input blocks are not operands. Active nonfinite scales/outputs,
truncated spans and invalid geometry fail; zero checked rows cannot pass.

The bound is explicit at the call site. Host fixtures use the existing
same-format witness bound `L1 * 1e-5 + 1e-9`; this exercises the checker,
not a newly measured GPU error allowance. Parent/candidate bit equality is
a separate mandatory GPU gate and rejects a one-bit difference even when
the tolerance witness would accept it. No production selector, kernel,
weight format, precision or arithmetic changes.

Actual host commands compile the header as strict C++20 and fixtures with
the actual C17 native planner. Normal and ASan/UBSan/LSan runs each pass:

| Executed coverage per mode | Count |
| --- | ---: |
| Reached model shapes | 6 |
| Extra K/output tails | 3 |
| Packed-operand patterns | 5 per shape |
| Complete fixtures | 45 |
| Positive output rows checked against FP64 | 92955 |
| Counted deliberate defect/refusal checks | 243 |

Real shapes: M2560/K6144, M2560/K640, M2560/K2560, M10240/K2560,
M512/K2560 and M128/K2560. Extra M13/K96, M1/K32 and M17/K544 cover
partial K distribution and output tails. Patterns cover asymmetric codes,
independent per-row/group scales, signed extrema, sparsity, subnormal scales
and zero weight scales. Unused auxiliary sums contain NaN and padding is
unrelated. Synthetic outputs rounded from FP64 exercise the checker; they
are explicitly not device outputs or a retained parent reference.

A hand-priced three-block dot gives `2.25 + 36 - 7 = 31.25`, with negative
and zero rows. Swapping rows or selecting a wrong active scale fails. Other
controls corrupt a formerly unsampled row, inject NaN, truncate spans/counts,
use invalid shapes, corrupt one parent-output bit and request an empty
comparison. Fixture counts are asserted explicitly.

Five final actual commands exit 0; initial and final runs are retained.
Final CPU peak77.625C, under98C, GPU visibility masked. No local CMake/CTest,
HIP compile, model payload read, GPU run or performance measurement is claimed.
Two new CTests are registered for the future actual HIP build; registration
is not execution. Emitted images/ABI, device arrays/graphs, timing and eventual
model admission remain open. R792 original Mini owns `.157`; no second GPU
workload is admitted. R757 remains the performance reference, MTP optimization
paused and the overall PP/ordinary-AR objective open.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r793-q8-generic-numerical-witness/`.
