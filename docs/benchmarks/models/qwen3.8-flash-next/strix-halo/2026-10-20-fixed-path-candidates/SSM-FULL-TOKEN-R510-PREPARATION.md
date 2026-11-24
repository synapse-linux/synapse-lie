<!-- SPDX-License-Identifier: MIT -->
# SSM complete-token specialization — R510 preparation

The selected R483 8K cumulative-prefill trace attributes 618.590 ms/144 calls
(12.04% of its kernel sum) to the SSM projection/convolution. This is a measured
stage priority, not an estimate of recoverable whole-model speed. M16384/K2560
are already fixed in the native source. Historical stage-timer and small-tile
results are retained; this work does not repeat those experiments.

This private variant accepts exactly2048 rows, the canonical full chunk. All
128-token input tiles and32-token convolution tiles are complete. It removes
redundant token-tail predicates, preserves each32-token tile's first/last three
raw history rows and retains the unchanged boundary convolution. Neighboring
row counts and generic callers keep their native route.

Original Q8_0 weight bits/scales, F16 activation/WMMA operands, F32 accumulation,
four-tap convolution expressions, K order, BM256/BN128/BK2/WM8/WN1 geometry,
lookahead ownership, swizzled addresses, barriers and160-byte argument frame
remain. There is no new quantization, activation narrowing or model selection.

Six CPU tests pass with normal and ASan/UBSan/LSan configurations, leak detection
enabled and GPU visibility masked. They compare8,388,608 old/new output masks,
163,840 input-address bounds, exact production-entry/boundary arguments,
neighboring-shape refusals and sticky launch errors. CPU peak82.5 C.
These tests do not execute the numerical kernel or qualify model output.

The initial compilation unexpectedly promoted its64-byte/thread B lookahead
array into another16 KiB of LDS. Its failed resource check and complete image
are preserved. Named scalar-vector registers retain the same four input loads
and swizzled stores without that promotion. A second observer failure was an
existing output-directory refusal; it is also retained. Final compilation and
the exact image/host audit pass.

| Static property | Native | Private complete-token variant |
|---|---:|---:|
| Function instruction packets | 3877 | 3700 |
| VGPR | 220 | 220 |
| SGPR | 19 | 17 |
| LDS bytes | 49152 | 49152 |
| Scratch/spills | 0 | 0 |
| WMMA instruction sites | 64 | 64 |
| CTA barrier sites | 2 | 2 |
| Exec-zero branch sites | 70 | 59 |
| Save-exec instruction sites | 101 | 107 |

All24 native device functions and their complete metadata match selected R482;
all12 native public host entry bodies also match. Exactly one private kernel
and its guarded host entry are added. No root CMake/default activation exists.
Static counts include all return blocks and exclude alignment padding. They
do not measure dynamic instruction execution, occupancy, bandwidth or speedup.

- [x] Exact shape/predicate/actual host-entry CPU checks and sanitizers.
- [x] Full native function/metadata/ABI and private resource audit.
- [ ] Complete GPU output arrays, FP64 witness, graph and loaded-image gates.
- [ ] Matched complete-operator performance measurement.
- [ ] Actual shared-core model integration and full-context qualification.

R508 remains the only active GPU window. R482 remains the selected normal
build. No SSM timing, new throughput, task quality or future window is claimed.

[Receipt](../../../../../development/validation/qwen-ssm-full-token-preparation-2026-10-28.json).
