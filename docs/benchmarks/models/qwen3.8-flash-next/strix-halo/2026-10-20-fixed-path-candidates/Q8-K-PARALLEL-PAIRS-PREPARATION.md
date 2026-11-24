<!-- SPDX-License-Identifier: MIT -->
# Parallel output owners for the selected Q8 input operator

Subsequent [R386 complete GPU qualification](Q8-K-PARALLEL-PAIRS-COMPONENT.md)
passes the numerical/module gates but regresses both shapes1.477/1.939%in
all24measured pairs. The candidate stays private/unselected. The following
records R385's preparation and its then-pending target checks.

R385 prepares a distinct private ordinary-decode candidate for the reached
Q8_0 shapes K2560/M16384 and K2560/M13312. It is built and statically checked,
not GPU-qualified, measured or selected by the normal model. Prefill and MTP
routes remain unchanged. No throughput or task-quality improvement is claimed.

## Current cost and precise hypothesis

The saved R374 recovered-normal PP2048/TG1 diagnostic, independently reattributed
by R375, has zero unclassified time. Q8 dense projections cost14.241158ms,
41.3891% of its34.408005ms decode kernel sum. The selected two-wave input entry
alone costs8.796816ms over48calls:36atM16384 and12atM13312. The once-per-layer
router and down calls independently establish one decode step. These profiled
costs are not the unprofiled AR throughput clock or a measured DRAM ceiling.

The original kernel assigns two waves to one output row. This candidate puts
two such independent owners in a128-thread CTA, with two waves per row.
Wave0 reduces row0 and wave2 reduces row1. Each owner keeps its original
ten ordered K-group products, ten FMA updates and32-lane butterfly. Only the
first owner publishes the common input scales; both owners read them after
one CTA barrier. Weight codes, scales, activation bytes and arithmetic types
are unchanged; there is no additional quantization, conversion or mirror.

This is distinct from the [R377 shared-input row pair](Q8-K-ROW-PAIRS-COMPONENT.md),
where wave0 reduced both rows sequentially and each producer held both rows'
weights. R377 was exact but2.30/2.60%slower and stays unselected. The new
candidate repeats input-code reads across its two owners. It does not inherit
the sequential instance's code-load savings, and historical timings do not
isolate the cause of any future difference.

## Logical requests per pair of output rows

| Requested quantity | Two native CTAs | One parallel CTA |
|---|---:|---:|
| Threads / waves across the pair | 128 / 4 | 128 / 4 |
| Weight-code bytes | 5120 | 5120 |
| Weight-scale bytes, including lane repetition | 1280 | 1280 |
| Input-code bytes | 5120 | 5120 |
| Input-scale bytes, including lane repetition | 1280 | 640 |
| LDS allocation across the pair | 5120 | 3840 |
| Logical LDS reads plus writes | 10240 | 8960 |

These are source-level requests and allocation sums, not physical traffic,
cache misses, concurrent residency, occupancy or a speed prediction. Unique
weight payloads are M*80*34 bytes:44,564,480 and36,208,640 at the two shapes.
The unique Q8_1 activation payload is2880bytes for either shape. No host/device
format preparation is added. A larger CTA and different masked instruction
schedule can offset the shared scale publication.

## Static and CPU gates completed

The actual coordinate helper is shared by the private device entry and its
C17 test. The test enumerates all5120element owners, both320product cells,
320scale publishers and both32-lane reducers. Per-row coordinates match the
original64-thread mapping. Existing C17 shape/format/span admission is reused;
new graph checks require native64/candidate128threads and exact borrowed
weights/input/output values. Malformed dimensions, phase, formats, alignment,
span lengths, overflow and aliasing refuse without changing the plan output.

Normal and ASan/UBSan/LSan CTests each pass6850checks. Four unchanged original
reviewer unit tests and five parallel-contract tests pass. The archive oracle,
timing calculation and complete loaded-image checker retain their exact prior
ASTs. The original64-thread graph-check default is retained; the parallel
wrapper explicitly requires128threads for the candidate. The shared old
fixture rebuilds and emits byte-identical masked build-info.

Exact retained compiler flags target C++20/gfx1151; all96original device bodies,
ABI and resource metadata match the protected recovered provider. Exactly one
private entry is added. Both reached entries are bound to the same complete
private code object embedded in the frozen qualifier.

| Actual compiled entry | Static packets | VGPR | SGPR | LDS bytes | Scratch bytes | Barriers |
|---|---:|---:|---:|---:|---:|---:|
| Native one-row/two-wave | 175 | 36 | 11 | 2560 | 0 | 1 |
| Private two-row/four-wave | 214 | 35 | 10 | 3840 | 0 | 1 |

Static packet counts span different CTA work. Neither their ratio nor register
counts establish a speedup. Local GPU visibility was masked throughout builds
and CPU tests. Observed build/test CPU peaks93.75C and92.25C stayed below the
98C local bound. No remote stage, model read or GPU workload occurred in R385.

## Required next evidence

A fresh bounded synthetic GPU window must compare complete operators using
the current native entry and this distinct candidate in one frozen executable.
The shared fixture retains103full output pairs,76encoded FP64 witnesses,
168timed complete arrays, three changed-input replays and21binding refusals.
Actual five graphs must expose14nodes/all42argument values/nine dependencies,
including native64 and candidate128thread geometry in the timing graphs.
Post-workload HSA capture must match both complete expected images. Numerical
equality, independent frozen CPU replay, all timing pairs including order
strata and strong/external closure are pending. No positive result is assumed.

The later model/session gate must explicitly exclude MTP even when it happens
to submit one row. This private fixture binding is not normal model admission.
Bitwise parity to the current parent would preserve its arithmetic, not prove
the quality of the preexisting Q2 checkpoint, F32-to-F16 weight preparation or
activation quantization. The separate original-precision gate remains open.

Original numerical parentage is retained in `q8_k_cooperative_body.inc` and
the ggml/Gufo/Synapse notices. The private entry is
`kernels/hip/qwen_flash/q8_k_parallel_pairs.hpp`; its actual C ABI caller is
`tools/qualification/q8-k-parallel-pairs-probe.hip`. The common fixture selects
it only in the explicitly built parallel qualification target. Normal product
dispatch and original model files are unchanged.

[Machine-readable build, source and pending-gate receipt](../../../../../development/validation/qwen-q8-k-parallel-pairs-preparation-2026-10-25.json).
