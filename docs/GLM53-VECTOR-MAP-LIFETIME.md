<!-- SPDX-License-Identifier: MIT -->
# Protect live expert maps from vector aliases

The private Qwen vector wrapper now refuses input, scratch, output and weight
views that overlap a live expert map. All four checks occur during complete
group validation, before zero bank IDs, activation packing or output writes.
A later descriptor cannot cause an earlier valid projection to write first.
Disjoint vector work remains allowed in the same FIFO scope; exactly adjacent
views remain disjoint, and a retired map range can be reused.

Previously the vector wrapper checked aliases within its projection group but
did not consider routes_buffer. The new host regression includes the actual
production wrapper and its actual byte-range helpers. Against the saved old
wrapper, an active-map scratch alias returns success and reaches one zero,
one packing and one projection spy before the test exits1. The corrected
wrapper returns LIE_INVALID with zero writes/launches for that call.
This is a host reproduction; no GPU has observed or executed these spies.

The test exercises65 calls:30 active-map refusals and35 allowed cases.
Five geometries cover actual Q8 K128/8192 and block-aligned Q8/Q2/Q4/IQ2.
Four alias fields and late output/weight descriptors preserve all byte sentinels;
disjoint singleton/paired work, adjacent views and post-retirement reuse succeed.
No mock computes a dot product, activation quantizer or model forward.

Candidate/default focused CTest1/1 and native ASan/UBSan/LSan1/1 pass,
320 checks each, leak detection enabled without suppressions. The standalone
test links no HIP runtime. It is a C++17 fixture for the private numerical shim;
the production model graph, executor, state and resource policy remain C17.
C++ is enabled only for BUILD_TESTING. No dependency is installed.

The existing row_bytes/has/overlaps helpers are moved verbatim into a private
include shared by production and the fixture. Reinserting them restores the
previous numerical source exactly. Removing only the four new map checks
restores the previous vector wrapper. No numerical equation, stored format,
activation encoding, public ABI, resource plan or completed-result contract
changes. All21 selected numerical source files and333 frozen benchmark files
remain exact. Both retained vector archives and eight native sanitizer controls
remain hash-identical; unchanged qualified controls are not rerun.

The existing --mmq-only GPU fixture additionally prepares one active-map
guard case: six overlap/late-descriptor refusals, full map/scratch/output
sentinels and a permitted disjoint vector call with a still-valid ticket.
That GPU case is compiled and unrun. Older low-rank/head/expert modes retain
their contracts. Offline explicit-gfx1151 candidate/default CLI and numerical/
DSA fixture links, plus the candidate's existing benchmark, pass.

An initial request for the new target before CMake regeneration exits2.
Reconfiguring the existing three build directories resolves it. A source-read
error, two patch-construction/context tool failures and a helper's incorrect
artifact-count assumption are also retained separately. None is a numerical
failure. The intentional old-wrapper regression exits1 and remains preserved.
[Exact source, commands and host-only receipt](../config/glm53-vector-map-qualification.json).

This closes a map-lifetime validation gap, not a measured throughput bottleneck.
Actual HIP retirement, component outputs, persistent state, model quality,
memory fit and performance remain unqualified for the optimized graph.
No GPU/remote/model access, new build directory, lease, window or reservation
is introduced; the owner hold remains active on every host.
