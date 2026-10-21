<!-- SPDX-License-Identifier: MIT -->
# Q2 adjacent-lane code transport — R168/R170

This exact-output candidate is slower and remains excluded from normal and
model selection. Complete operator latency increases 5.192% on uniform routing
and 2.938% on sparse/skewed routing; none of the twelve measured pairs improves.
The selected R165 product is unchanged. The complete-operator regression blocks model integration before any
original-model performance test.

|Routing distribution|Native ms|Paired-load ms|Latency change|Favorable pairs|
|---|---:|---:|---:|---:|
|Uniform40rows/expert|2.861712|3.010279|+5.1915%|0/6|
|Sparse/skewed expert rows|2.822646|2.905576|+2.9380%|0/6|

Each distribution has two warmup and six measured balanced A/B pairs, eight
complete operator calls per arm, with two equal conditioning calls immediately
before timing. Every sample, including warmups, remains in the portable record.
This is eager-stream wall timing including synchronization, not a kernel-only
clock or model tok/s result. The two distributions use distinct inputs/maps.

## Measured target and distinct mechanism

The current R166 profile contains 48 native Q2-down calls totaling
146.036780 ms at physical 2K. The operator uses original Q2_K storage with
logical K640 and physical K768, M2560, BM128/BN48/BK2 and 256 threads.
Each adjacent pair of fetch lanes owns the same output row and raw 32-byte
code group, then applies a different two-bit shift. The candidate loads one
disjoint 16-byte half per lane and exchanges them through DPP quad permutation
`[1,0,3,2]` before the original unpack. All lanes participate, including the
existing redirected row-tail loads. No scale/bias, FMA/palette, half rounding,
K16 WMMA order, activation staging, barriers or output map changes.

This differs from earlier BK4 staging, wave-local register delivery, register-bank
identities and temporal prefetch-depth trials. It keeps block-shared reuse.
The source-request budget per output row is:

|Requested source bytes|Native|Paired|
|---|---:|---:|
|Packed codes|640|320|
|d/dmin words|80|80|
|Scale/min bytes|40|40|
|Total|760|440|

The unique required original bytes for logical K640 are 212. These are source
load/access counts, not measured DRAM traffic: duplicate lane addresses can
already coalesce or hit cache. The reduced source byte count does not establish
a speedup. The measured negative result is the decision.

## Machine and ownership checks

The actual selected parent object remains physically unchanged and supplies all
42 identical GPU function bodies and kernel metadata dictionaries. Exactly one
new candidate kernel is added. C17 owns exact-shape eligibility and the unchanged
binding/grid plan. The new HIP entry is compiled only in the standalone
`LIE_QWEN_Q2_PAIR_LOAD_DIAGNOSTIC=1` gfx1151 qualifier; no model selector is added.
The common numerical template keeps its original default and explicitly false
paired-load parameter. Header-defined common kernels are suppressed only in the
isolated template instance, avoiding duplicate emitted definitions.

|Static resource|Native|Candidate|
|---|---:|---:|
|VGPR|96|97|
|SGPR|38|38|
|LDS bytes|18560|18560|
|Private bytes|0|0|

Both retain the same WMMA and barrier instruction counts. The final candidate
has eight literal adjacent-lane DPP moves in the unrolled body and no general
`ds_bpermute` exchange. A pre-admission general-shuffle form used 98 VGPR and
was replaced after ISA inspection; it was never GPU benchmarked. These static
facts do not identify occupancy, achieved bandwidth or the cause of the slowdown.

## Numerical qualification and preserved failures

655,360 CPU transport checks cover every packed byte value, all 256 thread
owners and all ten K64 stages, including DPP selector mapping and the logical
tail. Four normal/ASan/UBSan tests verify the C17 gate and unchanged original
host dispatcher. They are CPU contracts, not inference.

The actual GPU fixture passes 30 full half-output array pairs, sparse/empty
experts, tile boundaries, zero values, unaligned output, input/map immutability,
three graph replays with changed inputs, 88 refused invalid bindings/shapes and
960 saved original-code FP64 witnesses. Every required output must be finite
and written; both arms carrying matching poison/NaN cannot pass. The independent
review rejects 16 deliberately wrong array/witness/timing records.

The first separate header instantiation failed to link duplicate common kernels.
A combined recompilation then failed the full byte-identity audit on ten unused
IQ2 functions and was not accepted as the control image. Isolating the template
instance while borrowing the exact selected object preserves every parent body.
R169 was rejected before stage because a duplicated prefix was also copied into
its dummy-scope test. R170 corrects the runner and tests the actual frozen plan,
plus ten malformed scopes and executable stage roundtrip. All failure exits
and the unaccepted images remain retained.

R170 workload/review/launcher exit 0. All 20 artifact hashes verify and a
fresh GPU-masked local review agrees exactly with the frozen remote result over
1,902,194,620 bytes per arm, all 30 pairs and all 960 witnesses.
The new raw archive SHA equals an already retained complete archive; collection
reuses those exact immutable bytes by hardlink after full SHA verification,
rather than duplicate about 1.9 GB. No output is inferred or regenerated.
CPU replay peaks at 94.75 C under its 98 C margin. External verification finds
two empty owned PID/start/group scans, empty KFD, unchanged model metadata and
the matching registry release. Standing original-FD/GLM-off waivers apply;
no held-five-FD claim. No model inference, model payload/hash/conversion,
remote build/install/tuning, foreign cleanup or future grant.

Plan `9b2b50d1e36dbcc38aeb4c3929d28cd93b673acf7c89218d537e83a40cce6caf`; strong
`5da0d9434942409342728144d90cdcb60500bf89435e84c93aafc4a4e182aeda`; release
`fd133db698a51b18cde8fbd15f73f132e1cc0726e743c41dbf9d45fad70e24fc`.

## Remaining work

The larger P03 reuse/lookahead proposal remains open. A separate P04 gap is now
identified: Q2 compute already skips wholly dead 16-token fragments, but its
activation-stage stores currently suppress dead fragments only for paired IQ2.
A future Q2 staging-only candidate must prove that every omitted byte has no
reader and retain zero padding inside the last live fragment. It is not included
in this experiment or claimed implemented. Larger dense, IQ2, HC and readiness
work remains open; MTP optimization stays paused. The 2300 PP / 37 AR target is
not achieved by this negative component result.

[Portable qualification](../../../../../development/validation/qwen-q2-pair-load-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r168-q2-pair-load/`,
failed pre-stage `r169-q2-pair-load/` and closed `r170-q2-pair-load/`.


The later [R171–R174 store-liveness qualification](Q2-LIVE-ACT.md) implements
that then-unimplemented P04 mechanism independently. Its numerical/component
records do not promote or combine this rejected paired-code transport.
