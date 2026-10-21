<!-- SPDX-License-Identifier: MIT -->
# IQ2 half-wave operand delivery — R177 build

The distinct diagnostic is implemented and its source/CPU/static checks pass.
It has not run on the GPU and has no measured latency or model t/s result.
The selected normal R165 product is unchanged. MTP optimization stays paused.

The current parent R1762K/TG1 trace charges136.803ms/48calls to the reached wide
paired IQ2 projection. Original IQ2_XXS type16 has640x2560 rows at660bytes/row:
422400bytes per expert/projection and432537600bytes for both matrices over512
experts. These are stored bytes,not measured DRAM traffic or a bandwidth ceiling.

## Actual reuse deficit

The parent already decodes once and reuses A fragments across its live16-token
tiles. Its eight waves address distinct gate/up output rows. Neither baseline
mechanism is an unimplemented cross-wave sharing opportunity.
The remaining duplicate is inside each wave: lanes0..15 and16..31 reconstruct
the same two K16 operands of each weight row. The candidate makes one half-wave
produce each half,then uses identity-column permlanex16 to exchange the already
rounded32-bit words. Both WMMA operands remain replicated as the ISA requires.

Only private `kHalfWaveDecode=true` on the original640x2560 BM128/BN128/BK2
fixed-bounds body changes. The flag defaults false; no model selector exists.
Codebook/sign lookup,half scale,packed half FMA rounding,K16 accumulation,
activation masks/tails,all barriers and F32 paired SwiGLU epilogue remain exact.
The compact LDS representation is retained. This is distinct from the earlier
expanded-half LDS and register-only producer-stage trials. Q2 affine sharing is
a related historical mechanism,not evidence that this typed IQ2 instance wins.

The integer proof checks all40stages,8waves,32lanes and2K32blocks:327680unique
weight values per CTA,655360original versus327680candidate source half
conversions. Every replicated consumer obtains its original row/K element.
An omitted exchange produces327680mismatches in the deliberate negative.
The independent original integer grid/parity oracle checks all256grid indices,
128sign codes and8values(262144comparisons). These are CPU proofs,not device
permlane validation. Unique logical weight reads are unchanged; fewer source
LDS requests do not prove fewer bank transactions or achieved bandwidth.

|Static property|Native|Candidate|
|---|---:|---:|
|Packed F16 FMA instructions|32|16|
|permlanex16 instructions|0|16|
|All instructions|1686|1718|
|VGPR|150|149|
|SGPR|34|38|
|LDS bytes|25728|25728|
|Private bytes|0|0|

The increased complete instruction count is retained as a cost,not hidden by
the lower conversion count. No occupancy/performance claim follows from these
resources. All42physically retained parent GPU bodies and full ABI metadata are
identical in the final linked qualifier; one candidate is added. The candidate
body and complete metadata match its static object audit. This binds compiled
code,not an actual launch.

## Host checks and pending device qualification

Four normal/ASan/UBSan C17 gate/original-dispatch tests pass. Exact eligibility,
original grids and borrowed bindings remain in C17. The HIP wrapper retains the
original IQ2 deferred last-error contract: its caller queries the error and
synchronizes; no extra per-call API,allocation,stream or wait is introduced.
All builds/proofs were GPU-masked locally,peak CPU below90C under98C margin.

The built synthetic fixture prepares30full F32 output pairs,960independently
decoded FP64 witnesses,three changed-input graph replays,two distinct256thread
kernel nodes,110refusals,nonpadded bounds,valid8byte but non16byte output and a
complete zero-input case. These checks have not executed on hardware yet.
Timed arrays are compared in full against both arms and the retained full base
array before explicit archive references deduplicate repeated identical bytes.
No outputs are regenerated or substituted by checksums. Complete eager operator
timing uses2conditioning calls and64calls/arm,two warmup plus six measured
alternating pairs for uniform/skew routing. This internal fixture changes no
synapse-lie-bench protocol.

Before any performance verdict: finish the independent archive/FP64 reviewer
and deliberately bad-protocol controls,freeze a fresh bounded .157 plan,run
numerical/graph/refusal gates,collect and replay independently,then complete
owned strong closure/release/external checks. No future GPU grant or reservation
is inferred. Model integration/default admission requires a separately qualified
positive component and actual-model phase/caller/exclusion evidence. Wider P02
repeated-expert grouped-vector reuse remains distinct and open.

[Portable build/proof record](../../../../../development/validation/qwen-iq2-halfwave-build-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r177-iq2-halfwave/`.
