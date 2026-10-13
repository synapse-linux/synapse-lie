<!-- SPDX-License-Identifier: MIT -->
# GLM Q2: cost of the selected 454 tok/s composition

Two `rocprofv3` traces on `.157` used the exact selected original-antirez-Q2
`synapse-lie-bench` binary, 16,384 physical prompt IDs, C1, chunk2048,
context16512, TG128, cache off and ordinary autoregressive decode. The
instrumented requests are **diagnostic kernel attribution**. The separate
unprofiled ABBA comparison remains the rate reference: **454.048 PP and
13.553 AR TG tok/s** for its candidate arm. Both profile commands, independent
review and external release verification exited 0. The local 27 MB compressed
archive preserves the raw 270 MB evidence; all 58 collection hashes were
verified against the archive and pinned local inputs.

| Prefill kernel family | Mean seconds/request | Share of 35.843 s kernel sum | Next Kyojin transfer to test on original blocks |
| --- | ---: | ---: | --- |
| Routed IQ2_XXS gate/up | 6.394 | 17.8% | The selected BN128 tile already reuses each decoded row's weights across eight token tiles. Inspect decoder work and register/load scheduling before changing its ownership. |
| Dense Q8_0 I8 WMMA | 4.431 | 12.4% | Tune actual M/N/K shapes and block-scale reuse, including packing cost. |
| DSA sparse PV | 4.044 | 11.3% | Reuse value fragments across heads/queries and reduce LDS/probability traffic beyond the already selected double buffer. |
| Routed Q2_K down | 3.914 | 10.9% | Adapt Kyojin's two-output-row-group wave ownership to the selected packed BN64 original-Q2_K reader; check scratch traffic as well as the full request. |
| Flash chunk KDA | 3.891 | 10.9% | Target `finish` (about 1.156 s) and the intra/off inverse (about 1.022 s) with fewer intermediate passes. |
| mHC and normalization | 2.958 | 8.3% | Remove remaining prefill materialization after the selected apply→mix route. |
| Q4_K projections | 2.789 | 7.8% | Adapt load/unpack scheduling to the original Q4_K role; retain its weight format. |
| DSA sparse QK | 2.177 | 6.1% | Reuse selected key fragments and consider a bounded QK/PV tile only after counting its scratch/LDS cost. |

An opt-in prefill-only KDA port now writes the existing tiled Q8_1 input of
the `kda_output.weight` projector directly from KDA normalization. It targets
the measured 1.156 s `finish` pass and the immediate Q8 packing pass, but
the 0.551 s quantizer total includes other projections and is **not** the
savings estimate for this role. The two local gfx1151 builds and C17 graph
test pass. A later matched original-model 16K ABBA comparison measured
**454.815→460.156 PP tok/s (+1.174%)**; the explicit Kyojin composition now
enables `LIE_GLM53_KDA_PACK_OUTPUT` for prefill. This kernel-cost table remains
the earlier 454 tok/s composition, so its costs are not a post-promotion trace.
[Build receipt](../config/glm53-kda-pack-output-codegen-20261013-r1.json),
[matched result](../config/glm53-kda-pack-output-core16k-157-20261013-r1-results.json).

The saved raw traces now have a reproducible [Q8 shape attribution](../config/glm53-q8-shape-attribution-20261013.json)
from [the offline reader](../tools/glm53-q8-shape-attribution.py). Grid Y
counts workgroups; the output-row counts below follow from its tile size.
Each row reports the mean of the two profiled requests, including every
occurrence across the eight 2K prefill chunks.

| Original-Q8 I8 WMMA tile | Output rows from grid | Calls/request | Kernel seconds/request |
| --- | ---: | ---: | ---: |
| 128×128×BK4 | 8,192 | 272 | 1.181 |
| 128×128×BK4 | 4,096 | 272 | 1.113 |
| 128×128×BK2 | 4,096 | 112 | 0.916 |
| 128×128×BK2 | 2,048 | 672 | 0.734 |
| 128×128×BK2 | 12,288 | 48 | 0.309 |
| All other Q8 I8 tiles | 64–1,536 | 992 | 0.178 |

The first two BK4 shapes account for **2.293 s** of the 4.431 s Q8 I8
kernel cost. Their source dispatch selects K4096/M8192 and K8192/M4096;
that K assignment follows the LIE dispatch policy, since the ROCm trace
records grid/tile dimensions but not K or tensor identity. The BK2 4,096-row
shape is likely the K16384/M4096 path; that K is likewise an inference. The
existing kernel already stages Q8_0 weights and Q8_1 activations together in
LDS, prefetches one K stage and uses AMD integer WMMA. A new screen should
change reuse/ownership for one of these reached shapes, with register and
scratch checks, instead of repeating a generic BK4 or BM256 switch.

Kyojin's broader prefill difference is temporary F16 weight reconstruction
followed by a tuned library GEMM. For the two reached Q8 shapes, an original-
Q8_0 adaptation can compare that full pipeline against the current W8A8
operator. The 112.25 MiB padded F16 weight/input/output footprint at N2048 fits
the existing 256 MiB expert scratch by size; lifetime and GPU fit still need
validation. The two kernels' 2.293 s/request ranks the opportunity; the
separate activation-packing cost must be included in a whole-operator
comparison, and no gain is projected from the source contrast alone.

An opt-in `LIE_GLM53_Q8_RECON_HGEMM` candidate now implements that comparison
without changing the stored Q8_0 model. For K4096/M8192 and K8192/M4096 at
N1024–4096, it unpacks original Q8_0 blocks into temporary F16 weights,
narrows the F32 input directly into a K+64 row pitch, calls HIPBLAS F16 GEMM
with F32 accumulation, and
widens the result into the existing F32 graph buffer. The C17 batch planner
uses the already owned expert scratch; N2048 requires 112.25 MiB, below its
256 MiB allocation. Other prefill shapes and all autoregressive decode use
the prior kernels. The selected profile and default leave the option OFF.
The full four-stage operator, including repeated weight reconstruction, must
beat the current weight/activation packing plus I8 WMMA; the 2.293 s kernel
subtotal is not a predicted saving. GPU-masked local Release builds and
focused C17 graph/layout checks pass. The coordinated original-weight 16K
ABBA screen measured **452.568→436.578 PP tok/s (−3.533%)**, while AR TG
was **14.468→14.473 tok/s**; the option stays OFF. Numerical quality was
not evaluated or used as a performance gate. The schedule adapts Kyojin's
`LinearEXL3.reconstruct_hgemm`
and ROCm library-GEMM selection; its EXL3 packing code was not copied.
The first screen uses the installed HIPBLAS default heuristic. Kyojin then
searches rocBLAS solutions by shape and retains same-output winners, so this
negative default-heuristic result does not reject the tuned version of this
transfer. Reconstruction and GEMM costs need separation before a cache or
per-shape solution is selected.
The original unpadded local pair was replaced before GPU qualification because
it missed Kyojin's ROCm input pitch. Its r1 receipt remains historical;
the [current matched local build receipt](../config/glm53-q8-recon-hgemm-codegen-20261013-r2.json)
pins the padded pair.
[Matched original-model result](../config/glm53-q8-recon-hgemm-core16k-157-20261013-r2-results.json).
Two candidate `rocprofv3` traces explain the loss: mean library F16 GEMM
**3.096 s**, Q8 unpack **0.247 s**, input narrowing **0.209 s**, output
widening **0.138 s** per 16K request. The remaining native W8A8 kernels and
their input packing cost **2.161 s + 0.387 s**. A separate selected-control
trace puts all native W8A8 kernels and packing at **4.431 s + 0.551 s**;
the diagnostic dense-path gap is about **1.255 s**, close to the matched
unprofiled PP-time loss. The trace control uses another saved binary/window,
so only the matched unprofiled ABBA pair is causal evidence. A 2 GiB stable
cache for 32 of 68 reconstructed weights could save at most about **0.102 s**
of the observed unpack time across eight chunks; it cannot close this gap
alone. [Stage profile](../config/glm53-q8-recon-stage-profile16k-157-20261013-r1-results.json).

Two OFF-by-default, exact-BK4-shape ports are prepared. A `WM2/WN4`
ownership split keeps BN128 but raised static VGPR **203→235** and LDS load
instructions **152→164** with unchanged 64 WMMA and 28 global loads; it is a
low-priority screen, with no measured rate yet. The BN64 port reuses the
existing original-Q8 numerical body: **171 VGPR, 27 KiB LDS, no spills**
versus **203 VGPR, 36 KiB LDS, no spills** for BN128. Its body is byte-identical
across the two local builds. BN64 halves per-CTA WMMA but doubles token CTAs,
so total useful work is unchanged while weight traffic may grow. These are
code-generation observations; the canonical 16K ABBA result below includes
packing and full-request time.
[WM2/WN4 receipt](../config/glm53-q8-bk4-wave24-codegen-20261013-r1.json),
[BN64 receipt](../config/glm53-q8-bk4-bn64-codegen-20261013-r1.json).

That [matched BN64 comparison](../config/glm53-q8-bk4-bn64-core16k-157-20261013-r1-results.json)
has now completed on `.157`: **455.211→452.356 PP tok/s (−0.627%)**,
while one-token AR TG stayed **14.476→14.476 tok/s**. Both candidate PP
samples were slower than both controls. The full-request result includes the
Q8_1 pack, which costs **0.551 s** separately in the selected-profile trace.
BN64 remains OFF at 16K. Its doubled token grid likely repeated weight
traffic; that mechanism follows the launch geometry and has not been
separately measured with memory counters. WM2/WN4 has only static evidence
and remains OFF as well. The next Q8 candidate must reduce weight/activation
traffic or useful WMMA work rather than only lower per-CTA registers.

The previously selected exact-shape BK4 option has now been isolated against
BK2 on original weights. BK2 lowers static resources from **203 to 180 VGPR**
and **36,864 to 18,432 LDS bytes** per CTA, without spill. Matched physical
16K C1 ABBA PP was **467.113→467.164 tok/s (+0.011%)**, below the control
sample spread; AR TG was **14.484→14.482 tok/s** and all four 128-token
outputs matched. There is no demonstrated gain from reverting those two
prefill shapes to BK2, so the selected BK4 policy remains in place. The
current cost ranking is from the older 454 tok/s trace, not a new profile of
this exact 467 tok/s build.
[BK4/BK2 result](../config/glm53-q8-bk4-recheck-core16k-157-20261013-r1-results.json).

The older, previously unmeasured original-Q8 K16384/M4096 F16 WMMA option
has now been tested despite its FP64 fixture flags. It changes only prefill
for `n>=96`, preserves original Q8_0 weights, and leaves AR decode dispatch
unchanged. The matched 16K comparison measured **455.254→449.121 PP tok/s
(−1.347%)** and **14.481→14.471 AR TG tok/s**. Both candidate PP samples
lost to both controls. The option remains OFF; its failure is based on full
model performance, not the old numerical fixture.
[Result](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-results.json).

The routed IQ2 and Q2 paths already decode each output row once per K stage
and reuse the resulting register fragment over the token tiles: eight for the
selected IQ2 BN128, four for Q2 BN64. Distinct output rows have distinct
weights, so the remaining Kyojin transfer is **activation-fragment reuse
across two output-row groups per wave**, plus a different global/LDS schedule.
An opt-in four-wave Q2 down BN64 port implements that ownership without
changing original Q2_K bytes or the AR decode path. Its local gfx1151 build
has 161 versus 97 VGPR and 48 versus 0 private bytes per thread; ISA contains
two scratch loads and four scratch stores. The matched original-model 16K
ABBA screen measured **455.057→449.191 PP tok/s (−1.289%)**. Both candidate
samples lost to both controls. AR TG was **14.479→14.476 tok/s**, on an
unchanged dispatch. The scratch traffic is a plausible contributor, not a
measured causal attribution. This exact option remains OFF. A further Q2 down
port needs to eliminate the new scratch lifetime before another full-model
screen. [Codegen audit](../config/glm53-q2-down-wave4-codegen-20261013-r1.json),
[matched result](../config/glm53-q2-down-wave4-core16k-157-20261013-r1-results.json).

The wave top-8 router now costs **0.00857 s for 336 calls** in these traces.
The older 428.6 tok/s binary spent 1.054 s in its scalar prefill router.
The matched unprofiled pair saved 1.002 s whole-prefill latency, so another
standalone prefill top-8 rewrite has little remaining ceiling. The profile
still spends about 0.623 s in the distinct F32 router **matrix** operation;
that is a separate candidate.

| Decode kernel family | Mean seconds/request | Next isolated test |
| --- | ---: | --- |
| Q8_0 pipeline, K4096/8192/16384/2048 | 3.181 | Keep the selected two-group route; test a different activation/block-scale reuse mechanism for the reached shapes. |
| Other Q8 vectors | 0.698 | Distinguish their roles and share prepared activation where compatible. |
| Routed IQ2_XXS vectors | 1.354 | Adapt original-IQ2 load reuse and address work to single-token vectors. |
| Q4_K vectors | 0.788 | Inspect unpack/scale reuse by role. |
| Scalar expert top-8 | 0.616 | The later decode-only one-wave comparison improved AR TG by 6.577% and is now selected separately from prefill. |
| BF16/F32 vectors | 0.605 | Reduce repeated projection/materialization only at reached shapes. |
| Routed Q2_K vectors | 0.548 | Reuse original-Q2 scales and routed metadata. |
| mHC and normalization | 0.403 | Retain the selected decode fusion; isolate any remaining consumer pass. |

The four Q8 pipeline shapes plus other Q8 vectors cost about **3.879 s**, or
43.4% of the **8.940 s** decode kernel sum. The generic classifier reports the
pipeline under “Other”; this table uses the actual kernel names. The wave
router was prefill-only in this profiled binary, so its scalar decode cost was
real. A subsequent matched decode-only screen selected the wave route at
**13.572→14.465 AR TG tok/s (+6.577%)**; the profile cost table remains the
pre-selection attribution. Earlier K4096 and
K8192/16384 triple-lookahead variants regressed matched AR TG; repeat neither
unchanged.

A separate K4096 two-output-row Q8 decode kernel reduced static global-load
instructions from 16 to 12 per two output rows with no reported spill, but
the matched original-model screen measured **14.479→14.361 AR TG tok/s
(−0.811%)**. Its PP dispatch was unchanged. The option remains OFF; fewer
load instructions alone did not establish a memory bottleneck or a speedup.
[Codegen](../config/glm53-q8-decode-rows2-codegen-20261013-r1.json),
[matched result](../config/glm53-q8-decode-rows2-core16k-157-20261013-r1-results.json).

The decode wrapper already quantizes its Q8_1 input **once per projection
group**, then launches every descriptor in that group against the shared
scratch. The C17 graph already groups paired matrices, including shared
expert gate/up. A separate Q/K/V grouping exists but its earlier 2K screen
was mixed/negative and stays OFF. There is no repeated packing *inside* the
reached groups to remove; a future cache must identify a repeated input
across distinct groups and account for its lifetime.

The 600 PP tok/s 16K milestone still requires **8.778 s** less prefill
latency from the 454.048 tok/s measured point. The kernel figures rank work;
they are not savings that can be added or subtracted directly from the
unprofiled timer. The latest composition has no matched 128K profile yet.
The later isolated BM128/BN128 IQ2 depth-two prefetch screen measured
**454.401→449.079 PP tok/s (−1.171%)** and remains OFF, so it does not
change this selected-profile cost table. [Matched result](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-results.json).
An isolated CTA-local table staging port for this exact paired IQ2 tile then
measured **455.252→444.084 PP tok/s (−2.453%)** despite 44→38 static global
loads and unchanged 143 VGPR with no spill. It remains OFF; the full-request
screen does not support treating the codebook's cached global gathers as the
dominant IQ2 cost. [Matched result](../config/glm53-iq2-lds-table-core16k-157-20261013-r1-results.json).

The first profile plan stopped before stage/admission because its copied
runner expected a `future_grant` field in an older strong-closure format.
Its five locks were released and the registry remained unchanged. The r2
runner verifies that field in the signed release receipt, then completed its
full window. Strong closure SHA256
`cb2ffff161955dea251c4eaff3dff881906f83d54fe9563dccb78aa416a983d4`;
five-FD release SHA256
`6c43d53c9023d6befc17606ae219e76a3b66788510bc86aeb8941a0502a112a8`.
[Machine-readable costs](../config/glm53-current-prefill-profile16k-157-20261013-r2-results.json),
[canonical rate pair](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json),
[decode-only result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json),
[profile plan](../config/glm53-current-prefill-profile16k-157-20261013-r2-plan.json).
