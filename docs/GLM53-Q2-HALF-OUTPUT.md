<!-- SPDX-License-Identifier: MIT -->
# GLM routed Q2 half-output import

`LIE_GLM53_Q2_HALF_OUTPUT` is a default-OFF port of the retained
[LIE/Qwen Q2 storage experiment](Q2-DOWN-HALF-STORAGE.md) to original antirez
GLM5.3-Flash GGUF weights. The routed Q2_K down kernel keeps its encoded
reader, scaled F16 activation, F32 WMMA accumulation and F32 inverse-scale
multiplication. It rounds the resulting expert output once to F16. The
immediate sparse expert combiner widens that F16 value to F32 before the
existing eight-slot ordered weighted sum and shared-expert addition.

The physical `GB_EXPERT` allocation and the C17 graph remain unchanged.
At a 2,048-token/top-8/hidden-4,096 chunk, the logical routed output written
and consumed falls from 256 to 128 MiB. This is a byte-count reduction in
the producer/consumer path, not a measured DRAM or allocation saving. No
weight conversion, cache, persistent buffer, stream, public ABI, metric or
decode path changes. KDA may reuse `GB_EXPERT` earlier in the layer; the
routed producer fully replaces the logical output before its immediate
combiner. The wrapper still validates the full original allocation extent.

The new F16 boundary is **numerically different** from the F32 parent. The
Qwen experiment measured +2.394% complete prefill on a different model and
shape, with eight changed logit files and unchanged generated IDs. That is
motivation for this port, not evidence of a GLM gain or acceptable GLM quality.
The generic default remains OFF. A later matched original-weight 16K screen
measured **459.889→465.825 prefill tok/s (+1.291%)** with the KDA packing
contributor enabled in both arms. The explicit Kyojin performance profile now
selects this prefill-only variant. The historical GLM logit/ID difference
remains a diagnostic quality question; the rate comparison did not use it as
a veto. [Matched result](../config/glm53-q2-half-output-core16k-157-20261013-r1-results.json).

Two local control/candidate gfx1151 builds pass with GPU visibility masked.
All six compiled IQ2 expert bodies and the original F32 combiner are byte
identical. Q2 down BN16 remains 86 VGPR and BN48 remains 96 VGPR; both have
zero private bytes/spills and unchanged SGPR counts. The two Q2 bodies
change only for the opt-in build, and a new F16 combiner is present. These
are code-object facts, not inference performance. No GPU kernel, model or
integration test has run for this GLM import.

A later source-only specialization removes the unreachable F32 epilogue from
the F16 Q2 instantiation while leaving **every control kernel byte-identical**
to the preceding build. BN48 falls from 17,628 to 11,640 code bytes and from
3,001 to 1,989 static instructions. Its VGPR count rises 96→97, SGPR falls
38→34, LDS remains 18,560 bytes and private/spill bytes stay zero. BN16 falls
6,936→6,360 code bytes, with unchanged 86 VGPR and no spill. This does not
measure runtime. In the saved `.155` 16K trace, Q2 down costs 7.543 seconds
and the expert combiner 0.525 seconds of a 62.902-second kernel sum. Even
eliminating both entire stages would affect only 12.83% of those kernel
seconds; the actual F16 transfer preserves most computation and has a lower
unknown gain. [Specialization audit](../evidence/glm53-q2-half-specialization-local-r1/static-audit.json).

The frozen final-gate binaries retain that BN48 crossing: lossless imports
use 96 VGPR and the all-imports F16 specialization uses 97. gfx1151 allocates
these as 96 and 120 registers per wave. The C17 planner selects BN48 for
every full 2048-token/top-8 chunk because 16,384 assignments exceed its
4,608-assignment threshold. For this 256-thread/18,560-LDS-byte CTA, however,
a 512- or 1,024-byte LDS allocation granule permits six CTAs
per WGP; the register bounds are eight and six respectively. Thus the
simple register/LDS model permits six CTAs in *both* arms. This is not a
runtime occupancy measurement, and it does not settle the benefit of the
smaller F16 output or its numerical impact. The existing all-imports versus
lossless-imports gate remains the decisive comparison.
[Frozen-binary resource receipt](../evidence/glm53-import-final-resource-screen-r1/receipt.json).

The original F32 route remains available as the comparator. The 16K rate
screen is complete; a separate quality review must distinguish intended F16
rounding from any functional defect before a quality-qualified default can
be claimed. Wider-context performance, quality and memory fit remain open.

[Local build receipts and code-object audit](../evidence/glm53-q2-half-output-local-r1/static-audit.json),
[source import manifest](../config/glm53-q2-half-output-import.json).
