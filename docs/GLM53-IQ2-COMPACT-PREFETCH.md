<!-- SPDX-License-Identifier: MIT -->
# GLM original-IQ2 compact prefetch import

`LIE_GLM53_IQ2_COMPACT_PREFETCH` is a default-OFF port of two retained LIE/Qwen
expert-loader transformations to the original antirez GLM5.3-Flash Q2 path.
The first stores the exact F16 high byte of each signed IQ2 magnitude in the
existing one-byte-per-weight LDS plane. The second prefetches the original
eight-byte encoded group and two-byte F16 superblock header, then performs
the unchanged codebook/sign lookup and scale conversion at LDS commit. The
previous loader kept 32 expanded signed bytes plus the header live across
the current WMMA stage. No GGUF bytes, model conversion, persistent cache,
stream, allocation, public ABI, C17 graph or decode policy changes.

The generated 2 KiB high-byte table derives from the checked-in original
[`iq2_grid.inc`](../src/models/glm53/iq2_grid.inc), whose 256 entries were
compared byte for byte with the independently pinned Gufo provider table.
Magnitudes 8, 25 and 43 have exact F16 high bytes `48`, `4e` and `51`;
the sign bit is copied from the original sign table. The generator checks
all 256 codebook entries × 128 sign choices × eight lanes, or 262,144 signed
F16 operand bits. The original half scale rounding, packed half FMA, K16 WMMA
order, Flash gate/up clamp, SwiGLU and Q2 down calculation remain in place.
This is an operand-level proof for that table, not model-quality evidence.

The source import changes only the six compiled IQ2 expert functions. A
saved default-IQ2 routed code object and one new gfx1151 candidate object
were inspected offline with GPU visibility masked; the other six functions,
including both Q2 down bodies, are byte-identical. The active paired BN64
body falls from 11,292 to 10,692 code bytes and from 102 to 96 VGPR per
thread, with zero private spill in both. Code bytes and VGPR are static
resource evidence, not a latency or occupancy measurement. The prior
[LIE/Qwen compact decoder](Q2-IQ2-HALFBYTE.md) produced a marginal full-model
gain, and its [deferred expansion](Q2-IQ2-RAW-PREFETCH.md) gained 0.424% over
that parent on a different model and point. Neither result predicts this
GLM candidate's throughput.

The frozen final-gate executables confirm this register change in the
*composed* active paired BN64 kernel: saved index control uses 102 VGPR and
lossless imports uses 96, both with 17,536 LDS bytes and zero private bytes.
The C17 planner selects BN64 for each full 2048-token/top-8 chunk: 16,384
assignments exceed its 4,608-assignment down-tile threshold, and the chunk
meets the 1024-token paired-tile threshold. Thus this is the relevant paired
kernel for the eight full chunks of the frozen 16K comparison. This is a
source dispatch check, not a measured per-kernel rate.
gfx1151 allocates wave32 VGPRs in 24-register blocks, so this crosses the
120-to-96 allocation threshold. With a four-SIMD WGP and 256-thread CTA,
register capacity alone rises from six to eight CTAs per WGP. A 512- or
1,024-byte LDS allocation granule bounds this shape to seven CTAs, yielding
a *resource-model ceiling* of six versus seven. Other residency limits and
the actual dispatched-wave count are not measured; fewer code bytes and a
higher ceiling do not establish an end-to-end gain.
[Exact frozen-binary metadata and arithmetic](../evidence/glm53-import-final-resource-screen-r1/receipt.json).

One initial CMake configuration failed before compilation because the
required GPU-scopes option was omitted; its exit 1 and log are preserved.
The corrected configure and isolated routed-target build exit 0/0. No GPU
kernel, numerical fixture, original model or integration test has run for
this candidate **at this source-only stage**. The later grouped final gate did
run the composed `lossless-imports` binary, which contains this IQ2 import and
the packed sparse-PV probability stores. On `.155`, all 129 original-model
F32 frontiers and 128 generated IDs matched the saved index control byte for
byte. One ordered same-window `.157` C1 16K sample measured 269.832→272.096
prefill tokens/s (+0.839%) for the **combined** imports, with 11.896→11.902
decode tokens/s. The frozen device-code audit confirms changes in both routed
experts and sparse PV, and there is no per-kernel trace for this `.157` run.
Consequently the sample cannot assign the 0.505-second prefill reduction to
IQ2 compaction alone, nor establish repeatability or long-context quality.
The import remains default OFF. Do not rerun the already completed grouped
16K gate merely to repeat this source-only validation; the next useful
measurement is a long-context stage trace and exact-output comparison on
frozen real physical IDs.

[Source and static receipt](../config/glm53-iq2-compact-prefetch-import.json),
[generator](../tools/generate-glm53-iq2-half-grid.py),
[derived table](../src/models/glm53/iq2_half_high.inc),
[grouped-result reconciliation](../evidence/glm53-lossless-import-outcome-reconciliation-r1.json).
