<!-- SPDX-License-Identifier: MIT -->
# GLM decode index-score wave candidate

`LIE_GLM53_DECODE_INDEX_WAVE` is an explicit default-OFF source candidate for
the single-token DSA index-score step. It reuses LIE's existing F32 prefill
wave scorer with a one-token launch. The C17 session and its score/selection
buffers are unchanged; the original scalar scorer remains the control.
Kyojin's pinned few-query indexer suggests moving work across heads, but its
F16 query, head weights and score boundary are not imported here.

The original decode kernel launches one 128-thread block per visible pool row.
Its 32 heads each perform a 128-product tree and synchronize the whole block
at every reduction stride. The existing prefill scorer assigns heads to eight
waves in a 256-thread block. For each head, lane `l` first joins products at
`l`, `l+64`, `l+32`, and `l+96` as
`(p[l]+p[l+64])+(p[l+32]+p[l+96])`; the remaining shuffle offsets are 16,
8, 4, 2, 1. This is the same grouping as the original block tree's strides
64 through 1. Thread zero then accumulates the 32 weighted head results in
ascending order. The option changes scheduling and the reduction mechanism,
not the intended score formula or top-512 selector. Device bit equality is
**unverified** until the existing GPU fixture compares all score and selected
ID bytes, including NaN/Inf and the 1M frontier.

The candidate passes masked-GPU local HIP syntax checks with the option
both ON and OFF. `hipcc -fsyntax-only` exited 1 because its wrapper supplied
an unused `--hip-link`; direct ROCm clang syntax checks exited 0. CMake
configuration and the `lie_glm53_gpu` plus existing decode fixture builds
also exit 0 with the option ON; the new build occupies 12 MiB. No GPU kernel,
original-model inference, numerical fixture, or rate comparison has run for
this option. The first gate is the existing
`test_glm53_dsa_gpu --decode-index-only` on the owner-assigned non-performance
GPU, followed by same-binary C1 decode timing only if all full score and ID
buffers match. A model-quality and matched-rate gate is required before
enabling it by default.

The locally compiled gfx1151 assembly has two static block-barrier sites in
the wave scorer and nine in the original scalar scorer. In source, the
scalar scorer traverses all nine barriers for each of 32 heads, whereas the
wave scorer has only the initial key-load and final head-dot barriers per
block. This is a scheduling opportunity, **not a timing result**: the wave
block uses 256 rather than 128 threads, 640 rather than 512 bytes of LDS,
and 18 rather than 9 VGPRs. Occupancy, shuffles, selector cost and memory
traffic still determine the measured result.

A read-only SSH probe to `.155` and two later retries all exited 255 with port
22 `Connection refused`.
The fixture was therefore neither staged nor run; no GPU lease or model was
opened. The local fixture executable and assembly remain under the persistent
ignored `.deps/` and `run/` trees for the next coordinated functional window.

For long-context decode, the selector has a separate boundary: at 131,076
visible tokens it switches from resident 32,768-key radix selection to a
streaming radix kernel. The latter reduces compiled VGPR demand from 169 to
55, but its finite path can read the score array up to 34 times if all 16
four-bit radix digits are visited. At that first streaming frontier the
source bound is 4.25 MiB of score reads per DSA layer; just below it, the
resident path keeps packed keys for a 0.125 MiB score array in registers
across radix passes. These are source bounds, not measured
traffic or rate. The existing 131,076-token synthetic fixture is appropriate
to check byte identity across the dispatch boundary. Canonical model-rate
comparisons must still use their agreed physical token sequence and context
points. [Boundary arithmetic and assembly resources](../evidence/glm53-index-topk-boundary-static-r1.json).

The saved `.155` original-model 16K/TG128 trace gives a practical priority
bound: 1,408 scalar score calls total 0.307869 s and 1,408 parallel selector
calls total 0.056997 s. Together they are 2.232% of its 16.348283 s decode
GPU kernel sum. Even removing both entirely could save at most 0.364866 s in
that trace, assuming no secondary effects. This is a saved `.155` ceiling,
not a `.157` rate or an expected gain from the wave candidate.

The 128K prompt boundary differs between prefill and decode. The final
prefill query at 131,072 visible tokens has 32,768 pools and uses resident
radix selection. Single-token decode switches to streaming when `visible/4`
first reaches 32,769, at **131,076 visible tokens**. A 128K-prompt TG128
measurement can therefore include both selector implementations. The score
kernel launches one CTA per pool row: eight times as many at the 128K
frontier as at 16K. At those exact frontiers across 11 DSA layers, the
scalar score source executes 12,976,128 versus 103,809,024 CTA-barrier
events per decode token; the opt-in wave score source has 90,112 versus
720,896. These counts are scheduling geometry, not elapsed time or a
promised speedup. Separate scorer, selector and latent-attention times and
selector dispatch counts are needed at the agreed 128K/256K model points.
[Saved-trace and source arithmetic](../config/glm53-decode-index-context-audit.json).

[Source hashes and actual local exits](../evidence/glm53-decode-index-wave-local-r1.json).
