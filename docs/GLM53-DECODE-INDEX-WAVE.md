<!-- SPDX-License-Identifier: MIT -->
# GLM decode index-score wave candidate

`LIE_GLM53_DECODE_INDEX_WAVE` selects the eight-wave scorer for the
single-token DSA index-score step and is now ON by default in the GLM CMake
profile after an original-model performance screen. Set it OFF to select the
scalar control. It reuses LIE's existing F32 prefill wave scorer with a
one-token launch; the C17 session and score/selection buffers are unchanged.
Kyojin's pinned few-query indexer motivates moving work across heads, but its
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
not the intended score formula or top-512 selector. Exact device score-buffer
identity has not been measured; that diagnostic does not decide whether this
path receives a performance run.

The gfx1151 HIP benchmark build and original-antirez-Q2 C1 run both completed.
At 128K, the single sample produced 289.671 PP and 9.008 TG tok/s, TTFT
458.239 s, and total 475.111 s. Against the saved direct-top-k parent it
observed +0.55% PP, +12.00% TG, −0.53% TTFT and −0.76% total time. This is a
promising decode result, not statistical qualification. All 128 output IDs
matched the parent in this sample; that remains a diagnostic, and task quality
is unassessed. This one-shot result supports the current GLM CMake default but
does not establish performance at every context. The scalar path remains
selectable with `OFF`; the final curve will show whether a context-specific
dispatch is useful. Numerical and fixture results are retained for diagnosis,
not used as performance vetoes.

A fresh GLM CMake configure with no wave override now resolves the option to
ON. Its compile-only Release executable is byte-identical to the explicitly
ON binary used for the rate sample.
[Default-build record](../evidence/glm53-dsa-decode-wave-default-r1-build.json).

The first sandboxed runner attempt exited 1 before lease acquisition because
that namespace hid `/dev/kfd`; it started no model process and did not advance
the GPU registry. The frozen r2 plan then ran through the host execution path
with the same candidate and physical IDs. Independent strong closure verified
the child/group retired, KFD empty, original lease free, model stats unchanged
and all collected hashes. `.157` was not used. [Build, plans, metrics and
receipts](../config/glm53-dsa-decode-wave-155-20261010-r2-results.json).

The locally compiled gfx1151 assembly has two static block-barrier sites in
the wave scorer and nine in the original scalar scorer. In source, the
scalar scorer traverses all nine barriers for each of 32 heads, whereas the
wave scorer has only the initial key-load and final head-dot barriers per
block. This is a scheduling opportunity, **not a timing result**: the wave
block uses 256 rather than 128 threads, 640 rather than 512 bytes of LDS,
and 18 rather than 9 VGPRs. Occupancy, shuffles, selector cost and memory
traffic still determine the measured result.

A read-only SSH probe to `.155` and two later retries all exited 255 with port
22 `Connection refused`, so the exact score-buffer fixture remains unrun. The
separate original-model rate sample above was run and strongly closed on
`.155`; it is not an exact score-buffer comparison. The local fixture
executable and assembly remain under the persistent ignored `.deps/` and
`run/` trees for the final functional/integration stage.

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
