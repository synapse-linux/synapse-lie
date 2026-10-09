<!-- SPDX-License-Identifier: MIT -->
# GLM bounded-index candidate-count diagnostic

`LIE_GLM53_INDEX_CANDIDATE_DIAG=ON` is a default-OFF diagnostic build option.
It requires the bounded WMMA indexer. For each sparse DSA layer, it counts
the approximate score rows that satisfy the **same** refinement predicate,
`!(score < threshold && isfinite(score))`, including the non-finite fallback.
The extra kernel runs after the preview selector and bounded threshold, before
exact F32 refinement overwrites passing scores. It writes one count per query
into the existing `GB_HEADS` buffer, which sparse DSA does not use and which
the following head projection overwrites only after C17 has read the counts.
The 512-query score-tile path writes each tile into its own query offset.

C17 reads the counts inside its explicit submission scope and emits one JSON
line per sparse DSA layer and chunk to stderr. Each line gives `position`,
`tokens`, `layer`, `passing_rows`, `live_rows`, and the per-query minimum and
maximum. C17 checks that no count exceeds the causal visible-row count. The
GPU shim checks the diagnostic output's ownership, extent and aliasing before
the first cache/state mutation. The default-OFF build has neither the extra
kernel nor the per-layer read. No new persistent allocation, public ABI,
state, metric, quantization or model-forward path is introduced.

The diagnostic read synchronizes once per sparse DSA layer and the extra
kernel scans the scores again. **Its PP/TG times are invalid as performance
comparisons.** This build exists to determine whether long-context refinement
is spending its work on bound-passing exact dots or on the all-row scan. Use
an uninstrumented binary for matched PP/TG and stage timing. A 128K prompt
with 2K chunks produces 63 sparse chunks × 11 layers = 693 records; the
physical token IDs and output headroom must be frozen before an original-model
run. No original-model candidate counts or long-context quality result exist
yet for this option.

Both diagnostic-ON and default-OFF gfx1151 executables compile locally with
GPU visibility masked. Four focused host CTests pass in the ON build. Three
ASan/UBSan host tests pass with LeakSanitizer disabled because the local
ptrace environment makes LSAN itself exit fatally; the original failed exit
is preserved. The GPU counting kernel has **not run**, so its numerical
agreement with a direct CPU count, the exact model output and the 128K
candidate distribution still require an admitted GPU diagnostic. The host
graph fixture validates the C17 read of `GB_HEADS` before the head projection,
but its fixture counts of 512 per query are not model evidence.

The existing `test_glm53_index_wmma_gpu --candidate-count-only` now has a
separate 26-query component gate. It checks the CPU predicate against the
device count at the 2K boundary and a 17-query 128K shape, including NaN,
infinities, signed zero, threshold fallback and output sentinels. Both
diagnostic-ON and default-OFF fixture binaries compile with GPU masked; the
new mode is present only in the ON binary and remains **unrun**. An admitted
`.155` non-performance fixture run should precede any original-model 128K
diagnostic. The latter must use a frozen physical-ID file, then compare
model outputs separately from a canonical uninstrumented PP/TG run.

[Offline command results](../evidence/glm53-index-candidate-diag-local-r1/receipt.json),
[source-level launch screen](../config/glm53-index-refine-grid-audit.json),
[normal 16K bounded-index result](GLM53-INDEX-WMMA-BOUND.md).

The separate [256-CTA scheduling candidate](GLM53-INDEX-REFINE-CAP.md)
reduces the source-level long-context launch grid while retaining this
diagnostic's threshold and exact-score predicate. Its GPU speed is unmeasured.
