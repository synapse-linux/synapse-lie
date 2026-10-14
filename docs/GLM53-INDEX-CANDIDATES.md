<!-- SPDX-License-Identifier: MIT -->
# GLM bounded-index candidate-count diagnostic

The first original-model 128K `.155` diagnostic and its 26-query GPU fixture
have now completed. See the [measured candidate distribution and graph](GLM53-INDEX-128K-CANDIDATES.md).
The preparation status and unrun statements below describe the earlier
checkpoint before that admitted run.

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
maximum. Schema v2 also reports `neg_inf_cut_queries` and
`all_passing_queries`. The first counts queries whose `-Inf` cutoff forces
every visible row through exact F32 refinement; the second counts all-pass
queries even if their cutoff is finite. The kernel packs the cutoff flag in
the high bit of its per-query count, which is safe because the model's 1M
context has at most 262,144 pooled rows. C17 masks that bit before checking
counts against each causal visible-row count. A ragged chunk crossing 2048
tokens reports zero live rows and no cutoff flag for its dense-window queries;
it does not read their unset threshold or count them as all-passing. The
GPU shim checks the diagnostic output's ownership, extent and aliasing before
the first cache/state mutation. The default-OFF build has neither the extra
kernel nor the per-layer read. No new persistent allocation, public ABI,
model state, Prometheus metric, quantization or model-forward path is introduced.

The current bound uses the maximum absolute F16 pooled key over the whole
visible prefix. That maximum is nondecreasing as a sequence appends pools;
one large key can therefore keep the error allowance broad in later chunks.
The new counters distinguish a `-Inf` fallback from a finite cutoff that
still accepts every row. A low passing fraction supports testing the smaller
refinement grid; a high fraction makes its longer per-wave loop more likely
to matter. Neither counter alone measures GPU time.

A possible later tightening has a precise conditional rule. If each score
has a proven error bound `E_i`, let `S` be the 512 approximate winners and
`L = min(a_j - E_j)` over `j` in `S`. All 512 exact scores in `S` are at least
`L`, so a row with `a_i + E_i < L` cannot enter exact top-512; equality must
remain eligible because lower pool IDs win ties. Block-local pooled-key
maxima could supply smaller `E_i` than the current global maximum, but the
gfx1151 WMMA error envelope itself is not independently proved and the
block-local scheme is unimplemented. It needs real 128K passing counts and
separate numerical qualification before a performance trial.

The diagnostic read synchronizes once per sparse DSA layer and the extra
kernel scans the scores again. **Its PP/TG times are invalid as performance
comparisons.** This build exists to determine whether long-context refinement
is spending its work on bound-passing exact dots or on the all-row scan. Use
an uninstrumented binary for matched PP/TG and stage timing. A 128K prompt
with 2K chunks produces 63 sparse chunks × 11 layers = 693 records; the
physical token IDs and output headroom must be frozen before an original-model
run. The [exact 131,072-token original-vocabulary input](../evidence/glm53-existing-bench-input-131072-r1/input.json)
is now frozen; TG128 requires capacity at least 131,200. No original-model
candidate counts or long-context quality result exist yet for this option.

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
infinities, signed zero, threshold fallback, the packed `-Inf` cutoff flag
and output sentinels. Both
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

The v2 diagnostic and its GPU fixture compile with GPU visibility masked.
The host graph fixture emits 67 parsed v2 records, including a mocked
negative-infinity cutoff; four focused CPU tests and three ASan/UBSan host
tests pass. Leak detection remains disabled in the local ptrace environment.
These are synthetic graph checks, not model candidate counts.
The follow-up source check found and fixed an uninitialized-threshold read
when an irregular chunk crosses the 2048-token dense/sparse boundary.
Those early queries now emit zero candidates and no cutoff flag; C17 excludes
them from live-row and all-passing totals. A new C17 graph case crosses from
position 2040 to 2072 and verifies 12,354 live pooled rows in each of 11
sparse layers, excluding its first eight dense-window queries. The existing
2K-boundary GPU fixture covers the device case when it can run. The corrected
source still compiles with GPU hidden and the focused CPU/sanitizer checks pass.
[Corrected offline receipt](../evidence/glm53-index-candidate-diag-local-r3/receipt.json).
