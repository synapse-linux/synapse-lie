<!-- SPDX-License-Identifier: MIT -->
# Original completed-packet choose_rows in the shared C17 core

`choose_rows.h` ABI1 preserves frozen TensorFold `exact_sampling.choose_rows`
for completed F32/I64 HOST candidate packets. It has no model/HTTP/client
dependency and performs no neural CPU forward. The actual prepared draft
consumer now selects this entry; main grouped GPU producer selection remains.

The complete candidate order is preserved before top-k clipping:

1. Initialize column indices, stable-sort the I64 physical-ID key, then
   stable-sort the F32 negative-value key with that existing index order.
2. Take the ordered prefix, convert F32 values to F64 and divide by the
   original `max(temperature,1e-6)` denominator.
3. Compute keyed scores with original seed/absolute-position/physical-ID
   mixing. Seed work occurs once, row work once per row, then candidate work.
4. When top_p cuts, compute exponentials, original pairwise mass sum,
   normalization and sequential cumulative sum. Apply the original prefix
   score mask; do not replace its `<top_p` count with another cutoff rule.
5. Apply the min_p score mask, then first-index argmax, including original
   NaN score behavior. Negative-infinity candidates are retained throughout.

The former heap candidate consumer removed masks early and did not preserve
that full order. The existing AR full-row heap sampler retains its historical
ABI/scope; draft packets now use the original complete-order entry with I64
mapped IDs. Its storage/admission accounting includes the complete index order,
sort scratch, negative values, scaled values/scores/masses and staged outputs.
Configuration is validated per draw, with no hot allocation or RNG advancement.
Strided packets, broadcast IDs, full-row broadcast arange and empty cohorts
are supported. Every result remains private until all rows succeed; aliases,
late invalid IDs, budgets, extents and non-nearest rounding are refused.

`sampling_timsort_pinned.h` mechanically retains NumPy v2.4.3's two numeric
indirect stable sorts: natural runs, insertion extension, gallops, powersort
merge decisions and forced collapse. Raw source, descriptor dispatch/comparison
and BSD-3-Clause license remain under `third_party/numpy-v243-sampling/`.
Names/types/swap/branch-hint facades change to C17; caller-provided bounded
scratch replaces realloc/free without changing sort decisions. Generator and
definition/output hashes make these changes reviewable. No C++, NumPy or Python
runtime is linked to production. The separately attributed existing pairwise
reduction retains its BSD notice; first-party ownership/control is MIT.

Three focused Debug and three ASan/UBSan/LeakSanitizer CTests pass outside
ptrace. Unchanged original choose_rows AST with real local NumPy2.5.3 matches
221 synthetic completed-packet cohorts and331 physical tokens. Original
lexsort matches52 complete index permutations/1,333,380 indices, including
columns79591/248320, equal keys, natural/adversarial runs and NaN/infinity keys.
The selected draft consumer matches unchanged original `_picks` over128 tokens
and128 confidence bit patterns at0 ULP; `_draft_all` retains8 complete traces.
No numerical model/GPU arithmetic or performance is measured by these checks.

The initial reference failure exposes original Python list dtype inference:
mixed nonnegative I64/U64 positions promote through F64 before uniform_rows.
A separate extreme upper-edge fixture exposes the local NumPy2.5.3 saturating
U64 cast. Both behaviors are preserved; failed sources/binaries/command exits
remain in persistent evidence. Physical model positions are far below these
limits. Original installed SDK/NumPy provider behavior remains a future
qualification gate; local matching does not qualify that provider or another
platform's libm. The initial mistaken upstream header path/404 is also retained.
[Source-bound receipt](benchmarks/2026-10-07/choose-rows/verification.json).

Main BF16 group concatenation/argmax, F32 top-k/full-row producers, existing
reactive completion and original all-launch-before-read group order still need
actual collective/request binding. Main output/verification, mapped GPU indices,
copy-index/single/warm/cut/prefix/pressure and full integrated State/logit/
stochastic/mixed/long/fault acceptance remain. Finish functional implementation
before new integrated GPU/evaluation campaigns; repeated matched performance
follows algorithm acceptance. Bench remains AR; whole1:1 conversion is open.
