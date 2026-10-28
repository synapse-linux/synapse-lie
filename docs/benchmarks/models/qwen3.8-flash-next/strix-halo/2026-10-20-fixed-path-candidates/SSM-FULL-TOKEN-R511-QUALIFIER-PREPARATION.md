<!-- SPDX-License-Identifier: MIT -->
# Complete-token SSM verifier — R511 preparation

The standalone verifier links the exact R510 native/private numerical object
without rebuilding it. Its one complete loaded-image expectation contains all25
audited functions. The native and private160-byte argument frames, complete
module bytes, output layout and original C17 policy are preserved. Build-info
is GPU-masked and does not run numerical work.

The retained complete-array, guard, required-store, FP64 witness, timing,
conditioning and graph-value oracles remain AST-identical. Original device
allocation/lifetime, input generation, transfers, archive and comparison helper
source also remains exact. The new selection and metadata checks compose those
oracles; they do not substitute smaller visible slices or empty-buffer equality.

The planned corpus distinguishes five private2048-row cases from six native-only
tail controls (1024/1025/1055/1056/2047/2049). Tail controls first require private
refusal and then run the native path. A separate refusal phase poisons all output
buffers and checks25 invalid bindings, including those six neighbors, before
verifying that no outputs changed. Native tail results are not private-variant
numerical evidence.

Planned GPU coverage retains both complete allocated arrays, unwritten interiors
and inactive tails:22 array pairs across11 cases, including10 private array
pairs,44 FP64 witness records and three changed-input graph replays. Two timing
graphs bind three distinct immutable weight banks. Each arm receives eight
conditioning replays outside its event. All eight alternating timing pairs
(two warmups/six measured) and48 complete timed output comparisons remain.
Exact observed symbols, full argument values, stream order, graph edges and
actual loaded-module bytes must agree with the frozen plan.

All15 CPU CTests pass, including prior reviewer/graph regression checks and the
new exact2048 selection/refusal checks; normal and ASan/UBSan/LSan configurations
retain leak detection. The final local build/test peak is72.25 C. These are
CPU/parser/build results, not actual GPU numerical or performance qualification.

- [x] Link the exact audited numerical object and verify complete image bytes.
- [x] Preserve original numerical/timing oracles and GPU helper source.
- [x] Reject false tail selection, incomplete graph arguments and omitted samples.
- [x] Run15 focused CPU CTests, including sanitizers.
- [ ] Freeze/admit a bounded SSM window after R508 closes and is verified.
- [ ] Verify complete GPU arrays, FP64 witnesses, graphs and loaded images.
- [ ] Assess matched complete-operator timings; then decide model integration.

R482 remains selected. R508 is the only active GPU window. No SSM speedup,
model-quality result or automatic future GPU admission is claimed.

[Receipt](../../../../../development/validation/qwen-ssm-full-token-qualifier-2026-10-28.json).
