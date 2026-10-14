<!-- SPDX-License-Identifier: MIT -->
# Original-Q2 GLM MTP burst timing

Kyojin's pinned [generator](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/generator/generator.py#L1994)
uses a cost-model gate for speculative decoding: it measures ordinary and
speculative rounds and periodically probes the alternative. LIE's embedded
layer-45 MTP is connected, but the saved original-Q2 16K batch-head screen
measured only **6.213367 generated tok/s** for MTP, versus about 15.1 tok/s
for the independently screened plain AR route. The MTP run emitted 128 tokens
in 71 rounds, drafted 209 and accepted 57. These are different binary pairs;
their rates are a priority signal, not a matched gate comparison.
[Saved MTP result](../config/glm53-mtp-verify-batch-head-core16k-157-20261012-r1-results.json).

At 128/71 = 1.803 output tokens per round, that MTP result implies about
290 ms per round. Even perfect four-token output per round would need at most
133 ms per round to reach 30 tok/s, with the same output-count contract.
Thus a draft-width switch or better acceptance alone cannot close the gap
without materially faster rounds. This arithmetic does not compare directly
to Kyojin's EXL3 model pack or published request shape.

`LIE_GLM53_MTP_BURST_TRACE=1` now emits one JSON line to stderr after each
successful GLM MTP burst. The `glm53_mtp_burst_timing` event reports input
position, requested limit, drafted/accepted/emitted counts, stop, and additive
monotonic nanoseconds for draft transaction start, predictor steps, target
verification, match decision, accepted-prefix commit, correction target pass,
state reconciliation, and publication. A failed burst emits
`glm53_mtp_burst_failure` with the active stage, status and elapsed time. The
default path emits no timing lines. This is diagnostic observability, not a
numerical change or a promoted speedup; printing and extra clocks can perturb
the request, so compare untraced runs for PP/TG. The fields are host-observed
API intervals: a deferred GPU operation may complete in a later interval, so
they are not exclusive GPU kernel durations.

The CPU executor-contract fixture exercises full acceptance, partial
acceptance, stop and a one-row fallback with trace enabled. The focused
ASan/UBSan test checks that the eight phase durations sum to each burst's
total, and that token accounting remains valid. It uses literal mock logits
and no model forward or GPU. The [local build and test receipt](../config/glm53-mtp-burst-trace-local-20261013-r1.json)
records the GPU-masked executable SHA256 as well as the initial compiler and
LeakSanitizer-environment failures; the corrected address/undefined run exits
zero. The next admitted `.157` diagnostic should use
the original physical-16K C1/chunk2048/TG128/cache0/MTP3 contract, collect
all raw trace lines and the canonical benchmark events, then rank predictor,
verification, commit and correction costs before choosing a Kyojin-inspired
gate or fused catch-up port. The higher-priority plain-AR and Q8 prefill
screens remain separate.

The offline [burst summarizer](../tools/glm53-summarize-mtp-bursts.py) reads
the raw stderr, checks each burst's additive phase and token accounting, and
ranks successful host-observed intervals by total time. It records failure
stages separately and returns a nonzero status for an incomplete trace. For
example, run `python3 tools/glm53-summarize-mtp-bursts.py raw.stderr
--output burst-summary.json`. Its accepted-per-draft and emitted-per-burst
figures help decide whether Kyojin's cost gate or draft policy is relevant;
they are not untraced model throughput.
