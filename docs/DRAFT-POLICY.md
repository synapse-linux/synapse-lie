<!-- SPDX-License-Identifier: MIT -->
# Original draft policy and candidate consumer in the shared C17 core

`lie_draft` implements the metadata transitions of the pinned TensorFold
`MultiDecoder._draft_all` and the HOST consumer of `_picks`. The independent
ABI1 in `include/lie/draft.h` contains no HTTP, Python, model or CUDA types.
It can serve future model/platform bindings and clients. The subsequent
[collective numerical binding](CUDA-MTP-DRAFT.md) consumes it for MTP staging/
compute with HOST qualification. GPU candidate production and model acceptance
remain open. Existing benchmark requests remain AR.

## Chain transitions

The owner admits bounded stream/kept-token metadata and reusable proposal
storage. A round clears previous proposals, clips draft room to remaining
output tokens and removes previously computed drafts from the selected MTP
frontier. Streams without room retain their old MTP frontier. The first
window stages the original caller's kept operands from main residual rows; later
windows consume one proposed token and the previous head residual row.

`NEXT` loans those windows to the numerical owner. Only after the owner has
staged and computed them may `computed` advance the controller's candidate
frontiers and expose `PICKS`. Original cohort logit rows, packed residual rows
and absolute sampling positions survive cohort filtering. A low-confidence
first proposal is retained; later low-confidence proposals stop without being
appended. Supplied copy-index continuations bypass sampling only after initial
absorption, as original. This helper consumes continuations; it does not
implement the original copy-index matching/extension algorithm.

All returned tokens are unverified proposals. The helper owns no device state,
accepted output, RNG advancement or model commits. It creates no worker,
queue, completion event, numerical operation or wait. The exclusive numerical
owner must retire every window/result loan before restarting or closing the
helper, including after a failed submission. The controller's MTP lengths
describe candidate state, not published accepted State.

## Original mapped sampling

The consumer retains the literal MultiDecoder cohort candidate width:
maximum positive-temperature `top_k + 8`, or 1, clipped to head vocabulary.
If all such configurations use `top_k=0`, this original branch requests one
candidate; a mixed cohort can request more. This differs from the separate
single-engine full-vocabulary branch and must not be silently substituted.

Completed packets must contain the original GPU top-k values/column indices,
first-maximum value/column and full raw-row logsumexp. Greedy sampling uses
that first maximum. Stochastic sampling maps columns to physical token IDs
before keyed draws and tie ordering. Temperature, top-k, top-p, NumPy-style
pairwise reduction and scaled-logit min-p follow `choose_rows`. Confidence
uses `exp(raw chosen logit - raw logsumexp)` at temperature 1, independently
of filtering and sampling temperature. No GPU extraction or full-row HOST
fallback is implemented by this consumer.

The additive `lie_sampler_candidates_f32` preserves existing full-vocabulary
sampler ABI/layout and behavior. Plans account for controller storage and all
sampler allocations; execution allocates nothing. Configuration and immutable
borrowed ID maps require valid caller loans. Cohort outputs are atomic and
disjoint from input packets, maps and descriptors. Invalid/failing packets or
unsupported rounding leave outputs unchanged. Producer maps/shortlists promise
unique IDs; the numerical owner establishes completed HOST copies before use.

## Evidence and remaining work

Two focused CTests pass Debug and ASan/UBSan/LeakSanitizer outside ptrace:
the unchanged existing keyed sampler and the new draft policy/consumer.
Controls cover budget/allocation failures, atomic refusals, output aliases,
rounding, room/copy/confidence branches, frontier trimming and reused storage.

The unchanged original `_draft_all` matches eight complete symbolic chain
traces, including copy filtering, no-room/depth-zero branches and a 128K
position. The unchanged `_picks`/`choose_rows` match 128 physical token IDs
and 128 confidence binary64 representations across 64 synthetic packet
cohorts with permuted maps, mixed widths, stochastic/greedy configurations
and min-p. Maximum observed confidence difference is 0 ULP with local
NumPy 2.5.3. This is metadata and original HOST sampling evidence, not CPU
model forward, GPU top-k/logsumexp arithmetic, real long-context execution
or portable bitwise confidence acceptance.
[Source, artifacts, commands and qualification limits](benchmarks/2026-10-06/draft-policy/verification.json).

The complete one-to-one engine still requires:

1. Original CUDA candidate production and live collective draft/verification
   binding, copy-index production, kept snapshots, partial cuts and synthetic
   constructor warm-up; nondefault vocabulary and single-engine branches.
2. Original prefix snapshots/restoration, resume-tail absorption and pending
   stream behavior under memory pressure in the same engine.
3. A fresh source-bound CUDA build and integrated equal-input numerical/State,
   stochastic/mixed/long-context/fault checks, followed by matched repeated
   performance comparisons. Existing historical GPU results retain their
   actual source identities and do not qualify this new source.
