<!-- SPDX-License-Identifier: MIT -->
# Original main sampling control and nucleus HOST rule

The grouped/nucleus GPU producer now composes these contracts in an actual
shared C17 owner. Collective decode and post-commit prompt joins bind original
BF16 logits/absolute positions; producer IDs select partial verification.
The bench defaults to this source path, remaining AR. Ten focused Debug/
sanitizer controls and24 unchanged-original HOST cohorts match102 tokens/182
operations over synthetic readbacks. Integrated CUDA/model/performance and
full request/warm/cut/prefix/pressure acceptance remain open.
[Current producer contract and receipt](CUDA-MAIN-SAMPLER.md).

The following component records retain their earlier qualification scope;
the producer source above advances their main-selection gaps.

Completed F32/I64 packets now use a shared C17 original choose_rows consumer:
both stable key sorts precede top-k clipping, keyed scores precede masks and
negative-infinity candidates remain. The actual draft consumer selects it;
main grouped/request selection still needs binding to its producer.
[Original complete-order boundary](CHOOSE-ROWS.md).

The original one-rank mass/shares/draw/whole-stream retry now has an actual
shared C17 owner borrowing the existing reactive completion/event/queue.
Both transfer frontiers remain; HOST-only controller qualification covers216
synthetic cohorts/432 token-probability bit pairs. Main grouped/request selection
still needs to connect this owner to real collective logits and request output.
[Current controller boundary](CUDA-NUCLEUS-FLOW.md).

Unmapped one_rank shares now has C17 composition of original sorted top-k,
offset ADD0, padding, I64 gather, HOST shard copy, I64 sum, packed cat/readback
and retired contiguous HOST values. Existing completions must preserve both
original transfer frontiers; no worker/event/query/wait is added. HOST checks
pass. Actual draw/retry/main selection and CUDA acceptance remain open.
[Exact scope](CUDA-NUCLEUS-SHARES.md).

Original2-D cat source and C17 control now support BF16 group concatenation,
F32 packets and opaque8-byte padding/packed shares, including expanded shard
widths. All original NVIDIA paths/batch metadata remain; HOST checks pass.
Shares/packet binding, group/main selection and CUDA bit-copy remain open.
[Exact scope](CUDA-CAT.md).

The original one-rank mass producer now has C17 composition: all ten separate
stages, both maximum reductions, original temperature clamp/reciprocal and
explicit temporary-buffer reuse. HOST source/order checks pass; scaled/mass
outputs are prepared for shares. CUDA arithmetic, shares/packet/retry and main
request selection remain open. [Exact scope](CUDA-NUCLEUS-MASS.md).

Standalone original pointwise source and C17 control now provide conversions,
HOST reciprocal/GPU multiply, row subtraction, exp/floor and fill operations.
This supplies another dependency for original mass/shares composition; main
producer integration and CUDA arithmetic remain open. [Exact scope](CUDA-POINTWISE.md).

Original ordered top-k now composes selection/sort/existing-ID gather and
separate ID/value copies in C17, with an independent reusable I64 gather for
the later mass producer. This closes that standalone source dependency; main
producer selection, mass/shares/cast/cat/readback and GPU arithmetic acceptance
remain open. [Current ordered component scope](CUDA-TOPK-ORDER.md).

Typed/F32 reductions, F32/F64 top-k/sort and draft packet source now compile
on ARM64/SM121. Main GPU producer selection and numerical sampling acceptance
remain open. [Current component SDK scope](CUDA-SAMPLING-SDK.md).

Direct BF16 greedy argmax, paired F64 maximum and I64 sum now have independent
C17 control and complete original ReduceOp source. HOST qualification does not
select or qualify the main producer. [Typed reductions](CUDA-REDUCE.md).

Current numerical source also includes whole-cohort F32/F64 top-k and the
original CUB medium result sort for the nucleus1024 shortlist. Its focused
HOST/source checks do not select or qualify the main GPU producer.
[Exact typed numerical boundary](CUDA-TOPK-F64.md).

`sampling_groups.h` ABI1 and `nucleus.h` ABI1 translate frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788 `cuda.sampling.sample_streams` grouping
and `_draw`. They are shared C17 contracts, independent of model, platform,
HTTP and client. Neither calls a Python/Torch production runtime.

## Original grouping order

Nucleus streams (positive temperature, top_k=0) appear first in original stream
order. Remaining groups use first insertion by candidate count: 0 greedy,
min(vocabulary,top_k+8) otherwise. Member order, source boundaries and per-group
packed offsets preserve concatenation and per-stream positions/settings.
A sole member borrows its original slice; multiple members require the original
separate BF16 cat. All groups launch before any group's readback. Greedy uses
BF16 argmax, top-k uses F32 unsorted selection, full-width uses F32 values with
implicit IDs. The planner copies metadata, allocates nothing and preserves
outputs on bad geometry/configuration/alignment/alias refusal. This is a plan;
the actual main GPU producer has not yet selected it.

## Original fixed-point nucleus draw

The HOST consumer accepts completed GPU-produced scaled F64 values and I64
ID/mass/shard-sum/width planes. Both original contiguous F64 values and strided
I64 packed views are supported without an additional HOST unpack copy.
Stable lexsort preserves descending values, ascending physical IDs and first
equal-key precedence. The top_p need is computed exactly as
`ceil(Fraction(binary64 top_p)*I64 total)`, using C17 two-word integer arithmetic;
it never uses a floating multiply as a shortcut. Per-rank coverage retains the
original strict last-value tie rule and min_p threshold.

An uncovered row requests the original entire-stream whole-shard fallback,
leaving every output pick unchanged. Covered rows use the original absolute-
position/physical-ID keyed Gumbel score and fixed-point mass share. The original
uniform1/-inf mask NaN score follows first-NaN argmax precedence. Invalid
packets return their actual error without publishing picks or readiness.
Admission budgets one stable sort workspace and staged outputs;
draw creates no allocation, RNG advancement, worker, device operation, event,
wait or State/output publication. The owner is serialized and HOST-only;
caller must first retire the real GPU readbacks. No CPU neural forward exists.

## Qualified boundary and remaining producer

Eleven focused Debug and ASan/UBSan/LeakSanitizer suites pass outside ptrace.
Unchanged original methods match 253 explicit packet frames, 57 whole-stream
fallbacks, 392 token/probability bit pairs, 600 exact rational cutoffs and 24 stream
group traces, including all-launch-before-read order. 240 cutoffs differ from
a floating multiply/ceil shortcut. Controls include actual 1024 shortlists/full
fallback, cross-rank ties, padding, strided loans, budget/allocation refusal,
atomic outputs and rounding-mode/payload errors. All command exits are0.
[Source-bound receipt](benchmarks/2026-10-07/main-sampling/verification.json).

This qualifies HOST sampling/control only. The original main GPU producer
still needs BF16 greedy argmax, BF16 concat/F32 selection or full-row readback
integration, and main selection/qualification of the nucleus mass and shares
compositions. I64 mass sums and original padded shares/readback have the source
composition above; actual producer selection remains. The controller above
supplies whole-shard retry. Original F64
top-k/medium sorted1024 source exists; small and whole-shard large sorts now
have standalone original source/C17 control. An additive ordered entry now
provides the original large-sort column permutation -> existing-ID gather ->
separate ID/value copies; main selection and CUDA arithmetic remain open.
[Ordered scope](CUDA-TOPK-ORDER.md).
The existing F32 draft packet producer does not implement that nucleus branch.
Main request sampling reconfiguration, grammar/probabilities/emission/done,
collective verification selection and original warm/cut/prefix/pressure remain
open. Bench stays AR and does not select these new main samplers. Fresh coherent
SDK/vendor and integrated State/logit/token/stochastic/mixed/long/fault GPU
checks, then matched repeated performance, remain required. Whole algorithm
or performance parity is not accepted by this increment.
