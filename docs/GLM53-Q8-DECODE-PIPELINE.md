<!-- SPDX-License-Identifier: MIT -->
# GLM original-Q8 decode load scheduling

The opt-in `LIE_GLM53_Q8_DECODE_PIPELINE` targets the original GLM Q8_0
projections at K2048/4096/8192/16384 and M>=2048. The C17 session selects a
private decode entry. PREFILL, including its final single-token vocabulary
projection, keeps the preceding entry and numerical kernel. K128 low-rank
projections, per-head projections, routed experts and other formats also
retain their existing paths. The benchmark remains `synapse-lie-bench`.

The original Q8_1 activation pack, per-block scales, two integer dot4
operations per lane/block, float sum order and descending-XOR reduction
remain the arithmetic contract. This changes neither the GGUF representation
nor activation quantization. No weight mirror, allocation, cache, stream or
reactive scheduling change is added. Identical model continuations are a
diagnostic rather than task-quality proof.

## Source mechanism and revisions

Kyojin's independently pinned INT8 GEMV explains how wide independent loads,
prefetch and row scheduling expose more work to the GPU. Its EXL3 extraction,
Hadamard transforms and affine corrections do not apply to this original-Q8
reader. The LIE adaptation retains its existing Gufo/Qwen numerical helpers.
[Provenance and exact source hashes](../config/glm53-q8-decode-pipeline-source.json).

Revision r1 placed four independent row waves in a CTA and expressed a future
K-group load before consuming the current group. The compiler compacted that
source schedule; the emitted loop still waits for its operands before the
dot, so sustained two-stage memory overlap was not demonstrated. Its 2K
original-model decode regressed and the binary/source archive remain saved.

Revision r2 restores one row wave per CTA. Each iteration loads two original
eight-block K groups, retains scales as half until consumption, then performs
the two float additions in their original order. The emitted body issues both
sets of loads before four dot4 instructions and has one full VM wait per pair.
It therefore offers more independent reads per iteration, without claiming
measured bandwidth or fewer logical weight bytes.

| Compiled gfx1151 body | Static instructions | VGPR | SGPR | Spill / LDS bytes |
| --- | ---: | ---: | ---: | ---: |
| Saved original Q8 vector | 151 | 18 | 24 | 0 / 0 |
| r1, four row waves and rolling source stage | 134 | 17 | 10 | 0 / 0 |
| r2, one row wave and two K groups | 117 | 19 | 11 | 0 / 0 |

The complete retained original Q8 vector function has identical instruction
bytes in parent and both candidates. Static instruction totals are not
dynamic instruction counts or throughput predictions.
[r1 code-object audit](../evidence/glm53-q8-pipeline-build-20261010-r1/device-audit.json),
[r2 code-object audit](../evidence/glm53-q8-pipeline-build-20261010-r2/device-audit.json).

## Original-model observations on .157

All rows use the existing physical 2048-token input, capacity4096, C1,
chunk2048, TG128, cache0, zero warmups and one repetition. The saved composite
control is reused from the preceding packed-Q2 window without rebuilding or
rerunning it. Each new row is one independently admitted request. These are
same-host observations, not a contemporaneous or statistically qualified pair.

| Observation | PP tok/s | TG tok/s | Prefill s | Decode s | TTFT s | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved composite control | 347.775 | 12.142 | 5.889 | 10.542 | 16.642 | 27.938 |
| Q8 r1 | 347.743 | 11.311 | 5.889 | 11.316 | 15.318 | 27.386 |
| Q8 r2 | 295.477 | 12.224 | 6.931 | 10.471 | 10.339 | 21.590 |

Revision r1 gives PP -0.009% and TG -6.840% versus that saved control. The
shorter total is outside the executor phase improvement: decode itself takes
0.774 seconds longer. All 128 generated IDs match. No quality oracle rejected
this candidate; its observed decode regression motivates the revised load
schedule. [Full r1 result and receipts](../config/glm53-q8-pipeline-157-20261010-r1-results.json).

Revision r2 observes TG +0.680%, saving 71.159 ms of decode. Prefill is
15.038% slower and takes 1.042 seconds longer despite retaining the preceding
prefill dispatch. Its cause is unresolved; the measured slowdown remains in
the report. Combined executor prefill plus decode takes 0.971 seconds longer.
The shorter total includes a reduction outside those phases and cannot be
attributed to the Q8 kernel. All 128 IDs also match the saved control.
[Full r2 result and receipts](../config/glm53-q8-pipeline-157-20261010-r2-results.json).

Neither observation establishes a substantial or repeatable improvement.
The generic CMake option remains default OFF. The explicit Kyojin candidate
profile now enables r2 as a decode-only contributor: its one-shot TG signal
is marginal (+0.68%), and the user requested that small candidates stay
available for composition. This is not a promotion to the generic default.
Both revisions, their source archives and all measurements are retained. No
numerical diagnostic vetoed either performance run. The saved control and r1
were not rerun for r2. [Complete comparison](../config/glm53-q8-pipeline-157-20261010-results.json).

## Validation and evidence limits

Three focused CTests pass in Release and native ASan/UBSan/LSan:
session lifetime, executor contract and batch graph. The graph checks that
PREFILL cannot enter the explicit decode projection entry, including a
single-token prefill tail. These are CPU fixtures, not model arithmetic.
The first sanitizer build retained an unrelated split-attention experiment
in its old cache and failed to link; applying the exact composite profile
fixed the configuration. The sandbox sanitizer run then hit the documented
ptrace/LSan incompatibility. The unchanged CPU tests pass on the host with
GPU visibility masked. All command exits and failures are retained.

In each window the GPU request, masked physical-input preflight and
independent CPU timing/hash review exit0. Twenty-six artifacts per window
verify after collection. The first r1 read-only external checker retained
the predecessor's plan SHA; the corrected checker passes without repeating
inference. The r2 checker passes on its first invocation. Both windows retain
all five original FDs through collection/review and strong workload closure;
two external scans then verify release, retired owned processes/groups,
empty KFD, free ports8000/19880 and unchanged model metadata. All three final
notices were sent for each window. No GPU job, lease or reservation
remains, and neither closure grants a future window.

This adds only private numerical/dispatch entries. Public ABI, model state,
cache behavior, resource allocation and metrics contracts are unchanged.
[Checkpoint hash and raw-timer audit](../evidence/glm53-q8-pipeline-checkpoint-20261010-r1/audit.json).

Task evaluation and the current full long-context curve remain separate
work. Numerical/output diagnostics do not veto the performance screen.
