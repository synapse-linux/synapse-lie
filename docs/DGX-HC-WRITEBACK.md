# HC writeback in the complete original model

Historical native-tree qualification: "original FP32 pairs" below refers to
the preceding native implementation's pairs. A subsequent retained original
TensorFold GPU comparison found a different adjacent-four reduction order.
The [2026-10-04 correction](DGX-HC-ORDER.md) now matches all11 first HC fields
exactly. The historical measurements below remain unchanged and are not
relabelled as performance measurements of that correction.

The CUDA writeback now performs the last five levels of its sum-of-squares tree
inside one warp, preserving the original FP32 pairs. With four streams, block
barriers fall from 40 to 20 per writeback. The complete 48-layer engine, C17
ownership/flow, launch count and public ABI stay the same. The observed 8K/C1
throughput change is small; the TensorFold performance target remains unmet.

## Complete resident measurements

The dedicated .158 GB10 uses the original checkpoint revision
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`, capacity262144, chunk2048, int8 KV,
16 fixed I/O workers and one inference owner. Each unprofiled arm loads weights
once, runs one warmup and five measured trials with fresh KV/GDN/ngram/session
state. Input is the same repetitive 8192-token physical prompt; output is 32
greedy tokens, seed1234/top-k20/top-p0.95, without MTP, vision or prefix reuse.
The separate profiled candidate is one legacy single trial and is excluded from
these medians. All13 output sequences match the preceding reference's32 IDs.

| Arm | Single load s | Prefill median s | Prefill median token/s | Observed prefill min–max | Decode median token/s | Observed decode min–max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous tree | 128.380117 | 4.123223 | 1986.795481 | 1984.068744–1993.055187 | 28.180134 | 27.832039–28.265032 |
| Warp tree | 129.469743 | 4.097232 | 1999.398822 | 1995.685003–2007.033983 | 28.608971 | 27.925316–28.760268 |

Observed median rates rise0.63% in prefill and1.52% in decode. Five serial trials
per arm, uncontrolled filesystem/GPU warming and overlapping decode ranges do
not establish statistical significance, a stable gain or general performance
parity. Prefill includes sampling/readback/scheduling; decode uses31 inter-output
intervals and excludes the first token. Loading, setup, generation and retirement
are separate in the [complete12 timing rows](benchmarks/2026-10-03/dgx-hc-writeback/measurements.csv),
[raw records/distributions](benchmarks/2026-10-03/dgx-hc-writeback/measurements.json)
and per-arm native report tables.

![All measured trials and observed ranges](benchmarks/2026-10-03/dgx-hc-writeback/benchmark.svg)

## Remaining cost in the candidate

The separate CUDA trace measures4.108269 s from first embedding to first logits
readback, with4.065496 s of kernel execution. Writeback takes0.409126 s across576
calls, about10% of that prefill interval. Other large kernel totals include dense
prefill projections0.843872 s, two grouped-expert paths0.648126/0.448694 s,
attention chunks0.637468 s, HC mixing0.253796 s and normalization0.194646 s.
These kernel totals describe this trace, not independent request latencies.

Decode spans1.088194 s over31 intervals, with0.873136 s of kernel execution.
Writeback takes0.014124 s across4464 calls, about1.3% of the interval. Dense qmm
and grouped experts dominate kernel cost. The non-kernel remainder includes
copies, host work, I/O and instrumentation; it is not an isolated reactive
scheduler penalty or a guaranteed speedup. See the
[complete phase/kernel totals](benchmarks/2026-10-03/dgx-hc-writeback/profile-phases.json).
There is no matched baseline trace in this campaign.

This change adds no inference thread, callback, host wait or native GPU batching.
It measures a numerical-kernel change under the existing reactive flow. Fused
small-row HC, GPU sampling, native batching/shared workspace, PLE read-ahead and
tokenizer/shared HTTP-client binding remain base-engine work. MTP and vision
remain with the other fork. No new128K/256K/1M, concurrent-serving, quality or
matched TensorFold comparison is qualified here.

## Exactness and native qualification

The new independent scalar GPU oracle checks every FP32 PSS bit using the
independent BF16 writeback output. It uses no warp collectives or shared-memory
barriers. Mixed finite exponents exercise rounding that short dyadic fixtures
can miss. The same test objects are linked separately against the previous
qualified HC library and the candidate, after checking unchanged C17 ABI files.

Both libraries pass six geometries/row counts: model1, small7, wide33, model129,
small257 and model2048. Each checks six branch/partial variants, exact PSS,
in-place output, repeated graph replay, immutable inputs and clear/blocked
guards. A blocked guard borrows uninitialized H to check read suppression.
The [12 operator receipts](benchmarks/2026-10-03/dgx-hc-writeback/operator-cases.json)
are synthetic GPU evidence, separate from the complete original-weight runs.
The complete decode1/prefill33 HC tests,16 guard cases,78 graph windows and
resident C1/C2 client fixtures pass. Focused native Debug and ASan/UBSan each
pass3/3. CUDA memcheck/initcheck/racecheck pass; guards also pass initcheck.

Capsule `60c9679c988b3d5d` builds the complete candidate benchmark, SHA256
`c883d2466da43968fee9b7c2d8867bffa437233ca06129bfc35a1f4118cd3044`.
The prior benchmark is capsule `b3925015b57b9f01`, SHA256
`f4c98d8f03c7af028c30e0e8294df850a2ee29f844ea5382248e9ef6eb3e2a83`.
The [verification receipt](benchmarks/2026-10-03/dgx-hc-writeback/verification.json)
binds all native exits, source capsules, outputs, thermals and postflight.
The derivation remains at the recorded TensorFold MIT pin; the warp-tree
implementation and scalar GPU oracle are first-party. See [HC contracts](CUDA-HC.md).

## Retained failures and restoration

Two baseline-relink controller attempts exit1: embedded-script newline escaping,
then CMake's response-file library arguments. Both are corrected without changing
compiled sources; the third native controller exits0. The original-model arms
all exit0. Their window controller exits125 while looking for a resident
`loaded` event in the legacy v1 profile, after completing inference. Its exact
source/result remains in evidence and the
[executed driver](benchmarks/2026-10-03/dgx-hc-writeback/executed-model-window.py).
The [future driver](benchmarks/2026-10-03/dgx-hc-writeback/model-window.py) handles
that absent event; it is syntax-checked, without rerunning the model window.

Independent strict record ingestion verifies both complete6-trial campaigns,
the single profile, all13 output sequences and reference restoration; it exits0
without an inference rerun. The failed window receipt is retained unchanged.
The pinned TensorFold container is restored healthy/idle with Config/HostConfig/
Image/Id and canonical full mounts preserved. At1791015939686556539 ns, final
postflight verifies69 recorded identities absent, both source capsules unchanged,
the same lease free and192 collected files by hash. Model peaks are GPU67 C/
platform76.7 C, minimum MemAvailable39790940160 bytes. No host tuning, dependency
installation, .157 operation, publication or inter-thread ACK occurs.
