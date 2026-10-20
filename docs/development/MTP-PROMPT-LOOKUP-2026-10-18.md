<!-- SPDX-License-Identifier: MIT -->
# Qwen Q2 MTP prompt-copy integration — October 18, 2026

Current R120 matched throughput is84.272tok/s on literal repetitive Chat,
versus66.040 for the same binary's previous MTP credit window and27.980 AR.
Ordinary corpus MTP is29.903/30.869/28.205/28.088tok/s at physical2/4/6/8K;
normal50% and repetitive116 targets remain open. Lookup and widened credits
are diagnostic candidates pending sampled-wide/state and prefill guards.
The earlier R97 result below is historical, not the current delivered speed.

## Actual integration and numerical scope

R91 rebuilt the provider and both clients. R92 exposed a missed singleton
DecodeStep caller: preparation admitted a wider chain, but the caller retained
a three-row vector limit and fell through to the serial exact verifier, which
refused the first copy. The failure and its actual exit1 remain preserved.
R93 changes that reached caller only. All other composed files, including
numerical leaves, are identical to r91. An actual-source recording fixture
checks28 cases under ASan/UBSan, including the original failing selector.

R94 completes all nine original-Q2 commands. Every128-ID output equals AR on
cold2/4/6/8K, repetitive Chat and an edited passage. Actual greedy copies reach
seven rows; the edited passage exercises two rejected wide chains. The frozen
review remains exit1 because it required eight-row greedy coverage. A separate
offline receipt states the narrower passing scope without changing that review.

R96 uses the same provider and a qualification client with a bounded custom
prompt. Six profiles emit384 tokens and retain384 full target rows, with230
point-mass verifications,10 rejections and25 wide sampled cycles. Its largest
chain has eight rows. Three previously pinned independent native CPU replayers
produce identical probability/RNG/history/correction witnesses. Rejected wide
sampled suffixes were not reached. Host fixtures do not replace original-model
v15 RAM restore, C2, retry/cancel, vision fallback or future-continuation gates.

The predictor's typed projections/head are Q8_0, HC F16 and embeddings BF16;
the trunk's Q2 label is not a reason to reject compatible Gufo MTP kernels.
At the R91 source checkpoint the two newer Vec4 hidden/embedding leaves
were missing; R110–R117 subsequently import, bind and GPU-qualify them.
Their historical small cost does not explain the whole remaining gap. The generic `Moe(n)`
call at4–8 decode rows retains the C17 vector-expert policy: its matrix predicate
requires prefill or more than32 rows. Earlier candidate descriptions calling
this a matrix route were inaccurate; no WMMA expert launch is claimed here.

## Unprofiled ABBA result

R97 uses the identical original Q2 GGUF and one r93 bench binary in
MTP/lookup/lookup/MTP order. Only `LIE_QWEN_MTP_PROMPT_LOOKUP=1` differs.
There is no profiler or cycle trace. Both modes use C1, chunk2048, TG128,
context133760 and cache OFF solely through `--kv-cache-ram-mb 0`. Cold walks
recompute each complete physical prefix. Chat uses the unchanged2388-ID
literal passage, one warmup and one measured sample per arm. Rates pool
equal-token phase durations; warmups are excluded. All measured and warmup
output IDs match, and all cache work is zero.

| Workload | MTP PP | Lookup PP | MTP TG | Lookup TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold2048 | 1587.86 | 1585.65 | 29.116 | 29.174 | +0.20% |
| Cold4096 | 1558.09 | 1544.27 | 30.074 | 30.189 | +0.38% |
| Cold6144 | 1535.44 | 1519.81 | 27.457 | 27.540 | +0.30% |
| Cold8192 | 1512.11 | 1520.47 | 27.363 | 27.446 | +0.30% |
| Repetitive Chat2388 | 1481.93 | 1435.70 | 35.408 | 65.659 | +85.43% |

PP/TG are tok/s. The small normal-corpus deltas are not an isolated kernel
speed claim, and normal6/8K remains below the retained AR rate of about28.
This is not the published Gufo HTTP/Q4 benchmark or its calibrated history.

Both measured copy TG samples are65.653/65.664, versus35.412/35.405 for the
controls. PP is less settled: measured copy samples are1479.842/1394.112,
controls1483.785/1480.078, and both copy warmups are approximately1480.
The slow copy PP includes about99ms extra. It is retained in the aggregate;
its cause is unknown. The prefill guard stays open, rather than excluding
that sample or attributing it to a kernel without a trace.

## Current attribution and isolated MoE comparison

R99 profiles the same r93 product in four sequential diagnostic requests:
fresh normal8192 AR/MTP and repetitive Chat2388 MTP/lookup. Chunk2048/TG128,
C1/cache0 are retained. All complete output IDs match within each pair.
The phase boundary follows the first short EmbedKernel after all prompt
embeddings, whose row counts must sum to the physical prompt length. Using
the first graph capture would omit initial eager decode (42–125ms); that
initial analysis failure is preserved. All observed kernel time is classified.
API durations overlap GPU work and are not additive host-overhead estimates.

| Normal8K diagnostic decode | AR ms | MTP ms | Delta ms |
| --- | ---: | ---: | ---: |
| Recorded core phase | 4705.037 | 4826.788 | +121.750 |
| Kernel/copy interval union | 4246.142 | 4292.969 | +46.827 |
| Core time outside that union | 458.896 | 533.818 | +74.923 |
| Routed vector experts, kernel sum | 568.371 | 745.298 | +176.926 |
| Q8/vector family, kernel sum | 2233.926 | 1998.716 | -235.210 |

The GPU plus residual deltas close the measured core delta exactly. Family
sums are explanatory subsets, not additional terms. Normal MTP executes185
target rows for128 confirmed tokens:92 drafts with35 accepted produce57
extra target rows. Predictor rows are counted separately from their hidden
and embedding launches. The current exact2/3-row target route serializes
whole MoE calls, although dense projections already amortize some work.

Lookup reduces repetitive diagnostic decode from3754.776 to2038.034ms;
these profiled times are not throughput results. R97 remains the unprofiled
rate authority. The matched copy PP traces differ by only0.476ms; this does
not explain or discard the retained99ms R97 PP outlier.

R101 compares existing numerical leaves with fixed operands at1/2/3/4/7/8
rows, actual target dimensions, inactive/duplicate/shared experts, varied
scales and zero activations. All96 cases complete; explicit guards, finite
checks and a deliberately changed comparison self-test are retained.
Quantization Q8_1, grouped IQ2 gate/up and shared Q8 gate/up each pass24/24
bitwise comparisons. Generic Q2 down differs from the selected Rows4 down
in17/24 cases (largest absolute difference0.000244140625). Fixture and frozen
review therefore remain exit1. This is arithmetic localization, not evidence
that the complete model's historical drift has a single cause.

The r102 opt-in candidate groups only IQ2 gate/up across exact2/3 target
rows. Router/shared calculations, fixed Rows4 Q2 down and final epilogue
keep their original one-row shapes. Actual-method recording tests cover28
normal/error/exception paths under ASan/UBSan, including restored row scratch.
No new numerical kernel is added. R103 now completes the same-binary
MTP/grouped/grouped/MTP ABBA with the unchanged cold2/4/6/8K walk and warmed
literal Chat. All24 jobs(including warmups) retain complete128-ID parity;
draft/accept counts match, cache work is zero, workload/review exit0,53 hashes
verify and independent external closure passes. Only the gate grouping option
changes. Literal Chat has lookupON in both arms.

| Workload | Control PP | Grouped PP | Control TG | Grouped TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold2048 | 1586.84 | 1586.36 | 29.124 | 29.533 | +1.404% |
| Cold4096 | 1556.50 | 1555.43 | 30.085 | 30.496 | +1.369% |
| Cold6144 | 1533.70 | 1530.45 | 27.461 | 27.858 | +1.445% |
| Cold8192 | 1519.43 | 1520.71 | 27.370 | 27.756 | +1.410% |
| Chat2388, lookupON | 1483.02 | 1482.08 | 65.669 | 65.814 | +0.222% |

Rates pool equal-token phase durations; both repetitions and all slow samples
are retained. Each normal candidate TG sample exceeds both corresponding
controls. Prefill dispatch is unchanged; its observed deltas range from-0.212%
to+0.084%, without a systematic loss. The small Chat gain does not close the
large difference from the unmatched published benchmark. This is a positive
performance diagnostic, not default admission: sampled/state/restore/C2/cancel
and current device-launch qualification for this regrouping remain open. The
normal6/8K AR deficit and the full MTP performance objective remain open.

## Exact Rows4 down across target rows

R104 extends the C17 fixed-down plan from10 slots to complete multiples of10,
up to80. The kernel remains Q2DownRowsKernel<Q2_K,4>; only its flattened slot
count and z-grid change. The original10-slot geometry and all generic paths
remain unchanged. The provider wrapper uses its existing Q8_1 planes view,
C17 scratch owner and stream. The candidate queues the complete down before
the original scalar per-row epilogues, inside the grouped-gate2/3-row target
path. It is selected only by the internal exact-down experiment override.

The normal and ASan/UBSan original-dispatch CTest pass. An actual-method
recording fixture passes60 success/error/exception paths with restored row
views. R105 then passes all120 GPU comparisons at1/2/3/4/7/8 target rows,
including separate quantization-plane comparisons, complete output bits,
finite values and guards. The generic-versus-Rows4 R101 failure is retained;
R105 changes the candidate arithmetic to the existing Rows4 oracle, rather
than loosening its checker.

This regrouping does not lower the logical weight-byte budget. The target's
Q2 down reads6,451,200 logical bytes per layer/row(10 experts,2560x768,
84bytes/256 weights); R99 charges348.211ms to8,880 such launches. These are
logical read counts, not measured DRAM transfers or a cache-reuse estimate.
No large speedup or bandwidth-ceiling verdict follows. R106 now completes
its same-binary unprofiled ABBA with grouped gate/up ON in both arms. Only
the exact-down option differs. All24 jobs retain128 output IDs and unchanged
draft/accept counts; cache work is zero. Workload/review exit0,53 hashes and
independent external closure pass.

| Workload | Grouped control PP | Exact-down PP | Grouped control TG | Exact-down TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold2048 | 1582.95 | 1581.96 | 29.580 | 29.821 | +0.815% |
| Cold4096 | 1556.27 | 1555.64 | 30.523 | 30.858 | +1.098% |
| Cold6144 | 1537.71 | 1530.47 | 27.878 | 28.185 | +1.101% |
| Cold8192 | 1520.61 | 1520.74 | 27.782 | 28.079 | +1.068% |
| Chat2388, lookupON | 1464.99 | 1481.11 | 65.805 | 65.950 | +0.220% |

Both normal TG candidate samples exceed their controls. These deltas are
against the grouped-gate parent in the same binary; do not multiply them
with historical comparisons to manufacture a matched AR result. Prefill
uses the same kernels in both arms. Its6K delta is-0.471% and is retained
(controls1540.232/1535.203; candidates1526.824/1534.140). Causal attribution
is unproven. Chat control PP includes a slow1447.246 sample, versus its
1483.183 peer and1481.305/1483.719 warmups. Its apparent aggregate PP gain
is not an exact-down effect claim. Together with R97's slow candidate PP,
this keeps the timing-anomaly investigation open rather than excluding
outliers. The candidate stays opt-in pending original sampled/state/restore/
C2/cancel and current launch qualification. No default or full-goal completion
claim is made.

## Remaining measured hypotheses

The source trace shows repeated seven-row copies separated by single-token
steps. The core grants eight initial confirmed-token credits. A C17 flow
fixture confirms that a one-token seed refunds seven credits, so a subsequent
eight-token reservation can receive seven before the consumer replenishes it.
An explicit16-credit fixture grants eight. Source review confirms that the
core already allocates eight records sized for the provider burst, but grants
eight token credits independently of burst width. A separate C17 hypothesis
is a two-burst token window, with the record/memory bound unchanged and AR/
singleton fallback remaining at eight. The public initial-credit contract
must be qualified and updated before default adoption. Both flow fixtures
pass ASan/UBSan; neither is
model or performance evidence. No core credit policy has changed. A controlled
comparison must quantify any benefit and preserve bounded backpressure.

The current C17 n-gram reader also allocates request gather plans; the newer
Gufo reusable gather reservation is a separate host optimization to assess.
The visible C++ unordered-map fallback is not the selected C17 reader.
R99 now supplies the current operator attribution above. Gather reuse and
credit-window changes remain separate, unmeasured hypotheses.

R92/r94 failures, R96 captures/replay and R97 raw samples are retained under
`evidence/refactor-e09-v-mtp-corpus-20261018/`. R97 workload/review exit0,
53 hashes verify, and independent external PID/group/KFD/model checks pass.
Strong3ccdc2cb3e42022b3c2982ed5a4c5ceca547feadbc7cc1bca3c8cd8ba0d2de2b;
release6c81823076bb82b35fa320b4026aaf02e233680af5c40d71bc1b30ac158e93a4.
No job, reservation or future GPU grant remains.

## Complete kernel intake and burst-credit correctness (R110–R119)

R110/R113/R114 complete the device-source intake: thirteen dedicated/selection/
vocabulary leaves are owned and bound; fourteen shared sampler leaves are
byte-identical to the same official donor pin in the compiled provider.
R117 passes472 fixed-operand GPU cases and2,510,595 comparisons with all612
expected launches. The frozen reviewer remains exit1 for an interleaved profiler
log record. Corrected offline review of the same hash-verified raw artifacts
passes; the original failure and independent closure/release are retained.
There is no throughput claim from that synthetic trace.

R108 adds the separate compile-gated C17 credit candidate. With its internal
`LIE_CORE_MTP_CREDIT_BURSTS=2` diagnostic it grants the larger of8 and twice
the admitted completed burst. Invalid/unset values retain8. The core still has
the same eight preallocated output records and payload bytes; loans, event
acknowledgements, terminal publication and cancellation remain under the same
owner. Normal and ASan/UBSan four-test credit/lifetime suites pass. The retained
retirement test's cache-OFF/live-KV setup failure also reproduces with the credit
candidate compiled out; fixing that setup preserves all close-failure assertions.
R118 rebuilds the candidate against the complete numerical provider.

R119 compares same-binary AR/legacy-credit/window-credit on cold physical
2/4/6/8K plus literal repetitive Chat and the fixed edited Chat, chunk2048,
TG128, cacheOFF solelyRAM0. All18 jobs preserve every128 AR IDs and zero cache
work. Legacy Chat cycles stop at seven rows; the new credit window reaches
eight and exercises two eight-row chains rejected down to two kept rows.
Ordinary corpus cycles remain width2 in both MTP arms. Thus the observed credit
fragmentation is repaired for copied chains; no ordinary-corpus gain is inferred.
All58 artifact hashes, independent review and external retirement checks pass.
Strongdb5ecb40; release0764ced4. The
[greedy credit receipt](validation/refactor-e09-v-mtp-credit-greedy-2026-10-18.json)
is neither sampled-wide state acceptance nor throughput/default promotion.

R120 is the separate unprofiled symmetric AR/legacy/window/window/legacy/AR
comparison using the same rebuilt binary and physical inputs. It retains every
PP/TG sample, uses the existing cold-core corpus contract, and adds no cycle
trace or profiler. The completed result below retains every timing sample; the public default is unchanged.

## R120 matched unprofiled credit result

All six arms, independent review and73 artifact hashes pass. All36 jobs preserve
complete128-ID sequences, including Chat warmups; no cache reuse, capture or
restore occurs. The new credit window reduces observed inter-cycle single-row
frontier gaps on the R119 literal Chat from14 to0 while preserving the target
outputs. This accounts for the source/trace change; R120 separately measures
its throughput effect. The old credit core and new credit core use exactly the
same rebuilt binary and numerical paths. Credit policy has no added record or
payload allocation, and the public default remains unchanged pending state gates.

| Input | AR PP | Legacy MTP PP | Window MTP PP | AR TG | Legacy MTP TG | Window MTP TG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold 2048 | 1584.089 | 1582.614 | 1581.075 | 27.922 | 29.907 | 29.903 |
| Cold 4096 | 1545.172 | 1529.901 | 1554.037 | 27.940 | 30.875 | 30.869 |
| Cold 6144 | 1535.219 | 1528.346 | 1527.879 | 28.005 | 28.191 | 28.205 |
| Cold 8192 | 1518.748 | 1518.713 | 1515.648 | 27.945 | 28.089 | 28.088 |
| Literal Chat 2388 | 1475.041 | 1480.050 | 1481.125 | 27.980 | 66.040 | 84.272 |

Credit-window TG changes versus legacy are-0.013%,-0.019%,+0.049%,-0.003%
for the normal2/4/6/8K cells, and+27.606% for literal Chat (66.040→84.272).
The latter is+201.188% versus current AR27.980. Ordinary MTP versus AR is
+7.093%,+10.482%,+0.715%,+0.513%; the credit change itself does not explain
those pre-existing numerical-parent gains. The roughly50% normal-corpus target
and the cited donor repetitive116tok/s are not achieved by this delivery.

All negative PP changes are retained: window versus AR-0.190% at2K,-0.478%
at6K,-0.204% at8K; versus legacy-0.097%,-0.031%,-0.202% respectively.
The apparent4K+1.578% PP gain versus legacy includes one slow1509.149 legacy
sample, with its peer1551.232; window samples1553.933/1554.140. It is not a
causal prefill-kernel improvement. At6K, AR1533.225/1537.217 and window
1523.321/1532.464 are retained despite unchanged prefill dispatch; the cause is
unresolved. Two samples do not establish stability or clear the prefill guard.
The [full report and raw spreads](../../evidence/refactor-e09-v-mtp-corpus-20261018/r120-credit-performance/result-summary.md)
and JSON retain every warmup/measurement and individual phase time.

Strongf4e9bf6e; release5edd59b0 and independent external checks pass. No owned
job or future grant remains. Next within the existing E09.V item: attribute the
remaining repetitive cost on this current84tok/s product, qualify rejected-wide
sampled correction plus original restore/C2/cancel, and clear the residual
prefill guard before any default/promotion. The performance objective stays open.

## R121 attribution and HC-down8 candidate

Four current-source profile commands pass review/81 hashes. Repetitive core
decode decreases432.134ms with the credit window: GPU interval union decreases
388.168ms and outside-GPU time decreases43.966ms. Kernel family sums are
subsets, and HIP API times overlap GPU activity. No profiled rates replace R120.
Fresh6K process history differs from the third R120 cold-walk prefix; its PP
trace cannot clear that specific negative unprofiled sample.

R122 reads the complete1256-tensor GGUF directory, no weight payload or model
hash. Reached HC-down8 F16 weights are320x10240 (6,553,600bytes), F32 inputs:
1386 calls cost150.891ms, about60.2GB/s logical weight traffic. The same-run
Q8 full head reaches218.5GB/s. Reached large Q8x8 dense shapes already achieve
216–218GB/s, so matrix instructions alone are not a supported next hypothesis.

The HC-down8 candidate specializes constant32-bit addressing and aligned
uint2/float4 loads. R126 reaches the new kernel but fails6/36 bit comparisons;
no timings are run. Explicit RN accumulator ordering corrects the compiler's
contraction change: R129 passes36 cases twice with74 exact custom launches,
guards/inputs/deliberate comparator corruption checked. Unprofiled isolated
ABBA means74.180us original versus23.863us candidate; no original-model PP/TG
or sampled/state promotion is inferred. Three normal and three ASan/UBSan
C17 geometry/route tests pass. The earlier missing-target build failure is
retained and fixed by regenerating CMake. Original-model HC_DOWN8 comparison
uses a fresh provider/product and remains pending.
