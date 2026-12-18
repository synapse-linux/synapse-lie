# DGX Spark engine port

The October 13 serving integration and SP17 functional benchmark are
recorded in [Progress](PROGRESS.md). The shared C17 core binds the
CUDA executor in both server and benchmark. The owner requested an update
of the R23 reference service on `.156`. The [December 16 serving check](PROGRESS.md#december-16--spark-q2-serving-at-eight-slots)
covers original Q2 with eight active sequences at a configured 256K.
The longest request in that check had 5,560 prompt tokens.
In [later live traffic](PROGRESS.md#december-16--halo-q4-startup-and-spark-live-prefill)
one active prompt reached 243,492 computed tokens at 1,623.20 tok/s.
That observation covers executor prefill only. It cannot qualify eight
simultaneous long prompts or establish a matched 2K gain.
Development qualification uses `.158`. Expanded IQ2 remains disabled.
On the [Q2 diagnostic server](PROGRESS.md#december-18--spark-q2-staggered-http-turns)
at `8d482e0d8`, exact RAM prefix reuse works across multiple slots.
Both complete and partial hits matched the greedy C1 responses on
the staggered fixture. This covers the 16K development check only.
The [original Q4 KV8 trial](PROGRESS.md#december-18--spark-q4-serial-prefill-and-cache-reuse)
also restored full and partial prefixes across slots. It covered
greedy AR at 16K capacity. The Q4 short prefill change applies
to routed experts only. No deployed service changed in these trials.

See the [Q4 short task evidence](PROGRESS.md#december-18--spark-q4-short-task-quality)
for the separate check on corrections, arithmetic and tool arguments.

The SP01–SP18 checklist retains its original numbering and SP18 is open.
[Service and qualification status](development/ROADMAP.md#current-work--resume-here).

The `dgx-spark-cuda-release` preset enables native QSA refinement for
eligible original Antirez Q2 C1 KV8 prefill on GB10. In the matched preset
ABBA, median PP at 262,015 positions rises from 1,393.65 to 1,738.34 tok/s,
with gains of 24.74% and 24.73% in the two pairs. All six frontiers in each
walk match the archived output IDs and prefill logits. The original-model
trace verifies all five refinement kernels during prefill. The runtime
requires an aligned full 256-row tile at 131,328–262,144 positions and
selects the generic path when the refinement arena exceeds its budget.
[Matched preset measurements](PROGRESS.md#december-11--enable-deep-qsa-in-the-spark-release-preset).

The preset also restores the native full-warp scorer and register selector
for eligible original Q2 C1 KV8 prefill on GB10. The scorer covers full
aligned 256-row tiles at 32,768–131,072 positions and the selector covers
65,792–131,072. In two reversed comparisons of the 64K-to-128K append,
the combined median PP is 1,933.28 versus 1,813.72 tok/s with the generic
leaves. All 2,048 long output IDs and 16 prefill-logit hashes match the
archived reference. The separate device trace confirms both native
leaves. SP17 and SP18 stay open for their remaining quality and serving
cases.
[Matched 128K measurements](PROGRESS.md#december-11--localize-the-remaining-spark-128k-prefill-gap).

The December 11 development build `3f483474d` completes the SP18 short
cohort screen on original Q2 and Q4 through the shared core at C1/C2/C4/C8.
Each of the two samples per width uses PP2048, chunk2048, TG32 and 4,096
positions with cache disabled. All 60 output streams match the model-specific
archived AR output. At C8, aggregate output including prefill is 24.70 tok/s
on Q2 and 5.71 tok/s on Q4. The average decode batch contains 6.86 rows on
both models. This screen closes the short cohort observation. The remaining
long-context cohort and integrated acceptance gates stay open.

## Serial prefill with multiple state slots

SP14 supplies the attention implementations. SP17 and SP18 still need
device qualification for the following change. The December 16 Q2 server
allocates eight state slots. Build `162ab9784` uses that capacity to
exclude the full-warp scorer, register selector and deep refinement even
when the cold-exclusive scheduler admits one prompt at a time. Full
2,048-token calls on two long prompts slow by 10.19% and 9.76% between
the 142K–194K and 194K–228K intervals. The counters alone cannot
attribute the slowdown to a kernel.

The private build switch `LIE_SPARK_QSA_MULTISLOT_PREFILL` defaults to
OFF. With all three native QSA options enabled, ON admits original Q2
serial prefill at two through eight resident slots under the existing
GB10, KV8, depth and tile conditions. Each window owns one selected
sequence. The runtime binds generic decode descriptors for both single
and cohort decode. The workspace planner may drop refinement before
submission under memory pressure. The checkpoint identity separates
the experimental policy. Expert dispatch, precision and the release
preset stay unchanged.

On December 18 the [fixed-operand graph checks](PROGRESS.md#december-18--spark-serial-qsa-device-parity)
passed through the shared tile launcher. This tests the eight-slot
policy with one synthetic tile. It does not allocate eight model states.

[Original Q2 at eight slots](PROGRESS.md#december-18--spark-prefill-and-decode-storage)
now covers one active request and an eight-user direct cohort.
In both cases prefill runs serially per prompt. Shared GDN decode
storage is bounded by the number of slots. At chunk2048 and eight
slots the planned device arena shrinks by 5,553,630,720 bytes, with
unchanged per-state prefill capacity. The standard C8 benchmark with
automatic reserve passes 128 eight-row decode batches in each of four
walks. All arms match at both frontiers and on every selected token.
One active request and eight agree on prefill and generated IDs but
differ on the last decode hash. A [comparison on the prior build](PROGRESS.md#numerical-check-across-widths)
reproduced both hashes. The 4.0183% relative L2 difference therefore
predates the storage change. The [per-step witness](PROGRESS.md#december-18--locate-the-spark-q2-width-difference)
first sees different logits at position 2141. At that step the first
observed discrepancy is a shared-expert weight in layer 1. The first
127 numerical decode forwards use eight rows in the joined run.
The last, untimed frontier uses one row per peer.

The [shared gate correction](PROGRESS.md#december-18--spark-q2-shared-gate-order)
at `874914760` keeps the original F32 weights and singleton reduction
order. It performs the 2–8 Q2 gate reductions in parallel during
decode only. All 128 observed per-step hashes and the final vector
match the same earlier singleton on this prompt. The model check
retains eight state slots and serial prefill. Other prompts, task
quality and the shared service remain separate gates.

[Original Q2 device activity](PROGRESS.md#december-18--spark-q2-prefill-and-decode-at-the-qsa-boundary)
shows the guarded full warp and register paths ending at 131,072,
and refinement in the following 2,048-token chunk. Both arms use
ordinary scoring and tiled selection on the next decode. The
refinement arm retains about 36 MiB more workspace at that boundary.
The [unprofiled increments](PROGRESS.md#december-18--spark-q2-increments-around-128k)
favor the prefill option in both pairs at both boundaries. This
retains the candidate for qualification without changing the preset.
Keep the fixed physical PP2048/chunk2048 comparison separate from
long increments. The [long HTTP check](PROGRESS.md#december-18--spark-q2-long-prompt-with-seven-active-decoders)
now covers 149,067 prompt tokens while seven peers wait. Both builds
resumed eight-way decode after one serial prompt and matched all
693 C1 tokens. The maximum measured prefill workspace grew by 38 MiB.
The [capped workspace check](PROGRESS.md#december-18--spark-q2-prefill-under-a-workspace-cap)
also kept the same owner across eight fallback chunks and restored
refinement on the tail. This covers the planner limit. The preset
remains experimental pending broader quality and system pressure checks.
Keep Q4 and the single-slot policy separate.

## Original Antirez Q4 AR integration

The existing Q2 and Q4 catalogue validators admit the same 48-layer trunk
geometry with a different routed triplet. The headless benchmark and shared
CUDA executor select the catalogue from the GGUF gate encoding. The C17 model
admission keeps the common Q8 dense, PLE, state and graph owners. For Q4 it
resolves direct routes with raw expert residency, up to 2,048 prefill rows.

The DS4-derived four-warp expert code from LIE commit `357de908d` is now
called by `src/cuda_qwen4exp_moe.c` for Q4_K gate/up and unpadded MXFP4 down.
Each lane processes four adjacent weights and retains the XOR reduction. The
Q4 leaf shares the router, BF16 activation, Q8 shared expert and hyper-connection
writeback with the rest of the C17 runtime. The exact source pin and wire
codec are recorded in [DS4 provenance](../third_party/ds4-spark-top5/README.md).

The host contracts and original-Q4 C1 AR device checks pass. The repeated
fixed-2K comparisons below establish numerical and timing evidence for the
reached AR path. Broader numerical acceptance, embedded MTP and vision still
require qualification. The SP01–SP18 checklist retains its existing scope.

The December 11 combined Q8 candidate retains the Q4-specific raw
Q4_K/MXFP4 route. The admission policy disables Q2 expert packing and
grouping for this layout. Both the joined shared gate/up and the packed
shared down are also outside its selected path. Four existing host tests
on the working branch pass three runs each in normal and sanitizer modes.
The archived November 9 native benchmark supports the original Q2 trunk.
On the development Spark, both `dd0a76796` builds complete one run on the
same original Q4, with fixed physical PP2048, chunk2048 and TG32. All 32
output IDs match. Both report 48 direct routed prefill enqueues and zero
packed expert bytes and FP8 stages. Control PP/TG are 141.40/23.15 tok/s
and candidate PP/TG are 142.35/25.57 tok/s. The single measurements
establish working dispatch and expose the slow ungrouped prefill path.
They have no matched historical Q4 baseline. A separate original-Q4 CUDA
trace attributes 95.27% of the kernel time to routed Q4_K gate/up and
MXFP4 down. The shared Q8 projections use 78.93 ms of the 14,292.64 ms
kernel budget. Prioritize a grouped gate/up prefill over the original
weight layout. [Device trace and limits](PROGRESS.md#december-11--qualify-initial-spark-q4-original-weight-admission).
See `evidence/g01-spark-original-q4-guard-host-20261211-r1/` and
`evidence/g01-spark-original-q4-guard-model2k-20261211-r1/`.

The grouped gate/up and down comparison matches 72,547,200 synthetic
BF16 words on GB10 and suppresses writes after invalid routes and upstream
faults. The Spark release preset selects both grouped kernels at 2,048
prefill rows. The direct override and the 2,047-row control use the
ordinary direct route. At physical
PP2048/chunk2048/TG32, same-binary ABBA on original Q4 reaches
316.82/26.230 PP/TG tok/s from 141.77/25.867. Both arms match the retained
logit hashes and generated IDs with equal resident weight bytes. This
diagnostic runs original Q4 independently of the Q2 SP assessment.
[Matched original-weight comparison](PROGRESS.md#december-11--measure-the-grouped-original-q4-route-through-the-core).
The paired device traces confirm both selected CUDA kernels and identify
MXFP4 down as 47.20% of remaining device prefill kernel time.
[Default dispatch](PROGRESS.md#december-11--qualify-automatic-grouped-original-q4-prefill-on-spark).

The later matched original Q4 C1 AR comparison at PP2048/chunk2048/TG32
reuses the BF16 activation within grouped Q4_K gate/up. It measures
403.87 → 460.02 PP and 26.026 → 26.027 TG with exact IDs and logit hashes.
The same build passes three server quality cases. `af8ce890a` selects
the qualified kernel in the normal grouped 2,048-row BF16 path. The rebuilt
client confirms selection and four exclusion controls on GB10.
[Timing, quality and normal dispatch](PROGRESS.md#december-11--reuse-activations-in-original-q4-grouped-gateup).

The rebuilt aligned Q4_K gate/up default, `b0e99e683`, reaches 493.25 PP
and 25.650 TG at physical PP2048, chunk2048 and TG32 in C1 AR. The same
binary with the aligned loads disabled reaches 444.39 PP and 25.627 TG.
All logits and generated IDs match. The paired traces verify 48 aligned
prefill launches and unchanged direct decode dispatch. A separate exact
MXFP4 down transport experiment reduced prefill to 485.59 PP against its
491.78 PP control. The experiment was reverted after both pairs lost speed.
These are original-Q4 fixed-2K results from the development Spark.
[Default qualification](PROGRESS.md#december-11--spark-original-q4-aligned-gateup-default-verified)
and [down transport screen](PROGRESS.md#december-11--exact-q4-down-transport-screen-fails-the-speed-guard).

## Performance gap analysis and roadmap — 2026-10-12

This is the October 12 performance work plan for `feature/qwen38-antirez-dgxspark`.
It uses `feature/dgx-spark@89eb38d9` as the implementation reference and the
candidate at `5a5066b7` plus its current working-tree changes. It does not
renumber or reopen the previous Python-to-C conversion checklist. The older
sections below retain their historical implementation and qualification scope.
Source presence, execution selection, numerical acceptance and performance
acceptance are separate throughout this plan.

### What the measured gap actually is

The retained Spark r7 result was built from `328d2fe3`, included in reference
checkpoint `89eb38d9`. It runs the patched TensorFold **MLX affine4/group32**
checkpoint through C/CUDA, collective flow, SSD PLE, KV8 and no MTP. The current
Antirez model uses IQ2_XXS gate/up, Q2_K down, Q8 dense/shared weights, native
F16/F32 auxiliaries and BF16 SSD PLE; the latest r3 test used BF16 KV. These are
different weight encodings and different test inputs. The following comparison
establishes the scale of the gap, not a controlled causal ratio between engines.

| Physical prompt | Spark native r7 PP / TG, tok/s | Q2 native-Q8 r3 PP / TG | Q2 FP8-prefill r3 PP / TG |
| --- | --- | --- | --- |
| 8,192 | 2,597.14 / 32.22 | 653.51 / 7.773 | 688.62 / 7.687 |
| 65,536 | 2,384.32 / 30.65 | 694.83 / 7.728 | 732.96 / 7.679 |
| 131,072 | 2,159.28 / 30.38 | Not measured in r3 | Not measured in r3 |

Both campaigns use chunk2048, capacity262144, C1, 256 outputs, one warmup and
three measured trials. Spark PP includes first sampling; Q2 `prefill_s`
excludes the final sample and separately records TTFT. SP01 normalizes reporting.
The owner's goal remains approximately **2,600 PP / 53 TG tok/s**; 53 TG is not
the measured AR rate of this retained reference run. At 8K, the current FP8
prefill needs about 11.90s versus 3.15s for the 2,600 target; decode takes about
130ms/token versus 18.9ms/token for the 53 target. Several 5% improvements
cannot, on their own, close that gap. Identical algorithms with different
weight traffic also do not guarantee identical rates.

Evidence: [Spark r7](../evidence/mlx-current-performance-summary-r7/summary.md),
[Q2 r3](../evidence/q2-q8-fp8-prefill-perf-20261012-r3/analysis.json).

### December G01 evidence intake

The original Antirez Q2 reference at `7382bac21` reached 2492.09 PP /
28.95 TG with fixed PP2048, chunk2048, KV8, C1 and TG32. A retained December
rerun and direct CUDA candidate at `8a64f5f38` used the same physical IDs,
allocation 4096, output length and KV precision. They reported 2438.21 /
26.69 in the reference shared core and 1119.87 / 22.23 in the direct
diagnostic. The change of client/timer contract and selected implementation
prevents attribution to one branch change. The original Q4 direct path with
per-token expert dispatch is a separate porting gap.

A same-client C1 ABBA now confirms the Q2 gap under the identical fixed2048
physical prompt, chunk2048, capacity4096, TG32 and KV8. Median PP/TG are
2400.42/28.241 on `7382bac21` and 1121.46/26.635 on `8a64f5f38`.
Both orders lose about 53% PP and match only 10 of 32 output IDs. The
candidate's public core binding lacks a CUDA host-dispatch snapshot, so the
first review failed the attribution gate. The four model runs, offline
timing and ID review, artifact checks and original-lock release passed.

The paired TG1 CUDA trace now resolves the first SP09/SP17 attribution.
Routed IQ2 gate/up consumes 919.045 ms in the candidate and 157.955 ms
across the reference's K128 warp-input and K32 scale-cache leaves. This
accounts for about 78% of the profiled PP call gap. Routed Q2 down adds a
separate ~77.5 ms difference. Use the unprofiled ABBA for the throughput
comparison. Intake the two measured IQ2 leaves first, keep the current
shared-core code as control and require fixed-route numerical evidence.
Retain the numerical gate for FP8 in SP12 and keep SP16–SP18 qualification
open. The reference service on `.156` was frozen during those comparisons.

The default-off `68a47c4b3` intake passes the fixed2048 synthetic oracle
and both original-weight ABBA pairs. Runner protocol preserves input IDs,
config and timer. PP rises 1118.44 → 1916.44 and all 32 IDs match the
shared-core control. TG remains within the prefixed guard (29.205 →
29.177). The historical native reference still measures 2400.42 PP and
matches only 10 of 32 IDs with either shared-core arm. Keep broad
recovery and numerical qualification open.

A separate device trace confirms the intake executes both K128/K32 leaves
in 158.303 ms against 918.685 ms in the grouped control. The original
weight audit also finds that the composed control enables the lossy FP8
staging forbidden by `5c58c51bd`. `b4e6d6e84` restores policy. With the
same IQ2 leaf in both arms, PP is 1917.22 with FP8 staging and 1794.73
with original weights. TG is 28.998 and 28.876. The 32 output IDs match
between these arms for this prompt. Only 10 of 32 match the earlier native
reference, so SP12 and overall SP16–SP18 remain open. Routed Q2 down is the
next measured cost center at 170.42 ms versus 95.03 ms in the native trace.
The original Q2_K down intake `8d0cc364c` moves matched original-weight
PP from 1798.45 to 1923.87 with exact outputs against its immediate
control. A separate trace confirms 168.299 → 94.909 ms for routed down.
The broader original-format cuBLAS trial reduces throughput and changes
output on this prompt. Keep it off. The fixed2048 GDN-only route with
capture-only startup preparation increases paired original-Q2 PP from
1951.54 to 2056.09 and preserves 32/32 IDs per pair. Its device trace verifies
actual Q8 route selection and the moved library initialization. It remains
opt-in with a 3.05 GB resident operand/workspace cost. An independent AR
probe localizes the first native/shared residual difference to the layer-1
PLE input. `76d831b0a` corrects the order of historical tokens passed to the
PLE hash. An original-Q2 ABBA restores all 32 native IDs in both corrected
arms. With prepared GDN Q8 in both builds, PP is 2073.99 → 2054.66 and TG is
28.765 → 28.883. Wider numerical qualification and the remaining native
PP gap stay open.
`16a46f79f` restores the complete-tile original F16 HC leaf. A
matched PP2048 ABBA measures 2066.74 → 2167.46 PP with exact native IDs.
A separate trace confirms 96 selected calls and 101.501 → 50.678 ms.
This option remains scoped to qualification builds.
`1c971bb32` extends the prepared original Q8 GDN path to the exact
M2048/N2560/K6144 output projection. Fixed2048 PP is 2164.78 → 2206.90
with all 32 native IDs in each arm. The separate trace verifies 36
replaced raw calls. The original F16 HC-down exact-subset candidate
`c29c9b52c` preserves weights and all 32 native IDs in the matched
fixed2048 ABBA, improving 2210.55 → 2243.43 PP. The direct typed GDN
candidate at `6422f3ec0` removes the 36 recurrent projection packs in
a separate trace. Unprofiled original-Q2 PP rises 2259.70 → 2291.20
with all 32 native IDs and stable TG. This remains an opt-in fixed2048
configuration. The native PP reference of 2400.42 and remaining Spark gates
stay open. A separate guarded QSA output candidate lowers the cost
of the 12 selected projections by about 5.3 ms. It keeps all native
IDs and exact BF16 fixture behavior. The four original-model timing
pairs have mixed PP changes, so QSA output remains opt-in.
[Matched-protocol receipts and interpretation](development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-and-point)
· reference receipt at `42f4cc305` under
`docs/development/validation/spark-q8-shared-pair-model2k-native-2026-11-09-r1.md`.

### Main source differences

An offline hash comparison finds **110 of 110 shared CUDA files identical**
between the two worktrees and 24 additional CUDA files in the Q2 worktree.
This confirms that the original numerical source is retained; it does not
mean the Q2 execution path calls that source. The important divergence is the
new original-GGUF weight/dispatch path.

In the fast reference, `cuda_qwen_weights.c::pack_upload/moe` uses
`affine4.c` and `expert4.c::lie_expert4_pack` to arrange codes, scales and
biases for contiguous vector loads and register fragments. Gate/up are packed
together. `experts.cu` loads `uint4` fragments and processes groups; its prefill
counterpart uses packed operands, BF16 pair operations and a size-selected
two-to-four-stage pipeline. These are part of the fast algorithm, not incidental
file-format details.

In the Q2 path, `cuda_qwen4exp_weights.c` mostly uploads the original row-major
GGUF bytes. `qwen4exp_q2_experts.cu` stages the raw 66/84-byte expert blocks;
its prefill loader expands individual coefficients through
`iq2_xxs_quant_parts/q2_k_quant` and `spark_decode_tile.cuh::decode_source`.
The decode adapter has register staging, but still gathers per-row source
blocks and performs IQ2 codebook/sign/scale decoding. Q8 has analogous
34-byte source-block alignment work. MMA is present, yet the operand feeding,
layout and instruction cost differ substantially from the reference.
These are concrete optimization targets; the exact share due to transactions,
instruction stalls or occupancy requires a current focused profile.

**SP02 supplies lossless internal expert packing.** It reorders original
IQ2/Q2 codes and scales into source-derived lane/block organization while
preserving all sign and minimum terms. SP03 consumes the IQ2 gate/up pair and
SP04 consumes Q2 down for admitted prefill; SP06 now consumes both packed
decode operands when selected.
The checkpoint remains in its original encoding; only the
separate FP8 candidate adds a lossy derived representation and needs its own
numerical/quality check. Q8 dense packing remains SP07.

| Section | Already present or exercised | Gap in the selected Q2 path |
| --- | --- | --- |
| Routed experts | Grouped prefill, fused IQ2 gate/up, Q2 down, MMA, async staging, register decode and route planner; SP02 supplies lossless packed sidecars, SP03/04 consume them in admitted prefill and SP06 consumes them in selected decode | SP01–SP06 all-feature 8K/C1 correctness and speed pass, but 64K/128K and broad automatic sidecar policy remain SP16/17. Mixed-phase sidecars require admission; the correction removes duplicate raw residency when both phases consume packed tiles. |
| Dense Q8 | BF16 MMA, native scales, K32 pipeline, split-K/clusters; K64 candidate built and operator-checked | Raw block layout remains; K64 is OFF in the r3 build. The qualified MLX reference itself uses group32, so merely choosing K64 is not proof of parity or speed. |
| Dense FP8 prefill | Imported E4M3 MMA body plus Q8 staging; measured PP gain at 8K/64K | Only eligible unguarded Q8 calls with sufficient scratch/budget select it; actual coverage/fallback counts are absent from r3. First-output divergence has not been numerically localized. |
| GDN projections | Mixed Q8 qkv/z plus F32 beta/alpha bundle, phase selectors and functional execution | r3 selects separate projections. The source uses one packed projection; native type differences require a Q8 pair plus F32 rates, not forced all-Q8 casting. |
| QSA projections | Five-Q8 joint projection and runtime selector | r3 selects separate; combined GPU/quality/performance acceptance is still open. |
| Shared expert | Heterogeneous Q8 fusion selectable independently per phase | r3 selects separate. Prior decode-only fusion measured about +4.5% TG with changed generation; prefill fusion measured −0.36%. Reassess decode on fixed routes and keep PP separate. |
| Native HC/F16/F32 | F16 up/mix and write/norm fusions; native Tensor Core paths | Narrow projections fall back to `scalar_mm`; native multi-plane operand construction and HC layout still differ from packed Spark. |
| GDN recurrence / QSA core | Shared Spark numerical kernels, 36 GDN / 12 attention layers | Not missing wholesale; prioritize projection/layout costs, then remaining attention/KV differences. |
| Graphs / SSD PLE | C1 prefix/suffix graphs, bounded I/O, read-ahead, nonblocking completion | New rotating PLE host loans invalidate a cached suffix when its pointer changes; frequency and cost are not measured for r3. Shared graph reuse needs stable captured addresses or a bounded slot-aware update. |
| KV / batching | BF16/I8/U4 state and native cohort source are present | r3 used BF16 versus Spark KV8 and C1 versus the source's collective controller. Cohort source presence is not measured batch speed. |

The claim that these kernels run on the CPU is incorrect: `scalar_mm` is a
CUDA kernel too, and the current Q8/expert paths already contain MMA. The
problem is efficient GPU execution and selection. Similarly, the reference
NVFP4 variants are available algorithm donors, but they are not the path that
produced the retained affine4/group32 result.

### Where the retained traces spend time

No new GPU run was made for this analysis. The most recent retained 8K Q2
Nsight trace here is `qwen38-iq2-readonly-model8k-20261012-r1`, preceding the
latest phase/FP8 changes. Boundaries below use the **model `lookup` kernel**,
not the later PLE `embed_bf16` kernel. Four prefill windows and 14 complete
decode intervals were extracted. They diagnose priorities, not current-r3
per-kernel latency or a controlled comparison with the older Spark trace.

| Q2 historical prefill section | GPU seconds over 8K | Share of summed GPU kernel time |
| --- | ---: | ---: |
| IQ2 gate/up | 7.153 | 47.76% |
| Q2 down | 2.292 | 15.30% |
| Dense register prefill | 2.487 | 16.60% |
| HC up/mix | 1.225 | 8.18% |
| Attention chunks | 0.633 | 4.22% |
| Remaining kernels | 1.189 | 7.94% |

The two expert kernels account for **63.06%**. Even removing all dense-prefill
time from that historical trace would cap the speedup at roughly 1.20x.
This explains why the measured dense-only FP8 increment cannot close a roughly
3–4x PP gap by itself. It is a useful independent improvement, not the main
remaining work.

| Historical decode section | Q2 GPU ms/token | Spark native GPU ms/token |
| --- | ---: | ---: |
| Routed expert kernels | 40.65 | 8.26, source includes shared expert |
| Q8 dense / source QMM | 28.49, 327 calls | 9.47, 99 calls |
| Q2 native scalar projections | 11.40, 216 calls | No identical group; source HC down is 2.12 |
| HC up/mix | 6.05 | 2.89 |
| Attention chunks | 1.95 | 1.23 |
| GDN chain | 1.25 | 1.18 |

The group scopes and checkpoints differ; do not sum cross-column differences
as attributable savings. Q2's complete interval is 107.89ms, with 99.87ms of
kernel coverage and 8.01ms uncovered by kernels (copies, CPU/I/O waits and
launch gaps are not separated by that number). Spark's retained interval is
32.62ms, with 27.99ms summed kernels. Thread-count changes cannot remove the
dominant Q2 arithmetic/operand cost. Reference profile:
[`native-original-8k/decode-profile.json`](benchmarks/2026-10-08/native-original-8k/decode-profile.json).
Offline extraction and source inventory:
[`spark-gap-analysis`](../evidence/spark-gap-analysis-20261012-r1/analysis.json).

FP8 is already gated on `mode == LIE_CUDA_QMM_PREFILL` in
`cuda_qwen4exp_linear.c`; decode and guarded calls retain Q8. Its r3 TG change
of −0.6% to −1.1% is an end-to-end observation with different output IDs and
potentially different expert routes. It does **not** establish a slower decode
kernel and is not a reason to discard a useful PP-only path. Isolate kernel
timing on fixed operands/routes; evaluate generated-output quality separately.

### SP01 completed — resolved execution profile, 2026-10-13

SP01 is closed by the shared C17 dispatch/graph diagnostics and one current
binary CUDA trace on the dedicated `.158`: original Q2 GGUF, 8,192 physical
prompt IDs, four 2,048-token chunks, 32 output tokens, C1, BF16 KV, MTP off,
4 PLE workers plus its coordinator, FP8 prefill budget 4 GiB. No numerical
kernel or default dispatch policy changes in this step. Build source manifest
`62789670ccacb7f92c07769e2550bc44fa31cbf9667505eb90c5a624bb38c3f6`;
exact executable SHA256
`bb1c5a300738cbfa7572ad4f2415ac1f36ba2673c792d7d8db37578c9eb81e2e`.

The trial JSON now reports PP-only and PP-through-first-sample rates separately,
plus 33 observed dense shape/phase bins, FP8 decisions and cache accounting,
MoE grouping/fusion, and graph counters. Host direct enqueues, capture-time
construction and device replays are separate quantities. Configuration and
JSON serialization occur outside the timed forward; fixed bounded counters
add no diagnostic GPU synchronization. See the
[ABI/metrics contract](reference/ABI.md#qwen4exp-resolved-execution-diagnostics-sp01).

The 62,396-event CUDA trace reconciles with the reported selections:

- **Dense decode:** compiled K32 and actual K32 row tile16; 10,137 original-Q8
  kernel launches over 31 decode calls. K64 is not selected in this binary.
  F16/F32 dense kernel counts also reconcile with direct calls and replays.
- **FP8 prefill:** 1,248 W8A8 launches with row tile128 and matching activation
  quantization calls; 312 weight stages and 936 cache hits. Sidecars occupy
  2,826,362,880 bytes of the 4 GiB budget, without budget denials or failures.
  No FP8 stage, activation or GEMM occurs in decode. Native-Q8 prefill fallback
  is explicit: 56 guarded calls and one scratch-ineligible head call.
- **Experts:** grouped prefill, direct decode, separate shared expert. Each
  routed projection runs 192 times in PP and 1,488 times in 31 decode steps.
  GDN/QSA projection policies remain separate.
- **Graphs:** prefix and suffix each capture twice and replay 29 times. CUDA
  records 4 captures and 58 launches; there are no disable events, PLE-pointer
  invalidations or window invalidations. The suspected PLE recapture cost is
  **not reproduced** by this C1 window; do not attribute its TG gap to it.

| Section | Whole 8K prefill GPU ms | Decode GPU ms / complete step |
| --- | ---: | ---: |
| IQ2 routed gate/up | 6,365.942 | 33.916 |
| Q2 routed down | 1,792.128 | 10.759 |
| Q8 dense K32 decode | — | 44.045 |
| HC upmix | 1,157.018 | 5.956 |
| F16/F32 scalar kernels | 196.204 | 11.382 |
| Native F16/F32 Tensor Core decode | — | 5.314 |
| FP8 dense GEMM | 319.133 | 0 |
| FP8 activation quantization / weight staging | 69.587 /70.939 | 0 |
| Attention chunks | 628.752 | 1.939 |
| All kernel time, union | 11,855.988 | 118.753 |
| Lookup-to-lookup elapsed | 11,960.369 | 128.300 |
| Elapsed time outside kernel intervals | 104.381 | 9.547 |

Kernel names are qualified by namespace: Q8 dense and routed expert decode
both have a leaf named `kernel`, so merging short names hides the bottlenecks.
PP covers the four embedding-lookup intervals up to the first decode lookup,
including first sampling. TG averages 30 complete lookup-to-lookup intervals;
all 31 decode calls are included in dispatch-count checks. The last interval
has no following lookup and is excluded from the wall-time average. Elapsed
time outside kernels includes copies, submission, waits and profiler overhead;
it is not a measured CPU-only cost. These **profiled timings are not a new
throughput comparison**. The r3 unprofiled 8K/64K campaign above remains the
performance baseline.

The dominant PP cost is routed gate/up plus down: 68.81% of kernel time. In
TG they cost 44.68 ms/step (37.62%), alongside Q8 dense 44.05 ms (37.09%). This
supports the existing SP02–SP06 packing/expert sequence and then SP07 dense
selection; no additional full-model benchmark is needed before those changes.

Validation: 4 focused CPU CTests pass under ASan/UBSan; LeakSanitizer cannot run
under this sandbox's ptrace and its initial exit 8 is retained separately.
The CUDA build exits 0. Nsight 2026.3 hardware tracing in R1 returned no kernel
events despite model exit 0; R2 reuses the identical executable with documented
`--trace=cuda-sw --cuda-graph-trace=node:host-only`, exits 0, and passes 14
trace/counter checks. Generated IDs match between attempts. R1/R2 collections
verify 17/13 files; two final scans verify 344 owned process identities retired,
no owned groups/containers/compute clients, model metadata unchanged and the
original lease free. No reference service was started. Raw outputs, shapes,
full signatures, timing breakdown, failed first trace and hashes are retained
in [R1](../evidence/qwen38-sp01-profile-20261013-r1/) and
[R2 analysis](../evidence/qwen38-sp01-profile-20261013-r2/analysis.json).

### SP02 completed — lossless packed expert operands (October 13, 2026)

`src/qwen4exp_expert_pack.c` adapts the 32-row fragment order of
`feature/dgx-spark@89eb38d9:src/expert4.c::lie_expert4_pack` and
`kernels/cuda/experts.cuh::Geo` to the actual Antirez GGUF encodings. Each
IQ2_XXS gate/up pair stores original F16 block scales and contiguous
group32 code/aux fragments; each Q2_K down tile stores original F16 `d/dmin`,
group16 scale/minimum nibbles and repacked 2-bit codes. The adapter rearranges
bits only: there is no requantization or expanded BF16 weight copy. The
physical down K=768, including its final 128 padding positions, remains
separate from the logical K=640 contract.

`cuda_qwen4exp_weights.c::lie_cuda_qwen4exp_weights_packed_experts_view` is
the explicit owner entry point. It stages an expert at a time from the pinned
GGUF into a device sidecar while retaining every original resident span. For
the validated 512-expert layer the sidecar is 762,839,040 bytes (gate/up
432,537,600; down 330,301,440); maximum host staging is 1,689,600 bytes.
The owner checks remaining resident budget after reserving the full FP8
ceiling before any payload read or device allocation. Each layer can be
retained or released independently; failed retirement leaves an exact retryable
handle. A full 48-layer duplicate would require 36,616,273,920 additional
bytes and is not preloaded. Unsupported or unadmitted layers continue to use
the original views.

ASan/UBSan CPU fixtures pass exhaustive 0–255 code/scale byte patterns across
two N tiles and all three physical Q2 K blocks, exact pack/unpack byte identity,
budget-before-read, cache reuse and failed-release retry. A separate read-only
collector took 50,304 payload bytes from the original model on `.158` and
verified gate/up/down slices with the same test. The original inode/size/mtime
remained 34742053 / 147,207,127,040 / 1789830972390000000; hashes and offsets
are in [SP02 evidence](../evidence/qwen38-sp02-packed-experts-20261013/).
Exact source-block byte recovery implies identical decoded coefficient values
for the existing decoder, including Q2 minimum subtraction and padding. This
is a data-layout qualification, not a new GPU kernel, dispatch selection or
speedup at the time of SP02. SP03 now consumes the IQ2 pair and SP04 consumes
Q2 down for prefill; SP06 still needs the decode consumer.

### SP03 completed: packed IQ2 gate/up prefill — October 13, 2026

`qwen4exp_q2_experts.cu` now stages the SP02 32-row gate/up pair in aligned
16-byte copies. Its register decoder reads group32 codes, signs and F16 scale
once per MMA fragment, then reuses both BF16 gate/up fragments across the M
tiles. The fused SwiGLU/scatter epilogue and original-weight decode path stay
separate. The C17 weight owner can stage only the IQ2 pair, retain it across
trials, account for it before CUDA allocation and retry failed retirement.
The runtime binds all 48 admitted layer views to prefill only; the MoE and
gate/up contracts reject a packed loan in decode. `synapse-lie-bench` records
the admitted bytes and actual packed prefill enqueue count.

The `.158` original-IQ2 GPU fixture compares every BF16 output bit on its
fixed route against the raw grouped path. The timed 65-row/64-route-tile case
falls from **1.684 to 0.973 ms** per gate/up call (16 calls each). An actual
8K/C1/chunk2048/BF16-KV model run selects the packed path **192 times** and
produces the same eight tokens as the identical-binary raw control. Matched
8K/one-output CUDA traces find **6,375.82 → 3,532.10 GPU ms** across those
192 gate/up calls (−44.6%); the other dominant kernels remain within roughly
1% of their raw times. In that profiled pair total PP is **652.17 → 838.93
tok/s**. One earlier unprofiled packed run measured **426.55 tok/s** versus
the identical-binary raw **654.45 tok/s** despite matching output tokens;
the cause is not established by these receipts. The packed sidecar adds
**20,761,804,800 device bytes** for 48 layers. Consequently the candidate
remains an explicit benchmark/runtime admission pending cold-run, full-output
quality and default-policy acceptance in SP16/17. This closes SP03's stated
operator, kernel-millisecond and actual-dispatch gates; it does not claim a
stable unprofiled end-to-end gain.

The initial BUILD_TESTING=ON container failed at CMake because the Spark image
lacks OpenSSL headers; R2 used the existing targeted CUDA-test mode and
compiled successfully. The three focused ASan/UBSan CPU contracts, the CUDA
numerical fixture, model trials and matched traces pass. All seven owned
containers are removed, their PID/start identities absent in two independent
scans, the model stat is unchanged, and the original lease is free. Raw data,
exit codes, hashes and review are in [SP03 analysis](../evidence/qwen38-sp03-packed-iq2-20261013-r4/analysis.json),
with the [failed build](../evidence/qwen38-sp03-packed-iq2-20261013-r1/remote/build-window/command.log)
preserved.

### SP04 completed: packed Q2_K down prefill — October 13, 2026

The SP02 down tile is now consumed by the same grouped prefill MMA body that
handled raw Q2_K. Aligned 16-byte copies stage 32-row code/scale/minimum
planes; register decode reconstructs each group16 value with the original
F16 scale/minimum arithmetic and BF16 weight boundary. The packed path
performs ten K64 tiles for logical K640, while the source buffer retains
physical K768 and all its padding. Decode still reads original Q2_K.
The C17 owner stages a down-only sidecar without duplicating SP03 gate/up
tiles, charges 15,854,469,120 extra device bytes across 48 layers and
binds the span to prefill only. The benchmark records planned/resident bytes
and actual packed down dispatches.

On the dedicated `.158`, synthetic scale/minimum fixtures and the first 32
down rows of the original layer-0/expert-0 GGUF agree bit-for-bit with raw
grouped prefill and the independent BF16 oracle. The fixed original-model
8K/C1/BF16-KV run selects packed down 192 times, emits the same eight
tokens and measures **654.49 → 671.76 prefill tok/s** (+2.64%) in one
unprofiled trial per arm. Matched one-output CUDA traces show **1,792.80 →
1,309.17 GPU ms** for the 192 down launches (−26.98%); gate/up stays
6,363.45 versus 6,375.24 ms. Profiled total prefill is **653.14 → 680.55
tok/s**. These trials establish a down-kernel gain, not a stable default
policy or a long-context result. The 15.85 GB sidecar and single unprofiled
trial keep automatic-default acceptance with SP16/17; the explicit
`--packed-down-prefill on` selector applies only to prefill.

The first fixture run crashed because its four-phase host oracle retained a
three-element temporary array. A later real-slice attempt read the 256-byte
GGUF header as weights and failed in the raw oracle. Both failures and actual
exit codes remain in the evidence. The corrected final CUDA build and all
three fixtures pass. [SP04 analysis](../evidence/qwen38-sp04-packed-down-20261013-r5/analysis.json)
verifies 13 collected hashes across the five bounded windows; the
[independent final audit](../evidence/qwen38-sp04-packed-down-20261013-r5/postflight.json)
finds all four final-window containers and owned PID/start groups absent,
compute apps empty, original model metadata unchanged and original lease
free. No future GPU grant remains.

### SP05 completed: source expert launch policy — October 13, 2026

The source `experts.cu::plan_kernel/plan_offsets` is already byte-identical in
the Spark branch; its expert-order items and members remain the route owner.
`experts_prefill.cu::Pre` now informs the Q2 grouped launch policy and the
separate activation/weight async rings in `qwen4exp_q2_experts.cu`. A packed
GGUF K256 block is reused by four K64 MMA steps, so each ring is sized from
the real IQ2 pair (4,224 bytes per 32 output rows) or Q2 down (2,688 bytes)
instead of treating the weights as TensorFold affine4. The launch also
reserves the larger of the routed packed and fused shared-Q8 requirements.
Previously, packed Q2 down with shared fusion reserved 46,080 bytes while
the Q8 branch needed 47,104; the all-feature SP04 baseline hit an illegal
CUDA access. That failure (r2 model child exit 4, window exit 125) and the
earlier oversized host-budget rejection (r1 model child exit 2, window exit
125) are retained with independent closure receipts.

The bounded wide-shape comparison rejected deeper staging for the actual
BM64/BN128 model shape: the 4-activation/3-weight candidate measured 876.45
versus 886.87 prefill tok/s for 3/2 (−1.18%) with the same 32 output IDs.
The final policy therefore keeps 3/2 for this shape and uses 4/3 only with
the explicit 16-route packed tile. The final CUDA fixture checks packed
IQ2/Q2 numerical parity on both 16- and 64-route tiles, including short
members; its raw cases retain output-tail coverage. The route16 IQ2 packed
operator takes 1.130 ms
versus 1.348 ms raw. That comparison is packed versus raw, not an isolated
3/2-versus-4/3 claim for the short tile.

The final matched `.158` benchmark enabled every compatible exposed
optimization together: packed gate/up and down prefill, grouped decode,
shared-expert fusion and GDN/QSA projection fusion in both phases, FP8
prefill with a 4,096 MiB budget, KV8, PLE read-ahead and 64 I/O workers.
Both arms used the same 8,192 physical IDs, C1, capacity 262,144, chunk
2,048, 32 output tokens, one warmup and three resident trials. The SP04
control was rebuilt from its frozen source with **only** the common Q8
shared-buffer fix. Median prefill is **887.49 → 886.69 tok/s** (−0.09%);
median decode is **8.055 → 8.045 tok/s** (−0.12%). All 32 output IDs agree.
Each trial actually enqueued packed gate/up and down 192 times each, selected
FP8 dense prefill, and recorded fused grouped MoE in both phases. The 36.62
GB of packed expert sidecars remains an opt-in memory cost pending SP16/17.
The final policy preserves baseline throughput; SP05 does not close the
remaining gap to the approximately 2,600/53 tok/s objective.

`cuobjdump` on the selected SM121 packed kernels reports 128/62 registers
per thread for wide gate/up/down and 64/40 for short gate/up/down, with
`LOCAL:0` and `STACK:0` for all four. The wide launch requests 69,632 bytes
for fused gate/up and 47,104 for fused down; this is allocation evidence,
not a measured achieved-occupancy percentage. The 8K prompt is not a 256K
context test, and FP8 quality and explicit short-stage incremental speed
remain unqualified. [Analysis and hashes](../evidence/qwen38-sp05-expert-launch-20261013-r5/analysis.json)
and the [independent final closure](../evidence/qwen38-sp05-expert-launch-20261013-r5/postflight.json)
retain the five windows' exits and verify no owned work or original lease
remains on `.158`.

### SP06 completed: packed IQ2/Q2 expert decode — October 13, 2026

`qwen4exp_expert_decode.cuh` retains the source `experts.cu` N32/four-warp,
two-register-stage `load_stage/compute_stage` schedule and direct/grouped
epilogues. Its SP06 loader reads the SP02 lossless IQ2 pair or Q2 down tiles:
IQ2 keeps codebook lookup, signs and F16 group scale; Q2 keeps group16 codes,
scale and minimum. The C17 owner binds each sidecar independently for prefill
and decode, and the diagnostic `--packed-expert-decode` selector accepts
`off|gate-up|down|both`. Original GGUF spans and Q8 shared-expert fusion remain
available. The complete CUDA fixture passes direct/grouped packed-vs-original
numerical checks, including the original Q2 down slice. The fixed-route
Nsight trace of that same binary pairs identical launches: grouped Q2 down
median **1.348 → 0.616 ms** (four pairs), grouped IQ2 gate/up
**51.125 → 47.040 ms** (two pairs). These are instrumented synthetic-operator
times, not unprofiled model throughput.

The requested **SP01–SP06 combined** test uses one binary and every compatible
feature: packed gate/up and down prefill, grouped decode, shared/GDN/QSA
fusion in both phases, FP8 prefill budget 4,096 MiB, KV8, PLE read-ahead and
64 I/O workers. The only arm difference is packed decode `off` versus `both`.
On `.158`, C1/8,192 physical IDs, capacity 262,144, chunk 2,048 and 256
output tokens, one warmup and three resident trials give median prefill
**887.701 → 888.194 tok/s** (+0.06%) and decode **8.114 → 9.120 tok/s**
(+12.40%). All three paired 256-token sequences match exactly. Both packed
prefill paths enqueue 192 times per trial; packed IQ2 and Q2 decode each
record 96 direct and 96 capture enqueues in the candidate and zero in the
control. Graph capture/replay and fused dispatch counts agree.

The +0.06% PP value isolates SP06 over SP01–SP05, not the total progress.
Before SP01, the retained 8K/C1 r3 medians were 653.511 PP / 7.773 TG tok/s
with native Q8 and 688.616 / 7.687 with FP8 prefill. The current combined
result is +35.91% PP over the former or +28.98% over the latter. An older
wider128 checkpoint measured 505.804 PP tok/s (+75.60% to the current run).
These historical ratios mix KV, fusion/dispatch, I/O and possibly prompt
settings; they are progress indicators, not isolated causal speedups.

The [integrated analysis](../evidence/qwen38-sp01-sp06-integrated-20261013-r1/analysis.json)
and [fixed-route trace](../evidence/qwen38-sp06-fixed-route-profile-20261013-r1/remote/fixture.sqlite)
retain raw inputs and exits. Both windows exit 0; their independent two-scan
[model-run closure](../evidence/qwen38-sp01-sp06-integrated-20261013-r1/remote/postflight.json)
and [trace closure](../evidence/qwen38-sp06-fixed-route-profile-20261013-r1/remote/postflight.json)
find no owned processes/containers or compute clients, unchanged model metadata
and the original lease free. This qualifies the 8K/C1 selected implementation;
long-context, quality and automatic default policy remain SP12/16/17.

### SP01–SP06 correction review — October 13, 2026

The post-SP06 source review found concrete gaps within the existing items.
The implementation reference remains `feature/dgx-spark@89eb38d9`; no task
identifier or performance target changes. The source `experts.cu`
`Stage/load_stage/compute_stage` structure and `experts_prefill.cu` operand
staging are retained, with source-format decoding adapted to IQ2/Q2.

| Existing item | Finding and correction | Actual consumer |
| --- | --- | --- |
| SP02 | Both phases used packed expert operands but retained 36,616,273,920 redundant raw GPU bytes. The C17 weight owner now loads packed storage directly when both phase policies select it; mixed-phase consumers retain raw fallback and its budget. | Bench weight options → weight load → runtime phase admission → typed MoE/FFN packed loans. |
| SP04 | Packed Q2 prefill reconstructed each scalar independently. One aligned code-word load and one scale/minimum load now produce a complete register fragment, reused across M tiles. F32 FMA then BF16 rounding remain unchanged. | `decode_packed_q2_down` in the selected grouped prefill kernel. |
| SP05 | Packed decode capacities were queried from raw template variants. Preparation now measures the exact packed/raw, routed/shared specialization and dispatches its own retained capacity. | `experts_prepare_shared` → expert-launch ABI3 → direct/grouped CUDA launch. |
| SP06 | Down decode iterated physical K768 with logical K640. It now retains the physical weight stride but executes only 40 useful group16 iterations instead of48. IQ2 codebook/sign lookup is reused for both K16 MMAs, and one independent dot fragment is consumed at a time. | Raw and packed source-schedule decode specializations, preserving per-output MMA/FMA order.  Expanded IQ2 follow-up: owner allocation/accounting, explicit kind propagation, DS4 selection and prefill/fallback global stride are implemented; four host sanitizer fixtures pass. CUDA and numeric parity now pass; fixed2048 median PP1134.873→1113.680 and TG26.109→24.136, with all256 IDs identical in three trials. Expanded storage is not promoted in either phase; original default retained. |
| SP01 diagnostics / SP12 existing FP8 path | GDN/QSA joined views failed the original-tensor extent test and silently selected Q8 despite the FP8 budget. The owner now admits only registered homogeneous Q8 bundle prefixes, with separate retained FP8 entries; native F32 rates are excluded. | Dense prefill dispatch → owner projection-view validation/cache → existing CUDA W8A8 kernel. Decode stays native. |

Seven focused ASan/UBSan host tests pass, including packed-only view/loan
checks and joined-cache budget/retirement. The complete CUDA fixture passes
raw/packed and packed-only direct/grouped oracles, all IQ2 codes, padding,
route faults and 24 shared-Q8 checks. R1's C initializer build failure is
retained; R2 corrects it and all five build/numeric/resource/model commands
exit0. No performance arm was repeated because of that pre-run build failure.

The [corrected comparison](../evidence/qwen38-sp01-sp06-corrections-20261013-r2/analysis.json)
uses the SHA-verified retained SP06 executable as control, the same model and
physical prompt8192, C1, KV8, chunk2048, capacity262144, TG256, 64 I/O workers,
PLE read-ahead, grouped decode, packed experts and shared/GDN/QSA fusion in
both phases, FP8 budget4096 MiB. One warmup precedes three measured trials:

| Trial | Control PP tok/s | Corrected PP tok/s | Control TG tok/s | Corrected TG tok/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 887.721 | 1018.180 | 9.107 | 9.320 |
| 2 | 888.248 | 1018.771 | 9.024 | 9.319 |
| 3 | 887.753 | 1021.477 | 9.183 | 9.287 |
| **Median** | **887.753** | **1018.771 (+14.76%)** | **9.107** | **9.319 (+2.33%)** |

Median PP time/TTFT falls from9.228s to8.041s; TG time for the remaining255
tokens falls from28.000s to27.364s. Output IDs are deterministic within each
arm but differ across arms from the first generated token. Expanded FP8
projection coverage changes prompt state and potentially expert routes;
these are end-to-end PP/TG rates, not an isolated decode kernel speedup or
quality acceptance. Native Q8 decode remains selected. FP8 quality is still
SP12/16, and actual64K/128K prompts remain the later fixed gates.

Dispatch proof: GDN N16384 (144 calls) and QSA N13952 (48 calls) now select
`fp8_prefill` instead of `source_or_geometry` Q8 fallback. FP8 cache hits rise
144→336 per trial, with zero budget denials/stage failures; resident FP8 rises
583,925,760→2,583,060,480 bytes. Native F32 GDN rates stay on `f32_mm`.
Both arms retain2 captures/253 replays per graph half and zero invalidations.
Packed-only mask3 removes36,616,273,920 raw GPU bytes (34.10 GiB); after the
extra FP8 coverage, the observed NVIDIA process peak falls78,544→45,500 MiB
(**76.70→44.43 GiB**). This is sampled process allocation, not total host RSS.
Maximum observed GPU temperature is59°C and fan step8/12 in both arms.

SM121 resource comparison reports shared/fused packed gate/up stack24→8
bytes at255 registers, packed unfused gate/up stack32→0 at168 registers,
and shared/fused packed down160→158 registers. Unfused packed down uses
96→123 registers while removing stack8→0; the correction must not be called
a universal register-count improvement. Every listed specialization reports
`LOCAL:0`; static stack/local reports are distinct from achieved occupancy.
The [independent closure](../evidence/qwen38-sp01-sp06-corrections-20261013-r2/postflight.json)
checks five owned containers/groups absent in two scans, empty compute,
unchanged original model metadata and free original lease. No `.157` is used.

The earlier SP06 Nsight fixture deliberately limits grouped decode to one or
two CTAs to test grid-stride coverage. Its 51ms/47ms IQ2 values are serialized
fixture diagnostics and must not be used as representative model-kernel times.

### SP07 completed: packed dense Q8 decode — October 13, 2026

The C17 weight owner now budgets and prepares a decode-only Q8 sidecar on its
ordered CUDA queue before inference capture. It transposes each eligible
original GGUF Q8_0 dense matrix into aligned signed-code tiles
`[K/32,ceil(N/64),64,32]` and a separate native-F16 scale plane
`[K/32,Npad]`. This is a lossless byte reorder: both K32 scales in a K64 tile
remain distinct, and the original resident bytes still feed prefill, the
explicit K64 comparison and joined-projection fallback. The K32 decoder now
uses aligned `cp.async` loads from those planes, retaining the imported
TensorFold/DGX four-stage swizzle, register MMA, source split policy and
ordered cluster/buffer reduction. The runtime's actual dense dispatcher reads
the owner-provided packed view only in decode; it keeps FP8/native prefill
independent. The reference is `feature/dgx-spark@89eb38d9`'s
`affine4.c::lie_affine4_pack`, `cuda_qwen_weights.c::pack_upload` and
`qmm_decode.cu`; the retained `nvfp4_qmmf.cu`-derived K64 path remains a
separate candidate. Q8 uses signed bytes and one F16 scale per K32, with no
affine4 bias, so its decoder adapts the layout without changing quantization.

The CUDA fixture passes 21 additional packed cases, exact code/scale byte
inversion, 130 independent decode oracles and the prior K64 cases. Matched
shape measurements on `.158` (median CUDA-event elapsed milliseconds per call,
five groups of 32 after two warmups, synthetic zeroed operands) are:

| Decode M×N×K | K32 raw | K32 packed | K64 raw |
| --- | ---: | ---: | ---: |
| 1×2560×6144 | 0.127 | 0.049 | 0.121 |
| 16×2560×6144 | 0.148 | 0.049 | 0.138 |
| 64×2560×6144 | 0.209 | 0.124 | 0.504 |
| 1×12288×2560 | 0.274 | 0.105 | 0.301 |
| 16×12288×2560 | 0.274 | 0.104 | 0.309 |
| **1×248320×2560 vocabulary head** | **5.986** | **2.865** | **5.613** |

The first head-like diagnostic used N248046; the independent exact-head
window corrected it to the actual N248320 without repeating model trials.
The [numeric/shape evidence](../evidence/qwen38-sp07-packed-dense-20261013-r1/postflight.json),
[exact-head receipt](../evidence/qwen38-sp07-head-exact-20261013-r1/postflight.json)
and [integrated review](../evidence/qwen38-sp07-integrated-20261013-r1/analysis.json)
retain the actual exits, source/binary hashes and independent lease closure.

One same-binary original-GGUF C1/8K/chunk2048/KV8/TG256 comparison then
enabled every compatible SP01–SP06 feature in both arms and changed only
packed dense decode. With one warmup and three trials, all six 256-token
sequences are identical. Median decode rises **9.299→10.259 tok/s
(+10.33%)**; median prefill stays **1021.042→1020.298 tok/s (−0.07%)**.
The sidecar adds 3,822,796,800 resident bytes (3.56 GiB), fits admission,
and is now the direct benchmark's default decode path; `off` remains a
diagnostic override. Four real decode shapes, including the vocabulary head,
select `q8_packed_k32`. Two fused GDN/QSA projection shapes remain on raw Q8
because their joined view does not yet have a combined packed operand; that
specific gap belongs to SP08. Both arms kept the same prefill routes; max GPU
temperature was 58°C, fan step 7/12 raw and 8/12 packed, with no thermal
violation. No `.157` resource was used. The 64K/128K, quality-reference and
later whole-engine acceptance gates remain SP12/SP16–SP18.

### Fixed implementation roadmap

The R47 source audit distinguishes the stock-Q2 kernel roadmap from the
upstream49 t/s recipe: the current parser rejects healed5/1280 geometry, the
dense loader rejects Q4_0 heads, and the linked CUDA executor has unsupported
MTP bindings. These are real implementation/checkpoint differences, not a
throughput-derived parity estimate. See `third_party/ds4-spark-top5/README.md`
for exact boundaries. No additional scope or SP identifiers are introduced.

R49 imports the donor Q4_0 head decode primitive and its C17 contract
under SP07. R50 adds the donor bounded-F32 Q4 prefill primitive and corrects unaligned
BF16 decode loads. Neither is model-selected yet: owner/loader/common-dispatch
integration and CUDA qualification remain pending. Stock-Q2 paths are unchanged.

SP01–SP18 are fixed identifiers for this performance objective. Existing
partial implementations are described in the rows; an unchecked item means
the stated deliverable is not closed. The original offline analysis itself
closed no kernel implementation item. Update these rows and
PROGRESS when they close, with evidence; do not create another checklist.
SP01–SP05 evidence diagnoses individual changes. The requested **SP01–SP06
together** 8K/C1 performance and correctness gate is complete under SP06;
64K/128K and automatic production selection remain later fixed items.
The October 14 audit keeps implementation evidence distinct from final
acceptance: SP16 contains a controlled C1 comparison, while its 1209.762 PP and
26.046 TG tok/s remain below the 2600/53 owner goals and its text tasks are
only partially satisfied. SP12 and SP17 are therefore open. The source audit additionally found that the normal build omitted the measured
shared-Q8 vector kernel, `make spark` still built the diagnostic client, and
SP18's public executor was C1-only. Current work centralizes the C17 policy,
reports linked kernel selections, aligns the build products and restores the
cohort adapter with corrected head selection, decode bindings and request-slot
graph identity. Five focused host contracts pass normally and under ASan/UBSan;
The combined CUDA build and113 synthetic numeric cases pass in r18. The r19
original-model attempt then failed at C1 prefill because the arena omitted
joined GDN scratch. The planner/binder correction and isolated GDN/QSA host
regressions now pass normally and under ASan/UBSan; corrected original-model
qualification remains pending. SP11's checked status covers its previously
selected HC path, not acceptance of the later cuBLAS/writeback candidates.
See [integration correction](PROGRESS.md#sp11sp18-joined-projection-integration-correction--october-14-2026).
The later owner direction is to complete the implementation through SP18 before
the overall comparison, preserving intermediate work. It supersedes the old
peak-speed prerequisite for SP18 implementation. Fixed2K remains the gain
comparison geometry; prior context curves remain evidence for their actual scope.

| ID / status | Reference → candidate / concrete work | Completion evidence |
| --- | --- | --- |
| SP01 [x] Resolved execution profile | `cuda_qwen_collective_forward.c`, `qmm_api.cu`, `experts.cu` → `cuda_qwen4exp_linear.c`, runtime and `cuda-bench-qwen4exp.c`. Record compiled K32/K64 selection, per-phase selected shape/path, expert grouping, fusion policy, FP8 staged bytes/hits/fallback reasons, graph capture/replay and KV dtype. Emit configuration outside timed loops; report both PP-only and PP-to-first-sample. | Closed 2026-10-13: shared bounded counters, normalized PP timing, 4 ASan/UBSan fixtures, CUDA build, R2 exact-binary 8K/TG32 trace and 14 reconciliations. [Results](#sp01-completed--resolved-execution-profile-2026-10-13); r3 throughput retained. |
| SP02 [x] Packed IQ2/Q2 operands | `expert4.c::lie_expert4_pack`, `cuda_qwen_weights.c::moe`, `experts.cuh::Geo` → lossless typed packer and lazy owned layer views in `cuda_qwen4exp_weights.c`. Gate/up code/sign/scale pairs and Q2 code/scale/minimum planes use contiguous 32-row lane tiles. | Closed 2026-10-13: exhaustive 0–255 source-field inversion, real `.158` gate/up/down slices, physical-K padding, admitted 727.5 MiB/layer sidecar with 1.61 MiB host staging, retryable owner cleanup. See [SP02 result](#sp02-completed--lossless-packed-expert-operands-october-13-2026). SP03/04 consume prefill tiles; SP06 consumes both in decode. The correction verifies packed-only residency: 34.10 GiB raw duplication removed, observed process peak76.70→44.43 GiB including expanded FP8. |
| SP03 [x] Packed IQ2 prefill | `experts_prefill.cu::prefill_kernel/load/compute` → `qwen4exp_q2_experts.cu`. Packed 32-row gate/up staging and register code-vector decode reuse across M tiles, source BF16 rounding and fused SwiGLU/scatter are integrated through the C17 owner/runtime. Decode remains raw. | Closed 2026-10-13: exact fixed-route BF16 outputs, 1.684→0.973 ms/operator, actual 192-call model dispatch and 6,375.82→3,532.10 GPU ms in matched trace. [Results](#sp03-completed-packed-iq2-gateup-prefill--october-13-2026). At SP03 closure this candidate was opt-in. Current shared policy enables packed prefill; broader acceptance remains SP16/17. |
| SP04 [x] Packed Q2 down prefill | Same source prefill body → Q2 down adapter. Preserve per-16 scale/minimum arithmetic and the existing BF16 weight boundary while consuming packed code blocks; handle logical width640 / physical768 without extra useful work or lost padding checks. Depends on SP02. | Closed 2026-10-13: original GGUF slice and synthetic BF16 oracles match bitwise, actual 192 model dispatches, down GPU 1,792.80→1,309.17 ms (−26.98%); unprofiled 8K PP 654.49→671.76 tok/s. [Results](#sp04-completed-packed-q2_k-down-prefill--october-13-2026). The correction also reuses one vector code/scale fragment and passes raw/packed GPU oracles. Default-policy acceptance remains SP16/17. |
| SP05 [x] Source expert launch policy | `experts.cu::plan_kernel/plan_offsets`, `experts_prefill.cu::Pre` → Q2 grouped contract/launch. Source route items remain intact; packed IQ2/Q2 bytes set activation/weight stage depths, and the fused Q8 branch receives its actual dynamic shared-memory extent. Wide 4/3 was rejected after a matched regression, so wide stays 3/2; explicit short packed tile uses 4/3. | Implementation closed 2026-10-13: 16/64-route packed numerical fixtures pass; diagnostic all-feature C1/8K matched SP04/SP05 medians are 887.49→886.69 PP and 8.055→8.045 TG tok/s, identical output IDs and selected dispatches. SM121 resource dump shows zero local bytes/spills for selected shapes. [Results](#sp05-completed-source-expert-launch-policy--october-13-2026). Combined 8K/C1 qualification is recorded under SP06; the correction prepares capacities from the actual packed specialization. |
| SP06 [x] Packed expert decode | `experts.cu::Stage/load_stage/compute_stage` → `qwen4exp_expert_decode.cuh`. Source vector/register loads and two-stage schedule now consume IQ2 lookup/sign/scale and Q2 group16 code/scale/minimum from SP02 tiles. Direct/grouped and shared-fused paths remain explicit; gate/up and down decode are selected independently from prefill. | Closed 2026-10-13: CUDA fixed-route parity and paired kernel trace, then all-compatible-feature same-binary SP01–SP06 8K/C1/TG256 test. Identical token sequences; median PP 887.701→888.194 and TG 8.114→9.120 tok/s. [Results](#sp06-completed-packed-iq2q2-expert-decode--october-13-2026); [correction review](#sp01sp06-correction-review--october-13-2026) verifies useful-K decode/fragment reuse and combined PP887.753→1018.771, TG9.107→9.319, with changed FP8 output state. Long-context and default-policy gates remain SP16/17. The subsequent direct DS4 `moe_mv` import is selected for C1 IQ2/Q2 decode on raw or SP02-packed weights; numeric/fault checks pass, fixed-route shared-inclusive gate/up and down improve 5.39× and 2.05×, and the matched all-feature model improves TG13.351→18.693 (+40.01%) with PP stable. A later complete fixed2K same-binary comparison of original versus packed DS4 decode weights gives TG19.905→20.249 (+1.73%) with identical IDs and PP unchanged, but adds34.10 GiB to preserve packed prefill. Original decode remains available; no universal default promotion for this memory tradeoff. The complete chunk2048 prefill trial loses PP1020.772→166.052, so production retains Spark prefill and DS4 C1 decode; the full candidate remains at `5897c0b1`. [Import qualification](PROGRESS.md#direct-ds4-routed-expert-decode-import--october-13-2026). Expanded IQ2 follow-up now has an explicit lossless C17 codec and a table-free DS4 four-value reader; exhaustive host coefficient/byte checks pass. Reader build/selection, typed owner/stride integration and GPU numeric qualification passed. The complete fixed2048 comparison loses PP1134.873→1113.680 and TG26.109→24.136 with identical tokens; the additional37.5 GiB layout is retained as a diagnostic and is not the default. |
| SP07 [x] Packed dense Q8 and decode selection | `affine4.c`, `cuda_qwen_weights.c::pack_upload`, `qmm_decode.cu` and retained `nvfp4_qmmf.cu` → C17 Q8 owner, `q8_0_mm.cu`, `qwen4exp_q8_decode.cuh`. Exact aligned code/F16-scale planes, source K32 stage/split/reduce and decode-only dispatch are selected; native/FP8 prefill is independent. | Closed 2026-10-13: 21 packed numeric cases plus byte inversion, exact-head and five other shape timings favor K32 packed over K32/K64 raw. Same-binary all-feature 8K/C1/TG256 keeps identical IDs, PP1021.042→1020.298 and TG9.299→10.259 (+10.33%), with 3.56 GiB admitted sidecar. [Results](#sp07-completed-packed-dense-q8-decode--october-13-2026). Joined GDN/QSA operands are covered by SP08; 64K/128K remain SP16–SP18. Direct raw DS4 `matvec_q8`/`matvec_q8_split` now passes numeric/graph checks; the common bridge automatically selects measured M1 N2560/K6144 and N320/K10240 winners. Actual GDN/QSA output drops 4.449→4.114 ms/token, but complete-model TG18.844→18.715 shows no overall gain. Joined inputs/head remain faster on Spark. [Measured follow-up](PROGRESS.md#direct-ds4-dense-q8-import-qualified--october-13-2026). Further DS4 packed-plane specialization passes CUDA build and18 raw-equivalence/FP64/graph cases (3032 oracle values). Complete fixed2K comparison passes but loses TG25.707→21.811 (−15.15%), PP1112.997→1112.444; output IDs diverge from index2. Broad selection stays diagnostic; per-projection trace also loses on joined GDN6.785→9.896 ms/token, QSA1.920→2.868 and head2.873→4.323; accepted default unchanged. Frozen raw-label ambiguity corrected in source with host ASan/UBSan coverage. Source-tile code-plane ordering is now adapted in the packer and both Spark/DS4 packed readers, with linked-layout benchmark metadata and independent byte inversion; host ON/OFF contracts pass. GPU qualification now passes130 dense oracle/21 packed/11 prefill checks plus18 DS4 packed cases. Fixed2048 comparison preserves every token and dispatch but loses TG26.039→25.842 (−0.759%); PP1135.314→1138.322 is flat on the unchanged prefill path. Source layout remains available, default unchanged. Native BF16 pair construction is also adapted from `qmm_frag.cuh::pair` to signed Q8: all65536 byte pairs and dense GPU checks pass, fixed2048 preserves tokens but PP1138.488→1136.713 and TG26.107→26.066 show no appreciable gain; retained diagnostic, not promoted. |
| SP08 [x] Joint GDN/QSA projections | `cuda_qwen_collective_forward.c::gdn/attention` → `cuda_qwen4exp_gdn.c`, `cuda_qwen4exp_attention.c` and their runtime bindings. The C17 owner packs the exact joined Q8 prefixes, retaining native F32 GDN rates and ordered slices. | Closed 2026-10-13: all-column N16384/N13952 GPU equality, typed GDN and host lifetime fixtures; same-binary original-model 8K/C1/TG256 confirms both packed decode bins, three identical 256-token sequences, PP1021.035→1020.709 (−0.03%), TG10.309→11.441 (+10.98%) with 1.92 GiB extra sidecar. [Review](PROGRESS.md#sp08-closed-packed-joint-gdnqsa-decode--october-13-2026). Long-context and broader quality remain SP16–SP18. |
| SP09 [x] Shared expert phase policy | Source packed shared slot in `cuda_qwen_weights.c::moe` and `experts*.cu` → `qwen4exp_shared_q8_prefill.cuh` and decode fusion. Reuse packed Q8 operands and source epilogues; select fused or separate per phase/shape. | Retain PP separate where it wins; qualify the prior promising decode-only result on fixed routes. The direct DS4 decode import now carries the shared Q8 slot through the same `moe_mv` launch and passes fixed-route numeric/fault checks. Compare total fused versus separate cost before closing this phase-policy item. No rejection of the TG path because PP fusion lost. Source `matvec_q8` eight-quant shared-slot traversal is now imported for both gate/up and down; CUDA build and6 fixed-route oracle/raw-packed/fault cases pass. Complete fixed2K PP1113.592→1114.337, TG25.676→26.123 (+1.74%), all candidate TG trials above controls; profiles match but output IDs diverge at index2. After applying the identical GDN correction to both arms, fixed2K gives PP1136.872→1136.429 (flat), TG25.718→26.089 (+1.44%), with token divergence at27 and matching dispatch. Selected policy is now separate prefill plus fused decode: same-binary fixed2048 median PP1135.316→1209.762 (+6.56%), TG26.099→26.046 (flat), with four paired 512-token text checks showing no obvious bounded-quality regression. Broader quality remains SP16; evidence `evidence/qwen38-sp09-phase-20261014-r2/analysis.json` and `evidence/qwen38-sp09-quality-20261014-r3/decoded-review.json`. |
| SP10 [x] Narrow native projections | Source `dot`/`matvec_rows`/`matvec_f16_split` → `ds4_spark_native_decode.cuh` and C17 dense bridge; original F16/F32 bytes, BF16 loans. N1/N4 retain qualified dedicated routes, other decode M1..8/N>4 uses DS4. Prefill is independent. | All16 double-dot/scratch/graph cases and host sanitizer contract pass. Model counters confirm rates, router and HC-down dispatch. Complete 8K/chunk2048/C1 comparison: TG18.837→19.286 (+2.386%), PP1020.485→1020.391. Current projection implementation is closed; natural-language quality and long-context acceptance remain SP16/SP18. [Evidence](PROGRESS.md#direct-ds4-native-projection-import-qualified--october-13-2026). |
| SP11 [x] HC packed layout and fusion completion | Existing Spark write/norm fusions retained; DS4 `hc_mix` handles single-row decode, `pack_half_components`/`dense_f16_components` plus `hc_rows` handle native F16 prefill. C17 workspace owns activation component loans; original weights and BF16 boundaries remain. Q8 HC retains its qualified Spark prefill. | Current-checkpoint HC implementation selected:28 native/graph and3 HC cases plus four host sanitizer contracts pass. Section profile verifies385 HC pack/projection calls,410.148 vs1176.685 ms/8K. Owner-required complete fixed2048-token/chunk2048 comparison: PP1008.479→1109.110 (+9.978%), TG19.385→19.718 with overlapping ranges; decode dispatch unchanged. Earlier8K result is historical. F16 HC prefill is automatic; slower native TF32 stays unselected. Broader quality/context remain SP16/SP18. The DS4 F16/Q8 component cuBLAS and pedantic-F32 fallback are now imported with model-owned handle, admitted scratch and common prefill dispatch; CUDA build and24 dense numeric cases pass in r18. The HC writeback adapter passes32 single-branch and42 grouped write/norm cases. Both remain candidates until combined original-model quality/performance acceptance. [Results](PROGRESS.md#sp11-closed-direct-ds4-hc-prefill-selected--october-13-2026).  DS4 HC-Q8 follow-up: source conversion is imported into `ds4_retype_q8.cu` with a C17 span contract; owner admission, startup staging, retryable retirement, phase-local HC/final-mixer consumers, scratch sizing and metadata are now wired and host checked; R41 CUDA build and exact upstream byte oracle pass. R42 full fixed2048 comparison loses33.06% TG /15.53% PP in the respective phase. R43 attributes20.229 ms/token to the missing narrow-Q8 inject dispatch; the source selector is corrected to DS4 split reduction. R44 passes12 selected CUDA cases and actual dispatch checks; fixed2048 TG27.779→29.201 (+5.12%), PP unchanged. Four exact-input quality comparisons change wording and retain shared task failures; candidate SPSC fullness wording raises a correctness concern, so quality/default acceptance remains open. This is lossy F16-to-Q8 conversion and remains unselected. Explicit phase follow-up: branch ABI2/grouped ABI4 now carry mode through serial/cohort binding; variant1 selects decode rows1..8 only, preserving short prefill tails. Seven host fixtures and focused CTest pass normally/ASan/UBSan; CUDA validation of this revision remains pending. |
| SP12 [ ] FP8 prefill acceptance and coverage | Unchanged `modelopt_prefill8w.cu` → `modelopt_q8_stage_fp8.cu`, owner and dense selector. Check fragment mapping, group scales and activation quantization against the staged reference; localize output divergence. Resolve supported guarded calls, scratch and deterministic cache coverage. | Operator and bounded-text checks passed 2026-10-14: 32,768 weight-fragment bytes, 512 scales, 2,176 activation bytes, 17 row scales and 2,210 W8A8 output cells pass; F32 max difference 0.000320435, BF16 0 ULP (`evidence/qwen38-sp12-operator-20261014-r6`). Same-binary four-prompt Q8/FP8 comparison uses 2048 physical tokens and 512 outputs per arm: same first generated token, no observed bounded text regression, original Q8 task failures also present in FP8. First ID divergence 104/71/66/19 (last after EOS). FP8 cold-stages 228 projections, holds 2.83 GB, reports no budget denial or stage failure; later same-model trials hit all 228 staged views. The 14 guarded calls and one scratch-limited head remain on Q8; decode also remains Q8. The source of later generated-token divergence has not been localized, and broad quality and fallback-policy acceptance are open. [Numerical and text review](PROGRESS.md#sp12-partial-original-q8-to-fp8-prefill-acceptance--october-14-2026). |
| SP13 [x] Stable decode graph/PLE reuse | Reference serial/collective graph ownership → `cuda_qwen4exp_runtime.c::graph_for_window/advance`. Retain stable captured PLE source addresses, use slot-aware graph keys or supported node updates, and preserve loan lifetime through replay. | Closed for the selected C1 path 2026-10-14: four 2048-token/512-output text runs each record 2 captures and 509 replays per prefix/suffix, with zero PLE pointer or window invalidations. A focused 8128-token/128-output run crosses the KV8 8192 growth boundary: exactly 4 captures and 123 replays per half, zero pointer/window invalidations, correct graph retirement/re-capture and no runtime fault. Existing parity-keyed graphs retain stable PLE source addresses in this path; the explicit pointer-change fallback remains. Owned process/container/lease closure passed. [SP13 record](PROGRESS.md#sp13-closed-decode-graph-ple-reuse-and-kv-growth--october-14-2026). Cohort/long-context scale remains SP18. |
| SP14 [x] Matching KV/attention path | Shared `attn_*`/KV kernels and reference `attention_prompt` → Q2 state/QSA binding. Qualify KV8 at the reference settings and retain explicit BF16 comparison; verify sparse indexing, capacity and context-bucket dispatch use the intended source kernels. | Closed 2026-10-14 for C1: `attn_prep.cu`, `qsa_score.cu`, `qsa_select.cu`, `kv_math.cuh` and checks are byte-identical to `feature/dgx-spark@89eb38d9`. The source CUDA QSA fixture passes 10 small and 3 256K geometry/sparse-index oracle cases. Same-binary original-model physical2K/chunk2K/TG128 runs complete in BF16 and KV8, with equal first 33 output IDs then expected lossy-KV divergence, two graph captures/125 replays per half and zero invalidations in each. SP13 covers the 8K→16K physical cache/context-bucket boundary. Broad quality and long-context throughput stay SP16/SP18. [SP14 record](PROGRESS.md#sp14-closed-kv8-and-qsa-attention-binding--october-14-2026). |
| SP15 [x] Remaining submission/SSD overhead | Reference request/read-ahead/graph flow → Q2 reactive runtime. Measure uncovered intervals after the main kernel work; reuse setup and descriptor bindings, retire recurring allocations/synchronization and preserve prefix/gather overlap. Keep one numerical submission owner. DS4 Linux small-request policy is now imported in `qwen4exp_ple_pipeline.c::read_rows`: below256 rows stay on the asynchronous reader, larger requests retain the pool; focused ASan/UBSan fixture passes. Complete fixed2K/TG256 medians PP1110.123→1108.807, TG19.739→20.408 (+3.39% provisional, overlapping trial ranges); all generated IDs and numerical profiles match. Immutable decode descriptor snapshot/restore is now implemented in the C17 runtime, replacing per-token graph bootstrap and weight rebinding; focused host ASan/UBSan and CUDA build pass; complete fixed2K medians TG19.729→21.104 (+6.97%), PP1107.538→1109.638, identical tokens/profiles. Private workspace lookup avoids repeated full-map validation: both host ASan/UBSan fixtures and complete fixed2K comparison pass, TG21.520→25.625 (+19.08%), PP1109.034→1113.630, identical tokens/profiles; automatic shared-core behavior. Runtime now also owns reusable transactional layer-binding staging for both single and cohort windows, replacing per-window allocation; also reuses the same-window prepared layout. Host ASan/UBSan, CUDA build and complete fixed2K comparison pass: TG25.653→25.678 (+0.10%), PP1115.734→1112.255, identical tokens/profiles; no appreciable throughput gain. Current fixed2K C1 profile closes residual attribution: 39.522 ms/token wall, 38.361 ms GPU-event union and 1.161 ms outside GPU events over252 complete steady intervals. Evidence `evidence/qwen38-ds4-current-profile2048-20261013-r1/analysis.json`. Longer-context/cohort qualification is separate. | Timeline explains residual CPU/I/O/copy gaps; no token-proportional thread creation, no claim that extra callbacks or64 workers improve C1. Existing io4/io64 no-gain evidence is reused. |
| SP16 [ ] Combined C1 qualification | Historical baseline/shared-Q8 paths failed all4 fixed2048 text tasks. GGUF GDN folded-A and tiled-head mismatches are now corrected: CUDA build and40 serial numerical cases pass. All4 corrected-model responses are coherent; task acceptance is partial (two512-token truncations, one reasoning error, copy-quote exact but rewrite omitted). Compare equally corrected baseline/candidate before promoting shared-Q8 or claiming speed gains. Fixed-route numerical checks and free-running quality/performance remain separate. | Controlled C1 comparison completed 2026-10-14; the full acceptance gate remains open. The original closure narrowed the deliverable to that comparison despite incomplete quality and common-client integration. Same-binary fixed2048/chunk2048/KV8/TG256/all-feature one-warmup/three-trial comparison of equally corrected shared-fusion policies: separate prefill + fused decode yields median PP1209.762 and TG26.046 tok/s; fused-both gives PP1135.316 and TG26.099. PP +6.56%, TG flat, token divergence at27. Four paired 512-output text cases remain coherent in both arms, with shared task failures; Q8/FP8 paired cases have the same first generated ID. The selected C1 rate is 46.5% of the 2600 PP target and 49.1% of the 53 TG owner target (the latter includes MTP in its reference); no parity claim. Broad model-quality and cohort/long-context acceptance stay separate. [SP16 review](PROGRESS.md#sp16-partial-combined-c1-qualification--october-14-2026). |
| SP17 [ ] Automatic production policy | [December 18 Q4](PROGRESS.md#december-18--spark-q4-serial-prefill-and-cache-reuse) groups routed prefill from 512 rows on the grouped path. Shared Q8 and decode are unchanged. Shared C17 planner/selector and bench metadata. Promote accepted winners per phase/shape; retire experimental switches from normal usage while retaining diagnostic overrides/fallbacks. Keep SSD persistence a separate user-controlled policy. | Functional defaults exercised 2026-10-14: the direct diagnostic and shared-core CUDA defaults now select KV8, 2048-token chunks, grouped expert decode, separate shared prefill/fused shared decode, GDN/QSA phase fusion, packed expert/dense routes and bounded FP8 prefill. SSD persistence stays separately controlled. The original-model direct default run and public `synapse-lie-bench` 2048+32 corpus walk both exit0 without optimization overrides; the latter verifies the F32 frontier through a non-consuming BF16 logits bridge and 32 reactive decode calls. Source, binary and output hashes are retained. A failed initial public run exposed the formerly unbound logits ABI; its failure is preserved. The public single cold sample (PP1059.910, TG18.269 tok/s) is functional evidence, not a steady-state performance comparison. Two-scan owned-resource closure passed. [SP17 record](PROGRESS.md#sp17-partial-automatic-defaults-and-public-core-benchmark--october-14-2026). That measured checkpoint had separate defaults: the diagnostic derived `packed_joint_decode=1` while the executor left it zero. The current source calls shared C17 policy defaults/resolution from both clients and emits the admitted choices plus linked shared-Q8/HC variants. The measured shared-Q8 vector kernel is now the default build choice; `make spark` builds the server/public bench/report and a separate kernel diagnostic. The public bench now also snapshots actual dispatch/FP8/residency and live-runtime graph counters through the C17 executor, before final-frontier work, using the same JSON formatter as the diagnostic. Counter lifetime is explicit. Host ownership/failure/lifecycle contracts and sanitizer checks pass; r18 compiles and links the public CUDA server/bench with ICU enabled. R35 verifies original-model dispatch through the public core: candidate cuBLAS shadows FP8 (zero stages), while the control stages228 FP8 views; both retain2 graph captures/253 replays per half. The one cold public run does not accept the production policy, SP12 quality remains open, and the `.156` reference at that checkpoint served an earlier binary. See the latest reference-service check above. Cohort and long-context qualification remain SP18. |
| SP18 [ ] Long-context and cohort closure | [Q4 staggered HTTP](PROGRESS.md#december-18--spark-q4-serial-prefill-and-cache-reuse) verifies eight slots at 16K capacity including RAM reuse and cancellation. [December 18 Q2](PROGRESS.md#december-18--spark-prefill-and-decode-storage) confirms serial PP2048 followed by 128 batches at width eight with automatic reserve. Final logits across widths still require numerical review. Existing QSA/state/collective source plus `synapse-lie-bench --concurrency`. After completing the preceding implementation blocks, extend once to128K/256K actual prompts and memory-admitted C2/C4/C8; export PP, per-session TG, aggregate TG, TTFT, memory and plots using the existing bench reporting path. | Out-of-sequence exploratory C1 curve retained from 2026-10-14: one public-core progressive raw-corpus run completed actual 8K/16K/32K/64K/128K/262015-token prompts, fixed chunk2048/TG128, CSV/SVG/PNG, with per-point new-token PP1127.084→860.346 and TG19.960→19.128 tok/s. Restore/replay is excluded from PP and disclosed separately; run exit0 and two-scan resource closure passed. [C1 record](PROGRESS.md#sp18-c1-long-context-progression-exploratory--october-14-2026). The retained first C2 attempt exits 1 on its initial prefill (`Qwen4Exp final head row selection is invalid`). Its patch is preserved. Current source restores that adapter, selects one head row for serial windows, reuses admitted decode bindings for cohorts and keys serial graphs by request slot. Independent cancellation, mixed ready rows and slot recycling pass host ASan/UBSan tests. DS4 MoE/HC adapters now retain their per-token source kernels for1..8 decode rows; r18 passes6 MoE8-row and6 HC2/4/8-row numeric cases. R34 completes original-model C2/C4/C8 functional execution (32 tokens/session, finite logits, identical peer outputs and cross-width sequences). Cohort SSD admission/completion now uses the same event-FD wait as serial PLE instead of the200-us GPU polling delay; focused executor lifecycle/identity fixtures pass normally and under ASan/UBSan (R48), without a GPU or speed claim. Current full-length quality, C1/cohort numerical assessment and long-context acceptance remain open. The later owner direction requires implementation through SP18 before the general comparison. MTP/vision and1M RoPE/context extension remain outside this kernel-gap roadmap. |

The G01 original-weight configurations reject Q8-to-FP8 requantization at
both policy resolution and weight-owner admission. SP12 retains its original
evidence and open experimental scope. No FP8 derivative is accepted for
the original-Q2 recovery comparison.

The December 11 SP18 replays on the original Q2 and Q4 checkpoints
now include C2, C4 and C8 at model-specific physical frontiers. The
integrated GDN reduction matches the two C2 references across 512
generated IDs. The native reporter exports the cohort timing and
peak CUDA memory. The six cells are single cold observations. Repeat
measurements, the remaining quality and production-policy gates and
the overall SP18 closure remain open. [C2 proof and replay](PROGRESS.md#december-11--verify-the-integrated-gdn-selector-at-long-c2-frontiers).

The December 12 SP17 F16 cohort selection uses a `4 × M` grid and
the original FP32 accumulation order for K10240/N4 at decode rows
2–8. Exact synthetic output words and both original-model C8 ABBA
comparisons pass. With eight different prompts, the slowest candidate
still beats the fastest control by 6.00% Q2 and 4.93% Q4. The normal
build selects the leaf without an override. The two original-model
C1 checks and both automatic C8 CUDA traces match all 576 output IDs.
This closes the narrow F16 selection item. Combined SP17 release-policy
and wider SP16/SP18 qualification remain open.
[Source and replay](PROGRESS.md#december-12--select-the-exact-spark-f16-cohort-decode-path).

The December 10 SP17 exact F32 decode candidate retains bit-exact router
and joined GDN operands in a compact sidecar when the original F32 bits
are representable. It uses the memory and dispatch contracts shared by
bench and server. In a same-source original-Q2 PP2048/TG32 C1 AR ABBA,
TG improves 28.534 → 29.046 tok/s (+1.80%) and PP changes 2343.16 →
2331.89 tok/s (−0.48%). All 128 IDs match. The GPU full-array oracle
and a separate executed-kernel trace pass. The four original-Q2 quality
prompts preserve the native reference's 1,513 IDs, finish conditions and
existing task limitations. The constrained host fallback preserves all
32 tested IDs and the prepared GDN prefill. Device-cap planning retains
the original F32 route with insufficient headroom for the sidecar. At
55,114 MiB the sidecar fits by itself but leaves too little workspace
for a forward that succeeds with original F32. The 55,202 MiB control
restores the same output with the compact view. The workspace reclaim fix
preserves the successful raw forward at 55,114 MiB and retains compact
dispatch at 55,202 MiB. On the combined build, same-source fixed2048 C1
ABBA improves TG from 28.390 to 29.041 tok/s (+2.29%) with exact output
IDs and all four retained quality cases preserved. The Spark release preset
selects the cache for original Q2 C1. The rebuilt preset repeats the native
fixed2048 comparison at 2386.49 → 2374.31 PP and 29.213 → 28.940 TG with
four samples per arm and exact output IDs. The wider qualification remains open.
[Source and evidence](PROGRESS.md#december-10--exact-f32-decode-views-for-the-spark-q2-router-and-gdn).
[Workspace correction and paired evidence](PROGRESS.md#december-10--give-mandatory-spark-workspace-priority-over-the-exact-fp32-cache).

SP17 also restores the native original-F16 HC injection prefill leaf from
`7282c21ff` at M2048/N4/K10240. Original Q2 fixed2048 ABBA passes its
timing and exact outputs gates with +0.78% median PP. The separate
natural-stop quality replay matches all 1,513 retained output IDs. The
release preset selects the measured prefill leaf.
[Source and evidence](PROGRESS.md#december-10--restore-native-f16-hc-injection-on-spark).

The release preset also selects parallel HC write and normalization
at M2048 prefill. The original-Q2 ABBA improves median PP by 0.81% with
exact output IDs and stable TG. The same candidate matches all 1,513
IDs across the four retained native quality cases.
[Source and evidence](PROGRESS.md#december-10--restore-parallel-hc-write-and-normalization-on-spark).

A separate native-versus-integrated fixed-2K repeat uses four unprofiled
samples per arm with original Antirez Q2. Native and integrated medians
are 2398.05 and 2372.27 PP, 29.144 and 28.482 TG, with exact output IDs in
all eight runs. Keep the decode gap open alongside the workspace gate.
[Protocol and evidence](PROGRESS.md#december-10--repeat-the-native-spark-fixed-2k-comparison).

The guarded release trace confirms 96 individual shared Q8 gate/up calls.
Against the retained joined design, gate/up and SwiGLU take 17.368 ms in
the preset and 13.486 ms in the native trace including its 96 device copies.
Shared down takes 10.342 and 6.742 ms respectively. Fixed2048 attribution
keeps the joined candidate and the shared-down specialization independent.
[Device activities and limits](PROGRESS.md#december-10--account-for-the-native-shared-q8-pair-copies-on-spark).

The isolated joined Q8 gate/up leaf uses direct input and activation loans.
Its fixed-operand CUDA fixture matches the staged control, preserves the
historical cuBLAS kernel selection, and verifies graph replay and the sticky
guard. The C17 runtime now binds it in an opt-in build. Original Q2 at fixed
2048 verifies resident and transient execution with identical output IDs and
successful replacement after pressure. The same-source four-pair comparison
gains 0.85% median PP with stable TG. A single −0.05% PP pair falls outside
the frozen repeat criterion. The joined candidate remains opt-in.
[Component qualification](PROGRESS.md#december-10--qualify-direct-cuda-loans-for-the-joined-spark-q8-pair).
[Runtime, memory boundary and paired rates](PROGRESS.md#december-11--bind-the-joined-spark-q8-pair-to-the-c17-runtime).

The fixed M2048/N2560/K640 shared-down projection now has an independent
packed Q8 candidate. The GPU fixture matches the original path across the
entire BF16 output. The original-Q2 device trace selects it in all 48
layers, matches all 32 output IDs and accounts for 6.947 ms of shared-down
device time. The previous joined-pair trace accounts for 11.008 ms on the
general path. With joined gate/up enabled in both arms, the unprofiled
comparison passes the prescribed timing gate with a +0.17% median PP change,
a −0.19% median TG change and exact IDs in all eight runs. Keep the scope of
the result to original Q2 C1 at fixed 2K. The candidate remains opt-in.
[Build, fixture, original-model trace and paired rates](PROGRESS.md#december-11--restore-packed-q8-shared-down-at-fixed-2k-on-spark).

The historical SP12 experiments and the G01 original-weight recovery
use different precision policies. The shared policy inherited from
`b4e6d6e84` defaults to zero FP8 staging budget and rejects requests for
lossy staging of original Q8 weights. The December 11 host check reiterates
that policy in the combined branch. Keep SP12's historical measurements and
partial status. A profile that starts from native FP8 weights requires its
own identity and qualification.

The combined original-Q2 candidate and the retained native public bench
complete their matched fixed-2K C1 comparison. Median PP is 2,410.07 native
and 2,409.57 combined. Median TG is 29.153 native and 28.968 combined. These
rates pass the frozen C1 bounds. The measured decode rate is lower in all
four pairs. All 256 timed IDs and the 1,513 IDs in the four paired quality
responses match. The existing task limitations are also reproduced. Long
contexts, cohort behavior and Q4 qualification remain open.
[Matched runs and quality](PROGRESS.md#december-11--restore-packed-q8-shared-down-at-fixed-2k-on-spark).

The latest default `3f483474d` and the retained native `7382bac21` also
match all 2,259 IDs on the four original SP16 cases with a 1,024-token cap.
All earlier streams are exact prefixes. The ring still truncates, the
library completes at 746 with a shared ordering error, the forecast
passes, and the quote-only output stops before the rewrite. The current
paired evidence supports scoped non-regression while those absolute
quality limits remain open.
[Expanded-cap evidence](PROGRESS.md#december-11--recheck-the-retained-sp16-prompts-above-the-old-cap).

SP18's original-Q4 C1 walk at `3f483474d` completes through 65,536
physical tokens. A platform thermal trip ends the later extension.
The cooled, separately admitted 131,072-token cold request completes at
387.61 PP and 24.24 TG tok/s with finite logits and 128 IDs. This uses
whole-prompt timing. The incremental 128K point, 256K and long-context
cohorts remain open.
[Q4 measurements and retirement](PROGRESS.md#december-11--qualify-cold-original-q4-at-128k-on-spark).

A later paced shared-core Q4 C1 walk reaches 262,015 tokens with zero
prefix replay. The `b0e99e683` repeat preserves all four streams and
raises incremental PP at the final frontier from 373.36 to 393.76
tok/s. AR TG moves from 23.77 to 23.30 tok/s. There is one sample
per build at each frontier.
[Paced repeat](PROGRESS.md#december-11--repeat-the-paced-spark-q4-walk-with-the-current-default).
The original Q2/Q4 cold cohort campaign reaches C2/C4/C8
on both checkpoints. Q2 matches all 14 archived outputs. Q4 C4 at 16K
has a peer divergence at index 81, and Q4 C8 at 8K agrees across peers
while differing at index 99 from archived C1. SP18 stays open pending
the numeric diagnosis and integrated acceptance.
[Long-cohort evidence](PROGRESS.md#december-11--qualify-original-q2q4-long-context-cohort-execution).

The first-decode replay on the same Q4 16K history reproduces the prior BF16
logit hashes. The first changed residual is after recurrent layer 10 (zero-based),
at 530 of 10,240 BF16 words. The width-one control remains exact. The layer-0
GDN projection has one changed BF16 word, and its residual is still exact.
[Matched stage witness](PROGRESS.md#december-11--resolve-the-first-q4-c4-residual-drift-to-layer-10).
The focused layer-10 replay localizes its first change to the GDN Q8 output
projection at two BF16 words. Its recurrent outputs and all ordered expert
IDs and weights at that layer match. A private device comparison reuses
the C1 DS4 reduction in the exact cohort shape. It restores all 66 first
decode cuts and all 512 C4 output IDs to the matched C1 values. SP18
remains open for integrated numerical and performance acceptance.
[Matched intervention](PROGRESS.md#december-11--recover-q4-cohort-parity-with-the-c1-gdn-reduction).

The integrated public bench at `e059f4d7e` restores all 512 Q4 C4
output IDs at 16K and preserves all 1,024 Q2 C8 IDs at 32K. The
earlier diagnostic bridge also verifies Q4 C8 at 8K and Q2 C4 at
64K. The CUDA operand oracle passes widths 2–8, and the original
fixed2048 guard passes both Q2 cohorts and Q4 C8. The first Q4 C1
comparison has a slow initial candidate. A reversed-order run with
resident weights gives 459.787 → 460.081 PP and 25.980 → 25.961 TG,
within the frozen limits. The same integrated `e059f4d7e` C2 receipt
compares the original Q4 at physical 32K and original Q2 at physical
128K against same-build C1. Every one of the 768 emitted IDs matches
its corresponding C1 history. Per-user median PP/TG at C2 is
449.93/14.98 for Q4 and 1,960.82/15.63 for Q2. Both cohorts reach two
rows, and the independent review verifies 37 files. The corresponding
C1 rates are 451.81/24.80 and 2,042.31/26.72. This is a fixed-depth
compatibility observation on the integrated GDN build. It leaves the
remaining SP16–SP18 qualification open.
[Integrated replay](PROGRESS.md#december-11--retest-q4-c4-and-q2-c8-with-the-integrated-gdn-selector).

The December 12 normal `c469cfd5f` build extends the original Q2 replay
to C4 at 131,072 physical tokens and C2 at 262,015. Both reach the full
requested decode width. All 768 IDs match two archived C1 walks on the
same physical histories. Median per-user PP/TG is 1,966.69/11.95 and
1,632.77/15.30, with sampled CUDA peaks of 67,679 MiB and 68,193 MiB.
Each rate comes from one cold cohort. Both cases and independent release
pass. The remaining SP16–SP18 qualification stays open.
[Deep cohort replay](PROGRESS.md#december-12--qualify-two-deeper-original-q2-cohorts).

The later `b0e99e683` aligned default retains exact C1 and C8 output
on Q4 at physical 8K and Q2 at physical 32K. Both cohorts select eight
decode rows. Median per-user PP/TG at C8 is 483.51/7.39 and
2,249.14/8.39 with 2,304 matching output IDs and 36 independently checked
files. A matched Q4 8K C8 ABBA repeat measures 455.84 → 486.14 PP
and 8.053 → 7.954 TG per user. Whole-request aggregate tok/s including
prefill rises 6.384 → 6.757, and all 4,096 output IDs match. The small
TG drop is still unattributed. [Current default evidence](PROGRESS.md#december-11--verify-c8-on-the-current-spark-aligned-default) ·
[Matched repeat and scope](PROGRESS.md#december-11--preserve-the-incomplete-spark-q4-c8-comparison).

The same-binary Q4 8K C8 comparison on `b0e99e683` isolates the
aligned gate/up transport. Per-user PP improves from 439.94 to 488.25
tok/s and per-user TG is 7.998 with the opt-out and 8.018 with the
default. All 4,096 output IDs and the decode batch counts match.
Whole-request aggregate TG improves from 6.180 to 6.783 tok/s.
[Same-binary comparison](PROGRESS.md#december-11--isolate-the-spark-q4-gateup-transport-at-c8).

The December 11 `c469cfd5f` normal build restores the measured direct
Q4 C1 decode route. The fixed PP2048/chunk2048/TG32 comparison gains
1.04–1.12% TG with exact IDs and logit hashes. The SP18 paced replay at
the four retained frontiers through 262,015 tokens preserves 512 IDs
and zero replay. At the final frontier PP/TG are 393.71/23.53 tok/s.
That is one sample per build and frontier. The three original-Q4 C1
HTTP tasks also pass with 119 exact output IDs. These results cover the
stated original-Q4 scopes. The SP16, SP17 and SP18 checkboxes retain
their broader acceptance requirements.
[Fixed-2K qualification](PROGRESS.md#december-11--qualify-the-normal-spark-original-q4-c1-decode-build) ·
[Paced replay](PROGRESS.md#december-11--verify-restored-spark-q4-decode-through-256k) ·
[HTTP task replay](PROGRESS.md#december-11--verify-restored-spark-q4-decode-on-cold-http-requests).

The same build reaches eight decode rows on original Q4 AR with 16,384
physical tokens per user. All 1,024 C8 output IDs agree with the new
same-build C1 control and the earlier C1 reference. The one C8 sample
has median per-user PP/TG 487.28/7.82 and aggregate end-to-end TG 3.58
tok/s. Wider Q4 cohort depths and the remaining SP16–SP18 gates are
open. [Gated C1 and C8 replay](PROGRESS.md#december-12--qualify-original-q4-c8-against-same-build-c1-at-16k).

The original Q4 C2 cohorts reach 131,072 and 262,015 physical tokens per
user. Both streams at each depth match the same-build paced C1
reference. Per-user PP/TG is 470.18/14.28 and 440.76/13.83 tok/s,
respectively, from one cold cohort per depth. The corresponding peak
CUDA memory is 88,082 and 92,563 MiB. At 262,015 tokens, whole-request
aggregate output is 0.21 tok/s, TTFT is 1,173.92–1,189.00 s and peak
platform temperature is 84.9 °C.
[Gated 128K C2 replay](PROGRESS.md#december-12--qualify-original-q4-c2-at-128k) ·
[Gated 256K C2 replay](PROGRESS.md#december-12--qualify-original-q4-c2-at-256k).

At 128K C4, the keeper retires the cold original-Q4 workload on the
85.0 °C platform limit. Two ACPI sensors reach the limit. The keeper
exits 125, the independent release passes and the cohort produces no
completed throughput or parity result. The C4 cell stays open.
[Stop and release](PROGRESS.md#december-12--retire-original-q4-c4-at-128k-on-the-thermal-guard).

Original Q2 reaches C8 at 131,072 physical tokens per user on the normal
`ca0b4c1a1` build. The median per-user PP/TG are 1,958.22/7.67 tok/s,
aggregate decode service is 59.33 tok/s and end-to-end output is 1.85 tok/s.
All 1,024 IDs match the same-build C1. The platform peaks at 83.9 °C and
CUDA usage at 78,257 MiB. This qualifies one cold C1/C8 comparison at
128K. SP18 retains its remaining deep-cohort requirements.
[Matched original Q2 replay](PROGRESS.md#december-12--qualify-matched-original-spark-q2-c1-and-c8-at-128k).

The SP18 memory screen reuses the loaded-weight and scratch allowances
from the admitted Q2 deep C4 and Q4 16K C8 plans. It scales only the
retained arena estimate by session count at each `prompt + 128 + 1`
capacity. The same 100 GiB planning screen bounds subsequent clean
comparisons.

| Model | Physical prompt per user | C2 estimate (GiB) | C4 estimate (GiB) | C8 estimate (GiB) |
|---|---:|---:|---:|---:|
| Q2 | 131,072 | 62.86 | 70.81 | 86.71 |
| Q2 | 262,015 | 67.32 | 79.73 | 104.56 |
| Q4 | 131,072 | 86.76 | 94.71 | 110.61 |
| Q4 | 262,015 | 91.22 | 103.64 | 128.47 |

These are capacity estimates from existing allowances. Live
loader, transient memory, temperature and output checks remain
part of each admitted shape. Run `python3 replay.py` from
`evidence/g01-spark-sp18-cohort-capacity-replay-20261212-r1/`.

The December 12 original-Q2 `ca0b4c1a1` checkpoints reach C8 at
131,072 physical tokens and C4 at 262,015. The cohorts match all
1,024 and 512 IDs against their same-build C1 and retained references.
Their decode-service rates are 59.33 and 44.79 tok/s. End-to-end rates
including all cold prompts are 1.85 and 0.78 tok/s. The native JSON,
CSV, SVG and PNG exports and independent releases are retained.
[256K proof and replay](PROGRESS.md#december-12--qualify-matched-original-spark-q2-c1-and-c4-at-256k).
The reference deployment on `.156` served R23 during those measurements.
The data come from qualification on `.158`. SP18 remains open.

The December 12 SP17 Q4 default check selects grouped routed prefill for
partial chunks from 1,024 to 2,047 rows in `162ab9784`. The normal build
confirms the reached path at 1,024 and 7,676 physical prompt tokens with
chunk2048 in both ABBA pairs. The 7,676-token pairs gain 48.65% and 49.23%
whole-prompt PP, and all 2,048 measured IDs and logit hashes match the
opt-in reference. This qualifies the scoped automatic Q4 selection.
[Paired evidence](development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-grouped-prefill-at-partial-chunks).

SP16 residual work now includes the imported DS4 GDN scan candidate, wired
through the common prefill entry with existing loans. Source mapping and the
8/9-row fixture boundary are recorded in [PROGRESS](PROGRESS.md#sp16-residual-gdn-scan-import--october-14-2026).
The same scan is now connected to decode as a separately selectable internal
candidate, with planner-owned Q/Y and serial fault handling. At R21 both candidates
were OFF; R38 subsequently promoted decode only. R21 now passes the combined CUDA build and28 GDN GPU
numerical cases; model/performance acceptance still does not close SP16.
Their linked variants are exposed by both benchmark clients and included in
the executor cache identity; changing a candidate cannot reuse an old-policy
prefix silently. Host policy separation and GDN operator qualification pass;
original-model qualification remains open: r22 still fails the initial C1
prefill with a dense-loan validation error. The validator now identifies the
operand, geometry and extent so the remaining binding defect can be localized;
no C2/C4/C8 or throughput acceptance follows from r22.
R23 identifies an absent loan in generic pre-binding validation. The common
dense bridge now distinguishes operand validation from workspace-bound cuBLAS
validation/enqueue; the host regression fails before and passes after the fix,
also under ASan/UBSan. R24 confirms C1 original-model2048+32 with actual cuBLAS
dispatch and stable graphs. C2 now fails `invalid_decode_frontier`; C4/C8 and
combined quality/performance remain open. Its cold PP657.124/TG28.045 sample
is functional evidence, not an accepted speed comparison.
R25/R26 identify that shared-core error handling masked the backend batch
failure by validating untouched outputs. The core now preserves that error
and fails all selected rows without publication; the host regression and
sanitizers pass. R27 localizes the backend failure to serial tiled-QSA descriptors restored for
a cohort. A dedicated immutable2/4/8-slot decode snapshot now preserves packed
policies with untiled cohort geometry; host restore checks and sanitizers pass,
while corrected original-model C2/C4/C8 remain pending. R28 passes
that QSA admission but fails PLE device-span validation: workspace binding was
updating the serial copy instead of the consumed cohort descriptor. Runtime
now binds the cohort copy throughout admission and stage rebinding; both host
workspace fixtures pass normally and with ASan/UBSan (LSan unavailable under
sandbox ptrace). R29 now passes PLE after removing redundant binds of nonempty workspace
loans, then rejects GDN enclosing-operand overlap. CUDA build and two host
workspace fixtures (normal/ASan/UBSan) pass. Review shared-arena lifetimes and
the GDN alias contract before the next GPU run. R30 confirms the fix for an
exact duplicate of shared MoE/GDN Q8 scratch; partial-overlap refusal remains
covered by host fixtures. C2 proceeds to `Invalid GDN cycle layer loan`, so
cycle lifecycle/loan integration remains open. Host reproduction identifies
whole-decoder preflight incorrectly using next-only layer loans. A separate
read-only layer-inspection API now handles future/submitted layers while
execution retains strict next-layer order. Four normal and sanitizer cycle
fixtures pass. R31 confirms passage of GDN preflight, then fails canonical
QSA storage validation. The cohort State binder now copies stream-zero K/V,
scales, index keys and pooled loans into all primitive descriptors; the host
regression fails before and passes after, including ASan/UBSan. GPU confirmation
of that binding remains pending. Source review also found the QSA pooling
status loan admitted only one U32 instead of one per stream. Planner/binder
now reserve rows*4 bytes before tables are attached; both workspace fixtures
pass normally and with ASan/UBSan. R32 passes those QSA checks, then reaches a PLE phase mismatch:
bootstrap selected PREFILL for multiple rows and cohort binding omitted the
DECODE assignment. The staged binder now sets the phase; host red/green and
ASan/UBSan pass. R33 reaches sampling after forward/acceptance, then rejects
State READY versus post-commit IDLE. Sampling now requires retired IDLE,
zero pending rows and matching owner/generation. The existing acceptance
fixture passes; the changed runtime guard awaits GPU confirmation. C2/C4/C8
now complete in R34 on the original model:32 steps per session, identical
peer IDs/frontier hashes and identical IDs across widths. Cold aggregate TG
33.113/58.622/82.006 tok/s is functional evidence, not the49 TG C1 target.
The prior C1 differs from index2 despite the same prefill hash; quality and
current long-context acceptance remain open. SP18 stays open.

R35 combined C1 acceptance evidence (source41c33720): fixed2048/chunk2048,
KV8/TG256, one warmup and three measured trials per arm. Candidate GDN PP/TG,
cuBLAS PP and HC writeback yield median PP727.339/TG27.689 versus selected
control PP1123.564/TG26.070: PP−35.27%, TG+6.21%. Every256-token sequence
matches within and across arms, but logits hashes differ. Preserve the decode
candidates; do not promote this combined prefill policy. This is a combined
end-to-end result, not attribution to any single kernel. R36 now measures that phase-separated configuration: retained prefill plus
DS4 GDN decode and HC writeback for1..8 rows. Median PP1120.570/TG27.683
versus control1119.549/26.036: PP+0.09%, TG+6.33%, all256 IDs and prefill
logits hashes equal. HC selection is row-based, so short prefill tails remain
a separate acceptance case. Broader quality/default acceptance remains open. R37 cannot close quality:
raw tokenization split chat markers and truncated all four retained prompts.
The bench now accepts exact diagnostic `--prompt-ids`; corrected GPU quality
acceptance remains pending, with the invalid R37 evidence preserved. SP11/12/16/17 acceptance scopes remain distinct; no checkbox closes.
Evidence: `evidence/qwen38-ds4-c1-combined-20261014-r35/analysis.json` and native
CSV/SVG/PNG report. The native report now accepts sample-bound execution-profile
events; these diagnostics do not substitute for numerical validation.

R38 closes the bounded quality comparison for the R36 decode pair: all
physical prompt IDs match the retained originals and all512 output IDs match
candidate/control for each of four cases. Task limitations remain shared
(two truncations, partial librarian answer, memo rewrite omitted). Combined
with R36, fresh builds now select GDN GGUF decode and HC rows1..8 automatically;
previous prefill is retained. Explicit CMake cache overrides remain diagnostic.
SP16/17 stay open for their broader scope; no performance target is lowered.

R39 updates section attribution for the selected R36/R38 paths: wall36.649,
GPU union35.599 and outside1.050 ms/token; GDN joined Q86.798, MoE7.885,
HC mix/down5.959, head Q82.857 and QSA joint1.928. GDN scan0.584. This is a
single instrumented profile, not a speed comparison. Prioritize selected Q8
staging and dominant weight feeding; broad matvec/source-tile regressions remain
retained and must not be retested unchanged. Prefill still spends998.435 ms
in IQ2 gate/up and185.853 in Q2 down for2048 tokens. See R39 analysis.

R40 implements and qualifies paired independent K32 staging inside the selected
Q8 kernel: original scales and FMA order, two groups per stage, odd-group/raw/
prefill fallbacks retained. Both CUDA oracle suites pass; fixed2048 full-model
comparison preserves all IDs and both frontier hashes but TG27.820→27.731
(−0.32%) shows no benefit. PP1120.160→1125.082 is an unchanged-path variation.
The candidate remains diagnostic OFF; earlier GDN/HC defaults remain selected.
No SP checkbox or target changes. See R40 analysis and SP07 progress record.

Historical corrected-GDN profile (same fixed2K geometry, prior selected paths): decode38.938 ms/token
wall,37.802 ms GPU-event union,1.136 ms outside. Largest sections: Q8 GDN
input6.778, routed/shared MoE7.752, HC projections5.939 ms/token; prefill expert
gate/up+down1196.641 ms/2048. Prioritize those numerical sections; graph halves
already retain2 captures/253 replays with zero invalidations. See the
[corrected comparison/profile](PROGRESS.md#sp09sp16-corrected-model-shared-q8-comparison-and-section-profile--october-13-2026).

Owner measurement priority (2026-10-13): use a fixed2048-token physical
prompt and chunk2048 exclusively for performance gain comparisons. Complete implementation through SP18 before the overall comparison, following
the later owner instruction. Previous8K results remain historical evidence,
not fixed2K comparisons. The existing SP18 context/cohort acceptance scope is
preserved; no task identifiers or performance targets change.

Execution order: SP01, then SP02–SP06 (dominant experts); SP07–SP11 (dense,
joint and native/HC work); SP12–SP14 (finish the phase-specific candidate and
runtime gaps); SP16–SP18 (integrated acceptance, defaults and scale). If SP01
finds repeated graph recapture dominates the current binary, advance SP13
without inventing another task. Batch builds and focused validation at these
boundaries; do not run the full benchmark after every file. A block closes
only with its concrete implementation and stated evidence, not a source-copy
count. If the final result still misses the owner's target, retain that gap
explicitly and investigate measured residuals rather than declaring completion.

Worktree [AGENTS.md](../AGENTS.md#qwen38-antirez-on-dgx-spark--owner-direction-2026-10-12)
records these rules for subsequent sessions.

The original-GGUF client now carries explicit PREFILL/DECODE mode from its
C17 runtime through48 layers, PLE, dense/expert dispatch and final head.
Q8 prefill uses an unsplit K chain at any row count; decode retains split-K
and eligible clusters. A final one-token prefill chunk remains prefill and
bypasses decode capture. Numerical GPU checks and an original-model2048+1/TG4
functional run pass; original-reference quality and phase-specific performance
remain separate gates. A confirmed gain in either phase selects only that
phase's optimized path, keeping the other qualified baseline. See the current
[implementation and qualification record](PROGRESS.md#dgx-spark-antirez-qwen38-path--october-12-2026).
Decode now also retains F32 routed/shared down outputs through the ordered
eleven-slot HC sum, rounds the branch once and applies one BF16 residual FMA.
Its16 independent source-CUDA comparisons pass within42 HC GPU cases, as does
the2048+1/TG4 functional model transition. Prefill retains the preceding BF16
down storage. The subsequent HC ABI3 correction adopts the source eleven-slot
combination and BF16 residual FMA for prefill too. All42 plain/fused cases now
compare against the generic Spark CUDA kernel; changed prefill rounding changes
the functional checkpoint IDs. Neither component correctness nor the functional pass
qualifies a PP/TG gain or original-reference model quality.
The next expert-decode increment adapts source N32 warp units, two register
stages and direct paired epilogues to original IQ2/Q2 blocks. It removes the
padded activation/raw-block/output shared staging while preserving all four
prefill numerical bodies. Phase-specific GPU oracles, odd/two-byte alignments,
a65535-row grid-stride/invalid-ID fixture and the2048+1/TG4 checkpoint pass.
PTX confirms no shared staging instructions or local spills; compiled static
shared allocation remains1024 bytes per new entry. The subsequent optional
grouped16 decode adapts source route-item/quad mapping and exact-kernel
occupancy capacities, prepared once by the C runtime before capture. It is
selected with `--expert-decode grouped`; direct decode remains the default.
All23 grouped/direct comparisons are bitwise equal and the2048+1/TG4 checkpoint
preserves all four preceding IDs. Prefill's four bodies remain byte-identical.
Grouped kernel resources are128/142/179 registers for IQ2/Q2/fused gate/up,
with8/0/0 stack bytes, zero local bytes and1024 static shared bytes. No shared
staging or local-memory instructions appear in the collected PTX.
This is numerical/functional qualification, without a decode-speed claim.

Eligible dense Q8 decode now adapts four K32 asynchronous stages and direct
register/ordered-cluster epilogues. Each original34-byte group has an aligned
32-byte asynchronous bulk copy and one bounded F16 header/tail read through
transient shared padding; resident weights are unchanged. The21 new-path and
24 retained-local-fallback comparisons are bitwise exact, as are cluster/
buffered cases including graph replay. Prefill retains its previous path.
At that checkpoint source16/32/64 row and split policy remained open. BM16 reports zero
stack; BM128 reports8/16 stack bytes, with zero reported LOCAL bytes. This
increment qualifies functionality, without a phase-specific speed claim.
The subsequent Q8 ABI6 adaptation closes runtime row/split policy: a caller
workspace selects source BM16/32/64, target160 column CTAs/minimum eight K32
groups per slice and N2560/K6144 split8. All three row tiles support clusters
and ordered buffered fallback. Runtime unsplit Q8 shapes borrow a four-byte
marker to select source policy; the no-loan API retains its local compatibility
path. All648 original-planner comparisons,61 independent decode checks and
104 cluster/buffered cases pass. Prefill is unchanged. The model transition
passes with a changed final ID after split-order adaptation. Original-reference
quality and phase-specific speed acceptance remain separate gates.
The shared Q8 expert now optionally joins the IQ2 gate/up/SwiGLU and Q2 down
route launches. `--shared-experts separate|prefill|decode|both` selects each
phase independently; default separate retains the preceding shared dispatch.
All24 heterogeneous phase oracles and routed bitwise comparisons pass, as
does the original-model2048+1/TG4 case with both phases selected. Prefill uses
swizzled register MMA and two encoded K64 stages; decode uses N32 warp units,
two register stages and native-scale K32 dot/FMA. It removes five separate
shared calls when active, without repacking the resident Q8 weights. New
decode resource costs and deliberately changed shared accumulation order are
recorded in PROGRESS; numerical success alone does not select a phase for speed.

The reference branch `feature/dgx-spark` starts from `develop` and incorporates
qualified checkpoint `07427b1`. Its owned C17/CUDA text engine executes all 48
original layers through the shared session/generation/physical-token benchmark
path. The
[latest complete-model comparison](DGX-HC-FUSION.md) qualifies small-row HC
fusion but establishes no throughput gain. GPU sampling, graph replay, native
batching and tokenizer/production HTTP binding remain; HTTP still uses the
transitional Gufo provider. This engine is the implementation reference for the
Qwen3.8 Spark path. This branch now has a bounded read-only C17 GGUF header and
tensor reader plus a Q2 profile catalogue for the 48 autoregressive layers.
The catalogue checks the Antirez Q2 metadata, layer schedule, hyper-connection
inject tensors, routed IQ2_XXS/Q2_K geometries, QSA/GDN roles and PLE descriptor
while leaving payloads encoded and the 102 GB BF16 PLE table file-backed. It
also validates the 256K context, RMS epsilon and RoPE base. It exposes typed
device views carrying each tensor's GGUF format and dimensions through LIE's
shared pinned source/direct-reader path. The CUDA weight owner plans and uploads
selected AR tensors in their original encodings through the existing two-slot
O_DIRECT/fallback flow. Dense Q8_0 matrices remain Q8_0; F32/F16/BF16 auxiliary
tensors and HC injection remain in their source formats. Q2 applies only to the
routed IQ2_XXS/Q2_K experts, and the binder rejects those expert formats on
dense operands. A transactional binder maps resident views into all 48
preallocated HC/GDN/QSA/MoE descriptors and PLE Q8_0 key/value projections plus
its BF16 convolution weight only after the whole schedule and encoding map
validates. GDN convolution/norm are bound as BF16 and recurrent vectors as
F32, matching the existing GDN validator. HC mixer formats remain
model-declared exceptions; all five active QSA projections require Q8_0.
The weight owner now classifies TensorFold cscale from all 48 attention HC
norms and uploads the resulting F32 gamma values in a separately budgeted arena.
The binder supplies derived HC/head/QSA/PLE gamma views while retaining original
encoded weights. Workspaces remain caller setup. A direct Q8_0 CUDA
matmul and a typed Q8_0/BF16 projection bridge now consume the resident bytes
without affine4/Q2 repacking. The Q8_0 kernel now retains its four-row small-M
path and selects a sixteen-row tile for M>=16 to reuse decoded weights across
larger prefill batches. Its CUDA parity test passed on `.158` for M=1/4/15/16/17/33,
odd output width, and both F32/BF16 results against an integer oracle. This is
synthetic operator correctness only. Full-model Q2 forwards now run on Spark at
2K/32, 8K/32 and 64K/1 (including a 64K prompt with 256K cache capacity), but
one sample per configuration does not qualify numerical parity or stable
comparative PP/TG performance.
Small-row HC decode now has its own Qwen path: it fuses norm/down and up/mix
while reading dense Q8_0 weights in place and retaining optional F16 injection.
Other valid HC formats and larger row windows keep the separate operators. Its
isolated CUDA test now builds and passes on Spark (NVCC 13.0.88, SM 12.1), with
exact synthetic output parity for injected and no-injection cases. This does
not qualify full-model numerics or performance.
The shared
state/cache implementation now accepts the validated 48-layer schedule and
256K context through model-specific planning and create calls, including
dynamic attention-cache growth. A direct Q2 expert projection primitive now
reads original IQ2_XXS/Q2_K block bytes through a typed tensor view; its C17
contract checks extents, spans, and aliasing, and its CUDA path flags invalid
expert IDs before results can be published. The IQ2 codebook is from the
hash-verified upstream GGML file recorded in `third_party/gufo-source.json`.
The dense bridge also dispatches F16/F32 auxiliaries directly in their source
formats and accepts rank-one vectors such as the separate shared router. The
router path projects the 512 routed logits and separate shared logit, packs
them in model order, and invokes LIE's deterministic top-10 plus shared-sigmoid
selector through a dedicated CUDA target. The Qwen4Exp FFN subgraph now
composes typed HC norm/down/inject/up/mix readout, Q8_0 routing and shared
projections, fused routed IQ2_XXS gate/up plus BF16 SwiGLU, per-route Q2_K down,
shared-slot packing and grouped HC write-back. Routed gate/up and down now
compute four output rows per CTA while reusing the input activation; this
reduces launch-grid rows fourfold without repacking the original expert bytes.
For multi-row prefill, a grouped route map is now shared by the IQ2_XXS gate/up
and Q2_K down kernels; each CTA reuses a decoded weight across four routes and
restores their original route positions. Single-row decode keeps the direct
path. Host contracts cover route-map scratch and launch geometry. The CUDA
candidate is included in the successfully compiled Spark runtime closure. Its
dedicated grouped-versus-direct GPU test now passes on `.158` (1/1), with
bit-identical synthetic IQ2_XXS gate/up and Q2_K down outputs. This checks
isolated operators, not a full model forward, and claims no speedup. The readout
consumes original
source encodings. Prefill retains all11 BF16 down outputs and the preceding
Metal-derived rounding boundaries for routed sum, shared sigmoid/product,
branch, injection product and residual add before producing ordered PSS groups.
Explicit decode instead retains F32 routed/shared down outputs, combines all11
route weights with ordered F32 FMAs, rounds once and uses the source CUDA BF16
residual FMA. This phase-specific path is selected through HC grouped ABI2.
The C17 enqueue path uses caller-owned workspaces with checked cross-stage
aliases on one stream. A recurrent GDN
subgraph now binds the four separate dense projections, packs their BF16 rows into the
TensorFold GDN input layout, runs the existing CUDA GDN chain, and applies the
source-typed output projection. The dense Q8_0 weights remain encoded Q8_0;
the subgraph accepts only the BF16 convolution/norm and F32 recurrent vectors
consumed by the existing GDN kernels. A state-window binder now attaches the
active shared-state ticket's recurrent/conv ping-pong banks, sparse KV/index
cache planes and PLE tail banks to the 48-layer descriptors, and sets context,
row count and GDN decode/prefill mode for that window. The binding is staged
and commits only after the ticket, state geometry and every cache extent pass.
A single-branch HC write-back now applies the same
BF16 injection/residual boundaries and ordered PSS sums to recurrent or
attention outputs. A C17 recurrent-layer entry point now composes attention HC
readout, GDN, single-branch write-back and the complete FFN subgraph for the
36-layer recurrent schedule. A QSA attention branch now projects the five
separate Q8_0 matrices, packs their BF16 rows into TensorFold's 13,952-column
layout, and composes preparation, block pooling/scoring, selection, attention,
gate and the Q8_0 output projection. Long prompts use the retained 256-row QSA
windows and compact attention partials from the Spark path. A C17 layer wrapper
now composes HC readout -> QSA attention -> guarded single-branch HC write-back
-> the full FFN/MoE subgraph, carrying the attention gate fault as sticky status
through both HC write-backs. A C17 decoder scheduler now validates and enqueues
the 36 recurrent and 12 QSA layer compositions in metadata order on one stream,
inserting the PLE subgraph before its metadata-declared layer. It enforces one
shared mutable H/PSS pair across all layers. The host contract fixture checks
layer order, PLE position and rejection of schedule, stream or PSS mismatches;
the original-weight binding fixture verifies all 48 recurrent/QSA mappings,
the Q8/Q2 split, exact GDN/PLE source formats and transactional refusal. These fixtures do
not run model math. A direct token lookup now reads Q8_0, F16, BF16 or
F32 rows in place and emits the BF16 four-stream activation without repacking
the table. The final HC readout reuses the same kernels with injection disabled,
then projects through the typed vocabulary matrix. A C17 forward composer binds
embedding and head weights from the loaded owner and submits embedding -> 48
layers/PLE -> finish; prefill may select the final row explicitly. A new C17
static graph initializer constructs the validated 36 recurrent + 12 QSA
per-layer descriptors and sizes persistent per-window storage. The device owner
still supplies launch geometry and binds weights, active state and transient
scratch through their existing owners.
The graph-storage owner now allocates the persistent device spans from one
shared CUDA arena, provides pinned host rows for the SSD PLE gather, and loads
the 32 RoPE frequencies using the original F64 power then F32 conversion.
Caller-owned pinned host buffers remain required for the PLE stage. The device
WORDS plane comes from the workspace arena with a lifetime spanning upload to
the scheduled PLE layer.
The state-bound helper plans physical IDs and submits the bounded SSD gather,
then binds a successful result to the forward descriptor only when its state
generation and row geometry match. The forward now queues
an OR of embedding, PLE, per-layer recurrent GDN, all MoE statuses and the
separate QSA gate statuses into one completion word for state sealing (98
sources for this profile). QSA gate status stays separate because the later
MoE kernel resets its own sticky word. Within each MoE, routed Q2 down now
accumulates faults into the gate/up sticky word instead of clearing it. The
state-bound submit binds/enqueues
and seals that result, or seals failed bind/enqueue attempts as cancelled work.
Its nonblocking poll discards failed windows and drives accepted state/cache
commit through completion. A C17 runtime owner now ties together dynamic state,
the graph-storage and workspace owners, asynchronous PLE gather, complete
forward and state commit. It exposes committed final logits or performs the
original BF16 GPU argmax and reads back only the winning index. It retries only
when the bounded PLE queue reports explicit backpressure and preserves SSD
callback errors. The recurrent GDN wrapper now ORs nonfinite
candidate recurrent state, convolution state, and the final output row into a
sticky word; the full-forward composer resets each recurrent status in stream
order before any model work. Host contracts cover reset ordering, workspace
growth, and queue backpressure. On 2026-10-11 the Spark runtime target and its
complete CUDA dependency closure compiled successfully; this is compile
evidence only. The isolated physical-token `synapse-lie-bench
--backend antirez-q2` executable now builds on Spark and its CLI help passes;
the Q2 checkpoint now passes the client's header-only profile gate at 256K.
The HC norm binder accepts TensorFold's flat `[hidden*streams]` source vector
as well as the equivalent grouped shape. A `--plan-only` mode emits the
validated memory plan and exits before reading weight payloads. The benchmark
now admits device plus host bytes against one combined budget when CUDA reports
an integrated device, keeps the two limits independent on discrete GPUs, and
passes only the remaining device headroom to the runtime workspace owner, so
scratch growth cannot reuse bytes already admitted for weights, state and host
staging on the shared pool. Resolved observed memory defaults are now carried
into runtime creation as well as planning, avoiding a zero-budget startup refusal
when the user omits explicit caps. The Spark plan-only runner returned exit 0,
but an SSH timeout during artifact collection leaves its
numeric JSON pending. No weights were loaded. On 2026-10-11 the first
exclusive-model performance trial attempted 2K physical prefill and 32 output
tokens at context 4096. Its memory plan passed, but resident weight startup
exited 3 because a borrowed, length-delimited GGUF tensor name reached a
NUL-terminated lookup. The lookup now recognizes its own catalogue pointer, and
a focused CTest passes locally in normal and ASan/UBSan builds; Spark rebuild and
the repeated model run remain pending. The supervisor retired the process group
and released its lease. Postflight was 39 C, 0% GPU utilization, no compute
clients, fans at step 0/12. No trial record or valid PP/TG result was produced.
See the [attempt receipt](../evidence/qwen38-antirez-dgxspark/qwen38-model-perf-smoke-20261011-r1/summary.txt).

Follow-up full-forward diagnostics: after fixing the router span, the r3
forward exposed a grouped-HC binding issue; commit `ce09bf05` fixes the 513-logit
workspace and readout aliases. r4 stopped before remote execution because SSH
timed out. r5 then built and passed the 2K prompt / 32-token context-4096 plan,
but exited 3 at QSA attention validation with `Invalid attention span`; no
inference trial or performance data was emitted. The model file's stat stayed
unchanged, owned processes were retired, and postflight observed 49.3 C and
fan step 3/12. The span validator now reports the failing field and byte
geometry. The exact r5 archive and command ledger are retained in
`evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r5/`. Full
forward and PP/TG results remain pending.

The r6 log identifies the cause: the tiled attention buffer covered 256 rows
(3 MiB), but the post-attention gate requires all 2048 rows (24 MiB). The
workspace now allocates that shared output slot using the full gate-input
extent; each attention tile writes into its own window. The focused decoder
workspace test passes in Debug and ASan/UBSan. r6 itself predates this fix and
is retained as a diagnostic failure, not a performance measurement. A new
full-forward smoke is still required before measuring PP/TG.

r7 confirms the full-row output fix passes validation and exposes the next
descriptor gap: tiled QSA score, selection and attention positions still
pointed at the static state cursor rather than tile control. The workspace
binder now retargets those per-tile stage positions while keeping preparation
and whole-cache pooling on the true state cursor. Debug and ASan/UBSan
workspace-binding tests pass; r7 stopped before inference output, so this is
not a performance result. The next full-forward smoke determines whether the
QSA branch now composes through the gate.

That smoke subsequently reached a series of final forward-only contract gaps:
the status combiner's CUDA source limit was 96 although the full graph submits
98 words; the runtime's typed argmax reducer omitted its required completion
guard; and active GDN rows were not copied into the nested GDN core descriptor.
The r18 run fixes the last binding and records a full model trial on `.158`
(2,048-token prefill, context capacity 4,096, 32 output tokens). CUDA build,
the memory plan, inference and result validation all exit 0. The single smoke
reports 59.83 prefill token/s and 10.43 decode token/s; it establishes a working
forward path, not a comparative benchmark or numerical qualification. The
[complete run receipt](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r18/summary.txt)
retains raw JSONL and supervisor observations. Longer contexts and reference
comparison remain open. The same validated binary then passed an 8K physical
prefill with 256K cache capacity, 2K chunks and 32 output tokens: 54.73 GB
integrated planned memory, 39.64 GB scratch headroom, 58.49 prefill token/s and
10.60 decode token/s. This is a capacity-plus-8K smoke, not a 256K-long prefill
or a comparative benchmark. See the [r19 receipt](../evidence/qwen38-antirez-dgxspark/qwen38-context-256k-prefill8k-20261011-r19/summary.txt).
The same binary also completed a physical 64K prefill at 256K capacity in
1120.38 s (58.49 token/s), with all 30-second fan/GPU monitoring checks clean;
the synthetic IDs and single cold sample do not establish quality or a stable
performance claim. This exercises 64K actual input rows, not just cache
capacity. The [r20 receipt](../evidence/qwen38-antirez-dgxspark/qwen38-context-256k-prefill64k-20261011-r20/summary.txt)
retains the inputs, raw timings and closure checks.

The PLE-overlap runtime's first full forward stopped before a trial because the
post-workspace state bind had left the vocabulary head borrowing an empty HC
normed span. Rebinding after workspace setup refreshed that alias. Corrected
r3 then completed the matched 2K/32 smoke and a physical 64K prefill at 256K
capacity. The 64K trial took 1060.72 s (61.78 token/s), versus r20's 1120.38 s
(58.49 token/s), an apparent 5.3% latency reduction in these individual runs.
The sample count is one per build, so this is a promising observation, not a
stable or causal performance result; numerical quality is also unqualified.
The [r3 64K receipt](../evidence/qwen38-antirez-dgxspark/ple-prefetch-overlap-model-r1/collected-64k-r1/qwen38-antirez-dgxspark/runs/qwen38-ple-prefetch-overlap-64k-20261011-r1/outcomes.txt)
and raw 2K receipt are retained with the source/build evidence. The unused
faulty r2 build was removed after that run (65,112,121 bytes); r18 and r3 were
retained at that checkpoint. A later disk cleanup removed the r18, r3 and
experimental H2D executables after archiving their results.
See the [cleanup receipt](../evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r3.log).

The generation loop drives this runtime in source, with input tokenization
external. Greedy sampling
no longer copies vocabulary logits to the host; decode includes the GPU reduction
and synchronization needed to fetch one token ID. HTTP integration is also
incomplete. The grouped prefill operators have synthetic GPU numerical parity,
but full-model numerical validation and repeated model-scale throughput
measurement remain open. The separate HC-fusion test remains operator-only;
the r18 and corrected r3 receipts confirm end-to-end trials but not stable comparative
PP/TG behavior. CPU
contract tests
cover the scheduler, embedding formats, no-injection HC readout, head binding,
forward submission order and four-row Q2 launch geometry; they establish no
CUDA numerical parity. The PLE
table remains
file-backed, and its CUDA subgraph accepts gathered BF16 table rows, applies the
original Q8_0 key/value projections, PLE gate and dilated convolution, then
writes a separate candidate tail. A C17 active-window stage now derives
physical PLE row IDs from state history and submits one bounded asynchronous SSD
gather. The runtime queues embedding and layers before the metadata PLE layer
while that SSD read is in flight. Gathered rows are uploaded on the compute
stream before PLE and the remaining layers; pinned gather rows stay borrowed
until transfer completion. A separate-stream H2D experiment measured 1059.977 s
versus 1060.723 s on the same-stream r3 path (0.07% lower latency); one cold
sample per build showed no measurable additional gain, so that experimental
stream was removed. The useful prefix-compute/SSD-gather overlap remains.
Multi-window PLE slots remain open, and PLE tail publication follows accepted
state commit.
The separate MTP predictor is excluded. The metadata layout follows the
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
the tensor names follow the [official Qwen4Exp mapping](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/tensor_mapping.py),
and block sizes follow [ggml's definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h).
MTP/vision belong to another fork. Source, builds and evidence remain in
persistent linked worktree and isolated remote capsules.

The [DS4 GPU interface](https://github.com/antirez/ds4/blob/main/ds4_gpu.h)
is a read-only architecture reference: its C ABI uses opaque device tensors and
file-range descriptors, keeping activations, KV state and scratch under GPU
ownership across inference commands. LIE follows that boundary with C17-owned
contracts and lifecycle plus CUDA-compiled numerical operators; no DS4 runtime
code is imported. DS4's [Qwen3.8 notes](https://github.com/antirez/ds4/blob/main/docs/QWEN38_FLASH_NEXT.md)
also describe the Q2 resident-weight and SSD-backed n-gram split that this
profile needs to preserve. Its [Qwen GGUF conversion recipe](https://github.com/antirez/ds4/blob/main/gguf-tools/README.md#qwen38-flash-next)
keeps ordinary dense projections at Q8_0 by default, exposes explicit HC and
indexer types, and selects Q2 only for routed experts. This Spark Q2 execution
path requires the Q8_0 indexer variant supported by that recipe.

The [TensorFold extraction](TENSORFOLD-EXTRACTION.md), [C17 shard/affine4 loading](WEIGHTS.md)
and [numerical qualification](CUDA-QMM.md) document earlier stages. The platform
preparation records below describe those stages; they are separate from current
complete-model generation evidence, general quality and performance acceptance.

## Platform facts and consequences

NVIDIA lists GB10 with a 20-core Arm CPU, 128 GB unified LPDDR5x and 273 GB/s
memory bandwidth. GB10's compute capability is 12.1. Sources:
[hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html),
[compute capability](https://developer.nvidia.com/cuda/gpus).

The NVIDIA build guide uses CUDA architecture `121-real` and recommends CUDA
13.0 or newer for the described cross-build route. Those are future numerical
provider settings, not switches that turn the current HIP provider into CUDA.
Source: [NVIDIA build guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/compilation.html).

Shared physical memory is one budget: model buffers, active state, RAM prefix
checkpoints, I/O staging, driver workspaces and the OS compete for it. Do not add
host and device free memory as two independent pools. NVIDIA also warns that
`cudaMemGetInfo` does not account for all reclaimable memory. Admission must
retain both observations and explicit accounting rather than treating either
number as a memory-fit guarantee. Source:
[UMA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html).

Unified system memory does not make every CUDA allocation coherently CPU/NIC
accessible. NVIDIA documents that the relevant GPUDirect RDMA paths are not
supported on Spark and requires capability checks. Keep completed host staging
for SSD checkpoints; do not assume GPUDirect Storage, RDMA or SSD-backed active
KV from the presence of ConnectX-7. Source:
[CUDA porting notes](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

ARM's weaker memory ordering makes synchronization part of qualification. The
current core uses pthread mutexes and C atomics; an x86 pass does not establish
ARM race freedom. Do not introduce volatile-based synchronization or extra
threads as a portability fix. Source:
[memory ordering](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/memorder.html).

## Existing build boundary

The headless C17 core already avoids protocol and GPU libraries. The opt-in
Gufo provider uses HIP device copies/quiescence, ROCm BLAS and a Qwen recipe
fixed to `gfx1151`. The original pinned Gufo top-level build requires Linux
x86-64; its model target uses wave64, AMD builtins and inline ISA. A metadata
audit verified all 1019 original files against LIE's existing upstream manifest,
without modifying them. This is source provenance, not an ARM or GPU test.

`cmake/LiePlatform.cmake` now provides:

- Default `portable`: preserves the ordinary C core/protocol composition.
- Explicit `dgx-spark`: requires Linux AArch64, little-endian, LP64 and a compiler
  that actually defines the target macros. A processor label alone is refused.
- Explicit rejection of the pinned HIP provider/header check for the Spark
  profile; runtime builds also reject non-x86 Linux targets before dependencies.

There is no fake CUDA provider, no CPU model fallback and no unused public
platform ABI. The profile name is a target check, not proof that the host is GB10.
HTTP/bench behavior, engine scheduling, executor/state layouts and metrics are
unchanged by this build preparation.

## Prepared builds and checks

Presets configure Debug, GPU provider off, and at most two build jobs. Use
`host-core` / `host-core-asan` for editing-host fixtures. The ARM presets are
`dgx-spark-core`, `dgx-spark-core-asan` and `dgx-spark-protocol`; they use Unix
Makefiles so they do not depend on Ninja, absent from `.158`'s observed PATH.
They do not install dependencies or configure CUDA.

On an admitted ARM host with its existing compiler/dependencies:

```sh
cmake --preset dgx-spark-core
cmake --build --preset dgx-spark-core
ctest --preset dgx-spark-core
```

The protocol preset additionally requires the existing libuv/json-c/llhttp/curl
and crypto development packages. Native headless core checks now pass on `.158`,
including ASan/UBSan; the protocol preset has not been exercised there.
For the model-specific CUDA checks without configuring unrelated OpenSSL-backed
tests, set `BUILD_TESTING=OFF` and `LIE_QWEN4EXP_GPU_TESTS=ON`, then build
`synapse-lie-bench`, `test-qwen4exp-q8-dense` and
`test-qwen4exp-q2-grouped` and run their registered GPU CTests. These qualify
synthetic operators only. `make spark` defaults to two build jobs and uses the
existing CUDA 13 compiler for SM 12.1. It builds the shared-core server,
`synapse-lie-bench`, the report generator and the separate
`synapse-lie-kernel-bench` diagnostic. It does not execute a model. The
`dgx-spark-cuda` presets build the headless diagnostic with `LIE_CORE_ONLY=ON`.
That build calls the direct physical-token client `synapse-lie-bench` and
exposes `--backend antirez-q2`. For comparison with the public core benchmark,
require the executable with `--suite core` and verify its masked build
identity. Ordinary CTest never launches GPU operators.

`tests/test_platform_config.py` checks wrong platform/provider combinations and
rejects a toolchain that merely labels the x86 compiler as ARM. It retains actual
configure exits, including expected nonzero refusals. The metadata inspector has
synthetic malformed/duplicate JSON, file/shape bounds, overlap, index membership
and Hugging Face symlink tests. No tensor payload is a fixture.

All local build/test commands in this fork use a thermal supervisor: at most
`-j2`, refusal/owned-child stop at 85 C or a lower sensor limit, no power/fan/clock
changes. A local pass is not ARM64, CUDA or model evidence. The verification
receipt is recorded in [PROGRESS.md](PROGRESS.md).

## Shared contracts for the SSD/core thread

Do not transfer the live-process RAM state domain to disk as stable identity.
Stable identity must include model/checkpoint representation, KV dtype and
packing, numerical provider/build and context/rotary profile. The CUDA affine32
and rotated-int8 KV paths are distinct from the current HIP GGUF/F16 layout.
Portable descriptors do not imply cross-provider payload compatibility.

Keep generic I/O/resource accounting in C17 and model row-ID/layout logic in a
model module. Prefix persistence writes complete immutable state; PLE SSD
access reads sparse immutable weight rows. Both may use a future shared bounded
I/O service, with different namespaces, identities and cancellation lifetimes.
GPU copies belong to the sole device owner, HTTP only translates requests/events,
and direct benchmark/chat/eval must consume the same core.

## Hardware coordination

On 2026-10-02 the operator explicitly dedicated `.158` to this worktree only.
This assignment supersedes the earlier pending ownership handover: main/Q2
thread acknowledgement is not a prerequisite for this fork's target work.
The existing `.157` leases remain host-specific and are not used on `.158`.

Fresh host/process/GPU/memory observations and a host-local nonblocking lease
still precede GPU execution, heavy I/O or remote GPU builds, preventing this
fork's own jobs from overlapping. Keep read-only model input and isolated,
persistent LIE source/build/cache/evidence roots. The existing TensorFold service
on port 8000 is the reference; preserve its configuration, local recipe edits
and writable cache. Dedicated hardware does not make its active workload a clean
performance baseline for a simultaneous LIE run, or authorize foreign process
termination, installation, tuning or deployment. Record coexistence or an
explicit reference lifecycle before attributing any performance result.

The inter-thread connector in this session currently fails at its saved local
endpoint; that communication fault is independent of `.158` ownership and does
not block offline development or properly admitted target work. Shared-core API
integration still needs compatible contracts and isolated changes.

The same-format index/shard reader, typed Qwen configuration, affine32 host
staging/packing and dense/grouped-expert CUDA primitives are implemented. The
native metadata probe accepts all 3747 tensors in the real 22-shard snapshot;
MoE gate/up/down also pass selected original-weight operator tests; the
[C17 composition](CUDA-MOE.md) now verifies the complete first-layer MoE branch
with the original router and all 513 expert entries. The
[DeltaNet state/operator port](CUDA-GDN.md) also passes native synthetic
continuation, accepted-prefix reconstruction and memory/race checks through a
C17 asynchronous composition. Its [original-weight branch](CUDA-GDN-BLOCK.md)
now includes both projections and model-specific loading with native numerical,
chunk/graph and memory/race checks. The [HC primitives](CUDA-HC.md) add C17-owned
normalization/readout/writeback with native synthetic numerical, chunk/graph and
memory/race checks. Its original HC weight binding and normalization-convention
detector pass native first-layer attention/MLP and final-mixer tests. The complete
graph includes attention/QSA/RoPE, GDN, MoE, HC, PLE and vocabulary head; original
text generation and small-row fusion are qualified separately from performance.
PLE uses a fixed C17 read pool and sessions support int8 KV. The full recipe
target still requires repeated matched long-context/concurrent measurements and
the remaining base-engine fast paths/client integration; MTP/vision remain with
the other fork.

## Original typed concatenated GDN projection

The Q2 runtime adapts the source packed qkv/z/b/a projection to the actual
mixed encoding: Q8 qkv/z and F32 beta/alpha. All four raw tensors share exact
adjacent slices of one45,547,520-byte allocation, loaded directly from file
ranges. Child views retain source encoding and extent. `--gdn-projection`
selects separate, prefill, decode or both, independently of shared-expert
selection. Runtime choices rebind after every graph bootstrap. The mixed path
uses one N16384 Q8 and one N96 native F32 projection plus a two-plane pack,
replacing four projections plus pack. A homogeneous Q8 group uses one N16480
projection directly. Core GDN/state publication, status and output projection
remain unchanged. Existing projected scratch remains; native-pair partials
are budgeted before allocation for both phases. Borrowed uploads and parent
retirement belong to the shared C17 core.

This adapts `src/cuda_qwen_collective_forward.c` at the recorded Spark pin,
using original-format dense operators. It does not establish source collective
controller, multi-sequence/tree GDN or complete parity. Ten focused host
contracts and actual CLI parsing pass normally and with ASan/UBSan. R1 passed
homogeneous Q8 GPU cases but refused actual-model fusion because its all-Q8
assumption was incorrect; that failure is collected and strongly closed.
The corrected mixed path passes all eight GPU shapes and both original-model
functional arms. Separate retains the previous four output IDs, while both
changes them, so functional success does not establish reference quality.
Independent PP/TG and quality acceptance remain open. Collection verifies24
artifact hashes,1,026 source hashes and119 parent link inputs; strong closure
releases the original lease06:11:04.298342 UTC with no future grant. Q8 split choice and native F32 dispatch can change accumulation.
Gains are selected independently per phase.

## Original packed QSA projection

The original collective-forward N13952 projection is adapted to the actual
five Q8 GGUF matrices. One raw parent allocation owns adjacent q/k/v/index-q/
index-k slices; exact original views remain available to the separated path.
`--qsa-projection separate|prefill|decode|both` selects one direct packed
projection independently per phase and from GDN/shared-expert policy.
Bootstrap, state/workspace binding and capture-copy descriptors carry the
selection; joint split scratch is admitted before allocation, and no new
worker, stream, weight conversion or resident copy is introduced. Existing
separate projection scratch remains reserved. Host contracts pass normally
and with ASan/UBSan. This new source path has no GPU qualification yet and
makes no speed or complete-parity claim.

## Q2 adaptation inventory — October 12, 2026

Reference: `feature/dgx-spark@89eb38d9`. This is a current source/binding
inventory, preserving the existing numerical checklist scope and numbering;
it is not a new percentage or a claim of whole-engine algorithmic parity.
The shared reference source is already present. The open work below adapts
its contracts and algorithms to the actual original-GGUF model.

| Already adapted and executed in the Q2 model path | Scope |
| --- | --- |
| Original weights and 48-layer binding | IQ2 gate/up, Q2 down, Q8 dense/shared, F16 HC, F32 auxiliaries, BF16 embedding/SSD PLE; explicit derived auxiliary casts. |
| Dense prefill | Adapts both DGX `qmm_prefill.cu` and TensorFold `nvfp4_prompt.cu`: source tile ordering/L2 row bands, 64-column weight reuse, swizzled BF16 activations, async multistage raw-weight staging, lane/register MMA, and output/scale ordering are retained in `spark_prefill.cuh`; the source table includes 128x256 and 64x128 shapes. Q8 reads two original K32 blocks per K64 tile and rounds each native Q8×F16 operand at the source BF16 boundary; native F16/F32 paths keep their component arithmetic. Format decoding and staging alignment are adapted, not used to exclude the algorithm. |
| Dense decode | The default Q8 path uses K32 integer dots/native-scale FMA, four register stages and BM16/32/64. The optional Q8 Tensor Core profile adapts DGX `nvfp4_qmmf`'s K64 tiles, N64/four-warps, 12 MiB grouped row-band order (including BM16), and per-native-K32 scaling; its row buckets are BM16/32/64, its split policy targets 192 CTAs with at least 8 K64 groups per slice and up to 8 splits, and non-split/loaned split-K paths use four-stage async lookahead. Each native 34-byte Q8 block stages in a padded36-byte row: async payload copies stay four-byte aligned across alternating source rows, while the half header/tail uses bounded two-byte loads. Ordered cluster reduction covers all three row buckets, with buffered reduction fallback. Public Q8 and GGUF bridges expose guarded/unguarded K64 decode calls plus ABI-safe partial sizing (the returned loan is max of K32 validator and K64 candidate extents; split count remains K64). CPU tests compare the adapted split policy to the retained DGX QMMF planner across 175 shapes. The GPU Q8 oracle fixture passes 48 direct K64 checks across all three row buckets, local/loaned split-K, odd-stride fallback, aligned async staging and a two-byte-aligned weight base ([plan and collection review](../evidence/qwen38-antirez-dgxspark/q8-k64-aligned-stage-gpu-20261012-r2/collection-review.json)). The complete headless CUDA runtime and fixture target also compile with `LIE_Q8_K64_DECODE=ON` ([integrated build review](../evidence/qwen38-antirez-dgxspark/q8-k64-integrated-build-20261012-r2/collection-review.json)); the fixture was not executed in that build-only window. No-loan local splitting remains a compatibility fallback capped at four slices. Select the profile with `make spark SPARK_Q8_K64_DECODE=ON`; fused expert kernels remain separately dispatched. Its workspace planner reserves the maximum K32/K64 partial extent. K32 remains the default. Full-model numerical/quality and performance acceptance remain open. |
| Routed experts | Adapts TensorFold `nvfp4_experts.cu` route-item/member scheduling, 16-route work grouping, register weight reuse, paired output epilogue and bounded CTA occupancy in `qwen4exp_q2_experts.cu`; original IQ2_XXS/Q2_K decoding and scale/minimum terms replace NVFP4 decode. Grouped prefill dispatches register-MMA kernels with asynchronous or synchronous staging; two unreachable scalar grouped kernels were removed. Direct and optional grouped decode remain available. |
| Quantized data movement | Direct lane decoding, activation XOR swizzle/ldmatrix, paired stores and bounded original block loads. |
| Prefill tiling | Dense128x128/grouped64x128, register weight reuse, two staging slots and12MiB L2 row bands. |
| Split-K | Ordered buffered reduction and eligible short-row hardware clusters with fallback. |
| Router and route plan | Deterministic top10/shared sigmoid and source route-item/occupancy scheduling. |
| Shared expert fusion | Adapts the reusable `nvfp4_shared.cu` route fusion, staged M16/N8 MMA, FP32 accumulation and scatter into the original Q8 shared route (`qwen4exp_shared_q8_prefill.cuh`); its 34-byte Q8 blocks get bounded aligned staging instead of FP4 repacking. Split-K plus ordered partial reduction is available for shared gate/up/down through the existing separate dense-Q8 path and its `q8_partials` workspace; the optional fused route kernel does not split K. That fused-path tradeoff is explicit and is not a format-based exclusion. Routed IQ2/Q2 slots use their own source-format decoders and phase-specific dispatch. |
| Hyper-connections | cscale, native F16 up/mix, ordered eleven-slot combination, BF16/F32 phase precision, within/inter-layer write/norm fusion. |
| Serial GDN | Existing convolution/recurrent chain and source-typed output; typed joint Q8/F32 input projection is optional per phase. |
| Serial/tiled QSA | RoPE/preparation, KV/index pooling/scoring/selection, attention/gate/output;256-row prefill windows. |
| SSD PLE | Exact physical n-gram IDs, original BF16 rows, bounded persistent read pool, prefix-compute/current-gather overlap, candidate tail. |
| State and cache allocation | Accepted window transaction/history, dynamic reserved KV growth and ordered capture invalidation. |
| Decode capture | Prefix/suffix graph cache keyed by state parity, cache capacity and context bucket. |
| Output head | Final-row vocabulary, GPU greedy argmax and omission of intermediate prefill heads. |
| Reactive owner | Nonblocking bounded PLE admission, I/O observation, GPU completion and accepted-state publication in shared C17. |

QSA joint input is adapted and host-checked, including its runtime selector and
original-weight parent allocation. A separate native multi-request adapter now
binds the five original Q8 projections, full-cohort QSA tables, gate and output
through the Spark AttnStep/multi-storage controller. The Q2 attention layer can
select that adapter as its cohort attention stage while preserving ordered
readout, HC write-back and FFN; a CPU contract verifies routing and decode-only
preflight. The runtime now invokes the cohort QSA, retained GDN cycle, joined
PLE gather, prefix/suffix compute and per-slot State commit adapters. Their
CUDA compilation, original-model execution and independent speed/quality
acceptance remain pending; host composition is not device qualification.

The C17 submit primitive now consumes an already bound decode cohort: one
compute enqueue, a shared GDN cycle seal and one completion seal per active
State. Enqueue/GDN-seal failures abort the cycle and fence all States as
cancelled; partial State-seal failures still attempt the remaining fences.
Its nonblocking poll checks the shared GDN event and every State event, reports
READY only after all retire, and continues draining States after an error. CPU
contracts cover submit and partial/error completion transitions. The runtime
now invokes the submit/poll/accept lifecycle and publishes accepted per-slot
logits. Partial MTP prefix acceptance remains unsupported by this State
lifecycle.

The C17 state binder now also joins active slot token windows and plans their
physical PLE row IDs in slot order with the exact model n-gram hash options.
Both outputs publish transactionally after every slot plans successfully. The
CPU fixture verifies joined token order, each per-slot PLE ID segment and
rollback on an invalid token. A cohort PLE stage submits the joined IDs through
the existing bounded SSD gather and retains State/gather identities and buffer
loans through H2D retirement; its CPU fixture checks the request and queue
backpressure. A result binder verifies the I/O witness, buffer identity and
all State generations before invoking the existing transactional cohort
compute preflight. The runtime now connects the decode path: it admits one
token per selected State, prepares/uploads QSA tables, starts and binds the
shared GDN cycle, uploads joined token IDs and enqueues the pre-PLE prefix
before submitting the joined PLE gather, then specializes the shared workspace
and submits/polls/accepts the collective forward. Successful completion
publishes one vocabulary row per slot in input order. `advance` keeps SSD
admission/I/O and GPU completion nonblocking. Joined
decode now queues embedding and pre-PLE layers before the SSD gather, then
queues the PLE-dependent suffix and seals the existing shared completion
frontier after the read retires. Prefix and gather use distinct pinned joined-ID
staging. This removes the prior host ordering bubble in source; actual device
overlap and its performance effect remain unverified. Per-slot cohort sampling
is now wired to the direct benchmark; production history/penalties/grammar,
CUDA-graph capture and mixed prefill/decode remain open. The C runtime passes
strict syntax checks and focused host contracts; full CUDA compilation,
original-model execution and performance/quality acceptance remain pending.

| Source integration status | Concrete behavior / remaining scope |
| --- | --- |
| [x] Cohort State/GDN admission (host contract) | Stable slot IDs, independent GDN bank parity, pending-row registration and shared cycle begin are implemented and CPU checked; decode runtime now invokes them. GPU acceptance remains pending. |
| [x] Recurrent layer-to-cycle binding | A transactional adapter maps the shared cycle/ticket and each layer's original convolution/A-log/dt-bias/norm weights to all36 recurrent descriptors in model order; decode runtime invokes it. GPU acceptance remains open. |
| [x] Cohort QSA table construction (host contract) | Active State KV loans, positions and capacities produce packed AttnStep host tables and per-layer multi-storage bindings transactionally; decode runtime now uploads them before forward. GPU consumption remains unverified. |
| [x] QSA table-to-layer attachment | A transactional binder checks all12 QSA ordinals, packed table layout and device extents, then attaches `multi_storage` to the matching attention descriptors; decode runtime invokes it. GPU acceptance remains pending. |
| [x] Joined token/PLE planning and gather | Active slot windows join in slot order; exact Antirez PLE IDs are submitted as one bounded SSD gather, with tickets retaining State/gather/buffer identity. |
| [x] Joined result binding and forward preflight | The I/O witness, gathered buffer and State generations are validated before transactional joined-compute binding. |
| [x] Shared forward submit/completion | One forward enqueue seals the shared GDN and every State; nonblocking poll drains every usable completion frontier even when another ticket is stale, and exposes READY only if all members validate and retire. |
| [x] Full-window accept/commit | GDN convolution acceptance and each State commit are sealed/polled together; a stale member does not prevent draining other commits. Partial MTP prefix acceptance is unsupported by this State lifecycle. |
| [x] QSA table upload primitive | The new helper validates exact packed extents, non-overlapping pinned HOST/device loans and queues integer, pointer and capacity H2D copies in order on the shared stream. Its CPU contract checks order, bounds, alias rejection and mid-sequence CUDA failure; after partial submission, the caller must drain before releasing any loan. |
| [x] Transactional QSA cohort preparation primitive | One entry point builds cohort tables, validates/attaches all QSA layer descriptors, and queues H2D before publishing the layout; on failure it restores prior layer pointers. CPU contract injects upload failure. Runtime invocation is connected; real CUDA consumption remains unverified. After partial submission, caller must drain loans and retire/abort the cohort. |
| [x] Runtime QSA preparation and consumption | Multi-slot runtime reserves and retains pinned HOST/device joined IDs, AttnStep arrays, capacities, per-State completion words, joined graph rows and per-slot head rows; decode admission invokes QSA preparation/upload, PLE/ID staging, and the collective submit path. CPU/syntax checked; device consumption remains unverified. |
| [x] MultiDecoder runtime orchestration (decode-only source path) | Runtime joins one decode token per selected slot, uploads IDs, overlaps the pre-PLE CUDA prefix with the SSD gather, then executes the PLE-dependent suffix, polls completion and commits all States; per-slot GDN parity advances only after acceptance. Device overlap remains unverified; mixed prefill/decode and CUDA graph capture remain open. |
| [ ] Transactional publication and client output | Runtime publishes per-slot logits only after cohort acceptance. The direct benchmark client now has a `--sessions` path that prefills independent States and uses collective decode plus slot-matched GPU sampling. Production HTTP/client binding, request history/penalties, mixed prefill/decode and end-to-end transactional error recovery remain open. |
| [x] GDN multi/pending cycle (source adapter; GPU acceptance pending) | Native original Q8/F32 projection binds into the unchanged retained front/tree/back owner, including full-cycle alias preflight, pending rows, accepted-prefix replay and convolution acceptance. Q2 recurrent layers pass their H/PSS, readout/FFN scratch and model weights through that retained-state preflight; the runtime now begins, seals, polls and accepts the joined cycle. Focused host fixtures cover cycle and recurrent-layer dispatch. GPU acceptance remains open. |
| [x] QSA collective decode (source adapter; GPU acceptance pending) | Original five Q8 projections bind to AttnStep/multi tables, independent per-slot positions, cache pointers and capacities instead of serial attention state. The 48-layer decoder checks each table's attention ordinal before enqueue, and the runtime prepares/uploads tables and invokes the collective attention stage. Host composition covers preflight and enqueue failures; GPU acceptance remains open. |
| [x] PLE next-piece futures (source binding; GPU acceptance pending) | Forecast raw active tail before current gather; exact U32-key depth-two cache; independent future/direct lanes and shared SSD gather pool. Four pinned outputs remain loaned through H2D/state completion. Runtime ABI6 and bench bind this path, with explicit off fallback. |
| [ ] Request prefix cache | Longest-match retention/fork/restore of complete recurrent/KV/PLE/history state, tied to Q2 request slots. Dynamic allocation itself is already connected. |
| [x] Request memory policy (C17 binding; collective GPU acceptance pending) | TensorFold admission, wait/termination, cache growth/finish and output-limit policy is restored under `lie_qwen_request_policy`, separate from LIE text-prefix cache policy. Collective sources bind it, and the benchmark client now uses the shared `lie_grammar_constraint_*` API. Host build passes for the collective client compile target; full model build and GPU acceptance remain pending. |
| [x] MultiDecoder GPU cohort sampling source path | Accepted BF16 logits rows are sent to the existing shared GPU sampler with one stream per cohort member, using that physical slot's immutable sampling profile and post-commit absolute position. Results return as slot/token pairs in caller cohort order; successful take consumes the accepted cohort. Strict syntax checked; device sampling and quality remain unverified. |
| [x] Direct benchmark cohort client binding | `synapse-lie-bench --sessions 2..16` duplicates one physical-token prompt into independent States, uses slot-selected next-chunk PLE forecasts during serial prefill, samples each initial row using its selected slot, then uses joined decode and the GPU cohort sampler. JSON reports the sampler profile, aggregate/per-session prompt counts and session-major outputs. Strict GCC/Clang host syntax passes; CUDA build, device execution, memory admission and quality remain unverified. |
| [ ] Complete sampling binding | Serial and cohort paths now use the shared GPU sampler, including temperature/top-k/top-p/min-p and seed with post-commit absolute positions. Request history/penalties and grammar integration with cohort picks still need wiring; XGrammar-enabled and CUDA acceptance remain pending. |

Text/tokenizer/request preparation and the Q2 provider for HTTP/direct client
selection also need integration; these are client/core bindings rather than
additional numerical kernels. MTP and vision remain assigned to the other
fork and are not claimed by this AR working set. Original-reference quality,
long-context and concurrent qualification remain acceptance work after source
binding, not additional source-conversion items.

| Documented unselected/reverted path to review | Current reason and scope |
| --- | --- |
| Dedicated PLE H2D stream | Reverted: prior single64K sample changed1059.977 vs1060.723s (+0.0703%); no established gain. Revisit with true next-piece staging, retaining current same-stream fallback. |
| Shared Q8 fusion in prefill | Implemented/qualified but not preferred: matched8K PP median633.060 vs635.365 (−0.36%). Decode-only candidate remains independently selectable. |
| Native64 SSD read participants | Available, default4: matched8K PP+0.073%/TG−0.988%, overlapping ranges; not established beneficial for that repeated-ID workload. Revisit workloads with more distinct rows. |
| N256 prefill variants | Component-qualified, not selected by default source shape policy. Current model uses dense128x128/grouped64x128. Model-scale phase-specific selection remains unqualified. |
| TensorFold W8A8 E4M3 prompt GEMM on Q8_0 dense weights | Adapted and measured on `.158`: matched 8K/64K medians improved prefill by 5.37%/5.49%; decode changed −1.11%/−0.62%. Output IDs diverged from native Q8 at token 0, so quality equivalence is unqualified and the route remains opt-in via `--fp8-prefill-budget-mib`; decode and guarded calls remain native Q8. Full build and benchmark passed. Evidence: `evidence/q2-q8-fp8-prefill-perf-20261012-r3/`. |

The old scalar Q8 HC fusion and no-loan Q8 split compatibility APIs remain
available for fixtures/compatibility. Runtime uses adapted native F16 upmix and
workspace-selected source Q8 policy; they are superseded paths rather than
missing numerical optimizations. Source kernels with different quantization
must be adapted to actual Q2/Q8/native types; format differences alone are no
performance rejection criterion.

## Original BF16 PLE next-piece controller — October 12, 2026

`qwen4exp_ple_pipeline.c` reuses the shared Spark `read_ahead` and `io_pool`
controllers, adapting only the row key and single BF16 gather plane. It copies
exact physical U32 keys, caches two eligible futures in four physical slots,
keeps evicted reads alive until actual completion, and serializes whole SSD
gathers on the original shared mutex. It borrows the direct dispatch queue,
table and pinned outputs. Owned future dispatch, lazy helpers, scratch, keys,
queue metadata and maximum512KiB worker stacks are admitted before startup.
No extra numerical owner or compute stream is introduced.

Runtime ABI6 supports next-chunk forecasts computed from the active window's
raw newest-first tail, preserving EOS segment resets without publishing state.
Forecast submission precedes current gather; optional pressure skips only the
forecast. Current I/O remains mandatory and nonblocking. A successful result
must match the exact active output extent and retains its exclusive loan through
GPU/state completion. Decode suffix captures include a pinned H2D source: when
read-ahead rotates that pointer, the runtime retires/recaptures the suffix.
Checked close retires unused futures and owned producers before freeing buffers.

Bench defaults `--ple-read-ahead on`; `off` retains the earlier single-gather
path for comparison. `--io-workers N` still bounds participants in each gather;
with read-ahead, maximum total I/O threads is N+1 (future/direct dispatchers
plus N-1 shared helpers), and there remains one numerical submission owner.
Helpers and the future lane live per runtime/trial, never per token. The plan
accounts four scratch/output slots and both dispatch stacks; trial JSON exposes
cache hits, current misses, duplicate forecasts and submitted reads. Waiting
for SSD uses the exposed notification FDs; CUDA forward still uses the existing
nonblocking state poll with a200us client fallback.

Focused real-queue/synthetic-reader and raw-tail/EOS fixtures pass2/2 normally
and with ASan/UBSan. Strict C17 runtime/client syntax passes using declarations
from the retained test CUDA stub. Evidence, including initial construction and
compiler failures with actual exit codes, is preserved under
`evidence/qwen38-antirez-dgxspark/ple-next-piece-local-20261012-r1/`. These checks
are not original-weight GPU execution, speed evidence or whole-engine parity.

## Joined decode cohort lifecycle — October 12, 2026

The host-side path now has explicit helpers for assembling active slot token
windows and Antirez PLE row IDs, staging the joined PLE gather, validating its
result against all State generations, binding a joined compute, submitting one
forward, and polling the shared GDN plus every State completion frontier. It
then supports full-window cohort acceptance and nonblocking polling of the GDN
acceptance frontier and State commits. Partial MTP prefix acceptance is not
supported by the current State lifecycle and is left to the MTP workstream.
Four focused CPU contracts pass normally and under ASan/UBSan with
`detect_leaks=0` (LeakSanitizer cannot run under this environment's ptrace).

This is still a library-level lifecycle, not runtime integration. Runtime must
wire admission through these helpers, upload and consume joined QSA tables,
publish convolution/KV/PLE/history state transactionally, and coordinate
rollback/commit. No native CUDA or original-weight test has been run for this
change, so it establishes host-side contracts only, not GPU correctness or
performance parity.

### SP16 fixed-continuation scoring — October 14, 2026

`tools/score-bench.inc`, reached by the public `synapse-lie-bench --suite score`,
now scores a supplied continuation through the existing shared executor. The
input file contains physical prefix IDs followed by expected continuation IDs:

```sh
synapse-lie-bench --suite score -m MODEL --prompt-ids prefix-and-continuation.ids \
  --output NEW-SCORE.jsonl --pp 2048 --tg 256 --prefill-chunk 2048 --ctx-alloc 4096
```

The path reads raw logits before forcing the expected token, then calls ordinary
executor decode. CUDA remains responsible for model forward; host double-precision
log-sum-exp computes only the metric. EOS is scored and consumed as an ordinary
expected token. Every successful row records its position, expected ID, argmax
and NLL. The summary reports continuation-only conditional perplexity and argmax
hits. Input hashes, physical IDs, model policy, synthetic status and completion
exit status are retained. Nonfinite logits, wrong forced output/position, invalid
input, cancellation and context overflow refuse success. Output creation is
exclusive. This is neither a throughput run nor a broad quality certificate;
reference-generated continuations must be labelled as such because they bias a
quality comparison. Fixed independent text is needed for model-quality assessment.

The deterministic executor fixture passes the independent softmax oracle, forced
non-argmax IDs, EOS continuation, NaN refusal, input/capacity/option refusal and
exclusive-output checks in normal and ASan/UBSan builds (LSan disabled). The
existing corpus-walk CTest also passes in both builds. The Python score fixture
is registered only when the existing LIE_LEGACY_PYTHON_TESTS switch is enabled;
it was executed directly in these builds. This is host protocol/metric evidence,
not CUDA qualification. No GPU run or default promotion was performed, and SP16
remains open. HC-Q8 remains a retained faster candidate pending quality assessment.

### SP16 HC-Q8 fixed-continuation result — October 14, 2026

R46 builds source6080d770 twice, changing only the HC-Q8 decode phase mask.
All six public-core score executions complete: original-model prefix2048,
chunk2048, continuation512, context4096, C1, no MTP. The three input texts are
independently authored pinned upstream documentation, C and Python source;
none is a continuation generated by the compared models. The input manifest
records source/tokenizer hashes and exact selected IDs. Same physical inputs
and all other admitted policy fields are verified equal between arms.

| Independent continuation | HC F16 conditional PPL | HC Q8 conditional PPL | Change |
| --- | ---: | ---: | ---: |
| Upstream documentation | 4.714255 | 4.720967 | +0.1424% |
| C n-gram implementation | 1.499868 | 1.502651 | +0.1855% |
| Python dense converter | 1.689084 | 1.685066 | -0.2379% |

Equal-token aggregate over1536 scored tokens per arm gives mean NLL delta
+0.000298032 and conditional PPL change+0.0298077%. Argmax changes are28/7/8;
individual NLL changes reach2.677 nats despite the small average. This supports
retaining the faster R44 HC-Q8 decode path for completion; it neither proves
algorithmic identity of lossy weights nor resolves the specific R44 SPSC response
concern or broad quality. No automatic default promotion and no SP checkbox
closure. No new throughput measurement: R44 remains the speed evidence
(TG27.779→29.201, PP unchanged). The three short source excerpts are a bounded
quality diagnostic, not a representative language/code evaluation corpus.

Runner0, postflight0 and local analysis0. Two scans confirm owned processes and
containers absent, no compute clients, original lease released and model stat
unchanged. `.156` and `.157` untouched. Evidence:
`evidence/qwen38-ds4-hc-score-20261014-r46/analysis.json`, with raw score JSONL,
input manifest, source manifest, build settings and hashes. Scoring is now
CUDA/original-model exercised in addition to its R45 synthetic metric checks.
