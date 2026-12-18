<!-- SPDX-License-Identifier: MIT -->
# Synapse LIE

[0.1.1-alpha release notes](docs/releases/0.1.1-alpha.md) · [0.1.0-alpha release notes](docs/releases/0.1.0-alpha.md) · [Quickstart](docs/guides/USAGE.md) · [Model support](docs/guides/MODELS.md)

On Strix Halo gfx1151, the optimized Qwen Flash Next provider selects
guarded multi-session AR and greedy MTP decode for the admitted original
Q2 and Q4 tensor layouts. Enable MTP with `--mtp`. Sampled MTP continues
on the isolated target path. `LIE_DIAG_QWEN_AR_BATCH=serial` and
`LIE_DIAG_QWEN_MTP_BATCH=0` select the isolated reference for diagnosis.
[Benchmark and regression notes](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md#guarded-default-decode).

[Development measurements](docs/PROGRESS.md#december-18--gufo-q8-mtp-target-on-q2-c8)
cover a separate opt-in Q8 verification projection on Halo Q2.
Both comparison arms use identical sparse prefill. The projection
does not select a prompt path or change the shipped defaults.

The server, multi-slot C17 core and multi-user `synapse-lie-bench --suite core` default to
[`cold-exclusive`](docs/reference/ABI.md#multi-user-benchmark-scheduling).
One prompt at a time owns prefill across chunks and asynchronous waits,
including the remaining suffix of a partial KV hit. Only a cold prompt
pauses decode. After release up to eight eligible sequences can decode
together. A full KV hit skips prefill. Direct C1 and single-user benchmarks keep
`fair`. Check the `scheduler_policy` fields before comparing historical
benchmark results.
On Halo, the [C8 attention diagnostics](docs/reference/ABI.md#isolated-c8-prefill-diagnostics)
separate the first prompt chunk from later chunks. In the
[Q2 AR screen](docs/PROGRESS.md#december-18--q2-c8-sparse-prefill-on-halo),
the sparse option cut mean cohort time from 68.22 to 61.29 seconds.
Median aggregate decode fell 2.27%. In the separate
[MTP screen](docs/PROGRESS.md#december-18--q2-c8-sparse-mtp-on-halo),
median PP increased 15.25% and median TG changed by +0.05%.
Both new switches default off.
The [Spark Q2 staggered HTTP check](docs/PROGRESS.md#december-18--spark-q2-staggered-http-turns)
found one prompt at a time, zero decode starts during ten cold turns
and 47 eight-row decode batches. All 11 completed responses matched
C1 token for token. This development check used a 16K context limit.
A [longer Spark Q2 check](docs/PROGRESS.md#december-18--spark-q2-long-prompt-with-seven-active-decoders)
kept all seven peer decoders paused for 73 chunks of one 149,067-token
cold prompt. The first subsequent batch served all eight users.
Both builds matched C1 across 693 generated tokens.

In the [Spark Q2 development check](docs/PROGRESS.md#december-18--standard-spark-c8-after-the-gate-correction),
eight serial PP2048 prompts precede 128 eight-row decode batches.
The [shared gate correction](docs/PROGRESS.md#december-18--spark-q2-shared-gate-order)
matches the one-active-user logits on this prompt. Four AR walks
measure median aggregate PP / TG of 2,426.05 / 81.36 tokens/s. This direct
benchmark uses identical inputs and excludes client queueing.

The [eight-user 8K trace](docs/PROGRESS.md#december-18--q2-c8-serial-prefill-and-decode-paths)
records four consecutive chunks per cold prompt and zero decode starts
inside those turns. A decode batch can run between complete prompts.
The same rule held in the [Q2 MTP verifier comparison](docs/PROGRESS.md#december-18--q2-down-selection-at-c8)
with either one or two down launches per full verification layer.
In [separate ordinary runs](docs/PROGRESS.md#december-18--q2-c8-verifier-clocks)
AR reached 88.41 aggregate decode tokens/s and both MTP variants
rounded to 87.26. At this prompt length the median first AR token
event arrived after 6.98 seconds for the first slot and 57.71 for
the last. These timings include queueing inside the benchmark.

The [fixed Q2 C8 comparison](docs/PROGRESS.md#december-17--fixed-q2-c8-prompt-ownership)
checks 24 one-chunk prompts alongside the four-chunk controls. Raw
decode grants differed between MTP probes and the frozen review failed.
The offline analysis keeps the optional path experimental.

The [Q4 HTTP trace](docs/PROGRESS.md#december-17--q4-http-cold-intervals)
shows one uninterrupted cold prompt at a time and decode batches growing
to eight rows. The earlier direct C8 rates used FAIR.

The [Q2 C8 RAM check](docs/PROGRESS.md#december-17--q2-partial-ram-results)
matched all 48 cold states and output streams after restoring 6,144 tokens
per user and computing only the remaining 2,048.

The [eight-user HTTP restart](docs/PROGRESS.md#december-17--q2-c8-http-ssd-restart)
verified the same serial prefill rule after a real SSD restore. One
prompt owns all of its chunks. Cold turns pause decode. A validated
partial hit lets peer decodes run between chunks of its own suffix.

The [staggered HTTP check](docs/PROGRESS.md#december-17--staggered-q2-http-turns)
verified that six ongoing streams paused for a cold prompt and resumed
after its cancellation. AR and MTP each reached eight-row decode.
A ninth request received HTTP 429. A restored suffix held the prefill
turn while other users could decode between its chunks.

On Strix Point, the [dense F32 check](docs/PROGRESS.md#december-18--point-dense-f32-prefill)
improved PP2048 by 4.09% at C1 and 4.00% at C8 on the original
Unsloth UD-Q4_K_XL profile. The measured candidate kept the
December AR token sequence and both boundary hashes. October
prefill and task quality remain under review.

The [mixed C8 check](docs/PROGRESS.md#december-17--mixed-q2-c8-prompt-traces)
alternated four cold prompts with four partial RAM hits in each cohort.
Only one prefill advanced at a time across 112 chunks. No decode
started inside a cold turn. Twelve batches advanced between chunks
of validated RAM suffixes. All 32 outputs and states matched cold
controls, including four failed correction tasks per mode.

The [source default](docs/PROGRESS.md#december-17--automatic-c8-q2-prompt-selection)
now enables Panel16 and deferred HC for the first four aligned 2K
shared-target Q2 MTP text chunks on gfx1151 with eight slots, 16K context
and 2K chunk capacity. AR already admitted both routes. The measurements
below used explicit selectors on the preceding build.

The [verification comparison](docs/PROGRESS.md#december-17--q2-c8-verifier-comparison-with-serial-prefill)
held those prompt kernels fixed. MTP improved from 78.75 to 86.71
aggregate decode tokens/s with deferred GDN and packed HC up, versus
88.45 in AR. The source selects these verifier paths independently
on the same eligible Q2 allocation.

The [rebuilt C8 comparison](docs/PROGRESS.md#december-17--rebuilt-q2-c8-controls)
measured 1,154.24 PP and 88.31 aggregate TG in automatic AR, and
1,151.58 PP and 86.87 aggregate TG in automatic MTP. Four separate
traces showed 32 consecutive cold turns, with decode paused for
all four chunks of each prompt. Eight rows decoded after the last turn.

The [eight-user Q2 task check](docs/PROGRESS.md#december-17--q2-serial-task-quality)
found no decode starts during 64 complete cold prefills. Eight rows
resumed after the final prompt of each cohort. AR and all three MTP
settings passed 8/8 direct and 4/8 corrected tasks with identical outputs.
In [eight single-user controls](docs/PROGRESS.md#december-17--q2-corrected-tasks-at-one-and-eight-slots),
the same four corrections failed. All 331 generated IDs and all 1,024
observed sections at the end of prefill matched between C1 and C8 AR.

The [four-chunk Q2 C8 check](docs/PROGRESS.md#december-17--q2-c8-four-chunk-turns)
found zero new decodes during each serial cold prompt. The default
server and multiuser bench allow one eligible decode batch between
cold turns. A partial hit keeps its suffix serial and permits decode.
At 8K per user, pooled PP/aggregate TG in tokens/s were
AR 1153.28/88.23, MTP 1152.17/86.28, MTP narrow 1151.41/86.55.

The [Q2 C8 credit recheck](docs/PROGRESS.md#december-17--q2-c8-credit-recheck)
used 2048 prompt tokens per user. All 24 traced cold prompts ran
serially with decode paused. After release the eligible batch grew
to eight rows. The decode-only selector improved aggregate TG from
93.04 to 93.32 tokens/s. The prefill ranges overlap. It remains opt-in.

[Q2 narrower MTP groups](docs/PROGRESS.md#december-17--q2-narrower-mtp-groups)
extended two-position verification to groups of two through seven
users in a diagnostic run. The extra 11 calls saved about 63 ms per
cohort. Mixed groups cost more. The option remains experimental.

[Q2 decode by batch width](docs/PROGRESS.md#december-17--q2-decode-by-batch-width)
shows why the full group and the end of a run need separate checks.
With serial prefill, the diagnostic MTP probes delivered 94.50 tokens/s
at eight rows and 64.40 after the first completion. AR delivered 91.69
and 69.14 respectively. The original reviewer rejected the added clock
record. Offline replay verified the clocks. Use the ordinary balanced
comparison for end-to-end conclusions.

The [matched Q2 AR and MTP run](docs/PROGRESS.md#december-17--matched-q2-ar-and-mtp)
on the shared core confirmed 24 exclusive intervals across three probes.
For eight cold 8K prompts, Panel16 and deferred HC raised MTP prefill
from 1,132.80 to 1,152.65 tokens/s (+1.75%) against 1,152.10 in AR.
Aggregate decode reached 88.29 tokens/s in AR, 78.58 in ordinary MTP
and 78.74 with both prompt switches. Verification stayed unchanged.

The [Q2 C8 MTP traces](docs/PROGRESS.md#december-17--eight-serial-q2-prompts)
cover eight distinct 8K prompts in each of two runs. All 16 cold
intervals completed four chunks without another prompt or a decode
starting. Each release let every eligible sequence decode together,
from one row after the first prompt to eight after the last.

In the [Q4 C8 cold-exclusive measurement](docs/PROGRESS.md#december-17--q4-c8-cold-exclusive-timings)
with eight distinct 2K prompts, grouped prefill improved pooled PP by
10.68% in AR and 10.64% in MTP. The same 128 output streams matched the
AR controls. Aggregate TG remained near 72 and 86 tok/s respectively.
Those measurements used an explicit switch, the existing Q4 row table
and 16K capacity. The [automatic selection](docs/reference/ABI.md#q4-c8-dense-prefill-control)
additionally checks cold ownership and disables itself with KV retention.
The [automatic route check](docs/PROGRESS.md#december-17--automatic-q4-c8-route-on-original-weights)
confirmed 12 grouped host calls per prompt in both modes. All 32
streams matched the earlier AR controls.

In a [single-user prefill experiment](docs/PROGRESS.md#december-17--isolate-key-prefetch-in-ar),
AR ran the same dense F32 attention kernel as MTP with zero draft tokens.
Q2 improved in four paired trials. Q4 varied too much to pass the same
check. In the [separate warmed core comparison](tools/qualification/qwen-mtp-confidence/README.md#warm-process-control),
both improved in both orders. The [integrated build](tools/qualification/qwen-mtp-confidence/README.md#native-short-c1-replay)
showed a smaller Q2 gain (+0.45%) and a Q4 loss (−0.25%) in one order.
The development switch stays opt-in. The dense predictor recorded zero
prefill calls across both layouts.

On [eight simultaneous 8K prompts](docs/PROGRESS.md#physical-c8-comparison-on-december-16), development
build `cb6048206` with FAIR reached aggregate decode rates of
89.14 AR / 79.02 MTP on Q2 and 72.84 / 70.67 on Q4 in tokens/s.
MTP saved dispatches but increased time per dispatch.
The [reverse-order comparison](docs/PROGRESS.md#halo-c8-start-order-on-december-16)
did not reproduce the initial Q4 AR prefill loss. On Q2, MTP prefill
was 1.83% and 1.99% below AR in the two windows. The repeat measured
89.33 AR / 79.48 MTP on Q2 and 72.99 / 71.34 on Q4 in aggregate decode.
The mode order remained fixed.

The [fixed-build Q2 comparison](docs/PROGRESS.md#q2-c8-mode-order-on-december-16)
alternated the starting mode. MTP trailed AR in all four pairs. Aggregate
prefill was 1,160.56 AR / 1,138.77 MTP and decode was 89.42 / 79.28
tokens/s. All 64 sequences matched their archived controls.
The [paired GPU traces](docs/PROGRESS.md#q2-c8-prefill-dispatch-on-december-16)
confirm different recurrent and residual kernels in all 32 prefill chunks.
A [separate MTP experiment](docs/PROGRESS.md#q2-c8-prefill-selectors-on-december-16)
enabled both prefill paths together. Prefill rose 1.39% and decode changed
by −0.11% against the same executable with both options off. The control
varied by 2.00% in prefill. Both options remain experimental.
The [device traces](docs/PROGRESS.md#mtp-selector-traces-on-december-16)
confirm the intended changes in all 32 chunks. The two MTP runs had
identical decode launch signatures and the same 12,816 restore calls.

On the [six-stream HTTP test](docs/PROGRESS.md#december-16--staggered-halo-http-replay),
two late prompts received first content 24–29% sooner with
`cold-exclusive` than with FAIR. Peer p99 content gaps rose to 2.31–2.36 s
on Q2 and 4.98–5.30 s on Q4. With the exclusive policy, aggregate decode
reached 95.33 AR / 122.32 MTP on Q2 and 82.14 / 99.51 on Q4 in tokens/s.
Q2 MTP was 1.22% below the December 10 median. Attribution remains open.
The [same-window Q2 MTP recheck](docs/PROGRESS.md#december-16--q2-mtp-staggered-pairs)
found overlapping decode ranges in one of two pairs per policy.
Cold-exclusive HTTP output still fell 1.00% and 0.38%, with longer
p99 content gaps for existing clients.

[Integrated state evidence](docs/PROGRESS.md#december-18--q2-c1-independent-prefill-paths-through-32k)
Halo Q2 C1 diagnostic through 32K. All 10,240 output IDs matched
their own AR or MTP reference. The four MTP settings agreed across
135 state sections at each of 16 boundaries. State capture excludes
these runs from throughput comparisons.

[First-block evidence](docs/PROGRESS.md#december-18--q2-c1-first-block-with-the-release-allocation)
Halo Q2 C1 MTP, cold 2K at 262,273 positions. The private
deferred HC trial changed prefill from 1674.24
to 1696.03 tokens/s (+1.301%).
PP cleared the screen. TG within bounds. The 4K row is a restored increment.

[Q2 timing data](docs/PROGRESS.md#december-18--q2-c1-timing-from-14k-through-32k)
Halo Q2 C1 MTP, four pairs from 14K through 32K. The private
extension measured PP 1245.46 to 1270.74 (+2.030%) and
TG 35.389 to 35.371 (-0.050%) in tokens/s.
PP cleared the screen. TG within bounds. All 16,384 generated IDs matched the historical MTP run.

A [private Q2 C1 probe](docs/PROGRESS.md#december-18--q2-c1-prefill-routes-through-32k)
found different AR and MTP prefill calls on all ten increments
ending at 14K through 32K. Extending the MTP selection to match AR
preserved the MTP state and logits at all 13 checked boundaries.
The experiment leaves defaults unchanged and supplies no timing.

[Automatic Q2 timing](docs/PROGRESS.md#december-18--q2-c1-automatic-prefill-timing-through-12k)
Halo Q2 C1 build 1a271e339 compared automatic MTP against a control
with both continuations disabled in four PP2048 / TG128 pairs between two AR walks.
At 10K median prefill changed by +2.592% (4/4 wins), below the 3.116%
control range. At 12K median prefill changed by +1.051% (2/4 wins). The prefill
gain remains unconfirmed. Decode stayed within bounds at both depths
(+0.030% and +0.075%).

With 262,273 positions, [Halo Q2 C1 build `1a271e339`](docs/PROGRESS.md#december-18--q2-c1-automatic-prefill-through-12k)
continues the AR prefill routes for full 2,048-token MTP text blocks
ending at 10K and 12K. The automatic selection matched all five
instrumented controls. [Earlier measurements with explicit switches](docs/PROGRESS.md#december-18--integrated-q2-c1-prefill-and-ssd-recovery)
on `758edba95` showed +1.84% and +1.91% median prefill at those
two increments. Decode changed by −0.04% and −0.10%.

On development build `41dc051f6`, original Antirez Q2 also selects
an ordered F32 score reduction for three sparse C1 prefill blocks
on gfx1151. At 262,273 allocated positions, [paired measurements](docs/PROGRESS.md#december-16--automatic-sparse-attention-on-q2)
show 3.12–3.37% higher median paired PP at 4K, 6K and 8K in AR and
greedy MTP. The first 2K block and decode keep their earlier paths.
[HTTP quality across the three blocks](docs/PROGRESS.md#december-16--q2-http-quality-beyond-8k)
matched the control on all six paired requests.

On the December 16 development build, original Antirez Q2 C1 selects
four-head F32 attention and packed SSM input for the first dense
2,048-token block at 262,273 allocated positions. With the release flags
the [matched Halo comparison](docs/PROGRESS.md#december-16--automatic-q2-first-block-selection)
measured 1,688.04 PP / 30.20 TG in AR and 1,673.79 PP / 37.57 TG
in greedy MTP, in tokens/s. This check covers increments through 8K.
In [separate HTTP checks](docs/PROGRESS.md#december-16--q2-http-quality-on-the-automatic-build),
all 18 responses matched their earlier controls across three small tasks,
two decode modes and three prefill settings.

For original Antirez Q4 C1 AR, the optimized Halo development build
selects four-head F32 attention on the first dense 2,048-token
chunk at 262,273 positions. The [matched check](docs/PROGRESS.md#december-16--automatic-first-block-selection-on-q4-ar)
measured 1,587.62 → 1,710.67 PP and 28.58 → 28.55 TG in tok/s.
This comparison covers the first block only. Use
`LIE_DIAG_F32_LONG_QUAD=0` for the diagnostic opt-out.

The [Q4 walk through 8K](docs/PROGRESS.md#december-16--q4-stability-through-8k)
repeated the first-block AR gain (1,588.36 → 1,707.77 PP in tok/s).
AR at 4K and 6K and all four MTP depths missed timing limits.
All 8,192 generated IDs matched. Longer-context stability remains open.

The [Q4 storage experiment](docs/PROGRESS.md#december-16--q4-index-storage-at-release-capacity)
saved 1.50 GiB per AR session and 1.62 GiB with MTP in the admission
estimate. Just one of eight timing checks passed. The original layout
remains the default.

The [Q2 sparse attention test](docs/PROGRESS.md#december-16--sparse-q2-attention-at-release-capacity)
improved incremental PP by 3.11–3.47% at 4K, 6K and 8K on Halo
in C1 AR and MTP. It used the explicit switch at 262,273 allocated
positions. At 2K the dense path stays unchanged.

The [Q4 sparse attention test](docs/PROGRESS.md#december-16--sparse-q4-attention-at-release-capacity)
saved 49–54 ms in GPU attention per sparse increment. Three of
eight full-path timing checks passed. The automatic selection
at 262,273 positions stays unchanged.

At native capacity 4,096 the optimized Halo Q2 C1 path now selects
Panel16 GDN and the following Q8 projection for the first 2,048-token
text chunk. [The controlled test](docs/PROGRESS.md#december-16--native-q2-gdn-selection)
on the preceding build isolated this change with one override. The
new default measured 1,688.12 PP / 30.67 TG in AR and 1,683.39 PP /
37.20 TG in greedy MTP. The larger allocation above already used that
pair through the release flags.

Outside first-block specializations, the optimized gfx1151 F32 path for
full 2,048-token AR C1 prefill chunks on original Antirez Q2 and Q4
reuses K/V loads across three query heads through 8,192 physical tokens
and across two through 262,144.
For full sparse chunks starting at 32K or later it shares one compact
block list between the head pairs, using the existing indexer scratch.
Beyond 64K the paired route requires that scratch span. If the span
is unavailable or the frontier exceeds 256K, the core uses the
existing scalar route.
Set `LIE_DIAG_F32_HEAD_TRIPLE=0` to measure the two-head short-context
path or `LIE_DIAG_F32_HEAD_PAIR_COMPACT=0` to disable compact block lists.
Set `LIE_DIAG_F32_HEAD_TRIPLE_COMPACT=1` to try the three-head reader
on the same compact block list during an eligible sparse chunk.

On the current guarded gfx1151 build, Antirez Q2 and Q4 use the
same text prompt dispatch for AR and MTP. Context, model layout,
chunk eligibility, available workspaces and C8 isolation still matter.
The predictor starts on decode. Its first draft uses the retained
target tail. The previous MTP-only attention and late prompt switches
belong to historical builds. A [C1 phase check](docs/PROGRESS.md#december-18--shared-halo-prompt-dispatch-at-c1)
on `9bc218034` observed zero predictor calls in PP2048, followed by
active drafting only in MTP decode. Q2 and Q4 each matched 127
common state sections and all logits across decoders. Q4 prefill
still varied by run. [Reader diagnostics](docs/PROGRESS.md#december-18--q4-prompt-read-boundaries)
located waits for n-gram rows on the original file. Record the
weight source independently of the KV cache settings.

[Build e53de50f4](docs/PROGRESS.md#december-18--qwen-predictor-starts-in-decode)
also excludes the unused predictor call from the standard target
source. Q2 and Q4 each matched across AR and MTP at both 2048 and
512 tokens per chunk. Changing chunk size changed the output in
both modes. Longer contexts, C8 and task quality need separate checks.

The earlier grouped F32 experiment at 262,273 allocated positions
measured 256K MTP prefill gains of 33.16% on Q2 and 30.62% on Q4 with
identical generated IDs. These figures describe that experiment.
[256K measurements](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md).

The [release benchmark and separate matched 2K replay](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md#separate-matched-2k-replay)
show different allocated contexts and RoPE modes. The paired short replay
confirms slower MTP prefill in the published alpha on both original models.
Its AR samples vary by run order.

## G01 development checkpoints

The [original Q2 AR repeat through 64K](docs/PROGRESS.md#december-18--original-halo-q2-ar-in-both-orders-through-64k)
measures 1362.73 and 1362.08 tok/s in the 34K–64K band of the reverse
pair. The [Q4 repeat through 32K](docs/PROGRESS.md#december-18--original-halo-q4-ar-in-both-orders-through-32k)
shows the 8K→10K prefill step on both builds.

The [Q4 lossless row backing replay](docs/PROGRESS.md#december-18--q4-ar-with-existing-lossless-row-backing)
uses one build and corpus with original GGUF and existing sealed rows.
At 10K–16K the two pairs reach 795.59 → 1184.89 and
804.63 → 1293.07 PP tok/s. All generated IDs match. This qualifies the
backing for the measured 16K C1 AR walk. The [follow-up through 32K](docs/PROGRESS.md#december-18--q4-ar-with-existing-lossless-row-backing-through-32k)
measures 669.21 → 1130.66 and 707.11 → 1157.09 PP tok/s in the
18K–32K band, with all 8,192 generated IDs matching. The 256K
validation with the same backing stays open.

The [original Q4 AR check](docs/PROGRESS.md#december-18--original-halo-q4-ar-with-the-two-binaries-in-both-orders)
runs both retained binaries through 8K in both orders at the
release allocation. Median pooled prefill is 1,185.45 and
1,203.27 tok/s. All 32 generated streams match. A separate
[page and reader diagnostic](docs/PROGRESS.md#december-18--original-q4-first-block-page-and-reader-attribution)
measures 259–380 ms of exposed PLE wait on the first block in
four current-build starts. The 256K walk results retain their
own measurements and scope.

On Strix Halo a [small HIP memory test](tools/qualification/row-backing/residency/README.md#fixed-address-context-growth)
replayed one graph across two mappings and checked a copy across the
page boundary. A [private Q4 C1 comparison](tools/qualification/row-backing/residency/context/README.md)
then mapped a smaller initial range for selected arrays. Through 8K,
both AR and MTP spent less time waiting for the reader in both pairs.
AR restore and MTP load missed the acceptance criteria. A subsequent
[20K diagnostic](tools/qualification/row-backing/residency/context/README.md#ten-frontier-diagnostic)
matched all 10,240 archived token IDs across the first mapping extension.
Restore regressed in both modes and MTP load remained slower. The
production path still allocates the full session at creation.

The [session lifetime check](tools/qualification/row-backing/residency/context/README.md#session-lifetime-and-initial-mapping)
measured acquisition and close as well as restore. Sizing the initial
mapping saved 6.83 and 13.74 ms combined over three late AR restores.
Both MTP pairs missed a gate. The first 2K requests used identical
mapping sizes but had very different waits for input pages. These
results keep the alternative experimental.

An [offline replay of the same Q4 walks](tools/qualification/row-backing/residency/context/README.md#prompt-pages-and-waits)
also found a gap after 8K. With observed waits and page surveys
accounted for separately, the MTP prefill remainder exceeded AR by
82–87 ms per 2,048-token block at 10K–20K. A subsequent
[Q4 dispatch comparison](tools/qualification/row-backing/residency/late/README.md)
enabled the packed GDN panel and deferred residual for the shared MTP
prompt under explicit overrides. It recovered 85 and 82 ms of that
remainder in the two orders. Published rates still use the full timers.
Decode took 32 ms longer over six blocks in the reverse order, so the
experimental predicates remain out of production.

The [automatic Q4 profile check](tools/qualification/row-backing/residency/late/profile/README.md)
removed the five explicit overrides. After 8K the default C1 path
stopped issuing wide down calls. Extending it through 20K in a private
benchmark reduced prefill time in both AR and MTP. The continuations
changed in all four pairs and three failed the decode timing requirement.
The production cutoff stays in place. This profile requires one configured
slot, so the result does not cover an eight-slot server.

The [10K score comparison](tools/qualification/row-backing/residency/late/profile/README.md#fifth-block-decisions-at-10k)
reproduced the change at the third generated token in fresh AR.
Both profiles passed two pre-rendered 10K tasks. A subsequent
[first-layer comparison](tools/qualification/row-backing/residency/late/profile/experts/README.md)
found smaller errors with the extended profile for all ten routed
experts on the last prompt token. Relative down error fell from
1.2497% to 0.0556% against the decoded Q4 weights.

The [fixed continuation check](tools/qualification/row-backing/residency/late/profile/forced/README.md)
keeps 128 decode IDs identical. Full fresh 10K AR prefill improved
35.17% and 27.54% in the two orders. Fixed decode changed +2.26%
and −0.33%. The measured private profile is available for further
qualification via `LIE_DIAG_QWEN_Q4_PREFILL_20K=1` in the integrated
gfx1151 build. The engine reads this option at creation for C1 text
prefill only. The [integrated 10K comparison](tools/qualification/row-backing/residency/late/profile/integrated/README.md)
measured AR PP gains of 30–36% and MTP PP gains of about 28%.
All eight natural-stop task checks passed. Free TG128 changed
continuation at the third token. The default stays at 8K pending
broader quality checks and evidence for the remaining frontiers.
The option does not select a decode kernel.

In the [12K AR control](tools/qualification/row-backing/residency/late/profile/integrated/choices/README.md),
changing only the fifth prefill block affected the first choice
after restoring the 10K snapshot. Changing only the sixth block
also affected it. Keep the faster prefill available for testing and
measure decode on identical continuations as well as free generation.
The original CPU review failed on decimal rounding. The corrected
offline review retained the failure and verified the recorded scores.

The [14K component comparison](tools/qualification/row-backing/residency/late/profile/integrated/choices/components/README.md)
reproduced the change from ID 11 to 248068 with six identical
preceding draws. The wide expert path was sufficient. Adding the
GDN panel and deferred HC left all 640 later corpus score vectors
unchanged relative to wide alone. Against the 8K cutoff, the wide
path changed 15 top choices. Broader task quality remains open.

The [projection crossover](tools/qualification/row-backing/residency/late/profile/integrated/choices/components/projection/README.md)
kept ID 11 with either gate/up or down changed in isolation. Only
the combination selected 248068 on this history. The combined
projection was closest to the F64 reference on the sampled row.
Keep the 8K cutoff pending independent task checks.

In two [14K natural-stop chat tasks](tools/qualification/row-backing/residency/late/profile/integrated/choices/components/projection/natural/README.md),
both prompt profiles applied the corrected case label and returned
the exact integer in JSON. Outputs matched in each pair. These C1
results leave other tasks and multi-user quality open.

The historical [late MTP target control](docs/reference/ABI.md)
required both the extended Q4 profile and
`LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL=1`. The current guarded build uses
the same late panel and residual gates with either decoder.
In the [10K shared prefill screen](tools/qualification/row-backing/residency/late/profile/integrated/README.md#separate-mtp-prefill-paths-at-10k)
both operations together improved MTP PP from 1,378.08 to 1,398.83
tokens/s. AR measured 1,406.56. All 128 generated IDs matched across
the five settings. The TG change within MTP reversed sign between
orders. That comparison covered prefill qualification.

The [Q4 C8 attention experiment](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q4-c8-unprofiled-attention-comparison)
on Halo used eight 2K prompts, MTP and the same binary in both orders.
The existing F32 selector raised prefill throughput 8.88% and 8.01%.
Aggregate decode fell 0.26% and 0.59%, exceeding control variation.
All 8,192 output IDs in that unprofiled comparison matched the AR
control. The [development selector](docs/reference/ABI.md#q4-c8-dense-prefill-control)
`LIE_DIAG_QWEN_Q4_C8_F32_PREFILL=1` now admits the initial dense
prompt independently of decode and of the C1 text selector. The
rates above belong to the earlier private build.

In the [native C8 crossover](tools/qualification/qwen-mtp-confidence/README.md#native-prompt-selector-december-17),
the median job prefill fell from 1,405 to 1,291 ms in AR and
1,404 to 1,291 ms in MTP. Across 16 cohorts all 128 output
streams matched their respective AR controls. Slower jobs
reversed the pooled prefill effect when the order changed.
The selector remains opt-in pending a reproducible phase gain.
In a [separate diagnostic](tools/qualification/qwen-mtp-confidence/README.md#per-prompt-crossover-inside-one-process),
the grouped path finished prefill sooner on 13 of 16 matched pairs.
Higher row-reader waits outweighed the advantage on the other three.
All 32 streams matched the original outputs.
In a [second instrumented check](tools/qualification/row-backing/residency/README.md#c8-worker-reads),
worker I/O matched process read bytes on 32/32 calls. The largest
wait reached 860 ms. All 16 pairs improved outside the wait and
10/16 improved with the full cost included.

With the [existing lossless row table](tools/qualification/qwen-mtp-confidence/README.md#native-c8-prefill-with-a-sealed-row-table)
available on both arms, all 64 streams matched. The first comparison
measured 1,593.62 AR and 1,593.42 MTP prefill tok/s on the grouped path.
MTP prefill cleared its timing screen. AR improved twice but the two
controls varied by 36.35%. In reverse order AR prefill improved from
1,461.94 to 1,590.82 tok/s with aggregate decode at 72.13 in both
arms. MTP improved by 2.21% overall but one pair lost 0.49%.
Across both orders, 32/32 AR and 26/32 MTP jobs had lower prefill
times. All 128 streams matched. These are C8 development results
with the existing decoder in both arms. Task quality on the C8
server remains open.

The [Halo Q2 C8 input comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-input-crossover)
uses one binary with two sets of eight physical 8K prompts. MTP reaches
100.42 tok/s on the December 4 inputs and 79.16 on December 11 inputs.
Four streams in the first set repeat just two token IDs each.
[Per-run acceptance and phase times](docs/development/validation/g01-halo-c8-inputs-2026-12-12.json).

The [Q2 C8 verifier diagnostics](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-target-hc-projection)
isolate recurrent buffer exchange, packed HC up and the
[Q8 output tile](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-target-q8-output)
on the December 11 inputs. Each comparison retains an AR control and
four uninstrumented MTP runs. With the Q8 tile, mean aggregate MTP
decode changes from 79.23 to 79.19 tok/s against 89.79 in AR.
The two pairs move in opposite directions.
All three switches default to off.

The [Q2 down comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-down-specialization)
checks why fewer MTP calls can take longer. On these inputs, shared
target calls fall from 133 to 92 while the positions they process
rise from 1,022 to 1,369. Seven single calls and 330 accepted drafts
bring the 687 batched user advances to 1,024 output tokens.

The [short IQ2 group comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-short-iq2-groups)
saves 4.27% on the isolated gate/up operator. On original Q2 at C8,
aggregate decode is 89.99 tok/s in AR. Mean MTP decode moves from
79.35 to 78.81 tok/s, with opposite changes in the two pairs. All six
runs match the archived output IDs. Production dispatch stays unchanged.

The [follow-up control](docs/development/validation/g01-halo-c8-order-2026-12-12.json)
repeated four MTP runs with the same binary and settings.
[Review failed](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-run-order)
because one stream changed its draft counts despite identical output.
These readings are excluded from performance claims.

In the [Halo Q4 adaptive MTP comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q4-zero-draft-timing),
grouping expert work when no draft is proposed changes mixed C8 aggregate
decode from 69.03 to 69.88 tok/s. Both configurations preserve all greedy
output IDs. The candidate misses the predeclared follow-up gate. The switch defaults off.

The [Halo Q2 draft filter comparison](docs/development/validation/g01-halo-c8-filter-cost-2026-12-12.json)
uses a single development build at C8. Pooled aggregate TG in tok/s for AR,
fixed MTP, adaptive MTP and filtered MTP is 89.03 / 78.67 / 84.32 / 84.98
on mixed inputs and 87.76 / 101.06 / 98.95 / 98.47 on repetitive inputs.
The latter include four streams with only two distinct output IDs each.
AR leads on mixed input. Fixed MTP leads on repetitive input.
The 0.60F confidence filter remains experimental.
See [timing and criteria](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-filter-timing).

The [Halo Q2 predictor KV comparison](docs/development/validation/g01-halo-c8-kv-cost-2026-12-12.json)
uses a single development build at C8. Pooled aggregate TG in tok/s for AR,
fixed MTP, adaptive MTP and adaptive KV-only is 88.87 / 78.13 / 84.62 / 84.73
on mixed inputs and 87.32 / 100.29 / 98.18 / 98.34 on repetitive inputs.
The latter include four streams with only two distinct output IDs each.
The KV-only option remains experimental. [Timing and criteria](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-q2-c8-predictor-maintenance-cost).

The [adaptive C8 experiment](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-c8-adaptive-mtp-verification)
reports pooled aggregate TG for AR, fixed MTP and adaptive MTP on original
Q2. The rates are 88.84 / 78.16 / 83.21 tok/s on the mixed inputs and
87.04 / 100.01 / 98.50 on the more repetitive set. Adaptive MTP stays
off by default after the [two-order comparison](docs/development/validation/g01-halo-c8-vector-cost-2026-12-12.json).
The separate [Q2 and Q4 traces](docs/development/validation/g01-halo-c8-vector-trace-2026-12-12.json)
check draft acceptance and state advancement.

The [full Halo C8 rebuild](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-c8-clean-build-after-the-predictor-repair)
uses eight 8K prompts, chunk 2,048 and greedy TG128 per user.
After the compact predictor repair, aggregate decode on these inputs
is 72.12 AR and 70.56 MTP for Q4, 87.26 AR and 78.26 MTP for Q2, in tok/s.
All 8,192 output IDs match their references. The [paired measurements](docs/development/validation/g01-halo-c8-clean-2026-12-12.json)
compare modes on one build. They do not measure a speedup from the repair.

The December 12 [unified Halo C1 corpus walk through 256K](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#unified-halo-c1-release-walk-through-256k)
matches all 512 output streams of the December 5 release on the same
physical inputs. Relative to the release, median frontier Q2 AR PP rises
10.10%. MTP TG rises 7.14% Q2 and 10.73% Q4. The Q4 AR first frontier
varies substantially across runs. [Matched frontiers](docs/development/validation/g01-halo-unified-walk256k-2026-12-12.json).

The December 11 Halo [C1 corpus walk through 256K](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#current-halo-c1-release-walk-through-256k) places the December 5 release, the December 10 integrated build and `67bce4242` on the same physical Q2/Q4 input and timer. All 512 output streams match. Against December 10, median frontier MTP TG rises 2.67% for Q2 and 9.90% for Q4. Median Q4 AR PP falls 6.15%. These are single-walk depth comparisons. [Measured frontiers](docs/development/validation/g01-halo-c1-current-walk256k-2026-12-11.json).

The Spark Q4 development build `162ab9784` groups partial prefill chunks
from 1,024 to 2,047 rows. Same-binary C1 AR at 7,676 physical tokens
improves whole-prompt PP by 48.65% and 49.23% in two pairs with chunk2048,
TG128 and cache off. All measured IDs and logit hashes match the qualified
opt-in, including the 1,024-token cutoff. [Paired data](docs/development/validation/g01-spark-q4-grouped-tail-default-2026-12-12.json).

Each comparison uses 2,048 physical prompt tokens, chunk2048, capacity4096,
C1 and cache off. Halo reports harmonic means and Spark reports medians in
tokens/s. The native-reference and packed shared-down comparisons use ABBA
followed by BAAB, with four samples per arm. The IQ2-only Spark diagnostic retains the
earlier FP8 policy. The Q2_K down and later Q8 comparisons use original weight
precision in both arms. The Spark GDN and packed Q8 QSA comparisons use
opt-in qualification builds. The [December 5 release walk](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md)
uses a separate context and checkpoint protocol.

| Case | Output tokens | Control PP / TG | Candidate PP / TG |
| --- | ---: | ---: | ---: |
| Halo Antirez Q2 MTP | 128 | 1,403.76 / 35.297 | 1,518.72 / 35.291 |
| Halo Antirez Q4 MTP | 128 | 1,469.39 / 33.670 | 1,599.55 / 33.683 |
| Halo Antirez Q2 MTP · dense F32 finalization | 128 | 1,523.62 / 34.543 | 1,592.17 / 35.253 |
| Halo Antirez Q4 MTP · dense F32 finalization | 128 | 1,598.00 / 33.125 | 1,668.30 / 33.681 |
| Halo Antirez Q2 MTP · verified short default | 128 | 1,518.05 / 34.587 | 1,586.27 / 35.374 |
| Halo Antirez Q4 MTP · verified short default | 128 | 1,598.77 / 32.647 | 1,665.60 / 33.565 |
| Spark Antirez Q2 AR · IQ2 kernel only | 32 | 1,118.44 / 29.205 | 1,916.44 / 29.177 |
| Spark Antirez Q2 AR · restore original weight precision | 32 | 1,917.22 / 28.998 | 1,794.73 / 28.876 |
| Spark Antirez Q2 AR · original Q2_K down kernel | 32 | 1,798.45 / 28.971 | 1,923.87 / 28.928 |
| Spark Antirez Q2 AR · original Q8 warp geometry | 32 | 1,924.19 / 28.941 | 1,952.71 / 28.817 |
| Spark Antirez Q2 AR · GDN Q8 without code preparation | 32 | 1,952.29 / 28.853 | 1,751.12 / 28.826 |
| Spark Antirez Q2 AR · GDN Q8 with startup code preparation | 32 | 1,951.54 / 28.786 | 2,056.09 / 28.850 |
| Spark Antirez Q2 AR · corrected PLE token history order | 32 | 2,073.99 / 28.765 | 2,054.66 / 28.883 |
| Spark Antirez Q2 AR · original F16 complete-tile HC | 32 | 2,066.74 / 28.795 | 2,167.46 / 28.750 |
| Spark Antirez Q2 AR · original Q8 GDN output projection | 32 | 2,164.78 / 28.777 | 2,206.90 / 28.733 |
| Spark Antirez Q2 AR · original F16 exact-subset HC-down | 32 | 2,210.55 / 28.729 | 2,243.43 / 28.752 |
| Spark Antirez Q2 AR · packed Q8 QSA candidate | 32 | 2,265.76 / 28.766 | 2,272.71 / 28.604 |
| Spark Antirez Q2 AR · direct typed GDN prefill | 32 | 2,259.70 / 28.611 | 2,291.20 / 28.679 |
| Spark Antirez Q2 AR · guarded Q8 QSA output candidate | 32 | 2,297.72 / 28.739 | 2,304.43 / 28.521 |
| Spark Antirez Q2 AR · original F16 HC injection | 32 | 2,334.54 / 28.476 | 2,352.78 / 28.457 |
| Spark Antirez Q2 AR · parallel HC write and normalization | 32 | 2,356.55 / 28.470 | 2,375.68 / 28.495 |
| Spark Antirez Q2 AR · exact F32 decode with workspace reclaim | 32 | 2,353.46 / 28.390 | 2,369.44 / 29.041 |
| Spark Antirez Q2 AR · native versus integrated without exact F32 | 32 | 2,398.05 / 29.144 | 2,372.27 / 28.482 |
| Spark Antirez Q2 AR · native versus guarded release preset | 32 | 2,386.49 / 29.213 | 2,374.31 / 28.940 |
| Spark Antirez Q2 AR · packed shared down with joined gate/up | 32 | 2,400.26 / 29.018 | 2,404.29 / 28.963 |
| Spark Antirez Q2 AR · native versus combined Q8 candidate | 32 | 2,410.07 / 29.153 | 2,409.57 / 28.968 |
| Spark Antirez Q4 AR · exact grouped prefill candidate | 32 | 141.77 / 25.867 | 316.82 / 26.230 |
| Spark Antirez Q4 AR · shared Q8 matrix prefill | 32 | 316.33 / 26.099 | 319.06 / 26.131 |
| Spark Antirez Q4 AR · two outputs per warp in grouped MXFP4 down | 32 | 318.93 / 25.968 | 403.74 / 26.047 |
| Spark Antirez Q4 AR · aligned grouped Q4_K gate/up default | 32 | 444.39 / 25.627 | 493.25 / 25.650 |
| Spark Antirez Q4 AR · restored single-row decode | 32 | 492.12 / 25.623 | 492.60 / 25.932 |

The combined Q8 candidate matches all 256 output IDs in the 2K comparison.
Median prefill is within 0.02% of the native build and median decode is
0.63% lower. A separate four-case quality check matches all 1,513 output
IDs and finish reasons, including two responses that reach the token cap
and an incomplete memo rewrite.
[Matched Spark Q8 comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-q8-versus-native-at-fixed-2k).

The original Q4 grouping comparison uses one resident warmup before each
of four same-binary trials. The 2K prefill and decode logit hashes and
all generated IDs match the archived Q4 control. Separate device traces
verify that the local Spark release preset selects both grouped operators
at 2,048 prefill rows.
[Matched Spark Q4 comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#grouped-q4-original-weight-comparison-at-2k).

The normal Spark Q4 development build restores the measured single-row
decode kernels. Both fixed-2K pairs gain 1.04–1.12% TG with exact output
IDs and logit hashes. Prefill changes by −0.004% and +0.307%.
[Matched decode comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-normal-q4-c1-decode-at-fixed-2k).

The shared Q8 comparison measures original Q4 AR using the grouped path
in both settings. The prefill gain is 0.86–0.99% across the two pairs.
Generated IDs and three separate quality-task outputs match. The
changed floating-point order produces different logit hashes. A separate
device check verifies automatic dispatch in the guarded grouped
2,048-row path.
[Shared Q8 timing and qualification](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-common-q8-paths-and-routed-q4-attribution).

The grouped MXFP4 down comparison reuses each activation vector across
two output rows per warp. Both original-Q4 AR pairs gain 26.38–26.66%
PP with the same generated IDs and logit hashes. The local timing and
trace replay passes after the remote collector's finalizer error.
Both arms pass three cold serving tasks. The rebuilt development
preset selects the variant for grouped 2,048-row prefill with
the standard route tile.
[Original Q4 results and release receipts](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-grouped-mxfp4-down-at-fixed-2k).

The rebuilt aligned gate/up default uses the same original Q4 weights
and reduction as the opt-out. The two fixed-2K pairs gain 10.78–10.99%
prefill, with matching logits, output IDs and decode dispatch.
[Matched stage and timing evidence](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4_k-aligned-gateup-transport).

The same Spark builds run one matched original Q2 walk each through
262,015 physical tokens. At that frontier the observed native and
candidate prefill rates are 1,761.52 and 1,411.63 tok/s. All 768
generated IDs match.
[Matched Spark Q8 walk through 256K](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-q8-versus-native-through-256k).

The same-source deep QSA comparison measures 1,409.14 → 1,757.29 tok/s
PP at 262,015 positions with refinement OFF and ON. Both ABBA pairs
preserve output IDs and prefill logits. The original-model dispatch capture
and release-preset confirmation use separate scopes documented below.
[Measured Spark refinement](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-deep-qsa-refinement-through-256k).

The PLE correction restores all 32 historical native output IDs for this
Spark prompt.
The combined Spark release-preset candidate completes three C1 samples
at 2,048 physical prompt tokens and 32 output tokens. Median PP/TG are
2,311.56/28.94 tok/s. A separate capture localizes the initial C2 divergence
to the recurrent state of decoder layer 0. The corrected build records
2,303.93/28.99 tok/s at C1 and preserves all 45 output streams at C1–C8.
Its matched C1 walk reaches 1,367.81/25.85 tok/s at 262,015 physical tokens
and preserves all 768 output IDs across six frontiers. The long walk has
one sample per frontier. Broader Spark acceptance remains open.
The [Point UD replay](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#december-17-development-replay)
shows a 15% prefill loss and diverging tokens with nearly unchanged decode rates.
The later Spark release-preset comparison at 262,015 physical tokens
measures 1,393.65 → 1,738.34 tok/s prefill with exact output IDs and prefill
logits on the tested original Q2 C1 AR walks.
The separate 64K-to-128K append comparison measures
1,813.72 → 1,933.28 tok/s prefill with the restored scorer and selector.
The complete preset against the retained native binary measures 1,766.03 →
1,738.12 tok/s prefill at 262,015 tokens, with exact output IDs and prefill
logits. Median whole-walk time is 292.77 → 305.63 s. Snapshot capture
accounts for 10.90 s of the additional time.
With automatic checkpoint capture, a new native comparison measures
292.06 → 295.77 s for the whole walk and 0.20 → 0.21 s for capture.
All output IDs and prefill-logit hashes match at six physical frontiers.
[Automatic capture data](docs/development/validation/g01-spark-auto-checkpoint-walk256k-2026-12-11.json).
[Deep QSA preset data](docs/development/validation/g01-spark-deep-qsa-refine-walk256k-2026-12-11.json).
[Combined Spark evidence](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-release-build-and-initial-sp18-results).
[Spark cohort and long-walk data](docs/development/validation/g01-spark-qualification-2026-12-10.json).
The current Spark Q2 and Q4 development build completes fixed PP2048, chunk2048
and TG32 at C1, C2, C4 and C8. The C1 per-user PP/TG medians are
2,399.03 / 28.90 on Q2 and 399.89 / 25.29 on Q4. At C8 whole-sample output
rates including prompt processing are 24.70 tok/s on Q2 and 5.71 tok/s on Q4.
All 60 output streams match the archived reference for their model.
[Spark fixed-2K cohort data](docs/development/validation/g01-spark-fixed2048-cohorts-2026-12-11.json).
A separate fixed-2K run on `ca0b4c1a1` measures C8 aggregate decode service
at **67.99 tok/s** on Q2 and **61.48 tok/s** on Q4. The corresponding
end-to-end rates, including prompt processing, are 24.56 and 6.84 tok/s.
All 36 output streams match their archived references.
[Spark decode-service receipts](docs/development/validation/g01-spark-fixed2048-decode-service-2026-12-12.json).
On original Q4 C1 AR, the Spark context walk reaches 65,536 tokens
at 390.55 / 24.16 tok/s on its final increment. A separate cold
131,072-token request reaches 387.61 / 24.24 tok/s. A platform thermal stop
ended the unpaced walk before its incremental 128K point. A separate cold
256K request also hit that limit.
[Spark Q4 context data](docs/development/validation/g01-spark-q4-context-2026-12-11.json).
A paced shared-core run reaches 262,015 tokens with zero prefix replay and
373.36 / 23.77 tok/s on its final suffix. Whole invocation is
1090.27 s including 360.01 s of pauses. The 64K and 128K output
streams match their retained Q4 references.
[Paced Spark Q4 data](docs/development/validation/g01-spark-q4-paced-2026-12-11.json).
The normal Spark Q4 build `c469cfd5f` repeats the four paced frontiers.
At 262,015 tokens, incremental PP/TG are **393.71 / 23.53 tok/s**.
Against the aligned build, TG improves 1.00–1.41% across the four
frontiers while PP stays within 0.081%. All 512 output IDs match the
two earlier builds. Each build contributes one sample per frontier.
[Matched paced comparison](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-restored-single-row-decode-through-256k).
Long-context Spark cohorts reach C8 on both original checkpoints.
The historical Q4 C4 and C8 failures led to a correction in the GDN
decode projection. The corrected development replays match all 3,584
generated IDs against both same-build and archived C1 controls across
Q2 and Q4 C2/C4/C8. The integrated and diagnostic builds are identified
per row. SP18 is still open.
[Historical cohort data](docs/development/validation/g01-spark-long-cohorts-2026-12-11.json)
and [cohort replays](docs/development/validation/g01-spark-gdn-cohort-parity-2026-12-11.json).

The deeper original Q2 replay reaches C4 at **131,072** and C2 at **262,015**
physical tokens per user, with per-user PP/TG of **1,966.69 / 11.95** and
**1,632.77 / 15.30**, respectively. All 768 output IDs match the two retained
C1 runs. Each rate comes from one cold cohort.
See the [deep Q2 replay](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q2-deep-c4-and-c2-cohorts).

On `ca0b4c1a1`, original Spark Q2 at **131,072 physical tokens per user**
measures **2,046.46 / 26.72 PP/TG** at C1 and **1,958.22 / 7.67 PP/TG**
per user at C8. The C8 aggregate decode service is **59.33 tok/s** and
end-to-end output is **1.85 tok/s**, including all eight prompts.
All 1,024 C8 output IDs match the same-build C1. Each width contributes
one cold observation.
[Matched Spark Q2 128K data](docs/development/validation/g01-spark-q2-128k-c1-c8-2026-12-12.json).

The unified Spark build `715e22041` adds matched C1, C2 and C4
observations at the same **131,072 physical tokens per user**. Per-user
PP/TG are **2,039.99 / 26.68** at C1, **1,958.03 / 16.40** at C2 and
**1,958.98 / 12.25** at C4. C4 reaches **48.12 tok/s** in aggregate
decode service and **1.84 tok/s** end to end across four cold prompts.
All 896 IDs match the retained C1 reference.
[Unified Spark Q2 128K data](docs/development/validation/g01-spark-q2-128k-unified-c1-c2-c4-2026-12-12.json).

On `ca0b4c1a1`, **262,015 physical tokens per user** give
**1,876.36 / 25.88 PP/TG** at C1 and **1,633.01 / 11.32 PP/TG** per
user at C4. C4 reaches four decode rows, with **44.79 tok/s** combined
decode service and **0.78 tok/s** end-to-end across the four cold prompts.
All 512 C4 output IDs match the same-build C1. Each width contributes
one cold observation.
[Matched Spark Q2 256K data](docs/development/validation/g01-spark-q2-256k-c1-c4-2026-12-12.json).

The normal Spark build `c469cfd5f` runs original Q4 at **16,384 tokens
with C4** and **65,536 tokens with C2**. Per-user PP/TG are **486.26 / 11.03**
and **478.30 / 13.85 tok/s**, respectively. Both cold cohorts reach the
requested decode width and all 768 IDs match their retained C1 sequences.
[Normal Q4 cohort replay](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-normal-original-q4-16k-c4-and-64k-c2).

At **16,384 tokens per user** the same normal Spark Q4 build reaches
**486.90 / 25.15 tok/s** PP/TG at C1 and **487.28 / 7.82 tok/s** per
user at C8. The eight sessions match all 1,024 output IDs against the
same-build C1 control. The aggregate end-to-end rate is 3.58 tok/s at
C8, with prefill included. Each width contributes one cold observation.
[Matched Q4 C1 and C8](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-matched-c1-and-c8-at-16k).

At **131,072 physical tokens per user**, the same Spark Q4 build reaches
C2 AR with **470.18 / 14.28 tok/s** median per-user PP/TG and all 256
output IDs matching its paced C1 reference. The one cold cohort measures
0.45 tok/s end to end including both prompts.
[Spark Q4 128K C2](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-c2-at-128k).

At **262,015 physical tokens per user**, the same Spark Q4 build reaches
C2 AR with **440.76 / 13.83 tok/s** median per-user PP/TG and all 256
output IDs matching its paced C1 reference. The one cold cohort measures
0.21 tok/s end to end including both prompts.
[Spark Q4 256K C2](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-c2-at-256k).

The original Q4 **128K C4** repeat reaches **468.78 / 10.57 tok/s**
median per-user PP/TG at 131,072 physical tokens per user. All 512
output IDs match the same-build paced C1. End-to-end throughput is
0.45 tok/s including all four cold prompts. The peak platform reading
is 85.7 °C with the 100 °C ACPI guard and 11.0 °C of minimum GPU margin.
[Matched Spark Q4 128K C4 data](docs/development/validation/g01-spark-q4-128k-c4-2026-12-12.json).

The original Q4 continuous **256K C1** check reaches **440.57 / 23.51 tok/s**
PP/TG on the same 262,015 physical tokens as the paced reference. All
128 output IDs match. Request TTFT is 594.74 s, with all prompt work
included. [Matched Spark Q4 256K C1 data](docs/development/validation/g01-spark-q4-256k-c1-2026-12-12.json).

[Matched Halo replay through 256K](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#matched-halo-c1-release-walk-through-256k)
records all four Q2/Q4 AR/MTP modes on the integrated candidate and exact
agreement with all 512 published output sequences. The warmed Q4 MTP
repeat against the prior development build measures 1,660.25 versus
1,656.52 tok/s PP at 2K. The single cold-start samples remain in the data.
On Halo with original Q2 and YaRN2, the local development build
reaches 1,319.62 / 35.566 tok/s at 6K and 1,326.52 / 33.766 tok/s at 8K
with automatic MTP. PP times each new 2,048-token block and
excludes snapshot restore. The same-binary opt-out comparison
keeps output IDs and speculative counters exact.
[Matched Halo Q2 continuation data](docs/development/validation/g01-halo-q2-mtp-continuation-2026-12-11.json).

The same-binary short MTP replay with DPP score reduction measures 1,590.69 → 1,606.74 tok/s PP on Q2 and 1,671.44 → 1,693.11 tok/s PP on Q4.
The subsequent four-head opt-in comparison reaches 1,617.91/35.35 tok/s
on Q2 and 1,700.49/33.70 tok/s on Q4 at fixed 2K. All timed output IDs
and speculative counts match. [Matched four-head evidence](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#four-head-dense-f32-attention-at-fixed-2k).
The separate Q4 AR resident-model repeat measures 1,579.97 → 1,584.23
tok/s PP at 2K from archived alpha to the integrated build. Six steady
samples per arm use the prepared-phase timer with prefix reuse disabled.
[Matched resident-model evidence](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#q4-ar-fixed-2k-repeat-with-a-resident-model).
On Halo original Q2 and Q4 C1 adaptive MTP, the grouped device verifier
raises decode in both paired comparisons. Each model uses its own
development binary, 8,192 physical input tokens, chunk2048 and TG96.
PP times the entire prompt. Output IDs and speculative counters match.
[Samples and verifier receipts](docs/development/validation/g01-halo-mtp-c1-8k-verifier-2026-12-11.json).

| Original model | Control PP / TG | Automatic PP / TG | Paired TG changes |
| --- | ---: | ---: | ---: |
| Q2 | 1,379.66 / 34.496 | 1,377.33 / 35.240 | +2.04% / +2.18% |
| Q4 | 1,231.36 / 31.363 | 1,227.00 / 34.014 | +8.44% / +8.48% |

At physical 8K C8, the December 11 Halo Q2/Q4 replay preserves all 32 output streams per model. Aggregate decode is 89.27 AR / 80.20 MTP tok/s for Q2 and 72.86 AR / 71.13 MTP tok/s for Q4. The same-binary Spark Q4 transport comparison improves per-user PP from 439.94 to 488.25 and measures per-user TG of 7.998 and 8.018. See the [C8 measurements and receipt identities](docs/development/validation/g01-current-c8-qualification-2026-12-11.json) for the distinct timer scopes.

The separate Spark Q4 C8 control after restoring the C1 decode kernel
measures **488.783 → 488.776 PP** and **8.010 → 8.022 TG** per user. All
4,096 output IDs match. The two decode timing pairs change in opposite directions.

In the same-window Halo Q4 C8 repeat at 8K per user, aggregate AR TG
measures 73.02 → 72.99 tok/s and MTP PP measures 1,190.67 → 1,190.31 tok/s.
All 64 archived output streams are exact.
[Matched Q4 C8 data](docs/development/validation/g01-halo-q4-c8-matched-2026-12-11.json).
Two later C1 AR comparisons use PP2048 and equal inputs in each pair.
At the 8K Halo frontier, incremental PP rises 1,336.19 → 1,376.65 tok/s
on Q2 and 1,357.02 → 1,399.94 tok/s on Q4 with TG128. On Spark Q4, the fixed
2K comparison with TG32 measures 403.87 → 460.02 tok/s PP. Output IDs match
within each comparison. [Matched prefill data](docs/development/validation/g01-paired-prefill-2026-12-11.json).
[Results and receipts](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md)
· [checkpoint data](docs/development/validation/g01-fixed2048-checkpoints-2026-12-10.json).

### Q2 and Q4 AR first-block key prefetch

The optimized gfx1151 provider prefetches the next key for original
Antirez Q2 and Q4 AR C1 on the initial dense 2,048-token block at 4,096
positions. The [matched comparison](tools/qualification/qwen-mtp-confidence/README.md#q2-ar-control-and-http-confirmation)
on `d5d67001f` selected this path explicitly. Control and candidate
measured 1,679.33 / 30.74 and 1,695.66 / 30.73 PP / TG in tokens/s.
All four Q2 PP pairs improved. The selector leaves MTP, other
capacities and decode unchanged. The diagnostic
`LIE_DIAG_F32_AR_KEY_PREFETCH=0` restores ordinary AR key loading.

On `3cd7e3c8f` the [automatic comparison](tools/qualification/qwen-mtp-confidence/README.md#automatic-q2-selection)
measured 1,682.33 / 30.76 with ordinary loads and 1,697.66 / 30.72
with the default. All four AR prefill pairs improved. The paired
median decode change was −0.045%. MTP controls measured 1,704.68 / 37.37
and 1,696.42 / 37.40. These figures apply to the short C1 workload.

On the same build, [Q4 with an explicit override](tools/qualification/qwen-mtp-confidence/README.md#q4-ar-control-and-http-confirmation)
measured 1,716.80 / 28.99 with ordinary loads and 1,730.60 / 28.99
with prefetch. The change to automatic selection covers only the
Q4_K gate and up projections with MXFP4 down on this path. Multi-user
serving keeps exclusive ownership across every chunk of a cold prompt.

The [automatic Q4 comparison](tools/qualification/qwen-mtp-confidence/README.md#automatic-q4-selection)
on `c3e7edde6` measured 1,718.95 / 28.99 with ordinary loads and
1,733.65 / 29.00 with automatic AR selection. All four PP pairs
improved. TG remained within control variation. The two MTP controls
measured 1,738.32 / 37.21 and 1,734.19 / 37.20. No long-context
or C8 speedup follows from this C1 measurement.

### Halo shared short prefill

Same-binary medians in tokens/s at PP2048, chunk2048, TG128, C1, native
4,096-position allocation and cache off. The paired AR control and shared
prefill comparisons match full logits and generated IDs.

| Original model | AR control PP / TG | AR shared prefill PP / TG | MTP shared prefill PP / TG |
| --- | ---: | ---: | ---: |
| Q2 | 1,561.05 / 30.59 | 1,662.69 / 30.70 | 1,616.40 / 35.28 |
| Q4 | 1,598.82 / 28.92 | 1,699.26 / 28.94 | 1,701.57 / 33.71 |

[Matched AR and MTP evidence](docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md#why-short-ar-prefill-trails-mtp).

## Qualified Halo execution paths

For AR C1 on the original Antirez Q2 and Q4 models, this provider
also selects lossless packed HC-down and HC-up readers when their mirrors
fit the shared GPU memory budget. The eligible one-row HC-down projection
applies SiLU in its device epilogue. Wider cohorts, MTP and vision use the
native readers.

For an explicit gfx1151 build with the optimized Qwen provider and DS4
state access, `LIE_QWEN_C1_GREEDY_VOCABULARY=ON` enables exact greedy
vocabulary selection for eligible single-stream AR requests. Set the
CMake option when building both the verified provider and LIE clients.
The variant uses an extra 400,308,000 bytes of GPU workspace. Sampling
and score consumers can use the native dense projection. The diagnostic
`LIE_DIAG_Q8_SESSION_GREEDY=0` keeps the same workspace and selects the
native vocabulary route for a matched comparison.
For eligible gfx1151 AR C1 models, `LIE_DIAG_Q8_SESSION_GREEDY_RAW=1`
selects exact refinement on the original Q8_0 output tensor and saves
606.25 MiB versus the planar binding. The ordinary-provider GPU check
for this opt-in is pending.
With that build, `LIE_DIAG_Q8_SESSION_PROGRESSIVE=1` selects a
four-bit bound followed by selective fifth-bit tightening. Survivors
are still evaluated with the original Q8_0 scores. This diagnostic
adds 1,986,560 bytes to the preview workspace. Set the same
environment value for the entire process.

For the optimized gfx1151 provider, build both the provider and LIE
clients with `LIE_QWEN_C1_FUSED_ROUTER=ON` to enable exact F16 router
fusion for eligible single-stream AR requests. The fused kernel writes
the native router scores and shared gate, then selects the same experts
and probabilities. The kernel plan reports the fused route separately.

For eligible single-stream AR requests, `LIE_QWEN_C1_MOE_Q8_REUSE=ON`
builds the verified gfx1151 provider and both clients with one shared
Q8_1 activation row for the shared and routed gated expert projections.
The kernel plan reports the reuse on the decode `shared.up` entry.

For plain thinking chat, the server and bench can recover when the model
selects end of turn during reasoning. Use `--recover-reasoning-eos` to try
recovery after nonempty reasoning, including prose. Use
`--recover-reasoning-draft-eos` to restrict it to a complete hidden JSON
object. Both default to off. The core commits the model's separator and
lets it sample the answer within the original token limit.
[Coverage on original Mini responses](docs/development/validation/mini-open-reasoning-eos-r1355-2026-11-22.json).

The [selected medium Mini comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-SELECTED-R1260.md)
reports task wall times against Gufo and separates standalone parser warnings
from warnings delivered with rejected replies. The ten-task cohort passed all
ten original verifiers.

The [full-prefix row comparison](docs/development/validation/mini-reference-prefix-hashes-r1241-r1242-2026-11-19.json)
finds 623,680 matching row hashes at the first five layers' HC-down boundaries,
while final reference logits still vary. This limits the earlier layer-4 causal
hypothesis; it is not a quality fix. Both diagnostic processes are retired,
685 collected hashes verify, and original high/medium remain **16/19**.

The [matched reference captures](docs/development/validation/mini-reference-blas-repeat-r1240-2026-11-19.json)
localize the first saved numerical divergence after recurrent layer 4; the
reference still cannot serve as a unique accuracy oracle. Both processes and
external closure passed, with 425 hashes verified. No Mini score or runtime change.

The [headless lifetime audit](docs/development/validation/mini-headless-generated-lifetime-r1239-2026-11-19.json)
identifies a close-order defect in the model-generated task program. An isolated
HOST witness confirms the defect, but the historical wait remains unattributed.
No benchmark/runtime patch or score change: high/medium remain **16/19**.

The [source-budget server integration](docs/development/validation/mini-source-budget-server-r1237-r1238-2026-11-19.json)
is now qualified on two short original-weight MTP requests: traced and untraced
physical outputs match and both servers close successfully. Six numerical
archives remain unchanged. The first external port check failed; its separately
retained later check passes. All 79 collected hashes and local review agree.
This completes a diagnostic correction, not a quality fix: **high/medium remain
16/19; three anomalies closed / five open**. No original task was retried.

The [actual QSA top-k check](docs/development/validation/mini-reference-topk-actual-r1233-r1236-2026-11-19.json)
captures 192 last-query rows from a retained failed prefix, then replays four
real score vectors: all 4,096 checked selections keep the original membership.
The broad-tie instability seen synthetically is not observed in this cohort.
Both scopes are retired; 1,166 collected hashes verify. No production or original
task change: **high/medium 16/19; three anomalies closed / five open**.

The [fixed-input SGEMM check](docs/development/validation/mini-reference-sgemm-r1223-r1226-2026-11-18.json)
passes 112 synthetic executions across two processes, with exact repeatability
and independent FP64 checks. The observed atomics mode is zero. This narrows
the reference investigation without explaining its whole-model variation.
A source audit identifies top-k boundary ties as a separately testable
hypothesis; no actual membership change or production fix is yet demonstrated.
The GPU scope is released and externally verified. **Original high/medium remain
16/19; three anomalies closed / five open.**

The [unmodified reference repeatability control](docs/development/validation/mini-reference-repeatability-r1218-r1222-2026-11-18.json)
finds different final logits in two executions of the same saved F32 reference,
input and runtime: centered RMS 1.414881, maximum absolute difference 7.298150.
The earlier historical-row mismatch cannot be attributed solely to observation.
Internal reference captures remain unqualified; failed reviews are preserved.
Both diagnostic scopes are externally retired, with no production quality fix
or original task retry. **High and medium remain 16/19; 3 closed / 5 open.**

The [final-prompt observation check](docs/development/validation/mini-prompt-tail-r1215-r1217-2026-11-18.json)
captures 96 LIE endpoints at token 31,183 and preserves the original failed
prompt's complete logits exactly. The observed reference differs from its saved
baseline, so the paired comparison is rejected and its failed review is retained.
Both scopes are externally retired. No production quality fix or task retry:
**original high and medium remain 16/19; three anomalies closed / five open**.

The [first routed-MoE check](docs/development/validation/mini-moe-routed-r1211-r1214-2026-11-18.json)
completes the observed first-block interval: all 20,480 routing slots and tile
maps agree; top-ten IDs and activation packing match exactly. Independent GPU
FP64 comparisons pass predefined bounds for IQ2 gate/up, Q2 down and the final
MoE combination on four captured rows. Both scopes are externally retired;
130 capture and 58 reference files rehash locally. This is a bounded numerical
qualification, not a quality correction. The next investigation must establish
a causal difference at a retained failed generation prefix, rather than repeat
the completed first-block checks. **Original high and medium remain 16/19;
three anomaly IDs closed / five open.**

The [preceding router/shared check](docs/development/validation/mini-moe-input-r1207-r1210-2026-11-18.json)
now binds actual F32 router, Q8 shared-pair and F16 shared-down inputs. Independent
FP64 GPU comparisons pass predefined local bounds; the passive replay preserves
all final logits. Q8 versus F32 shared input changes the down output by 0.07602%
relative L2 on this cohort, without proving a generation cause. Both scopes and
external retirement pass. Routed selection/experts and combination are covered
by the later bounded check above.
Production and original Mini remain unchanged: **16/19; 3 closed / 5 open**.

The [first FFN HC check](docs/development/validation/mini-hc-ffn-r1203-r1206-2026-11-18.json)
now follows actual down/up, SiLU, mixing and injection on sixteen captured
prefill rows. Independent GPU FP64 comparisons meet predefined local bounds.
The packed Q8 activation view also matches its quantization contract, with
0.6546%relative-L2 error versus the native F32 values; this is expected lossy
quantization, not a quality verdict. Original final logits are unchanged.
Both scopes, local reviews and external retirement pass; normal/sanitized HOST
checks pass. Next bind the actual shared/router/routed consumers. Production
and original Mini remain unchanged: **16/19;3 anomaly IDs closed /5 open**.

The [original-prefix GDN state check](docs/development/validation/mini-gdn-state-r1186-r1189-2026-11-18.json)
now compares all12,582,912 recurrent outputs,786,432 final-state values and32,768
Q/K normalization rows against independent FP64 GPU work. Declared diagnostic
thresholds pass; shared native decay/beta and sigmoid remain explicit limits.
The [headless74/73 response gap](docs/development/validation/mini-headless-final-handoff-r1190-2026-11-18.json)
is reconciled with exact physical replies and the original agent's deferred
trajectory recording. The Docker/Tmux stall itself remains unexplained.
[Eight normal/sanitized HTTP/core checks](docs/development/validation/mini-source-budget-http-r1191-2026-11-18.json)
complete the R1180 source-budget HTTP validation using the already cached SDK.
Production generation, original tasks/rewards and anomaly3closed/5open are unchanged.

The [R1183–R1185 independent FP64 GPU check](docs/development/validation/mini-gdn-fp64-r1183-r1185-2026-11-16.json)
validates 49,152 first-GDN projection values and 10,240 convolved/activated values
against predefined local FP32 error bounds on captured original operands.
All five deliberately incorrect comparisons are rejected; local replay agrees.
The first rocBLAS attempt failed its synthetic gate and remains failed; the
independent gfx1151 kernel succeeds. Production precision and original tasks
are unchanged. This is a local numerical check, not a generation-quality fix:
**3 closed / 5 open** anomaly items remain.

The [R1180 diagnostic budget correction](docs/development/validation/mini-sampling-source-budget-r1180-2026-11-16.json)
separates source callbacks (up to16M after rebuild) from serialized records
(still at most4M), with unchanged byte/scratch bounds and explicit failure on
exhaustion. Twelve focused normal/sanitized HOST CTests pass; the original
failed capture remains failed under the new reader. Complete HTTP requalification
is pending the unavailable YAML dependency. This is not a generation-quality
fix: the completed original high and medium suites remain16/19, with3closed
and5open anomaly items. No original task or numerical kernel is changed.

The [optional initial-target diagnostic](docs/development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json)
now has a default-off server integration and26passing HOST CTests, including
ASan/UBSan/default LSan. It records private first-target RNG metadata without
changing generation. Original-model qualification is still pending; the active
Mini suite keeps its immutable earlier server and is 8/19 PASS at 08:30 UTC;
headless-terminal is active at that checkpoint.
No generation-quality correction or complete high-profile result is claimed.
The [real-provider HOST link](docs/development/validation/mini-initial-target-anchors-provider-link-host-r1125-2026-11-15.json)
now rebuilds59C17archives while preserving six numerical archives exactly;
masked no-model loading and imported interfaces match the qualified control.
It has not replaced the admitted server. A [closed-task comparison](docs/development/validation/mini-high-next-completed-tasks-r1126-2026-11-15.json)
finds two native parser rejections in the first six high tasks, versus one with
medium; all six already pass in both. Higher thinking has not yet demonstrated
a quality correction.
The [OCaml rejected-turn control](docs/development/validation/mini-high-ocaml-template-stop-r1127-r1129-2026-11-15.json)
now matches four actual original prompts, including multi-turn history, to the
original template byte for byte. The356-byte non-JSON answer and reasoning
also match physical generation. Its final ordinary target draw agrees with the
saved-state replay; filtered stop probability is1on that row. This does not
prove the earlier neural/cache state correct. Two actual original logit rows
and an unchanged positive-control input are prepared for a later cold-prefix
comparison; no new model scope is admitted.

The [shared original/fresh data reader](docs/development/validation/mini-original-frontier-offline-reader-r1130-2026-11-15.json)
now passes 12 synthetic HOST tests and one standalone CTest. It preserves row
differences and refuses mismatched inputs, corrupt/private-file violations and
mid-review changes. Both actual malformed calls restored 6,144 RAM-cache tokens;
this is a diagnostic observation, not a cache-defect verdict. The reader checks
data integrity only: actual GPU/source authentication and original-versus-cold
numerical comparison remain pending. Native core, sampler and numerical code
are unchanged; no original task or parser is repaired.

The [completed COBOL audit](docs/development/validation/mini-high-cobol-completed-r1131-2026-11-15.json)
confirms three rejected high-profile responses, including one physically empty
final, despite the task passing. All six inspected prompts match the original
template and all six physical/native response boundaries match. High takes
128m33s versus the retained medium task's 7m16s; most of its wall time is actual
decode. These are different stochastic trajectories, not an isolated engine
speed comparison. No high-profile quality promotion or anomaly closure follows.

The [cache-path audit](docs/development/validation/mini-original-cache-state-audit-r1132-2026-11-15.json)
checks 14 retired requests: nine RAM hits, all aligned to 2,048 tokens, with
prefill remaining before decode. The selected server uses the typed component
KVC path, rather than native session snapshots. HOST normal/sanitized residual
admission checks pass; no cache defect is proven. A same-HTTP cold/RAM comparison
is prepared at the first target, before generated-prefix/MTP scheduling can
confound the observation. It reuses the existing candidate and creates no new
GPU admission; the original suite must first complete and release.

The [completed regex audit](docs/development/validation/mini-high-regex-completed-r1133-2026-11-15.json)
retains four parser rejections despite PASS, including a physical empty final
after only 646 reasoning tokens. One malformed answer is entirely cold, without
RAM/live-cache reuse. Seven checked prompts and physical/native boundaries
match. The first eight high tasks have nine rejections versus medium's one;
this is a partial stochastic comparison, not a full quality verdict. The next
cache control can use the current server's existing full trace and four bounded
requests to compare raw first-target rows; the earlier unstarted FNV/candidate
draft is superseded. No new server code or GPU admission is needed to prepare it.

The [bounded first-target reader and HTTP preparation](docs/development/validation/mini-initial-target-data-review-r1134-2026-11-15.json)
now pass16synthetic tests in each normal/sanitized mode,18client wiring controls
and12closed-review controls. The client reuses the unchanged qualified HTTP
lifecycle and stops after a failure. The shared reader reports raw-row changes
without treating them as a quality verdict. This is HOST preparation only:
no new model request or GPU admission, and the original suite keeps running.
The [subsequent keeper integration control](docs/development/validation/mini-initial-target-owner-integration-r1135-2026-11-15.json)
reproduces and corrects a missing process-group receipt in the unstarted wrapper.
Both real HOST child identities now join the unchanged keeper correctly; the
original lifecycle receipt is preserved. Actual numerical GPU qualification
and the five open Mini anomalies remain pending.
The [recorded-policy alignment](docs/development/validation/mini-first-target-recorded-policy-r1136-2026-11-15.json)
then corrects the reader to expect the server's recorded `min_keep=0`, rather
than its later effective minimum1. Seventeen normal/sanitized cases and15data
integration controls pass. The actual sampler and active suite are unchanged.
The [actual short-empty regex terminal](docs/development/validation/mini-high-short-empty-regex-terminal-r1137-2026-11-15.json)
now matches independent token/acceptance/RNG replay: its saved raw row already
assigns stop99.98875%mass. This narrows the inspected final decision without
proving earlier neural/cache state correct. No quality fix, EOS mask or new
model request follows; final source reconciliation remains pending.
The [prepared profile-summary correction](docs/development/validation/mini-high-summary-profile-correction-r1138-2026-11-15.json)
also prevents a stale medium label from being used for this high scope. It
preserves original results and writes a separate projection only after final
collection. No final high result or generation-quality fix is implied.
The [local HTTP integration check](docs/development/validation/mini-first-target-local-HTTP-r1139-2026-11-15.json)
then exercises the complete prepared client/review path on real loopback sockets,
with five owned Python fixture servers and synthetic C17 trace data. Success
and failure propagation pass without retries. It runs no model/GPU and leaves
the actual cold/RAM numerical comparison and quality correction pending.
The [large headless reply check](docs/development/validation/mini-high-headless-large-boundary-r1141-2026-11-15.json)
also matches actual generated and received bytes on two long retired replies,
including a199KBthought field. Their malformed/missing JSON fields are already
present before transport. Earlier neural/cache/MTP state and the whole active
task verdict remain unproved; no quality correction is claimed.
The [cold/RAM keeper recipe](docs/development/validation/mini-first-target-window-preparation-r1142-2026-11-15.json)
is now locally prepared with29unchanged keeper functions and six passing scope
controls. It is deliberately unsealed and cannot validate without the final
predecessor receipts. The actual numerical comparison, fresh live admission
and quality investigation remain pending; the active original suite is unchanged.
The [closed high headless task](docs/development/validation/mini-high-headless-timeout-r1143-2026-11-15.json)
then fails with an agent timeout during terminal-command transport. Its seven
assertions pass in7.08s, but the900sverifier phase yields no final reward.
The post-summary wait and generation anomalies remain unresolved. The suite
continues with8PASS/1FAIL/1exception over9completed tasks; high is not promoted.
The [bounded cold/RAM transport](docs/development/validation/mini-first-target-window-transport-r1142-2026-11-15.json)
is locally prepared and refuses execution without final predecessor evidence
and a seal. Synthetic transport/entry checks pass; actual neural comparison
still awaits the original suite's complete collection and release.

The [completed no-quote DRY experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-DRY-NO-QUOTE-R1035.md)
records **16 PASS / 3 FAIL / 1 exception** over all19original Mini tasks,
one attempt each. The retained baseline is17PASS/2FAIL/no exception; the
experimental policy is not promoted. All2784collected hashes and external
retirement checks pass. The frozen full-capture review remains exit1:496captures
are complete and one cancelled-window metadata record is incomplete and unbound.
Its missing physical IDs are not invented. A separate native-result/release
review does not turn that capture failure or any zero reward into PASS.
[Final counts, task times and evidence](docs/development/validation/mini-no-quote-suite-final-r1056-2026-11-14.json).
[Full anomaly reconciliation](docs/development/validation/mini-final-anomalies-r1058-2026-11-14.json):
87original parser rejections,89warning turns and26empty STOP finals. All491native
reply boundaries match physical generation; one original LENGTH recovery is
accounted separately and the cancelled output remains unavailable. Passing tasks
still contain28of these rejections; no parser patch or quality promotion follows.
The [OCaml audit](docs/development/validation/mini-dry-ocaml-r1037-2026-11-13.json)
matches all21physical/native turns with no parser rejection or empty final.
Its529.056sverifier phase is separate from model generation.
The [next completed-task audit](docs/development/validation/mini-dry-completed-batch-r1038-2026-11-13.json)
preserves git-leak-recovery FAIL: four verifier checks pass and one fails.
All 24 new physical/native boundaries match, including one malformed JSON
response. Zero core transport errors do not erase this parser rejection.
The candidate remains unpromoted; no task is repaired or retried.
The [saved-history DRY projection](docs/development/validation/mini-dry-answer-history-r1039-2026-11-13.json)
now checks all 54 captured outputs with the owned C17 metadata/DRY code. Removing
the quote breaker changes penalties at 71 thinking positions and 246 answer
positions on the same histories. This is not a thinking-only intervention or
proof of a selection cause. Two new global thinking-only stops are observed
while regex-log is active; their physical/native audit is pending. The
diagnostic passes normal and ASan/UBSan/default-LSan CTests with 18 refusal
controls per mode. No production sampler or numerical kernel changes.
The [next completed-packet audit](docs/development/validation/mini-dry-next-completed-r1040-2026-11-13.json)
extends boundary coverage to all 84 turns of the seven completed tasks. Five
original rejections and nine warning turns remain. Cobol's three malformed
answers contain objects but still fail JSON syntax; missing content in transit
does not explain them. The active regex-log packet remains outside this audit.

[Completed baseline Mini result](docs/Q2-TERMINAL-BENCH.md): **17 PASS / 2 FAIL /
0 exceptions**, all 19 original tasks completed. All 519 physical/native turns
are reconciled, including 40 original parser rejections and 15 empty finals.
All 2,889 collected artifacts and external retirement checks pass. Failed tasks
remain failed; a passing task does not establish correct generation.
[Full reconciliation](docs/development/validation/mini-full-suite-r1002-2026-11-13.json).

A [saved-logit DRY comparison](docs/development/validation/mini-dry-no-quote-r1032-2026-11-13.json)
isolates the quote-breaker coverage limit behind one repeated fragment. The
[bounded GPU continuation](docs/development/validation/mini-dry-natural-continuation-r1034-2026-11-13.json)
now reduces its occurrences26->10and the longest identical run10->3over the
same first41output tokens. This is one prefix/seed,not a task-quality result.
The candidate is not promoted;production and the17/19suite result are unchanged.
It does not change the46saved empty-final states.

The [passive shared-core sampler scope](docs/development/validation/mini-live-sampling-scope-r1041-2026-11-13.json)
passes focused HOST and sanitizer checks for clone correlation, capture faults
and exactly-once dispatch. R1042 adds the
[bounded private writer and explicit server attachment](docs/development/SAMPLING-TRACE.md),
including the independent effective DRY window. Thirty-two focused normal and
sanitized checks pass. A [real-header HOST cross-link](docs/development/validation/mini-live-provider-host-r1043-2026-11-13.json)
now preserves all selected HIP objects and binds the current sampler owner.
Target loading and actual original HTTP/MTP capture still remain; the local
link does not qualify transitive SDK runtime dependencies. This infrastructure changes no numerical or
generation policy and is not installed in the running original suite.
The [subsequent live-profile match](docs/development/validation/mini-live-profile-match-r1044-2026-11-13.json)
uses the retained engine and its actual HC/MTP defines, exposes bounded
startup-only long-response capture limits and passes24normal/sanitized HOST
checks. It supersedes the unexecuted R1043 candidate for future qualification;
target execution and causal generation correction remain open.

Four Mini investigations are closed and four remain open. Read a saved
Harbor trial with `python3 tools/qualification/mini_trajectory_boundary.py TRAJECTORY.json`
to distinguish repeated terminal input from empty polling. The reader reports
the period, number of cycles and turn indices. [Stable anomaly checklist](docs/Q2-TERMINAL-BENCH-ANOMALIES.md).

Current short/long state and sampling checks narrow
the investigation without proving independent model arithmetic. A separately
fetched HIP reference now loads the original weights under the verified ROCm10
runtime, but full-context compute reservation fails before target decode.
The [C17 guard and allocation-only preparation](tools/qualification/REFERENCE-CPU-GUARD.md)
keep CPU neural execution refused and preserve context/chunk/precision. The
[allocation-only reference build](docs/development/validation/mini-independent-demand-build-r1016-2026-11-13.json)
passes source review and3,913collected hashes. The subsequent
[three same-case GPU comparisons](docs/development/validation/mini-independent-prefix-logits-r1017-2026-11-13.json)
also pass, without CPU neural execution. At the short empty frontier both engines
give EOS probability1after top-k/top-p; the long frontier gives EOS rank2in both.
Raw logits differ, so numerical equivalence and generation causes remain open.
No quality fix, original-task retry or production change is claimed.
The [paired activation observer](docs/development/validation/mini-activation-frontier-r1018-r1021-2026-11-13.json)
now compares 96 matched internal rows while preserving each engine's complete-case
final logits bit for bit. The first captured attention output already differs
before the first expert block. The producing operation and quality impact remain
unproven. All diagnostic scopes are retired; no test or device window is reserved.

The [complete short accepted-prefix check](docs/development/validation/mini-prefix-support-r1022-r1024-2026-11-13.json)
now finds positive reconstructed target-law support for all963original accepted
tokens,with zero exclusions. EOS is absent from their preceding supports and
appears only at the final frontier;final logits are unchanged. This does not
replay the original HTTP/cache/MTP/entropy state or establish a quality fix.
R1024 is externally retired,with77verified hashes;the stable checklist and
original17/19result remain unchanged.

The [first-HC operand comparison](docs/development/validation/mini-layer0-operands-r1025-r1026-2026-11-13.json)
localizes the first measured difference further: embedding and grouped
normalization match bit for bit,while the following activated low-rank endpoint
differs0.281495%in relativeL2. Both final vectors remain unchanged by observation.
[Fixed-operand GPU controls](docs/development/validation/mini-hc-precision-r1027-r1029-2026-11-13.json)
now put native HC-down within0.001501%relative L2 of explicit F32 with the same
rounded input after activation. Exact F32 input does not remove the larger
reference discrepancy. Native SiLU replay and final logits are bit invariant;
no production numerical change or quality fix is justified by this comparison.
The [reference call observation](docs/development/validation/mini-reference-hc-precision-r1030-r1031-2026-11-13.json)
now witnesses F16 BLAS inputs/output with an at-least16-bit compute request and
a raw difference before SiLU. It is not a full-precision accuracy oracle.
Original live-generation-state causes remain open;all diagnostic scopes are retired.

**Historical investigation checkpoints follow.** Their admission/pending states
describe the dated checkpoint, not a currently running suite.
[Native RoPE qualification R959 was admitted](docs/development/validation/mini-native-rope-r958-r959-2026-11-12.json).
The original model metadata supports context262144. The previous explicit
static YaRN2 setting unnecessarily changes17/32frequencies and attention
scaling even below that capacity. Only the profile changes to `native`;
context/output cap262144, medium/MTP, sampling/DRY/cache, saved server and
original19tasks/harness remain unchanged. This is a configuration correction,
not a proven quality/EOS fix. R945 is retired incomplete:7receipts,6PASS/1FAIL,
1017verified hashes, clean external retirement; its failed full-scope review
and interrupted eighth task remain preserved. No cross-configuration score.
[Original tokenizer parity](docs/development/validation/mini-original-tokenizer-parity-r957-2026-11-12.json)
also matches all37988physical input IDs across the four completed empty-final
cases. Native RoPE does **not** eliminate the anomaly: a new
[physically verified empty final](docs/development/validation/mini-native-empty-frontier-r961-2026-11-12.json)
selects message-end after963reasoning-only tokens, without prefix reuse or an
output-limit hit. Its4633input IDs and17677prompt bytes match the original
tokenizer/template. The independent prefix/state diagnostic is now
[linked to the real qualified provider](docs/development/validation/mini-independent-prefix-host-link-r960-2026-11-12.json);
masked loading and five pre-model refusal controls pass, with no kernel rebuild
or model forward. Its original-model comparison still needs fresh post-suite
admission. Numerical/generation causes and seven anomaly IDs remain open.
The first unchanged native-profile task now passes in55:49.251, preserving two
EMPTY_FINAL and one INVALID_JSON rejections across34turns. All physical/native
turns match. The [unchanged original Gufo HTTP reference](docs/development/validation/mini-original-http-empty-parity-r962-2026-11-13.json)
also returns an empty answer for the same reasoning-only tokens. Across the
[complete first-task outputs](docs/development/validation/mini-r959-first-boundary-r963-2026-11-13.json),
32raw answers differ by two initial LF bytes, but all34original Harbor parser
dataclasses are equal without editing either input. The strict byte comparison
remains failed; the separate semantic comparison passes. This narrows these
failures to generation rather than the inspected output-parser boundary; it
does not qualify all HTTP behavior, numerical state or the incomplete suite.
The [second original task also passes](docs/development/validation/mini-native-ocaml-phase-r959-2026-11-13.json)
in30:23.546;507.968of its512.131verifier-phase seconds belong to the observed
original verifier exec. Its one format rejection and three terminal waits stay
explicit. A [saved-row original MTP proposal-law replay](docs/development/validation/mini-mtp-proposal-law-r964-2026-11-13.json)
matches63proposals/verifications and126FP64distribution rows, plus189separate
synthetic residual corrections. Those old no-DRY rows do not qualify current
DRY integration or independently reconstructed model state.
The [original Gufo server renderer itself](docs/development/validation/mini-original-renderer-input-parity-r965-2026-11-13.json)
also matches all127667input bytes/42621IDs across five actual empty-final
inputs, including the native-profile recurrence. This is separate from the
earlier Jinja comparison; full HTTP request parsing and model inference are
not executed by this metadata-only reference.
The [additional independent-state reviewer](docs/development/validation/mini-independent-review-r966-2026-11-13.json)
now recomputes before/after-warmup and actual-first-forward row differences,
binds the case and resolved controls, and refuses missing coverage. Thirteen
CPU methods and four synthetic C17 writer cases pass normally and with the
ASan/UBSan writer/default LSan. This is preparation for the real comparison,
not an original-model result or a replacement for full retirement review.
The [prepared numerical window kit](docs/development/validation/mini-independent-prefix-local-kit-r967-2026-11-13.json)
now binds the actual native-profile frontier and current DRY controls to that
reviewer. Eleven local scope controls pass; early execution returns 75 before
SSH while the current original suite remains active. No next window is frozen
or admitted. A [passive timing and repetition check](docs/development/validation/mini-reasoning-attribution-r968-2026-11-13.json)
records 2,260.528 s of core decode within a 2,379.545 s active `regex-log`
observation, approximately 95%. These are instrumented phase intervals, not
GPU-kernel-only time or a throughput benchmark. A separate bounded byte-period
scan finds no long exact repeat in the 34 completed first-task reasoning
channels; semantic loops and numerical/generation causes remain open.
The [completed-subset boundary check](docs/development/validation/mini-seven-task-boundaries-r970-2026-11-13.json)
now matches all 108 physical/native responses across the seven completed tasks,
including 214 commands and 15 completion markers. Four original model-format
errors remain before the inspected transport boundary; no answer is repaired
and the remaining original tasks continue unchanged.
The [static recurrent-state audit](docs/development/validation/mini-gdn-state-static-r971-2026-11-13.json)
also finds three source bodies equal to the original reference and the expected
FP32 rounding dependencies in the retained forward/restore code. This does not
qualify snapshot layout, executed GPU state or model quality; the independent
original-weight comparison remains pending.

Earlier investigation checkpoints: the sampling
inheritance correction is implemented and R927 passes the original first task,
but the later context-bound R931 run still develops a sustained reasoning loop.
Its [full physical capture and diagnostic retirement are verified](docs/development/validation/mini-context-r931-retirement-2026-11-12.json):
257,116reasoning tokens reach the actual context remainder, with a four-token
period extending from output5466to the end. No original task receipt or complete
19-task quality qualification is claimed. The new owner-only
`lie-mtp-frontier-capture` compares restored-prefix sampling rows at budgets1..8,
records actual adaptive drafts, and repeats budgets1/7/8. Four CPU contracts
pass normally and with ASan/UBSan/LSan; original-model numerical capture is still
pending at that CPU checkpoint. R938's original-model cold/primed-prefix
diagnostic is now [collected and released](docs/development/validation/mini-mtp-frontier-r938-result-2026-11-12.json):
723hashes verify; first verification rows match AR at reached widths up to7,
but a period4loop recurs after warmup. The subsequent
[R941 all-row comparison](docs/development/validation/mini-mtp-all-row-r941-result-2026-11-12.json)
finds all63observed verification rows bit-identical to their causal AR oracles;
786hashes and external retirement pass. This does not exclude every HTTP/cache
state or qualify width8. An [independent whole-prefix/first-forward oracle](docs/development/validation/mini-mtp-restore-forward-r952-2026-11-12.json)
is CPU-qualified with19normal/sanitized synthetic contracts; its original-weight
comparison is pending and the active suite is unchanged.
With `independent_prefix_oracle` enabled, a private qualification case can
set `restore_prompt_tokens` to a positive chunk boundary strictly inside
the prompt. The client captures that prefix, opens a fresh sequence, restores
the typed state and prefills the remaining IDs. A second sequence computes
the same target from the full prompt. The report records both logit rows,
the restored token count and the retained byte count.
[Original nginx prefix comparison](docs/development/validation/mini-nginx-restored-target-r1259-2026-11-19.json).

R943's original19-task medium/MTP suite tested the
existing DRY sampler. It is now retired incomplete: three completed original
tasks PASS, with56parser rejections and two empty finals. Its original operational
review and summary fail;981artifact hashes and external resource retirement
verify. Canonical decoding places the rejected replies before HTTP.
The subsequent [R945 initial full19suite checkpoint](docs/development/validation/mini-dry-r943-retired-r945-live-2026-11-12.json)
restores existing standard DRY breakers with the same server/model/kernels
and unchanged original harness. Its first task **FAILS** the original artifact
assertion in10:28, despite zero parser rejections/empty finals/literal loops.
All13accepted commands and two completion markers match the physical answers
through the original parser and native agent rules. No command-transport
mutation is found in this task; artifact/model quality remains unresolved.
At the19:20UTC R945 checkpoint, three tasks are complete: first FAIL, OCaml and PyPI PASS.
The [shared physical/native audit](docs/development/validation/mini-physical-boundary-r948-2026-11-12.json)
checks 137 completed turns across the separately retained runs, including all52
original rejections,122commands and10completion markers. No checked projection
mismatch is found; these runs are not combined into a quality score. OCaml's
original verifier takes10:06, including587.19s with no new LIE forward dispatch
and18.65s of unresolved boundary gaps. Neither configuration is promoted;
seven anomaly items remain open.
Later completed `fix-git` passes but retains a [natural empty final](docs/development/validation/mini-r945-fix-git-empty-r951-2026-11-12.json):
240reasoning-only tokens, no KV-prefix reuse or output-limit hit; physical/native
bytes match. The current DRY setting therefore does not eliminate every empty
final, and no cause or fix is inferred from the task PASS.
[Original-metadata classification](docs/development/validation/mini-r945-terminal-role-r953-2026-11-12.json)
finds message-end in all eight fix-git terminations, including its empty final;
this is not a reasoning-close/document-end confusion, and its generation cause
remains open. No inference or active-suite change was made for this check.
[Completed Cobol reconciliation](docs/development/validation/mini-r945-cobol-boundary-r955-2026-11-12.json)
adds49matched physical/native turns: original PASS in68:10, with6parser rejections
including3empty finals. All three empty replies select message-end with no KV
reuse or output-limit hit. R945 is7/19complete,6PASS/first-task FAIL, with no
native exceptions at that checkpoint; it was subsequently retired for the
non-native profile correction described above.
The [numerical diagnostic now accepts the same DRY controls](docs/development/validation/mini-frontier-penalty-controls-r954-2026-11-12.json)
through the shared C17 parser;28normal/sanitized synthetic contracts pass.
The exact accepted-token empty-final frontier is prepared privately. The
diagnostic is subsequently linked with the real provider in R960, but its
original-model numerical comparison remains pending.
[Original-template input parity](docs/development/validation/mini-original-template-parity-r956-2026-11-12.json)
now finds exact bytes for all four completed empty-final prompts:2525/7765/13058/
14640tokens. The original embedded Jinja template uses the scope's explicit
medium/thinking-on settings. This excludes a template-byte mismatch in these
cases; selected EOS and its numerical/generation cause remain unresolved.
[R943 exact configuration](docs/development/validation/mini-dry-qualified-r943-start-2026-11-12.json).
[Validation and limits](docs/development/validation/mini-mtp-frontier-capture-r936-2026-11-12.json).

[Historical original-task capture](docs/development/validation/mini-capture-audit-r919-2026-11-12.json):
Break-filter PASS68:45, with5answerless STOPs,9reasoning LENGTHs and1invalid JSON;
444hashes verify. A separate exact-input AR/MTP diagnostic is running. No
benchmark patch, generation-policy fix or new quality/speed claim.

[Mini HTTP lifecycle qualification](docs/development/validation/mini-http-lifecycle-r918-2026-11-11.json):
TB-A06 is closed: three HTTP CPU tests pass normally and with ASan/UBSan/LSan.
The seven generation/environment anomalies remain open; no model-quality gain
is claimed. `.157` is reachable after reboot; ComfyUI was subsequently stopped under explicit owner authorization.

[Mini anomaly repair](docs/Q2-TERMINAL-BENCH-ANOMALIES.md#2026-11-11-reconciliation-and-repair-status):
the complete medium R913 suite records17PASS, one native verifier failure and
one agent-setup exception. The first repair makes historical repetition and
live-job state explicit; focused normal and sanitizer CPU checks pass.
The [R915 original-parser audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-MEDIUM-ANOMALY-AUDIT-R915.md)
localizes four empty-final STOPs before parsing, distinguishes seven output-limit
recoveries and avoids counting normalized accepted-turn prose as malformed JSON.
Original model/benchmark behavior remains unchanged; further cause analysis
and full HTTP qualification remain open.

[Open Mini anomalies](docs/Q2-TERMINAL-BENCH-ANOMALIES.md) are tracked with
stable IDs, evidence, next investigations and closure criteria. A task PASS
does not erase reasoning repetitions, missing final answers or exceptions.
The [R1045 input replay](docs/development/validation/mini-http-prompt-replay-r1045-2026-11-13.json)
finds identical physical prompts and upstream template bytes for182completed
requests,including normal/sanitized controls. This metadata-only check stops
before model forward; actual HTTP/MTP sampling causality remains unresolved.
The [R1046 SPARQL audit](docs/development/validation/mini-sparql-repetition-r1046-2026-11-13.json)
finds a 39-token reasoning cycle consuming 85 minutes of decode despite PASS.
A saved-history ablation isolates newline as a DRY blind spot; the alternative
breaker set still requires actual generation and original task qualification.
The [R1047 conditional verifier](docs/development/validation/mini-sampling-law-replay-r1047-2026-11-14.json)
checks captured C17 Qwen draws, MTP RNG/proposal/deferred transitions and DRY
history. HOST fixtures pass; actual HTTP/MTP trace and task qualification remain open.
The [R1048 physical-output binding](docs/development/validation/mini-physical-trace-binding-r1048-2026-11-14.json)
joins those scope outputs to retired HTTP token witnesses and the successful
server/final-I/O receipt. Normal/sanitized synthetic HTTP checks pass; this
boundary check does not evaluate model quality or prove a generation correction.
The [R1049 HTTP session preparation](docs/development/validation/mini-real-sampling-session-r1049-2026-11-14.json)
binds the two original empty-final inputs and preserves real failure exits.
HOST session controls pass; actual target capture and causal correction remain open.
The [R1051 completed-task audit](docs/development/validation/mini-scheduler-timeout-r1051-2026-11-14.json)
binds115received replies and identifies58real malformed/empty STOP responses,
including35consecutive parser rejections. It preserves the original timeout
and explicitly unavailable cancelled output; no task-quality fix is claimed.
The [R1050 outer supervisor](docs/development/validation/mini-real-sampling-supervisor-r1050-2026-11-14.json)
passes HOST lifecycle controls and refuses to freeze while the original suite
is live. Actual target capture remains pending its verified release.
The [R1052 saved-history control](docs/development/validation/mini-dry-quote-newline-r1052-2026-11-14.json)
retains quote protection while removing newline; it intercepts the same saved
reasoning cycle. Live generation and JSON-quality qualification remain open.
The [R1053 EOS check](docs/development/validation/mini-selected-eos-r1053-2026-11-14.json)
also requires the selected final token to match the supplied stop predicate
and retired terminal metadata. HOST controls pass; actual model capture and
the cause of premature STOP remain unqualified.
The [R1054 capture kit](docs/development/validation/mini-real-sampling-ready-r1054-2026-11-14.json)
subsequently reached an actual preflight:both masked server checks passed,
but Python3.14 required a newer libm than the retained numerical runtime.
It stopped before model inference and externally retired; the failed exits
are retained. The corrected diagnostic uses already-present Python3.12 with
the same retained libc/libm; no dependency installation or generation-policy
change follows from that compatibility correction.
The [actual R1057/R1059 result](docs/development/validation/mini-real-sampling-result-r1057-r1059-2026-11-14.json)
passes conditional sampling/emission/EOS review on both requests. A49-token
reasoning-only EOS persists; DRY sensitivity at that fixed row is measured,
with no neural/KV or task-quality qualification. All75remote hashes and external
retirement pass; the trace remains remote.
The [R1060 selected original-task screen](docs/development/validation/mini-newline-only-original-screen-r1060-2026-11-14.json)
is admitted:quote protection retained,only newline removed from the baseline
DRY breakers. Two original tasks,one attempt each,same saved numerical server;
no full-suite score or policy promotion is claimed.
At06:34UTC, its first task passes in1596.657525s; the scheduler task is active.
One reasoning-only STOP remains in aggregate telemetry, so the PASS does not
close the empty-final anomaly. A separate read-only check of the two retired
R1057EOS frames matches the requested scalar controls and finds1064compiled
breakers rather than the1914default records. The CLI replaces defaults on its
first custom breaker; no extra `none` flag is required. Neither check qualifies
the complete neural/KV state or promotes the candidate.
The [R1062 closed-EOS inputs](docs/development/validation/mini-actual-eos-frontier-inputs-r1062-2026-11-14.json)
show the49-token case had zero reused RAM/live prefix tokens and one cache miss.
Its actual terminal logits and exact physical prefix are retained privately.
A HOST-only C17 client links the same64producer archives; numerical/HIP objects
are unchanged. The numerical comparison is prepared, not run or admitted.
The [R1063 HOST capsule](docs/development/validation/mini-actual-eos-prefix-window-host-r1063-2026-11-14.json)
passes scope/row/stage/retirement controls and real owned exec identity checks.
Its live predecessor check waits on the exact still-running R1060keeper;
no numerical window is frozen or admitted. At 07:51 UTC R1060 still runs its
second task, with seven aggregate reasoning-only STOPs and one whitespace-only
completion. The candidate remains unpromoted.
The [R1064 metadata comparison](docs/development/validation/mini-actual-dry-table-reference-r1064-2026-11-14.json)
also matches all 1064 breaker records captured in both retired EOS decisions
to the independent pinned reference. It establishes no generation repair.
The [R1065 original-sampler check](docs/development/validation/mini-actual-EOS-reference-law-r1065-2026-11-14.json)
also reproduces both captured EOS decisions. In the short case, DRY changes
the same-row target EOS mass from zero to 24.2%; this is not a corrected
generation replay or a proven MTP bias.
The [R1066 retired-prefix audit](docs/development/validation/mini-retired-prefix-reuse-r1066-2026-11-14.json)
finds a one-token tail divergence in all 473 consecutive prompt pairs.
The [R1067 core cache correction](docs/development/validation/mini-stable-prompt-checkpoint-host-r1067-2026-11-14.json)
captures and protects an earlier exact serving prefix; seven focused tests pass
normally and under native sanitizers. Original-weight state/performance
qualification is pending, and the active Mini server is unchanged.
That [R1060 two-task screen has since closed](docs/development/validation/mini-newline-only-original-screen-r1060-2026-11-14.json):
break-filter PASS, scheduler AgentTimeoutError; the failed review is retained
and the policy remains unpromoted. The
[R1063 original-weight comparison](docs/development/validation/mini-actual-eos-prefix-result-r1063-2026-11-14.json)
reproduces all 248320 raw logits at the actual short-EOS frontier bit for bit.
All 326 collected hashes and external retirement pass. This narrows the
inspected cause without establishing a generation-quality fix or qualifying
the newer serving-cache patch.
The [R1068 threshold controls](docs/development/validation/mini-dry-threshold-controls-r1068-2026-11-14.json)
remove EOS from that short saved row's support at allowed length 4 while
retaining penalties at all 78 inspected long-cycle phases. The
[R1069 original two-task screen](docs/development/validation/mini-dry-length4-original-screen-r1069-2026-11-14.json)
completes both selected tasks: break-filter PASS in 32m09s (previously 26m37s),
scheduler PASS in 56m58s (previously timed out). All 587 collected hashes and
retirement pass. The [58-turn closed audit](docs/development/validation/mini-length4-completed-native-audit-r1075-2026-11-14.json)
still finds 16 parser rejections, including three empty finals; no general
quality fix or full-suite score is claimed. Separately, the
[R1070 paired C17 binaries](docs/development/validation/mini-stable-cache-paired-host-build-r1070-2026-11-14.json)
pass masked HOST startup checks, with original-weight cache qualification pending.
The [R1071 cache completion](docs/development/validation/mini-stable-and-complete-cache-host-r1071-2026-11-14.json)
also retains the full prompt when it fits beside the stable prefix, avoiding an
exact-repeat regression under ample storage. Seven normal and seven native
sanitizer checks pass. The [final R1072 pair](docs/development/validation/mini-completed-cache-paired-host-build-r1072-2026-11-14.json)
includes that completion and replaces the interim candidate for future model
qualification. No model speedup or change to the active Mini is claimed.
The [R1073 cache diagnostic](docs/development/validation/mini-stable-cache-original-readiness-r1073-2026-11-14.json)
has completed all 32 original-weight AR/MTP calls, but its review exposes cache
retention and numerical/output gaps. It remains unpromoted; original failed
release checks and the subsequent independent retirement pass are preserved.
The [R1076 reconciliation](docs/development/validation/mini-cache-failed-diagnostic-reconciliation-r1076-2026-11-14.json)
collects all 286 artifacts and six traces without rewriting native failures.
The [R1077 C17 correction](docs/development/validation/mini-cache-native-boundaries-retention-host-r1077-2026-11-14.json)
preserves numerical prefill partitions and both input anchors under pressure;
13 normal and 13 native sanitizer checks pass. Fresh model qualification
now completes as [R1079](docs/development/validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json):
32derived AR/MTP calls,24bit-identical full initial rows,24equal output streams,
eight reuse checks and identical local replay pass. All 288 hashes/six traces are
collected; complete repeats execute zero prefill. Native external port failure
and later positive reconciliation remain separate. This qualifies the cache
contract for these cases, not Mini quality or canonical kernel throughput.
The [R1081 original Mini check](docs/development/validation/mini-qualified-cache-original-result-r1081-2026-11-14.json)
now completes both tasks PASS in 16m18s and 33m39s (previously 32m09s and 56m58s),
medium/MTP/ROCm10, one attempt each. All 527 hashes and retirement checks pass.
Generated reasoning work also decreases, so this is not a causal cache speedup
or a full-suite score. Its [43-turn closed audit](docs/development/validation/mini-qualified-cache-completed-native-audit-r1085-2026-11-14.json)
finds no parser errors in break-filter, but still 16 in scheduler, including three
empty finals. The generation anomaly remains open. The preceding stale-model
probe failed before any task; its failed receipt stays preserved. The
[three retired empty replies](docs/development/validation/mini-length4-empty-stops-r1082-2026-11-14.json)
from the older R1069 run are real end-of-turn STOPs with no cache hit or exhausted
context. R1081's three empty stops instead follow RAM prefix hits; their actual
terminal logits/RNG also remain missing.
The opt-in [selected-decision diagnostic](docs/development/SAMPLING-TRACE.md)
now passes [bounded original-weight qualification](docs/development/validation/mini-selected-sampling-original-result-r1087-2026-11-14.json):
16 derived AR/MTP cold/repeat requests, identical outputs and full/selected
sampler states, 200 verified hashes and identical local replay. Full capture
remains strict; selected coverage stays explicitly partial. Initial external
port failure and later positive retirement are preserved separately. An actual
original-task terminal witness is still required to resolve the empty replies.

The [R1055 completed-task audit](docs/development/validation/mini-configure-Cython-audit-r1055-2026-11-14.json)
separates a verifier failure without parser errors from a long PASS containing
five parser rejections; neither outcome closes the generation anomalies.

At R913's initial checkpoint,2026-11-10 11:09UTC,the fresh full Core-19
medium/MTP/ROCm10 suite was admitted and the first original task was active.
[Initial scope and automation binding](docs/development/validation/qwen-mini-medium-core19-rocm10-r913-start-2026-11-10.json)
records19new sequential single attempts and the retained public Gufo comparison.
Existing full-suite/diagnostic scores below are not substituted into this run.
Its separate CPU publisher generates `MINI-MEDIUM-CORE19-ROCM10-R913.md` and
the adjacent CSV in the existing Qwen Strix Halo benchmark directory only after
actual collection/retirement; results were pending at this initial checkpoint.

The [completed named-thinking comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-PROGRESSION-R911-R912.md)
uses the same original MTEB task, saved server, MTP and ROCm10: low FAIL,
medium PASS and high PASS. Native task walls are14:15/15:47/21:11;
agent times are5:30/7:10/12:33. Both new scopes independently retire with310
verified hashes each. This does not replace the complete R908 score or change
the default xhigh preset; one attempt per level does not qualify a general best.

The HTTP server and `synapse-lie-bench --suite core --chat-file` accept
`--reasoning-effort none|minimal|low|medium|high|xhigh`, using the same C17
level parser as the API. Use `generation.reasoning_effort` in a shared
profile to select the prompt policy. The server's `--reasoning-budget` sets
the token cap independently. Both frontends accept `--reasoning-answer-reserve N`
to leave up to N output slots for the answer after the model closes reasoning.
Zero is the default. [Model profiles](docs/guides/MODEL-CONFIG.md).
For the current Qwen template, `minimal` and `low` select the same brief
instruction, `medium` adds no effort instruction, and `high` and `xhigh`
select the same extended instruction. These aliases are not six distinct
compute budgets. `none` disables thinking; an explicit token budget is a
separate control and was zero in the inspected original empty-final cases.
Pass `--require-reasoning-answer` to the Qwen server or the core bench to
hold the sampled stop token until a thinking chat produces some answer text.
This opt-in accepts ordinary prose and applies to text chat without tools.
The output-token limit still applies. [Model profiles](docs/guides/MODEL-CONFIG.md).

For a thinking chat client that extracts a JSON object from ordinary text,
the server and core bench also accept `--require-reasoning-object`. The first
`{` after the reasoning close marker starts the object. Natural stop becomes
available once the object is complete. The client can receive prose or Markdown
around it. Use the existing response format for clients that parse the whole reply as JSON.

Server-side numeric defaults can be configured with `--temperature`, `--top-k`
and `--top-p`. The shared C17 core resolves only omitted request controls at
admission; explicit values, including `temperature: 0`, take precedence.
Chat/Responses null temperature/top-p inherit the policy. Direct core and bench
requests stay explicit by default. `/actuator/llm` reports `sampling_defaults`.
For a controlled Qwen thinking configuration, `--temperature 1 --top-k 20 --top-p 0.95`
matches the independently pinned source preset; this is not an
automatic production default or a completed original-task quality qualification.
The [R910 single-task `low`/MTP/ROCm10 diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-LOW-THINKING-ROCM10-R910.md)
is complete: mteb-retrieve still fails its content check, with no native
exception, after14min15s and1,513reasoning tokens. All310collected hashes and
external retirement pass. This does not replace the completed R908 score below.
The linked report also compares all19native task durations with published Gufo.

[Optimization campaign closed; original-F32 Mini](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-FINAL-R907.md):
the final tiled candidate passes the two saved-array numerical cases but fails
the actual model loaded-image gate and stays excluded. No speedup is claimed.
R908 completes the original19-task Mini with the saved R897 original-F32 server,
thinkingON/embeddedMTP,C1/one attempt and unchanged Mini/Harbor.
[Final native results](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-ORIGINAL-F32-R908.md):
19/19tasks completed,18PASS/1FAIL,zero native exceptions.
Mteb-retrieve fails its data comparison; nginx now passes. R895 also scored18/19,
so no overall score improvement is claimed. All795hashes, independent review,
collection and external retirement pass; the original task failure stays failed.
Exact native times and descriptive phase rates are in the linked table.
Three reasoning-repeat episodes,one answer-repeat episode,six LENGTH-in-reasoning
increments and four empty-open increments remain recorded. Full-suite success
and a causal quality improvement are not qualified. No new GPU window is granted.

[Original-F32 GPU diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-NUMERICS-R899.md):
48cases/144eager,capture and changed-input replay epochs pass independent
saved-array FP64 review across11,619,720outputs. All7,746,480basis outputs retain
original F32coefficients exactly. Buffer guards and nine corruption refusals pass.
R898's failed qualification-client NULL-options call is preserved;R899 fixes
only that client initialization,compiles/links one C17client and retains all six
numerical GPU images. Model clients and attention stay unchanged.
All434collected hashes and external retirement pass,CPUpeak85.25C<100C.
The later [R900 original-model AR/MTP diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-MODEL-R900.md)
now also passes:actual F32 router/alpha-beta consumers,embedded MTP proposals,
four matching AR/MTP output tokens and complete HSA SmallGemm image bytes.
Both cases fit the admitted262273-capacity configuration at8K;sampled owned-client
GTT peaks are53.735GiB AR/54.573GiB MTP,not allocator or full256K/cohort proofs.
All63model-diagnostic hashes/external retirement pass,CPUpeak88.125C<100C.
The [matched unprofiled PP2048/TG128 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-COST-R902.md)
now completes with191verified hashes:AR PP1719.687→1566.258(-8.922%),
TG27.880→27.891;MTP PP1582.203→1450.466(-8.326%),TG40.690→45.200.
Each arm reproduces its128outputs,but parent/candidate sequences differ in
both modes. MTP drafts/accepts change85/60→113/77;these are end-to-end rates,
not an isolated kernel gain or task-quality result. Complete BLAS/runtime byte
custody and long-context cost remain open. R908 evaluates all original tasks at
18/19; full-suite success is not qualified. No default promotion.

[F32 tiled candidate build and ISA](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-TILED-BUILD-R905.md):
the measured prefill-cost family now has a source-wired F32-only candidate.
Two target functions compile/link with original modules retained;exact-function
ISA confirms full F32operations and no half conversion. R906/R907 now qualify
the two saved numerical cases, but the model image gate fails; the candidate
stays excluded and has no qualified speed result. Normal defaults stay unchanged.

[Completed thinking-ON/MTP Mini comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-MTP-R895.md):
all19original tasks are collected and retired. Thinking ON has18PASS,one
reward0/no exception;OFF has10PASS,five reward0and four exceptions. Nine raw
fail-to-pass changes include four OFF verifier HTTP503bootstrap failures;
those four do not demonstrate a thinking quality gain. Nginx changes from
OFF PASS to ON reward0(7of8checks pass). The original first timeout/failed
operational review and OFF's two process scopes remain preserved.

Every one of the nine shared-PASS tasks takes longer ON;the median ON/OFF
native-wall ratio is3.15. Different generated work,failures and short verifier
bootstrap failures make this a descriptive task comparison,not a fixed
PP2048/TG128 or isolated kernel-performance result. Mteb-retrieve,the final
task,passes in3393.622197s versus1156.690126s OFF.
[Exact comparison CSV](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-OFF-ON-R895.csv).

The complete38-primary-trajectory audit retains positive anomalies:ON has
20accepted-token repetition episodes,16empty-open completions and22LENGTH
finishes during reasoning. Primary logged exact periodicity appears in3OFF
tasks/1ON task;these observations do not prove semantic loops or a numerical
cause. PASS does not erase these anomalies. No quality/precision default is
promoted from one attempt per mode.

Independent review and795artifact hashes verify. Original external checks and
an additional keeper/server-child retirement check pass:owned processes,
groups and containers absent,KFD empty,model metadata/registry release unchanged.
The five-FD/port-lock requirement was owner-waived;no locks are claimed. The
frozen comparison publisher and complete diagnostics both exit0on CPU. No new
GPU/model request or future window is implied. Historical snapshots and full
receipts remain in the dated report.

Both settings retain the same HIP weight preparation. The separately documented
F32-to-F16 precision gate is not closed by a thinking-mode comparison.
The separate original-value control progresses through230normal/sanitized host
checks,the actual R897matched build/review,and R899full-output GPU qualification.
R898's failed qualification-client NULL-options call is preserved and corrected
only in the standalone fixture. R900reuses the saved private model client for
two actual8K/TG4 AR/MTP core diagnostics,including source-shape F32dispatch,
SmallGemm HSAbyte identity,unchanged original storage and sampled owned GPUmemory.
Detailed failures,source/dependency/archive/image bindings and open gates remain
in [the existing checklist](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-THINKING-MTP-R895.md#independent-f32-build-reviewer-method-controls-only).
The predictor-inclusive139.614258MiB resident-stack delta is source-derived;
it is not a measured paired device-memory delta. No default or live server changes.

The retained parent8K AR captured-bench profile attributes52prefill/34decode
families:current-parent F16-stack proxies are1.58%/5.38%of phase kernel time;
selected Q8+HC decode families total68.13%. These are historical diagnostic
profiled costs,not R900F32costs or ordinary-bench throughput. Future throughput
comparisons retain fixed physical PP2048/TG128 and matched process/cache geometry.

[Original no-thinking/MTP Mini continuation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R891.md):
R893 is fully collected and retired18/18:10PASS,five reward0/no-exception
results and three exceptions. Four reward0s are verifier bootstrap HTTP503
failures before pytest;their solution quality was not assessed. ELF ran two
tests,one passed and one failed. Native rewards stay unchanged. Combined
distinct coverage is19/19 across R891/R893:10PASS,five reward0s/four exceptions.
The first scope's failed operational review stays failed;task1 was not retried.
Overfull-hbox ends after7877.58098s with HTTP400 invalid_messages and512agent
steps,as regex-log did earlier. The1024-message source limit is a concrete
capacity concern;the rejected wire array and primary recurrence cause remain
unobserved. No harness or active server change is applied.
The thinking comparison distinguishes these infrastructure-confounded rows
from evaluated outcomes;it cannot credit a later download recovery to thinking.
Mailman's terminal
context recovery logs32,556estimated free tokens,so the original client's
4,000-token unwind never removes messages;earlier command recurrence is separate.
All760continuation artifact hashes,operational review and external retirement
pass. This is complete distinct-task coverage over two scopes,not one continuous
19-task execution. Native per-task outcomes and wall times are published.

[Requested no-thinking/MTP Mini R891](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R891.md):
retired1/19 after the native first-task timeout; original failures retained,
308hashes/external retirement pass. R893 is admitted for only the18unattempted original
tasks, same saved server/settings/harness; task1 is not retried.

[Compatible Q8 model build R821](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-COMPATIBLE-MODEL-BUILD-R821.md):
13actual CTests,six clients,all61original executor symbols and all40numerical
images pass independent review. The earlier R819 legacy-batch link failure
is preserved.7735hashes/external retirement pass;no numerical GPU recompile
or new model PP/TG. Actual eager/capture model gate remains next,R757 selected.

[Actual selective-Q8 model failure R817](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SELECTIVE-MODEL-R817.md):
CU admission did not reach any CU launch;the loaded-image gate stopped the run
before warmup/ABBA. [R818 repairs the missing ordinary-AR caller propagation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-ORDINARY-CALLER-PROPAGATION-R818.md),
with source-derived normal/sanitizer controls. New complete build and actual
GPU model qualification remain pending;normalR757/MTP selection unchanged.

[Actual selective Q8 model link R816](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SELECTIVE-MODEL-BUILD-R816.md):
six shared-core clients,10actual CTests,exact numerical images and external
retirement pass. No numerical GPU rebuild or new model/rate claim;actual
eager/capture model qualification remains next. NormalR757 stays selected.

[Selective Q8 C17 execution-context binding R815](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SELECTIVE-CORE-CONTEXT-R815.md):
reached original-format callers,precise eager/graph envelopes and real normal/
sanitizer controls pass. Exact numerical-object/model link and actual model
measurement remain open;normalR757 stays selected,no new speed claim.

[SSM vector-epilogue actual GPU result R814](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-EPILOGUE-VECTOR-OPERATOR-R814.md):
complete arrays/FP64/graphs/loaded images and exact saved CPU replay pass.
Operator4.596427to4.600020ms(+0.078174%);the two order strata oppose.
Keep native selected;all samples and31hashes retained,no model speed claim.
The smaller code alone does not justify promotion;normalR757/MTP unchanged.

Q2 feature64 GPU qualification passes,but both measured expert distributions
regress(+2.38%/+2.62%latency). Native selection is retained;no model gain.
[Actual correctness,timing and closure](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FEATURE64-OPERATOR-R810.md).

Q2 prefill feature64 now has actual HIP compilation,8CPU CTests,exact native
extraction proof and a linked saved qualifier. It changes no selected model
path;full GPU numerical/graph/loaded-image/timing gates remain open.
[Build status and measured static resources](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FEATURE64-PREPARATION-R803.md).

Shared tool constraints have passed CUDA/original-model qualification and
real Pi thinking/read/edit/read on .156; HIP GPU qualification is separate. See the
[shared implementation record](docs/development/TOOL-CONSTRAINED-DECODING.md).

Offline conversion recipes are available for
[Gemma 4 routed experts](docs/development/GEMMA4-ROUTED-QUANT.md) and
[Qwen3.6 IQ2/Q2/Q8](docs/development/QWEN36-ANTIREZ-QUANT.md), with
[retained publication metadata](data/model-recipes/README.md). Runtime support
and model quality require their own qualification.
[Original no-thinking/MTP Mini R891](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R891.md):
the first-task timeout and failed operational review are preserved. The unchanged
server runs the18 unattempted tasks in R893, with no retry of that first task.
Historical repetition and later context-recovery evidence do not establish
physical KV correctness or a primary cause. The original harness is unchanged.
The known conditional API-default difference is rechecked on actual R886
sources:24 Chat/Responses cases pass normally and under ASan/UBSan,including
core copying. Effective Mini wire controls and a causal explanation remain open.

[SSM build-kit refresh R892](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-BUILD-KIT-R883.md):
14CPU unit cases and exact canonical/Mini receipt controls pass. The requested
Mini must actually finish before a fresh build scope;no automatic device work,
numerical qualification or performance gain is inferred from preparation.

[Normal Q8 host-input audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-NORMAL-DELIVERY-HOST-AUDIT-R888.md):
exact retained archive/member and independent host-symbol checks narrow the
open2K prefill guard. Model-opening binding is separate from dispatch recording;
no cause or additional speedup is claimed. The small measured ordinary-AR gain
is retained,while prefill attribution and broad promotion remain open. The
requested original no-thinking/MTP Mini R891 continues as the sole active scope.

[Symmetric Q8 model-route R869](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-SYMMETRIC-MODEL-ROUTE-R869.md):
actual R868 shared-owner client reaches192 native versus192 hint dispatches;
both original-model profiles,55hashes, independent review, saved CPU replay
and external retirement pass. Matched unprofiled throughput through256K is
recorded in R870 below; R869 itself is a route diagnostic.

[Canonical Q8 result R870](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-MODEL256K-R870-DECISION.md):
ordinary AR improves+0.240081%..+0.461049% in all128contexts and both order pairs.
All768samples,108hashes,saved replay and external retirement pass. Prefill
guards are mixed and fully retained;no PP gain claimed. Keep the small AR
benefit for shared normal-delivery integration;the normal default is unchanged.

[Normal Q8 delivery source R872](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-NORMAL-SOURCE-R872.md):
shared provider selection, distinct plan identity and native MTP/prefill fallbacks
pass14 actual normal/sanitized CPU executions. Actual normal CMake/client build,
GPU route and PP/AR delivery guards remain open; no artifact is promoted.

[Normal Q8 build R874](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-NORMAL-BUILD-PREPARATION-R874.md):
the GPU-masked build ran after Mini retirement. Actual CTest exits8:37of38
pass, with the retained attention-source reference check failing. All7373
artifact hashes and external retirement checks pass; the build remains failed
and unpromoted. No model inference was run in this build scope.

[Corrected normal Q8 build R886](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-NORMAL-BUILD-R886.md):
all38 actual CTests,three shared clients and independent39-image/function/
metadata/member review pass. All7662 hashes and external retirement pass.
The historical-source test correction preserves runtime,kernels and MTP fixes.
Actual normal AR/MTP route and canonical delivery benchmarks remain open;
this build alone promotes no artifact and claims no new speedup.

[Normal Q8 model gates R887](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-NORMAL-MODEL-GATES-R887.md):
actual normal AR8K/TG4 executes192hint calls with eager/graph evidence;the
host records96observations. Actual MTP drafts4/accepts2 with no hint calls.
All39images,complete loaded storage,221hashes and external retirement pass.
The private-image intake assumption is corrected before admission,with initial
failures retained. Normal canonical PP2048/TG128 through256K remains open;
these profiles claim no throughput gain or artifact promotion.

[Canonical normal comparison R888](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-NORMAL-DELIVERY-CANONICAL256K-R888.md)
is complete:two full process warmups,then four unprofiled ABBA walks,C1
PP2048/TG128 at every2Kfrontier through256K. Qualified R790 normal control
versus R886 normal candidate,same five frontend object pins and unchanged
canonical timing/cache/input. Net normal-build comparison,not isolated-leaf
attribution. All768samples/109hashes and external retirement pass. AR improves
at all128contexts in both orders,+0.187530%..+0.412705%;retain the small gain.
PP2K regresses-0.225565%in both pairs;other PP guards are mixed. No prefill
gain or broad non-regression is claimed;its cause and normal promotion remain open.

The owner-requested original Terminal Bench Mini is active as R891,
with `--thinking off --mtp`,C1,all19 Core-19 tasks and one attempt per task.
It admitted02:38:47UTC after verified R888 retirement and fresh live gates.
R890 failed locally before SSH/stage on a collection-schema reader mismatch;
its actual exit1 is retained. The corrected reader rechecks all109artifacts.
R891 uses the same saved qualified R886 server,context256K/Yarn2/chunk2048,
automatic RAM KV/live cache and original Harbor/tasks. At02:39:20UTC its first
task is running,MTPdrafts366/accepts363/reasoning0;these include admission probes.
No task verdict is inferred from this startup observation.

[Fixed-weight pricing R877](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/FIXED-WEIGHT-BYTE-PRICING-R877.md):
all327 Q8 and194 HC matrices bind to six reached names/ten roles and67.7509%
of retained AR kernel time. Sixteen refusals and independent exact sums pass;
logical byte rates are not a measured DRAM ceiling or a new throughput result.

[Prompt-budget observation R875](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PROMPT-BUDGET-OBSERVATION-R875.md):
shared C17 diagnostics and isolated HTTP JSON pass eight normal/sanitized CPU
executables. Coherent server/CTest and actual rejected-model prompt counts
remain pending. The active Mini and frozen Q8 capsule are unchanged.

[HC paired-feature GPU result R857](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PANEL-PAIR-OPERATOR-R857.md):
full arrays, FP64, guards, changed graphs and actual loaded images pass. Operator
latency rises0.726872to0.795612ms (+9.457%), with all12pairs slower; native stays
selected. Build/export/checker failures and actual successful compilation/CTests
are preserved separately. No new model PP/TG or numerical-default change.

[Completed original Mini R871](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R871.md)
finishes all19 original tasks with thinking OFF and embedded MTP: **13 PASS,
five verifier FAILs and one timeout**. Every task has MTP drafts and zero
reasoning tokens. Native task wall times sum to5h51m44.692s; per-task PP/TG
and completion times are in the report. All797 artifact hashes, the original
operational review and independent external retirement checks pass. Released
at23:57:06UTC on November7; no task or harness patch, retry or future grant.
The context-recovery/fallback cycle in timed-out `fix-ocaml-gc` remains distinct
from two repetition-detector episodes in passing `cobol-modernization`.

[Completed original Mini R867](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R867.md)
completed all19 tasks with no thinking and embedded MTP on .157: **12 PASS,
six verifier FAILs and one BadRequestError**. All792 artifact hashes, original
operational review and both external retirement scans pass. Released at
15:18:52 UTC; original tasks, sampling and timeouts stay unchanged, without retries.
All19 tasks have actual MTP drafts and zero reasoning tokens. Native task wall
times sum to227m08.531s; the full admitted scope lasts229m21.700s. These are
separate from canonical model PP/TG. Full task times and metrics CSV are retained.
Metadata-only verifier inspection identifies Mailman's
`test_join_announce_leave_flow` and SPARQL's `test_sparql_query_results` as
failed nodes;each native summary reports one failed/two passed tests. These
are reward0 task verdicts,not transport exceptions or a proven kernel cause.
Later metadata identifies the scheduler's `test_performance_thresholds`
(1failed/5passed) and webserver's `test_hello_html_exists`. These native task
test names do not measure LIE inference throughput or establish assertion cause.
The first-task parser failures contain nonempty incomplete JSON; their255-byte
repeated case has60native completion tokens. The causal origin remains open.
The matched Q8 host repair R868 subsequently passes31actual CTests and874hashes,
with all39 parent images plus the exact hint retained. The current numerical-
leaf link is verified; model-route proof and canonical throughput remain next.

[Previous completed original Mini R848](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R848.md)
has completed on .157: **19/19 tasks, twelve PASS, five verifier FAILs and two
context-budget exceptions**. All790 artifact hashes and external retirement
checks pass; the machine was released at09:02:42UTC. Cython passes in 33m46.8s, with
4m18.3s in the native recorded API intervals; the remaining wall time is
unassigned by those measurements. Extract-elf fails expected-output coverage
after100repeated turns and tolerated extra-text-before-JSON warnings; their
root cause remains unproven. SPARQL fails its expected-country
comparison after passing query execution. Overfull-hbox uses a forbidden synonym;
mteb-retrieve writes HumanEval instead of the expected MTEB result. Mailman's full native trajectory
confirms 288 repeated turns with terminal output present; the cause is unproven. A local HTTP
error-classification fix passes CPU/sanitizer checks;
it is not deployed into the frozen run.
[Actual Q8 weight-hint result R861](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-OPERATOR-R861.md):
15actual CTests,bit-exact GPU arrays/graphs/loaded images and independent replay
pass. Complete one-row operator latency improves0.226%/0.588% for K2560,
M16384/13312,all12pairs per shape and both orders. Both candidates are retained
for common-core ordinary-AR integration.
[R863 links matched bench/server/captured screens and passes31actual CTests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-MODEL-LINK-R863.md).
[R864proves192actual hinted model GPU executions](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-HINT-MODEL-ROUTE-R864.md)
with unchanged other dispatches. Before throughput testing,R865repairs an outer
wrapper host-path asymmetry and passes30real-owner host tests. Fresh repaired
model link/runtime and canonical PP/TG remain open;no default/deployment change.
Original failures and verified retirement remain preserved.

[Latest experiment tests and measured results](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).

[Private four-wave Q2 prefill preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FEATURE64-PREPARATION-R803.md):
source composition, C17 normal/sanitizer checks and host client compilation
pass. Actual HIP/device/performance gates remain; normal R757 stays selected.
The independent per-arm geometry reader also passes four CPU programs in
R804, with the complete array/FP64/timing helpers unchanged. This is reader
qualification only; no additional GPU workload runs alongside Mini.

[Selected-control prefill attribution reconciled](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-PREFILL-SOURCE-R802.md):
the closed R785 control trace matches the exact selected R757 numeric control.
All 57 names and 128 chunks reconcile locally; no new GPU work or speed claim.

[R801 Q8 build lifecycle prepared](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-GENERIC-CU-BUILD-METHOD-R801.md):
qualified ownership helpers reused; artifact review and post-Mini transition
controls pass locally. No new admission plan or GPU build exists.

[Q8 actual device qualification R806](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-GENERIC-CU-OPERATOR-PREPARATION-R795.md):
full arrays,changed graphs,actual loaded images,independent CPU replay and29
hashes pass. Large cells regress;four small positive shape/route cells remain
selective follow-ups (best measured latency reduction0.849%). All168timing rows
are retained. NormalR757 stays unchanged;no model PP/TG gain or global promotion.

[Actual Q8 build and strict-standard retry](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-GENERIC-CU-BUILD-METHOD-R801.md):
R805 passes both private HIP compiles,16/16actual CTests and independent review.
Full native/WGP/CU instructions and resources agree;only the validated mode bit
and entry offset differ. All243hashes and external retirement verify. R801's
strict-flag failure is preserved. GPU arrays,graphs,loaded-image custody and
operator timing remain;no numerical/default promotion or speed claim.

[R800 Q8 build capsule and driver](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-GENERIC-CU-BUILD-PREPARATION-R800.md):
78 bounded inputs read back; driver controls and host C++/C17 compilation pass.
Actual private HIP build, device arrays and timing remain pending; selected
native control stays unchanged. No new GPU window starts alongside Mini.

[R799 Q8 extraction-neutrality preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-EXTRACTION-NEUTRALITY-R799.md):
the unchanged native object is control; a private WGP sentinel must match its
code and hardware settings before the CU candidate can be measured. CPU audit
checks pass; actual private HIP compilation, device qualification and speed
remain pending. The sentinel is excluded from the client link recipe.

[Original Mini, thinking off and embedded MTP](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/MINI-NOTHINK-MTP-R792.md):
completed 19/19 tasks: **11 PASS, eight nonpasses** (three exceptions and five
reward0 results without exception). Original Harbor and task settings remain
unchanged. All reasoning deltas are zero. Strong closure, release, independent
external retirement and 795 collected artifact hashes verify. Per-task times
and application PP/TG are recorded separately from canonical benchmarks.
Overfull-hbox retains 81 JSON errors, 65 consecutive identical replies and a
forbidden-substitution grader failure. Conditional sampling-default differences
remain diagnostic; no production sampling or harness correction is applied.
The Mini scope is retired; collection grants no next GPU window.

[R798 metadata-only qualification fix](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CAPTURE-METADATA-PREFLIGHT-R798.md):
`--build-info` preserves the client exit without attempting image capture;
four normal/sanitized host checks pass. No kernel or model default changes.

[R797 original Q8 compiler custody](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-NATIVE-COMPILE-CUSTODY-R797.md):
native object and original Ninja command match; private requested flags are
aligned. The actual configured-command/HIP/device gates remain open.

[R796 independent generic-Q8 review](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-GENERIC-CU-INDEPENDENT-REVIEW-R796.md):
full-array, graph and timing readers pass CPU/sanitizer adversarial checks.
Actual candidate GPU/build/loaded-image gates remain open; no model default
or new speed claim. Original nothink/embedded-MTP Mini R792 has now completed;
its failures and independent retirement are recorded separately.

[R781 automatic-source integration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-NORMAL-PREPARATION-R781.md):
existing shared C17 owner/ABI/caller unchanged,qualified uniform-key body bound
by SHA. Fourteen normal/sanitized host programs pass.
[R784 normal build and three frontend links pass](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-NORMAL-BUILD-R784.md):
18/18 CTests, exact GPU functions/resources,38 unrelated images and all7509
hashes verified. Automatic normal model execution/performance remains;
normal R757 stays selected. R783 standalone-test link failure is retained.
[R782 target attempt](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-NORMAL-BUILD-R782.md)
preserves its HIP include-path failure;the include-only correction is isolated.
No new normal artifact is qualified by that failed attempt.

[Latest shared-core integration and actual model test R780](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-MODEL-R780.md):
19/19 actual CTests and three client links pass. The original independent
review failed on a missing receipt key; a separate saved-artifact audit
passes all 820 hashes without rewriting that failure or recompiling numerics.
[R780 is complete](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-MODEL256K-R780.md):
original Q2 C1 AR/noMTP, PP2048/chunk2048/TG128,all128frontiers2K–256K.
All8commands/reviews,147hashes,768full output streams,exact replay/publication
and external retirement pass. PP+0.466166%,both orders positive;retain for
automatic normal delivery. Normal R757 remains selected;MTP stays paused.
Local losses and unfavorable profiles remain in the
[existing-envelope decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-MODEL256K-R780-POST-REVIEW.md).

[Latest attention experiment R777 is GPU-tested](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-UNIFORM-KEYS-R777.md):
10/10CTests,29full GPU output pairs/176615424exact values,nine changed graphs,
37hashes/full saved CPUreplay/two scans pass. Integer key-state scalarization
has mixed operator timings:128K real-mask latency-0.567565%,identical+0.593717%.
All cells/orders retained;R780above completes the shared-core model gate.
Normal default delivery remains separate. NormalR757/MTPpause stay.

[Latest SSM candidate R773 is now GPU-tested](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-STAGE32-COMPONENT-R773.md):
8/8 CTests;22 full GPU array pairs,44 FP64 witnesses,three changed graphs,
31 verified hashes,exact saved CPU replay and two retirement scans pass.
Complete operator latency worsens20.364412% (4.572073to5.503149ms),all6pairs
lose. PrivateOFF;normalR757 selected,MTPpaused,no unchanged model rerun.
R771 checker failure is preserved;R772 audits the actual peeled final panel.

[Latest HC experiment R769 is GPU-tested](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NEXT-WEIGHTS-COMPONENT-R769.md):
10/10 CTests, 96 complete GPU output pairs,737,856 FP64 witness values,guards,
changed-input graphs,loaded images,30 hashes and saved CPU replay pass.
Original-F32 coefficient addressing is slower: 1.702921 to 1.718017 ms/call
(+0.886492% latency),all6pairs lose. Private OFF; no unchanged model rerun.
R767 include-order failure is preserved;R768 links the same numerical object.
The latest same-binary model result is R780above;the qualified normal-artifact
curve is R758below. Normal R757 and MTP pause are unchanged.

[R758 normal-model comparison is complete](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-NORMAL-MODEL256K-R758.md):
original Q2 C1AR PP2048/chunk2048/TG128,full2K..256K ABBA. All8commands,
148hashes,exact CPUreplay and external retirement pass. AR+0.204746%,
PPguard+0.020592% with opposing PPorder signs. NormalR757 is selected locally;
R718 remains the control. No deployment or MTP resumption.

[R760/R761 HC preparation now has actual GPU tests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-UNROLL4-COMPONENT-R764.md):
10CTests,HIP/ISA audit,120complete array pairs,216FP64 witnesses,guards and
changed-input graphs pass. Complete operator latency worsens1.285531%,so this
variant stays OFF. Build/reviewer/collector failures and CPUrecoveries remain
visible. No owned GPUjob remains;this is not a model speedup.

[R759 current prefill attribution](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PREFILL-COSTS-R759.md)
accounts for all57reached names and all duration. The next measured hypothesis
must use that current cost table and the retained negatives.

[R750 latest actual SSM GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-CU-MODE-COMPONENT-R750.md):
exact complete arrays, but4.621908to4.806569ms per full operator(+3.995355%);
candidate stays OFF. Actual HIP build/six CTests and saved-output GPU numerical
review pass;the original reviewer path failure is retained separately. No new
model PP/TG claim. Q8 positive below remains retained for normal delivery.

[R746 completed original-model Q8 CU-mode test through256K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-MODE-MODEL256K-R746.md):
All eight original-model commands,all reviews,147hashes,exact saved CPU replay,
integer-time publication and two external retirement scans pass. Ordinary AR
26.600333 to26.650369tok/s (+0.188101%);whole-curve
AB/BA +0.304078%/+0.072384%. All128ARcontext means
improve. PP1398.553010 to1398.481065 (-0.005144%) is an unchanged-dispatch
guard with mixed order signs. All768samples/local losses remain;no gain floor
or fitted context selector. Retain the small benefit for normal shared-core
delivery;normalR718 remains selected,MTPoptimization paused.

[R745 preceding8K model test: Q8 CU-mode](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-MODE-MODEL8K-R745.md):
all eight commands, review, 147 hashes, exact CPU replay and external retirement
pass. Canonical C1 corpus-walk, PP2048/chunk2048/TG128, 2K/4K/6K/8K, no MTP.
Aggregate ordinary AR 27.7685 to 27.7892 tok/s (+0.074536%), positive in both
whole-curve orders. PP 1619.488 to 1619.912 is an unchanged-dispatch guard
with mixed order signs. All 24 samples and local losses remain published.
R746 above closes its long-context gate;normal delivery remains pending.

[R735 earlier complete256K attention comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-CHUNK2048-MODEL256K-R735.md):
eight commands through256K, review,147 hashes,768 output streams and saved
replay pass. Chunk-attention PP1398.563 to1397.040tok/s(-0.108879%),both
orders negative;candidate stays OFF and normalR718 remains selected.
[R743 latest actual Q8 GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CU-MODE-COMPONENT-R743.md)
R742one native-body CU-mode compile/eight CTests/702hashes passes.
R743full GPU103pairs/76FP64/guards/graphs/loaded images,31hashes andexact saved
CPU replay pass. Latency191.692to190.092us(-0.834707%) and156.555to155.484us
(-0.684132%);all24pairs andboth orders improve. Retain the small positive.
R744shared C17bench/server/captured link passes13CTest cases and861hashes;
all38selected images plus the exact qualified CU image agree. No numerical
recompile ororiginal archive replacement. R745 above closes the 2K..8K model
PP2048/TG128 gate;R746 closes long-context qualification,normal delivery pending. MTP optimization paused.

[R720 actual normal-artifact model result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md)
is complete through256K:8/8commands,148hashes,exact CPU replay,publication
verification and external retirement pass. Aggregate PP1391.688to1396.900
(+0.374513%),both orders positive;ordinary AR26.5805to26.6061,unchanged dispatch.
Normal R718 is selected by the separate artifact-admission receipt;R654 remains
retained. The2K PP loss and every other signed sample remain;no fitted cutoff
or gain floor. No deployment or new task-quality result;MTP optimization paused.

[R726 actual HC-up GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-SUBWAVE-COMPONENT-R726.md):
263 complete output pairs/FP64/graphs/images/replay pass, but latency worsens
33.643192to37.482062us/call (+11.410540%),all12measured pairs slower.
Private HC-up stays excluded;normalR718 remains selected. The earlier R721/R723
numerical failures and compiler-reassociation diagnosis remain retained.

The earlier [R715 full256K result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-MODEL256K-R715.md)
retains its private same-binary PP+0.181577%scope;it is not substituted for the
new normal-artifact measurement. Earlier live/selected checkpoints below are
historical and superseded by the completed receipts above.

[R716 private HC-up preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-SUBWAVE-PREPARATION-R716.md)
passes four CPU/sanitizer tests,local HIP compilation and actual native-object
entry interception;GPU numerics and timing remain untested. It does not alter R715 or normal selection.
[R717 compiled GPU fixture and independent reader](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-SUBWAVE-QUALIFIER-R717.md)
adds15 passing CPU reader tests,seven full-reviewer CPU tests and exact
embedded native/private images. Synthetic arrays are not GPU/performance evidence.
R721 adds68 passing staged-CLI/lifecycle method refusals and28 fresh-state
refusals on CPU;no new HC-up GPU scope is admitted while R720 runs.

[R715 frozen admission and earlier live checkpoint](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-MODEL256K-R715-PLAN.md):
both masked preflights and both256K model diagnostic/case reviews exit0;
actual early/late candidate dispatch passes. Both complete process warmups
also exit0;three measured walks pass (**7/8 commands completed**),and the final
control walk is live at96K at the retained2026-11-01T06:52:58Z observation.
Same R714 binary/path OFF/ON,PP2048/chunk2048/TG128,C1AR/noMTP;
Final control,review and independent results were pending at that checkpoint;
the completed result above now closes them. NormalR654 remains selected.

[R714 shared-core model binding](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-MODEL-PREPARATION-R714.md):
bench/server/captured links,16 CPU/sanitizer CTests and actual HIP handle-key
interception pass. All37 selected images and the saved R713 image stay exact;
normal HC-panel preserved. R714 is preparation;subsequent model PP/TG is R715 above.

[R713 actual compact-tag attention GPU tests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-R713.md):
full numerics/graphs/images/replay/36 hashes/retirement pass. Saved-actual mask
latency improves0.414%/0.378%/1.241%/0.671% at8K/32K/128K/256K,with both order
means favorable. Identical256K loses0.370%;all samples/counterevidence retained.
Candidate retained for shared-core model qualification;normalR654 unchanged,
no new modelPP/TG. [R712 preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-PREPARATION-R712.md)
records the separate six CPU/sanitizer CTests and actual ISA gates.

[R711 actual masked-QK attention GPU tests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-PRUNE-R711.md):
23 full arrays / 101,117,952 elements compare bit for bit; graphs, loaded images,
36 hashes, independent replay and retirement pass. Complete attention is slower
in all eight cells through256K: +11.829 to +16.792% on saved actual masks and
+2.278 to +3.089% on identical masks. Private OFF, normal R654 unchanged.
[R710 preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-PRUNE-PREPARATION-R710.md)
separately records six CPU/sanitizer CTests and the machine-branch audit.
These are operator timings;the latest full model PP/TG test is R715 above.

[R709 actual Q8 tiled-weight GPU tests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-TILE-COMPONENT-R709.md):
packing/full numerics/graphs/images/replay/27 hashes/retirement pass. M16384
latency191.724207 to192.373769us(+0.338800%); M13312 156.519506 to157.583023us
(+0.679479%);0/12 faster pairs each,both orders worse. Private OFF,normalR654
unchanged;these are operator times,not new model PP/TG.
[R708 preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-WEIGHT-TILE-PREPARATION-R708.md)
separately records five CPU/sanitizer CTests and96 exact native functions.

[R702 full256K comparison is complete](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GROUP8-MODEL256K-R702-POST-REVIEW.md):
all8 commands/review/147 hashes/replay/retirement pass. PP1394.441 to1394.517
tok/s(+0.005462%),opposing AB/BA signs;AR26.5902 to26.5815. Group8 stays
private;normalR654 unchanged,MTP optimization paused. This supersedes the old
in-progress README status;R702 remains the latest complete model PP/TG gate.

[R701 actual group8 model test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GROUP8-MODEL8K-R701.md):
all eight commands/review/replay pass; PP1609.556 to1617.130 tok/s(+0.470563%)
through8K. Both whole-curve orders improve,2K/8K cell signs oppose. All147
hashes and retirement pass; full-context/AR guards and normal admission remain
open. [R700](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GROUP8-HOST-FIX-R700.md)
corrects the host HIP key and stale runner selector; numerical images unchanged.

[R699 preserved failed attempt](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GROUP8-MODEL8K-R699-FAILURE.md):
first control fails the HC ownership check before the target SSM projection;
ABBA did not start. No new model PP/TG; failure and retirement are retained.

[R697 current SSM group8 test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID8-COMPONENT-R697.md):
complete GPU operator 4.608376 to 4.591561 ms (-0.364879%), both order means
favorable, 5/6 pairs faster. Retained for the shared-model gate; normal unchanged.

[R695 current SSM stage measurement](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-CURRENT-STAGES-R695.md):
actual GPU numerics/replay pass; qualified loop/epilogue per-wave observations
150.716/19.577 us. Diagnostic only, no new model PP/TG or default change.

[R693 current SSM LDS-lookahead test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-B-LOOKAHEAD-COMPONENT-R693.md):
complete GPU operator4.565132→4.763390ms(+4.342859%),all six measured pairs
slower. Full numerics,32 hashes,saved CPU replay and retirement pass;private
variant OFF,normal R654 unchanged. No new model PP/TG or quality claim.

[R690 actual model pointer capture](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/OUTPUT-MODEL-LOANS-R690.md):
all72 W/X/Y/stream records from the original model have payload residues
`[0,0,0]` modulo256 in both OFF/ON arms. This matches R688's aligned envelope,
where the private variant regresses. Two model requests/review/driver0,
48 hashes/exact CPU replay/retirement pass. No new PP/TG or default change.

[R688 allocation-origin GPU diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/OUTPUT-ALLOCATION-ORIGIN-R688.md):
the same complete-tile function improves −2.507202% with the old guarded
origins but regresses +0.634872% with payloads aligned to256 bytes. Both
replicates/orders agree; all336 full pairs/5376 FP64/93 hashes/replay/retirement
pass, with identical data and outputs. Normal R654/private model OFF retained.
Actual model pointer origins still need capture; no new model PP/TG claim.

[R685 actual complete-tile model result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/OUTPUT-COMPLETE-TILE-MODEL8K-R685.md):
PP2048/TG128 C1 AR corpus-walk 2K–8K completes with all eight commands,
147 hashes, exact saved CPU replay and retirement checks passing. Aggregate
prefill 1617.580→1614.767 tok/s (−0.173863%); all four contexts regress in both
AB/BA pairs. The private variant stays OFF; normal R654 remains selected.
R683's isolated operator improvement is preserved, with its model gate now
completed by this negative result. [Latest test index](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).

[R683 actual Q8/F16 output GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/OUTPUT-FIXED-R683.md):
complete-tile latency 3.134656→3.035415 ms (−3.165927%), all 12 pairs and both
orders favorable; the matched shape-only comparison improves −3.953313%.
All 252 complete pairs/4032 FP64/76 hashes/replay/retirement checks pass.
R685 above completes its model follow-up with a regression; the isolated
operator positive remains retained. Normal R654 is unchanged.

[R680 actual packed-HC GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PACKED-R680.md)
R680 completes a new actual .157 GPU test of packed-LDS HCdown after R678
current attribution and R679 implementation. All240full pairs/432FP64/graphs/
images/53hashes/exact CPU replay/retirement pass. Complete latency regresses
0.731318→0.775851ms(+6.089417%)against normal and+5.137672%against the matched
layout,with zero favorable pair out of24. Keep it private/OFF;normalR654 and
MTP remain unchanged. These are operator timings,not new model PP/TG.

[R677 actual original-model IQ2 test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-HEADER-REUSE-MODEL8K-R677.md)
completes PP2048/TG128 C1 AR ABBA through2K/4K/6K/8K. All8commands,
147hashes,full outputs,loaded images and exact CPU replay pass. Mean PP
1616.450→1616.960(+0.031529%),but AB-0.094478%/BA+0.157723%;the private
instance remains OFF and normalR654 stays selected. Every sample is published.
The preceding R675 image failure is preserved;R676's host-only residency fix
is now actually verified on the model,without numerical recompilation.

[R673 actual current-IQ2 header-reuse GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-HEADER-REUSE-COMPONENT-R673.md)
passes 870 complete output pairs / 3264 FP64 witnesses, actual graphs and
three loaded images, all 86 hashes and exact saved CPU replay. Complete
mixed-operator latency improves **0.274772% / 0.215294%**, with both order means
favorable and all samples retained. Keep for a matched model comparison;
normal R654 remains selected. These milliseconds are not new model PP/TG.

[R672 actual header-reuse qualifier build](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-HEADER-REUSE-QUALIFIER-R672.md)
links the exact saved R671 candidate and selected current wide128/native64
objects without numerical recompilation. Three full images, all current route
counts/maps and nine focused CPU/sanitizer/reader CTests pass. Actual GPU
qualification belongs to R673; this build itself supplies no timing result.

[R671 current IQ2 header-reuse preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md)
builds a private variant over the exact selected wide128 control. Two CPU /
sanitizer tests, three expected compiler refusals and complete ISA/ABI/table
checks pass. Resources remain 232 VGPR / 34944 LDS bytes / zero scratch;
seven static instructions are added. GPU arrays, timing and model PP/TG are
pending. The historical model regression remains explicit; no default change.

[R670 actual current-model IQ2 route capture](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-CURRENT-ROUTE-CAPTURE-R670.md)
passes all48 independent Python/C17 map replays,34artifact hashes,actual
input/first output/loaded wide128image,unchanged direct storage and retirement.
Counts/maps equal historicalR347 for this prefix;71.691542%of tails have
at most16useful rows,but wholly dead16fragments are already skipped. This
instrumented diagnostic supplies no PP/TG;normalR654 remains selected.

[R669 fixed-path accounting and current route-observer preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/FIXED-PATH-ROUTE-INTAKE-R669.md)
prices current HC/Q8 work and reuses the C17 metadata observer with the selected
normal binary. Four CPU/sanitizer tests and exact original link/GPU-byte checks
pass. Current model-route capture and performance are not measured at this step.

[R668 actual Q8 paired-LDS GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-PAIRED-TRANSPORT-COMPONENT-R668.md)
passes103full output pairs/76FP64/graphs/loaded image/29hashes/exact CPU replay
and retirement. Operator latency **+0.058492% /+0.119725%** at the two reached
shapes supplies no supported benefit;the private option remains OFF. All28
warmup/measured pairs and both execution orders are retained. No new model rate.

[R666/R667 current Q8 paired-transport preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-PAIRED-TRANSPORT-PREPARATION-R667.md)
passes five CPU/sanitizer tests, the actual HIP build and all96native-function/
metadata checks. The intended64-bit LDS transfers are present. This checkpoint
itself had no GPU numerical/timing result;R668 above closes that separate gate.
Normal R654 remains selected.

[R665 actual SSM GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-K32-LOOP-COMPONENT-R665.md)
passes complete numerical/graph/image checks but regresses operator latency
**4.572170 ->4.727304ms(+3.393001%)** in all six pairs and both orders.
The private variant stays OFF;normal R654 and MTP state remain unchanged.
[Current phase table](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PHASE-COSTS-R663.md)
accounts for every194kernel/58family row from the closed R662 traces.

[R662 actual original-model test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-MODEL8K-R662.md)
now completes R661's pending model gate. PP2048/TG128,C1AR2K–8K:
**1618.482 ->1619.254 PP tok/s(+0.047752%)**, opposing aggregate order signs;
8K **1578.017 ->1577.020(-0.063177%)**. Four ABBA walks,two warmups,two
profiles,147hashes/exact replay/retirement pass. The private option remains
OFF under the frozen rule;normal R654 and MTP status unchanged.
[Every sample](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-MODEL8K-R662-SAMPLES.csv).

[R661 shared Q2 model preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-MODEL-PREPARATION-R661.md)
links the R660-qualified instance through one C17 submission owner for bench,
server and captured bench. Focused sanitizer/recipe tests, actual runtime CMake
binding and all three links pass; all 37 current device images plus the exact
private image are preserved. That checkpoint had no original-model GPU/PP/TG result;
R662 above now completes the separate matched model screen. Normal R654 remains selected; no precision change.

[R660 actual reuse-aware Q2 GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-COMPONENT-R660.md)
passes all 33 complete array pairs, 1056 FP64 witnesses, three changed-descriptor
graph replays, actual full loaded images, 40 hashes and exact CPU replay.
Complete operator latency changes **-1.424602% for skewed routing** (all six
pairs and both orders) and **+0.181066% for uniform40** (opposing order signs).
All warmups and counterevidence are published. The private instance proceeds
toward a matched original-model screen; no PP/TG or normal promotion is claimed.

[R659 reuse-aware Q2 preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-REUSE4-PREPARATION-R659.md)
keeps native coordinates for descriptor groups without repeated experts.
Six CPU/sanitizer tests, four wrong-map mutants, actual local HIP compilation
and complete native/ABI/ISA checks pass. R660 above subsequently closes its
GPU numerical/operator gate; the R659 checkpoint itself supplied no model rate.

[R658 actual Q2 grid-traversal GPU test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-GRID4-COMPONENT-R658.md)
passes 33 complete output-array pairs, 1056 FP64 witnesses, graphs, full loaded
images, 38 hashes and exact independent CPU replay. Complete operator latency
changes **+2.397271% for uniform40** and **-2.051434% for skewed routing**;
all six pairs per distribution have their respective sign. Both results and
all warmups are retained. The candidate remains private for a routing-aware
follow-up; no new model PP/TG or normal promotion follows from this fixture.

[R655 actual normal-build GPU/model test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-NORMAL8K-R655.md)
completes two separate profiles, two process warmups and four measured ABBA
corpus walks on the original Qwen Q2 model. All eight commands, review, 148
artifact hashes, exact CPU replay and external retirement checks pass.
PP2048/chunk2048/TG128, C1 AR/noMTP, 2K–8K: PP **1613.905706 -> 1615.980464
tok/s (+0.128555%)**, positive in both orders. The 2K mean is **-0.095278%**;
all samples remain published. AR **27.762394 -> 27.756572 (-0.020972%)** has
opposing order signs; no decode improvement or noninferiority is claimed.
The predeclared normal-delivery rule selects **R654**, retaining R648.
[Test matrix and open gates](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).
R653 is prior same-body 256K evidence, not a fresh normal-build 256K curve.
MTP optimization remains paused. Earlier checkpoint-time selections below
are historical; current selected build: `build/ssm-grid4-normal-r654`.

[R656 current stage attribution](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-KERNEL-COSTS-R656.md)
reuses the closed R655 traces: all reached time is classified. Routed work
29.58%, HC 23.84%, dense projections 23.39%. The largest single kernel is the
original Q2 down projection (149.885 ms/chunk2048). Its distinct
[R657 private grid traversal](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-GRID4-PREPARATION-R657.md)
is implemented and compiled; five CPU/sanitizer tests and native-function
preservation pass. R658 above now completes the separate actual GPU numerical/
timing gate. R657 itself remains a source/build checkpoint.

[R654 automatic shared SSM integration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-NORMAL-PREPARATION-R654.md)
passes65CPU/sanitizer tests, actual CMake bindings, HIP/C17 compilation and
bench/server/captured links. All existing GPU functions and the qualified new
function remain exact. R655 above now completes its actual normal GPU/model
qualification. R654 itself remains a source/build milestone, not a rate test.

[R653 complete current-model SSM comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-MODEL256K-R653.md)
passes eight model commands/review/driver, 148 hashes, exact CPU replay and
two external scans. PP2048/TG128 C1 ordinary AR/noMTP, all 128 frontiers through
256K: 1390.895401 -> 1395.386656 tok/s (+0.322904%), both orders positive.
All 128 PP means improve; all 768 samples and signed AB/BA strata are published.
AR guard -0.070467% and contrary diagnostic profile remain visible. Retain for
normal shared delivery qualification; R648 remains selected, MTP paused.

[R652 actual current-model SSM comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-MODEL8K-R652.md)
completes8commands/review/driver0,148hashes,exact CPU replay and two external
scans. PP2048/TG128 C1AR/noMTP through8K:1613.185551to1619.587811tok/s
(+0.396871%),both orders/all8PPpairs improve. At2K1717.467871PP;ARunchanged.
Normal HC is preserved. R653 above closes full256K qualification; normal delivery remains pending, R648 selected, MTP paused.
[All24warmup/measured samples](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-MODEL8K-R652-SAMPLES.csv).

[R651 actual SSM GPU operator qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID4-FIXED-COMPONENT-R651.md)
passes complete arrays/FP64/graphs/loaded image,32hashes and exact CPU replay.
Complete operator4.741735to4.610621ms(-2.765112%),all6pairs improve. Retain for
its measured R652model follow-up above;this operator result itself is not model PP/TG. R648 remains selected.

[Latest experiment tests and results](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
now include [R649 actual normal delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-NORMAL8K-R649.md):
eight model commands/review/driver0,169 hashes,exact CPU replay and two external
scans pass. PP2048/TG128 C1AR/noMTP,2K–8K:1611.046to1614.190tok/s(+0.195155%),
both orders positive,all four means improve. R648 automatic HC is selected;
R627 retained. Extra600MiB/20.5–22.2ms preparation disclosed;ARunchanged.
R647 remains the same-body full256K evidence,not a fresh normal256Kcurve.
MTP optimization remains paused. Older checkpoint summaries follow.

[R647 complete original-model HC panel comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-MODEL256K-R647.md)
passes all eight commands,174artifact hashes,exact CPUreplay and two external
scans. Full2K-256K PP2048/TG128:1391.085to1393.913tok/s(+0.203282%),
bothorders positive;124/128context means improve,all4negative cells retained.
All128rows/768samples are published. Small prefill benefit retained for normal
shared delivery qualification;R627remains selected,MTPoptimization paused.

[R648 shared automatic delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-NORMAL-PREPARATION-R648.md)
is built and host-tested; R649 above completes its actual normal GPU qualification and selection.

[R641 original-model attention comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WAVE-MODEL256K-R641.md)
is complete:all eight commands/review/driver0,147hashes,exact CPUreplay,two
external scans and all128published cells/768raw samples verified. Same-binary
PP2048/TG128 C1AR,noMTP,full2K-256K ABBA. PP1389.362to1389.187tok/s
(-0.012633%),orders-0.054863/+0.029651%;candidate remains privateOFF.
The existing late-V interval is also slightly negative with opposing orders.
No gain floor,fitted cutoff or isolated ARgain. NormalR627selected,MTPpaused.
Native PP2K1698.363,128K1380.953,256K1281.531;the old800collapse is absent.

[R640 shared attention caller](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WAVE-MODEL-PREPARATION-R640.md)
passed host/sanitizer/build gates;R641 now verifies its actual model launches,
full loaded images and outputs,but does not admit the private optimization.
The HC panel8K gain(+0.249338%) is now followed by the complete R647
2K-256K comparison above(+0.203282%). Normal/shared automatic delivery
qualification remains open; the selected build is unchanged.
The [latest experiment/test index](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
links the full tests,all128context/order rows and every warmup/measured sample.
R639's component gains and regressions remain retained in their original scope.

[R636 full256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-GLOBAL32-MODEL256K-R636.md) is complete: eight commands/review 0,147hashes,
exact CPUreplay,two external scans and all128published cells/768samples pass.
Global32 PP1389.756590to1388.141454tok/s(-0.116217%);orders-0.391283/+0.160000%.
11/128context means improve,none in both orders. Candidate remains private OFF;
normalR627selected,MTPpaused. Native PP2K1702.329,128K1381.970,256K1283.190;
the old800collapse does not recur. All warmup/order/negative data remain.

The shared server and benchmark support an optional reasoning-close policy for clients expecting JSON object answers. [Generation configuration](docs/guides/MODEL-CONFIG.md).

## 2026-10-30 — R635 original-Q2 global32 model test complete

Eight actual model commands/two masked preflights/review/driver0;147hashes,
exact saved CPUreplay and two external retirement scans pass. Same binary/path,
shared-core PP2048/chunk2048/TG128,C1AR/noMTP,2K–8K ABBA. PP aggregate
1610.139406to1610.863090tok/s(+0.044945%);orders+0.074204/+0.015721%.
2K1703.151813to1707.395290(+0.249154%);6K/8Kmeans-0.062244/-0.014350%remain.
AR unchanged dispatch guard+0.118491%is not a causal gain. All outputs/prefixes,
192Q2calls per profile,other geometry and both loaded-image roles in BOTH arms
pass. R632shared source/build/threeCPU-Ctests complete;R633pre-admission stage
failure andR634model0/case-review1event-contract failure remain preserved.

Retain the small positive for full256Kqualification without a gain floor or
fitted context cutoff. Normal R627 remains selected,MTPpaused;normal delivery
and full curve are open. Scope strongly closed/released;no own GPUwork remains.
[Full table,samples,failures and receipts](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-GLOBAL32-MODEL8K-R635.md).

The [actual R631 Q2 code-transport test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-ADDRESS-COMPONENT-R631.md)
qualifies both private numerical instances:66complete array pairs,2112FP64
witnesses,actual graphs/full modules,62hashes and exact CPU replay pass.
Global32 mean operator latency improves0.157/0.398%with opposing order strata;
retain it for an original-model screen. Buffer128 regresses0.599/0.672%against
matched global32 and stays private OFF. No new model PP/TG or default change;
normal R627 remains selected and the component window is released.

The [R628 normal SSM layout delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md)
passes the actual original-model2K–8K comparison and selects normal R627.
PP1605.189to1610.795tok/s(+0.349248%);both orders and all8observed PPpairs
improve. Actual automatic dispatch,full loaded modules,all26frontiers/24full
outputs,148hashes,exact CPUreplay and two external scans pass. Ordinary AR
dispatch is unchanged. Accepted same-body full256K evidence remains R623;
no new normal256Krun,task-quality or MTP claim. The window is released.

The [R630 private Q2 code-transport preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-ADDRESS-PREPARATION-R630.md)
builds matched global32/buffer128 instances and complete operator clients.
Six CPU/sanitizer tests, four compiler refusals and preservation of all42native
functions pass. The native code loads are already128-bit; no widening is claimed.
Its subsequent GPU array/graph/module/timing qualification is R631above;
R635 above completes its private original-model8Kgate;full256Kand normal delivery remain open. R628 is the latest normal-build delivery test.

The [R629 selected-kernel cost intake](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-PREFILL-KERNEL-COSTS-R629.md)
reuses the closed R628 traces; it introduces no kernel and is not another GPU
benchmark. Routed experts, HC and dense projections account for 29.49%, 23.86%
and 23.52% of selected profiled prefill kernel time. The actual tests and
unimplemented gates remain explicit in the [test index](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).

The [R627 canonical SSM layout integration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-LAYOUT-NORMAL-PREPARATION-R627.md)
passes80CPU/sanitizer tests and builds shared bench/server clients without the
private model-entry wrapper. The qualified numerical function and all native
GPU functions remain exact. Its actual normal GPU/model follow-up is R628above;
the preparation itself makes no timing claim.

The [actual R626 HC-down buffer comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md)
passes full GPU numerical/graph/loaded-module qualification and exact saved CPU
replay, but complete operator latency increases **0.727548 to0.760330ms
(+4.505816%)**, with0/12faster pairs. All33hashes and two external scans pass.
The candidate stays private OFF; no model/decode gain or precision change.
R623's separate positive prefill layout remains accepted for normal delivery.

The [actual R623 full 256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL256K-R623.md)
has completed: all 128 context means and all 768 warmup/measured samples are
published. PP aggregate is **1380.090 to 1388.938 tok/s (+0.641131%)**; both
whole-curve order pairs improve and all 128 PP means rise. Ordinary AR is
26.57920 to 26.58591 tok/s (+0.025254%, unchanged decode dispatch). All eight
commands, 148 hashes, exact saved CPU replay and two external scans pass.
Control-b drift and contrary profiled timings remain explicit. The prefill
candidate is retained for normal shared-core delivery. R627 implements its
normal source/build path and R628verifies actual normal GPUdelivery,selecting R627.
MTP paused. R626 has since completed its independent
HC operator test above; no own GPU work remains.

The [latest experiment/test checklist](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
separates completed GPU tests from analysis and untested drafts. R621 completes
component qualification; R622 completes the original-model 2K–8K comparison.
R623 now has complete verified 256K results above. R624 is CPU analysis; R625's
seven CPU/sanitizer tests and full native-control preservation precede its
actual R626 GPU qualification. R626 passes numerical checks but is slower and
stays OFF. R627integrates the separate R623improvement;R628completes its normal
GPUacceptance and selection.

The [R626 complete HC-buffer qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md)
is built from the unchanged numerical objects. Four CPU/sanitizer/reader tests,
owned-method refusals and real outer/inner review checks pass. The original
schema-omission failure is reproduced by a real reader test. Its actual R626 GPU result
is published above; this paragraph records the earlier preparation checkpoint.

The [R625 private HC-down operand variant](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-PREPARATION-R625.md)
completes CPU/static preparation: all39.3million packet coordinates, raw half
bits, actual four-pointer entry/refusals and seven normal/sanitizer/composition
tests pass. Native control bytes/metadata remain exact. Raw buffer128 delivery
reduces static packets598to577 and usedVGPR138to126, but reservedVGPR stays248
and SGPR rises17to25. Those static results alone do not qualify numerics or speed;
the subsequent R626 test supplies numerical qualification and a negative timing
result. R584 selected, MTP paused.

The [R624 CPU fixed-path intake](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/FIXED-PATH-INTAKE-R624.md)
reuses closed R622traces to price the next work:HC and dense projections together
cost47.601% of profiled prefill kernel time. Full HC ELF/resource/caller checks
identify the current fixed4-pointer HC-down path and its integer address work.
A distinct raw-buffer operand-address axis is proposed,not implemented or GPU
qualified by that intake. Its then-active R623 scope is now closed;no default or precision change.

The [R623 full256K follow-up](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL256K-R623.md)
has completed on `.157`, using the same R622 binary OFF/ON. Every declared
frontier verifies under PP2048/chunk2048/TG128,C1AR,noMTP,cacheoff. Full results
and the complete sample/order ledger are linked above. R584 selected,MTP paused.

The [actual original-model R622 corpus-walk](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL8K-R622.md)
tests the qualified LDS layout through the common C17 bench/server caller.
Same-binary PP2048/TG128,C1AR,noMTP,cacheoff,2K–8K ABBA measures aggregate
PP1605.361 to1612.198tok/s(+0.425908%);all8 observed PP pairs improve.
AR27.75859 to27.74043(-0.065419%) has opposite order signs and unchanged GPU
dispatch;no causal decode change is established. Keep the small prefill
positive for full256K qualification,R584selected,MTPpaused. All8 commands,
148hashes,exact saved CPU replay,two external scans and20normal/sanitizer
caller tests pass. Instrumented model traces do not reproduce the isolated
gain's magnitude;their complete signed counterevidence is published separately.

The [actual R621 LDS-layout GPU comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-COMPONENT-R621.md)
measures complete SSM operator latency4.823040 to4.743649ms(-1.646083%),
with all6 measured pairs improving. The GPU fixture exits0;the frozen reviewer
exits1 because its inner schema allowlist omitted the new variant. That failure
is preserved. A narrowly corrected CPU replay of the same34hash-verified saved
artifacts passes22full-array/44FP64/3changed-graph checks,with no GPU retry or
numeric-oracle change. All samples and11focused CPU/sanitizer tests are linked.
Its shared-core original-model follow-up is R622 above;R584 stays selected
and MTP stays paused.

The [R620 private LDS-layout preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-PREPARATION-R620.md)
changes only K32-dependent matrix staging addresses. Five CPU/sanitizer tests
and full ELF checks pass; all 25 native functions remain exact, with unchanged
48KiB LDS, register allocation and zero scratch. The source-derived bank-service
model supports a GPU comparison; it is not a measured conflict reduction or
speed result. Its actual numerical/timing GPU follow-up is R621 above. R584
stays selected and MTP stays paused.

The [R619 SSM observation result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-COMPONENT-R619.md)
fixes the diagnostic's asynchronous reset/read ordering. The old owner fails
the delayed-reset regression; the correction passes 19 CPU/sanitizer tests
and actual GPU full-array/FP64/graph qualification. Timer calibration passes;
instrumentation costs 0.934%, within the declared observation bounds. The
remaining K loop measures about 155us per wave, versus 22us for the epilogue;
overlapping waves are not additive operator latency or a resource diagnosis.
38 hashes, exact saved CPU replay and two external scans pass. This qualifies
the diagnostic, not a faster kernel. R584 remains selected and MTP paused.

The [actual SSM stage fixture R618](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-COMPONENT-R618.md)
ran on GPU after 17 CPU/sanitizer tests passed. It stopped with
`Rejected schedule wrote stage samples` after ten matching numerical cases;
the full reviewer and timing rounds were not reached. Driver/collection exit1
is preserved;29 local artifact hashes and two external retirement scans pass.
No speed claim or promotion follows. R584 stays selected,MTP stays paused.

The [selected-buffer SSM observation preparation R617](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-PREPARATION-R617.md)
adds a reversible four-marker diagnostic and corrects a CPU-only R616 wave-
identity test. Seven CPU/sanitizer tests/four wrong-HIP envelopes pass;all25
native functions stay exact and the accepted diagnostic has zero scratch.
Two intrusive eight-marker instruments are retained as static refusals,not
GPU results. Calibration,complete arrays and measurement perturbation remain
open;no new performance/default claim,R584selected,MTPpaused.

The [actual current-buffer token-reuse comparison R616](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md)
completes the next GPU experiment:original values/full-array numerics pass,
but complete-operator latency4.852518to5.219832ms(+7.569564%) loses all6pairs.
The private candidate stays OFF;R584selected and MTPpaused.34hashes,exact saved
CPU replay and two external retirement scans pass. This is an operator test,
not model PP/TG. No unchanged model retry or default promotion follows.

The [latest experiment test table](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
now includes actual GPU results for both latest candidates. R612 completes all
128context points through256K. [R615-r2 input-buffer qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-BUFFER-COMPONENT-R615-R2.md)
passes full arrays/FP64/history/tails/changed graphs and exact loaded image,
but increases complete-operator latency4.837063to4.897524ms(+1.249947%). All
six measured pairs and both orders lose;the candidate stays private OFF,with
no unchanged model retry.34hashes/exact remote CPUreplay/two external scans
pass. An initial TCP connect failure was pre-admission and remains retained.
R584 stays selected,MTPpaused;no owned GPU work remains after these scopes.

The [complete full256K SSM coefficient comparison R612](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TAP-CACHE-MODEL256K-R612.md)
passes all8 commands,148 hashes, exact saved CPU replay and two external
release scans. Same-binary PP1385.431 to1384.562tok/s(-0.062744%);AR26.56370
to26.61537(+0.194508%) with unchanged AR dispatch. PP loses in both order
pairs; all128 AR means rise, but no causal decode optimization is established.
Keep private: no normal promotion or post-hoc cutoff. Control PP1695.914at2K,
1375.627at128K and1279.250at256K; no old800collapse. Every128context and all768
warmup/measured samples are published. No own GPU job remains after this scope.

The [actual original-model coefficient-reuse comparison R611](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TAP-CACHE-MODEL8K-R611.md) completes
the private shared-core caller test: two profiles, two warmups and four C1 AR
corpus-walks through8K with PP2048/TG128 all pass. Same-binary aggregate PP is
+0.003732%, AR -0.005326%, with opposite order signs and a negative8K PP mean.
The small positive is retained; no broad model speedup or default promotion is
claimed.148 hashes, exact saved CPU replay and two external scans pass.
R584 stays selected; MTP remains paused. All model samples are published.

The [actual coefficient-reuse GPU test R610](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-TAP-CACHE-COMPONENT-R610.md) completes R609's device
qualification: full arrays, FP64/history/tails, changed coefficients/activations,
loaded module and graph ABI pass. Complete-operator time is4.801884 to4.776092ms
(-0.537135%);5/6 pairs and both order means improve. The small gain is retained
for the original-model comparison.33 hashes, exact saved CPU replay and two
external release scans pass. R584 stays selected; MTP stays paused. The subsequent
R611 model PP/TG result is linked above; R612 extends the same candidate to256K.

The [SSM coefficient-reuse preparation R609](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-TAP-CACHE-PREPARATION-R609.md)
keeps native tiling and reuses original F32 convolution coefficients in4KiB
of existing LDS. Four normal/sanitizer CPU tests and four wrong-HIP envelopes
pass. All25native functions stay exact;global128bit load sites136to9 while
248reserved VGPR/48KiB LDS/no scratch/64WMMA/two CTA barriers stay unchanged.
This is not GPU numerical or speed qualification;R584selected,MTPpaused.

The [actual SSM128x128 GPU result R608](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-TILE128-COMPONENT-R608.md)
passes complete arrays,FP64/history/tails,changed graphs and loaded-module checks,
but regresses complete-operator latency4.833446to8.710265ms,+80.208%. All six
measured pairs and both order strata lose. The candidate stays private OFF;
R584selected,MTPpaused.32hashes/exact saved remote CPUreplay/strong/release/two
external scans pass. This is not a model PP/TG measurement or a new default.

The [current-buffer SSM128x128 preparation R607](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-TILE128-PREPARATION-R607.md)
implements and builds one private prefill kernel. Four normal/sanitizer CPU
tests and four invalid-HIP-envelope refusals pass; all25selected functions
and metadata stay exact. Descriptor reservation248to224VGPR and LDS48to36KiB
are static facts,not a speedup. Extra input payload is charged. The old global
128x128 negative is retained;this adapts its shape to the selected buffer path.
R608above completes GPU arrays/operator timing;the slower candidate is not
admitted to the model. R584selected,MTPpaused;no default change is claimed.

The [selected-build TG128 profile R606](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-SUSTAINED-PROFILE-R606.md)
completes two original-model traces at2K/8K on exact R584. Every256decode step
is classified:about33.94ms of kernels plus3.17ms of observed gaps per step.
These are profiler diagnostics,not unprofiled throughput. The largest prefill
kernel costs155–158ms/chunk. Its211used-VGPR metadata corresponds to248reserved
VGPR in both the descriptor and actual trace;used counts alone do not prove
occupancy gains.44hashes/exact CPUreplay/external closure pass,R584unchanged,
MTPpaused. Full stage/kernel/step tables are retained.

The [actual Q8 AR GPU comparison R605](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-AR-WEIGHT-ADDRESS-R605.md)
passes raw bytes, full arrays, FP64 witnesses, changed graphs and loaded-module
checks, but increases operator latency by1.6345%/1.4282% at the two reached
shapes. All24 measured pairs are slower. The private candidate stays OFF;
50hashes, exact saved CPUreplay and two external release scans pass.
R584 remains selected, MTPpaused; no actual model PP/TG claim follows from this
component test. The full-model R601 result is separate below.

The [full256K Q8 output result R601](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/OUTPUT-Q8-ADDRESS-MODEL256K-R601.md)
is complete:8commands/review/driver0,148hashes/exact CPUreplay/two external scans
pass. Same-binary PP+0.020731% is retained,with opposite order signs;AR-0.024664%
is negative in both orders,so this instance stays private. All128contexts and
every sample are published. Control PP1697.207at2K/1375.709at128K/1280.096at256K;
no old800PPcollapse. R584selected,MTPpaused,no owned R601GPU work remains.

The [private Q8 AR weight-address preparation R603](docs/development/validation/qwen-q8-ar-weight-address-preparation-2026-10-30.json)
passes six normal/sanitizer checks and preserves all96native GPUfunctions/full
metadata. Original AoS codes/scales and numerical operations stay;only private
weight addressing changes.182versus175static packets and unchanged36VGPR are
not a speed result. R604links its immutable object and R605completes the actual
GPU gate above. Both measured shapes are slower;R584selected,MTPpaused.

The [current AR intake R602](docs/development/validation/qwen-current-ar-fixed-path-intake-2026-10-30.json)
reconciles two saved diagnostic traces: all36names are classified,35owned
symbols bind to the actual executable's36static images, and the external ROCm
copy helper remains in the time ledger. Fourteen operators price87.19%of kernel
time;dense/small projection and HC dominate. Eight full ELF bodies and six prior
Q8 decisions are checked. No new GPU run, throughput or default change follows;
The subsequent R605component is linked above;R584selected,MTPpaused.

The [full-context Q8 method R601](docs/development/validation/qwen-output-q8-address-model256k-method-2026-10-30.json)
retains the admitted same-binary/path OFF/ON PP2048/TG128 protocol,every2K
frontier through256K,206CPU method refusals and21fresh-state controls.
Its completed result and delivery decision are linked above.

The [Q8 output actual-model comparison R600](docs/development/validation/qwen-output-q8-address-model8k-2026-10-30.json)
passes actual kernel/full-output/image gates,148 hashes and exact saved-review
CPU replay. Same-binary PP improves0.191332% across2K–8K, with all four context
means positive and7/8 favorable pairs. The whole-curve order pairs disagree;
AR guard is-0.034683% with opposite pair signs. Retain the small PP benefit;
normal/full-context acceptance remains open. R584 selected, MTP paused.

The [Q8 output shared-model preparation R599](docs/development/validation/qwen-output-q8-address-model-preparation-2026-10-30.json)
links the real dense C ABI to one exact-shape C17 selector in bench/server/captured
products. The complete R598 GPU image is reused without kernel compilation;
14 host/sanitizer checks and all native/other-image invariants pass. Actual
model launch and matched PP/TG are next; R584 stays selected, MTP paused.

The [Q8 output GPU qualification R598](docs/development/validation/qwen-output-q8-address-component-2026-10-30.json)
passes raw transport,84 complete array pairs,1344 FP64 witnesses and actual
loaded-image/graph checks. Complete-operator latency changes -0.288807%, with
only6/12 favorable pairs and opposing order strata. The small aggregate signal
is retained for a shared-model comparison; no stable model speedup or default
promotion is established.52 hashes and exact saved-array CPU replay pass.
R584 stays selected; MTP optimization remains paused.

The [Q8 output qualifiers R597](docs/development/validation/qwen-output-q8-address-qualifier-2026-10-30.json)
now link the exact prepared numerical object and pass host/sanitizer, saved-array
protocol and complete embedded-image checks. Actual GPU numerics and timing are
recorded separately in R598;CPU fixtures make no speed claim. R584stays selected,MTPpaused.

The [private Q8 output preparation R596](docs/development/validation/qwen-output-q8-address-preparation-2026-10-30.json)
implements matched original-weight address controls with unchanged numerical
work. Native binding,25existing GPUfunctions and four host/sanitizer checks pass.
Actual GPU numerical and full-operator results are retained in R598;
R584stays selected,MTPpaused.

The [fixed-path intake R595](docs/development/validation/qwen-dominant-fixed-path-intake-2026-10-30.json)
reuses saved original-model traces: routed work28.727%,dense Q8/F16matrix23.362%,
HC23.251% of prefill. A reached Q8recurrent output alone owns5.353%;its original
weights and exact native machine code are bound before a private address-delivery
qualification. No new speed/default claim;R584 stays selected,MTPpaused.

The [normal IQ2 policy hold](docs/development/validation/qwen-iq2-global32-normal-hold-2026-10-30.json)
keeps global32 out of automatic builds after the matched negative. Actual canonical
native compilation matches the qualified fallback function,metadata and host
entry;the isolated diagnostic remains available. No new throughput claim or
selected-artifact change;R584 stays selected,MTP optimization paused.

The [matched IQ2 comparison R593](docs/development/validation/qwen-iq2-global32-composition8k-2026-10-30.json)
retains identical GPU composition and unchanged unrelated host functions.
PP regresses 0.104942% in both orders,while AR improves 0.031691%;the earlier
AR loss is not reproduced here. Previous small positives remain recorded,but
normal global32 admission is withheld. R584 stays selected,MTP paused.

The [IQ2 composition control](docs/development/validation/qwen-iq2-global32-composition-preparation-2026-10-30.json)
prepares paired clients with identical complete GPU images and all host functions
except the intended prefill selector.58host/sanitizer/source checks pass.
This is preparation for the R591ARguard,not a measured remedy or promotion;
R584 remains selected and MTP optimization paused.

The [automatic IQ2 delivery check R591](docs/development/validation/qwen-iq2-global32-normal8k-2026-10-30.json)
passes actual early global32 selection, native tails/late fallback, complete
outputs/images and saved-review CPU replay. PP improves 0.094274% in the matched
2K–8K aggregate, while the unchanged-dispatch AR guard loses 0.131488% in both
orders. The PP benefit is retained; R584 stays selected pending that guard.
MTP optimization remains paused. Earlier checkpoints retain their own scope.

The [automatic IQ2 global32 preparation](docs/development/validation/qwen-iq2-global32-normal-preparation-2026-10-30.json)
now passes 38 focused host/sanitizer/source checks and shared bench/server build
qualification. The normal gfx1151 entry needs no diagnostic override; original
arithmetic, C17 scope and native fallbacks remain. Actual automatic-caller/image
qualification is pending, so R584 stays selected and MTP optimization paused.

The [original-IQ2 global32 model comparison](docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json)
retains a small complete8Kprefill benefit(+0.078357%,both ABBAorder pairs
positive),with the8Kcell loss and adverse diagnostic profile kept visible.
All commands,full outputs,actual early/late dispatch,148hashes and independent
replay/retirement pass. Automatic normal delivery is next;R584 stays selected
and MTP paused. Earlier checkpoint paragraphs retain their recorded scope.

The [private original-IQ2 global32 integration](docs/development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json)
now links the qualified numerical body through the existing shared C17 model
caller into bench/server/captured products.27host/sanitizer/source checks and
exact native/candidate function, metadata and other-image checks pass. Actual
model selection and PP/TG remain pending; normal R584 stays selected and MTP
optimization stays paused. Earlier checkpoints below retain their own scope.

The [balanced HC producer](docs/development/validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json)
now has a shared C17 selector and common bench/server numerical entry. The
complete GPU operator improves latency by1.6775%;51host/sanitizer checks and
exact qualified machine-body/other-image checks pass. R569also qualifies actual
2K..8Kmodel calls,complete outputs/loaded images and canonical PP2048/TG128.
Short PP timing is inconclusive(-0.0156%aggregate,opposing pairs);full-context
and normal admission remain open. Normal R509/R520 and MTPpause stay.

The [R558 private short-prefill candidate](docs/development/validation/qwen-q2-panel-short-policy-2026-10-29.json)
uses shared C17 actual-context admission and the same qualified numerical images.
Source/host/sanitizer and three-client checks pass;full-context GPU/AR guards
and normal product admission remain pending. The normal build is unchanged.

R555 qualifies the private Q2 panel model lifecycle and full256K comparison.
The observed aggregate prefill change is-1.669%,so the normal build stays
unchanged;the component benefit is retained for matched-memory investigation.
[Complete measured curve](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-WEIGHT-PANEL-MODEL256K-R555.md).
The matched-residency diagnostic now passes24original-model cases and exact
CPUreplay:net2K..8Kprefill+0.886%,all six paired samples favorable. Additional
residency/preparation is charged;normal policy and long-context cause remain
open. [Complete three-state comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PANEL-RESIDENCY8K-R557.md).

The [R553 private model binding](docs/development/validation/qwen-q2-panel-model-preparation-2026-10-29.json)
connects the bounded C17 Q2 panel owner to shared load/forward/retirement.
Host/sanitizer and three-client link/source checks pass;all36old GPU images and
the additional R551 image stay exact without shader recompilation. Stored K768
and logical FF640 are validated separately. R555/R557 subsequently verify actual model launch/fit/successful retirement
and the reported model comparisons;normal performance admission and real-device
fault/highwater gates remain open. R509/R520 and MTPpause stay selected.

The [R552 shared C17 Q2 panel owner](docs/development/validation/qwen-q2-panel-owner-2026-10-29.json)
adds bounded mirror storage,completion-before-publication and executor/graph
lifetime tickets. Seven focused host/build-contract tests pass,including
ASan/UBSan/LSan and existing resource-owner regressions. R553/R555 subsequently qualify actual model binding,fit and the full256K
comparison;normal performance admission stays open. R509/R520 and MTPpause stay.

The [R551 complete Q2 panel comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-WEIGHT-PANEL-R551.md)
passes49full output pairs/1568FP64,three whole pack pairs,actual graphs/images,
32hashes and independent replay/closure. Resident consumer improves10.19–11.36%
in all12pairs;full cold preparation+consumer regresses122–126%. Retain the
resident benefit;later R552–R557qualify bounded ownership/model comparisons.
Normal performance admission remains open. R509/R520 and MTPpause stay,no normal
default change.

The [R550 full Q2 panel qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-WEIGHT-PANEL-QUALIFIER-R550.md)
reuses both numerical objects and the original complete array/FP64 proof.
Additional raw-pack and cold-path checks charge preparation explicitly. Five
local reader groups/build-refusal gates pass;actual GPU correctness and timing
remain unverified. R509/R520/MTPpause stay,no new speed/default claim.

The [R549 original-code Q2 panel preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-WEIGHT-PANEL-R549.md)
changes global byte layout without requantization. Four CPU/sanitizer tests
and all42native function/metadata identities pass;GPU numerics and performance
remain unverified. Charge the315MiB/layer mirror and cold preparation;R509/R520
and MTPpause stay. No new speed/default claim.

The [R548 complete native-footprint HC comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NATIVE-CHAIN-R548.md)
passes272full pairs/3128FP64,actual graphs/images,29hashes,identical independent
CPU replay and external retirement. Complete latency3.369332to3.392798ms
regresses0.696445%,0/6faster. Row16 stays private OFF;R509/R520 and MTPpause
remain. This closes the GPU gates of R546/R547 below,no new model PP/TG claim.

The [R546/R547 native-footprint HC preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-NATIVE-CHAINS-R546-R547.md)
retains the original tile/traffic and separate ordered K16 sums. One private
layout is spill-free;six complete-chain CPU/reader/sanitizer tests and exact
four-image/42function linking pass. GPU numerics and timing are still open;
R509/R520 and MTPpause stay,no new throughput/default claim.

The [R545 complete HC comparisons](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAIN-R545.md)
pass544full GPU pairs/6256FP64,actual graphs/images,50hashes,identical CPU replay
and external retirement. At equal geometry,local chains save1.169%(6/6pairs);
the complete retiled candidate loses10.050%against selected native(0/6faster).
Retain the positive mechanism;this configuration stays private OFF. R509/R520
and MTPpause remain,no new model PP/TG or quality claim. This closes the actual
GPU gates of the R543/R544 preparation notes below.

The [R544 complete HC clients](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAIN-QUALIFIER-R544.md)
reuse the numerical objects and complete array/FP64/timing protocol for native/
local and matched/local comparisons. Both link the exact four images/39functions;
ten CPU/sanitizer/reader tests and six wrong-build refusals pass. Actual GPU
numerics and timing remain unverified;R509/R520/MTPpause stay unchanged.

The [R543 local HC-chain preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LOCAL-CHAINS-PREPARATION-R543.md)
keeps the two original K16 sums within one wave on a private BM128/BN64 tile.
Final181VGPR/18KiBLDS/zero spills,full11ABI and four CPU/sanitizer tests pass;
all24native bodies/metadata,20host entries and the old tile function stay exact.
Initial spilling designs are retained. More operand requests versus native are
charged;GPU numerics and complete three-arm timing remain unverified. R509/R520
and MTP pause stay unchanged;there is no new speed/default claim.

The [R542 complete HC-chain comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-CHAIN-R542.md)
closes the R540/R541 GPU gates below:272 full array pairs,3128 FP64 summaries,
actual graphs/images,28 hashes,identical CPU replay and external retirement
pass. Complete latency3.384701 to4.146767ms regresses22.515%,0/6 measured pairs
favorable. This private variant stays OFF;R509/R520 and MTP pause remain.
No new model PP/TG or quality claim. The preparation notes below are historical.

The [R541 complete selected HC-chain qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-CHAIN-QUALIFIER-R541.md)
links the exact R540 numerical object and selected producer/down:all four images/
37functions stay exact. Five CPU/sanitizer/reader tests and five wrong-build
refusals pass. It preserves in-place injection,the shared half arena and the
HC-gate low/scales backing. Planned272full GPU pairs/3128FP64/296actual arguments
are not yet executed. Next is the bounded complete-chain GPU qualification;
R509/MTPpause remain,no new PP/TG or default claim.

The [R540 private HC register-epilogue preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EPILOGUE-PREPARATION-R540.md)
retains the low K16 chain in registers and publishes only the high chain to
existing LDS. Four C17/sanitizer checks and the exact24native function/metadata
and20host-entry audit pass. Static barriers26to18,VGPR242to250,packets3817to6883:
extra writer work/shuffles are charged. GPU parity and complete-chain timing
are pending;no default,PP/TG,precision or MTP change is claimed. R509 remains.

The [R539 complete SSM alternate-B-panel comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-B-PINGPONG-R539.md)
passes full GPU arrays/FP64/actual graphs/images,exact saved-array CPU replay and
external retirement. Complete latency5.161032to7.476183ms regresses44.8583%,
0/6measured pairs favorable,both AB/BA slower. All29hashes verify; this private
variant stays OFF. R509 and MTP pause remain,no new model PP/TG or quality claim.

The [R537 private SSM B-panel lifetime candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-B-PINGPONG-PREPARATION-R537.md)
builds with exact24native GPU bodies/full metadata and12host entries. It moves
original F16 input lookahead into alternate LDS panels:VGPR220to211, LDS48to64KiB,
no spills, unchanged WMMA/barriers. CPU lifetime/ASan/UBSan/LSan checks pass;
extra waits and storage are charged. At preparation,GPU numerics/timing were pending;R539 now closes this instance
with a regression. R509 and MTP pause stay unchanged. Static resources alone
establish no speed gain.
The [R538 complete exact-object qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-B-PINGPONG-QUALIFIER-R538.md)
now links the existing numerical object, all25function/metadata records and the
whole1953304-byte image exactly. Eight CPU/sanitizer/reader tests and five
invalid-build refusals pass; original array/FP64/timing helpers stay unchanged.
Actual GPU arrays, graphs, loaded modules and timing now close in R539 above.

The [R536 complete IQ2 producer-stage comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-HALF-STAGE-R536.md)
passes frozen GPU numerics/graphs/images, identical saved-array CPU replay and
external retirement. Complete mixed48 latency regresses +8.099/+8.092% in both
gathers, 0/12 measured pairs favorable; this private variant stays OFF. All150
hashes verify. No new model PP/TG, default change, precision reduction or MTP
resumption. R509 remains selected; broader performance targets stay open.

The [R534 private IQ2 operand-stage candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-HALF-STAGE-PREPARATION-R534.md)
reproduces the selected control's complete function/metadata and halves static
permutation/packed-half reconstruction instructions. CPU/sanitizer and refusal
checks pass. LDS rises from 34944 to 49280 bytes; VGPR, WMMA and barriers stay
unchanged. GPU numerics and complete mixed-operator timing remain pending;
there is no new speed result or default change. R509 and MTP pause remain.
The [R535 complete qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-HALF-STAGE-QUALIFIER-R535.md)
now reuses the exact numerical objects, full array/FP64/timing oracles and
captured mixed48 route. Eight CPU/sanitizer/reader tests, five build refusals,
legacy protocol checks and three complete embedded image bindings pass.
Actual GPU execution, runtime image capture and timing are still unverified.

Current Qwen Halo qualification selects the shared normal build
`build/q2-hc-moe-normal-candidate-r509`, retaining R482 and earlier controls.
The [R513 normal HC comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-NORMAL8K-R513.md)
measures C1 AR/noMTP, PP2048/chunk2048/TG128 through8K:1695.372PP/27.730AR
at2K,1564.208/27.760at8K. Equal-token PP+0.209709%,paired+0.160469/+0.258931%;
all four cell means improve. AR guard-0.052934%has unchanged dispatch and
opposing pairs;strict all-cell noninferiority is not proven.148hashes,exact
saved-review replay and two actual-run external scans pass. The first collector
used a historical checker root;its failure is retained and a separately bound
read-only verifier passes,without rerunning inference. Shared build policy now
selects the same qualified body only for optimized gfx1151 ordinary prefill;
the C17 phase/context/span gates remain unchanged.40distinct CPU checks,
including ASan/UBSan/LSan,32policy cases and7actual CMake configurations pass.
R508 remains the separate full256K same-binary envelope,not a new normal256Krun.
No new precision reduction,HTTP qualification or MTP resumption.2300PP/37AR
remain open. The [R516 eight-query indexer result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE8-R516.md)
qualifies complete score+mark with original F32 queries/stable ranking:latency
-22.306/-8.767/-3.150/-1.905%at8K/32K/128K/256K,all48measured rounds improve.
28cases/43complete operands/1008timed-array checks,three complete loaded images,
29hashes and exact saved-array CPU replay/external retirement pass. Actual
shared model launch and PP2048/TG128 were not measured by R516; normal indexer
is still four-query. [R517 private model preparation](docs/development/validation/qwen-indexer-query-reuse8-model-preparation-2026-10-28.json)
now links both exact scorers in one module through the shared C17 owner for
bench, server and captured bench. Fourteen distinct CPU checks, including
ASan/UBSan/LSan, and 32 actual CMake configurations pass. All other 35 GPU
images remain byte-identical. This is a built comparison, not a new model
throughput result or default. The [R518 complete model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-REUSE8-MODEL256K-R518.md)
now passes all128frontiers through256K,768full output vectors,148hashes,exact
saved-review replay and16whole loaded indexer images. Full-curve PP is
1383.522 to1388.417tok/s (+0.353778%); all128cell means improve,with opposing
pairs -0.134173/+0.843583%. AR guard+0.038838%has unchanged dispatch. Negative
pairs remain and strict all-cell noninferiority is unproven. The [delivery
decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-REUSE8-MODEL256K-R518-DECISION.md)
proceeds to automatic shared-client preparation and qualification; selected
normal R509/four stays unchanged until that gate closes. CPU/GPU95.625/85C,
two external retirement scans and release pass. No new precision narrowing,
task-quality claim or MTP resumption. Earlier records retain their decisions.
The [R519 normal-client preparation](docs/development/validation/qwen-indexer-reuse8-normal-preparation-2026-10-28.json)
builds the automatic shared bench/server/captured module without the private
runtime override. Both full instruction bodies/metadata match R516;other35
GPU images and existing core/matrix archives remain byte-exact.24CPU checks,
including sanitizers,and32actual CMake configurations pass. Original C17
phase/context/span gates and native/four fallbacks remain. This is preparation;
the normal-delivery comparison now closes below and R509stays selected.
The [R520 full256K method](docs/development/validation/qwen-indexer-reuse8-normal256k-method-2026-10-28.json)
passes173CPU refusal checks and19fresh-state refusals,with24owner helpers
unchanged. The [completed R520 normal comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-REUSE8-NORMAL256K-R520.md)
retains all128cells/768full vectors,148hashes,exact replay and16loaded indexer
images. PP1386.167to1386.154tok/s(-0.000988%),opposing pairs-0.295161/+0.294837%;
60means improve,68regress. ARguard-0.038690%has unchanged dispatch. At256K,
PP1276.868to1280.382(+0.275218%,both pairs positive)remains in the record.
The [decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-REUSE8-NORMAL256K-R520-DECISION.md)
keeps selected R509/four;the automatic source preparation remains prospective.
The original report step exited1 because its formatter required one binary;
an explicit normal mode passes39CPU refusal checks and resumes publication0
without changing statistics or rerunning GPU work. Two external scans pass;
CPU/GPU93.875/85C. No precision/default/MTP change or future grant.

The [R521 private IQ2 output prototype](docs/development/validation/qwen-iq2-feature-wave-output-preparation-2026-10-28.json)
reuses the shared arithmetic and replaces only epilogue output ownership.
Native tokens/control ISA/metadata/tables remain exact;two CPU/sanitizer tests
and four source checks pass. It is locally built,not GPU-qualified,selected
or measured. Explicit mixed-graph/numerical/image and timing gates remain.
The [R522 mixed qualifier](docs/development/validation/qwen-iq2-feature-wave-output-qualifier-2026-10-28.json)
now builds with exact linked control/candidate images and explicit five-block
wide arms/ten-block native tails. Nine CPU/reader/sanitizer tests and seven
source controls pass;actual saved legacy metadata reproduces its old contract.
This closes local preparation,not GPU numerics or timing. The initial wrong
container reference failure is preserved and corrected without weaker gates.
The [R523 bounded method](docs/development/validation/qwen-iq2-feature-wave-output-method-2026-10-28.json)
passes85CPU negative controls with four exact commands and unchanged owner
helpers. The [completed component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WAVE-OUTPUT-R523.md)
has four GPU process exits0,but its frozen reviewer/runner/collector exit1
remains preserved. Corrected CPU readers forward gather1and locate the unique
nested trace;two exact full-array reviews pass with145unchanged hashes.
870array/reference pairs,3264FP64 witnesses,graphs/refusals and12loaded role
images pass. Complete-operator duration+1.113/+1.118%,all12pairs slower;
private option stays OFF,R509 selected and MTP paused. Nine focused CTests
including three sanitizer executions and final external retirement pass.
The [R524 private Q2 raw-code transport](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-COMPACT-CODE-STAGE-PREPARATION-R524.md)
keeps original two-bit bytes in LDS until consumption,without new quantization.
All42native functions/metadata stay exact. Candidate96to88VGPR,18560to14464LDS,
zero scratch,unchanged WMMA/barriers;2641to2648static packets. Eight CPU/reader
CTests including two sanitized executables pass;20,971,520integer comparisons
and40,960changed-bit refusals per mode. That preparation did not include GPU
execution;the resource reduction alone is not a speed or occupancy claim.
The [R525 complete operator qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-COMPACT-CODE-STAGE-R525.md)
now passes33full bit-identical pairs/1056FP64/three changed graphs/112refusals,
actual arguments/edge/full images,28hashes and exact saved-array CPU replay.
Uniform duration+3.2964%(0/6faster),skew-1.8001%(6/6faster);both order strata
agree. Retain the skew benefit and native uniform path. Actual-model route
qualification and shared admission remain;no threshold fitted from two synthetic
patterns,no normal/model PP/TG claim. R509 stays selected,MTP paused.
The [R526 retained-count qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-COMPACT-REAL-COUNTS-PREPARATION-R526.md)
now builds over all48historical count sets and exact original C17 down-map
prefixes:28956descriptors/983040live slots,503..705tiles per bank. Weights,
activations and row permutations remain synthetic;this is not a current R509
route observation. Exact R525 numerical objects/images are reused without
recompilation. Four CTests,one sanitizer executable and seven new reader tests
pass. The [completed R527 cohort](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-COMPACT-REAL-COUNTS-R527.md)
now passes435full-array/exact-reference pairs(51unique),1632FP64,96nodes/
95edges/1152args,both complete loaded images,29hashes and exact CPU replay.
Full48operator duration143.416410to143.442429ms(+0.018143%),1/6faster with
opposing order means;all slow/warm samples stay. No coherent gain or normal
admission;R525's scoped skew benefit remains. R509 stays selected,MTP paused.
Return to the larger retained first2K HC chain before a distinct source/ISA axis.

The [R528 deferred-HC preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-SURFACE-PREPARATION-R528.md)
binds the actual selected deferred mixer, rather than the absent old parallel
instance. One private fixed2048-row caller shares its exact original numerical
body. All24 native GPU functions/full metadata and20 public host entries remain
exact. Two C17/sanitizer tests pass with8245 refusals per mode. Static packets
3817 to2890 and arguments11 to7 accompany higher VGPR242 to254; these are not
GPU speed or occupancy measurements. Those were preparation-only results;
R530below supplies the actual component result. R509 stays selected,MTP paused.
The [R529 complete HC verifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-SURFACE-QUALIFIER-R529.md)
now reuses those exact numerical objects,shared original archive/FP64 helpers
and one combined loaded-image contract. Four CPU/sanitizer/reader CTests pass.
Its planned34records/102full pairs/544FP64,actual8node/72argument graphs,
changed inputs/distinct poisons and balanced timings are exercised in
[R530](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-SURFACE-R530.md).
All numerical/graph/loaded-image checks pass,but native0.939137versus private
0.959562ms/operator is+2.174943%latency,0/6faster;both order strata regress.
The variant stays unselected.26hashes,exact saved-array CPU replay and two
external scans before replay pass. An additional post-replay SSH scan is
unverified after two automatic-review rejections;no successful extra check
is claimed. No model/default change or unchanged model rerun follows.
The [R531 private feature tile](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-TILE128-PREPARATION-R531.md)
instead keeps the original full11argument HC ABI and shared arithmetic while
changing only BM256to128. Local source/CPU/ISA checks preserve all24native and
25legacy fixed-surface functions;VGPR242to162,LDS24576to18432,no spills.
Two normal/sanitizer tests verify all output indices and reject bad chain/ABI
labels. Twice as many CTAs and repeated activation loads are explicit costs.
These are preparation-only results; R533 below supplies the actual GPU result.
The [R532 shared verifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-TILE128-QUALIFIER-R532.md)
now links the exact R531 object without numerical recompilation. Five local
CTest/sanitizer checks and whole linked-image/default-path audits pass. The
tile contract requires eleven arguments in both arms; R533 below exercises the
actual GPU numerical, loaded-module and balanced timing checks.
The [R533 actual component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DEFERRED-TILE128-R533.md)
completes under the owner's reaffirmed standing test consent. All 102 full pairs,
544 FP64 witnesses, 88 actual graph arguments, loaded image, 27 hashes and exact
CPU replay pass. Native 0.945534 versus BM128 1.239176 ms/operator means
31.055730% higher latency, with 0/6 faster pairs; native/R509 is retained.
Two frozen external release scans pass before replay. An optional later
duplicate scan is rejected and unverified; all required original-plan checks pass.

Previous Qwen Halo qualification selected the shared normal build
`build/attention-fixed-surface-normal-r482`, retaining R467/R420/R406 unchanged.
The [R483 actual normal-delivery comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-NORMAL8K-R483.md)
qualifies automatic exact2048-row ordinary-prefill attention with native other
rows/phases/targets and no diagnostic switch. Canonical C1 AR/noMTP through8K,
PP2048/chunk2048/TG128:1691.384PP/27.768AR at2K,1560.429/27.781at8K.
Equal-token PP+0.010259%has opposing pairs;2K/6Kmeans are-0.066606/-0.029149%.
Those losses stay explicit;all-cell non-inferiority is unproven. AR guard
+0.073790%with unchanged dispatch is not an attributed decode optimization.
[The delivery decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-NORMAL8K-R483-DECISION.md)
retains the earlier R481same-binary PP+0.135917%and repeated operator benefit,
with every contrary normal sample.148hashes,26frontiers/24full128-ID vectors,
exact saved-review replay and external retirement pass. No new normal256Kcurve,
additional precision reduction,HTTP/concurrency claim or MTP resumption.
2300PP/37AR remain open;next priority is the larger measured Q8/HC work.
The [R485 complete Q8 transport test](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-LOCAL-OWNER-R485.md)
passes GPU numerics/graphs/images but regresses latency1.133%/1.058%on both
reached shapes,all12pairs each. It remains private; normal R482 is unchanged.
The [current prefill attribution](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PREFILL-R486.md)
now prices the selected R482 trace. The [SSM tile/K-stage preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SMALL-TILE-PREPARATION-R487.md)
now has complete [R489 GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SMALL-TILE-R489.md).
Both smaller tiles preserve numerical outputs but lose to native by99.737%
and55.952%latency. The matched BK4versusBK2stage ablation saves19.879%;
this is not a native/model gain. Keep native SSM and selected normal R482.
The [native-output SSM preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SCALE-REGISTER-PREPARATION-R490.md)
now fits a private larger K stage in64KiB using original Q8 codes and losslessly
packed original scale bits. CPU/sanitizer and native-identity/ISA checks pass;
[R492complete GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-SCALE-REGISTER-R492.md)
now passes all four complete-array/graph/image comparisons and exact saved-array
CPU replay. Register-scale BK2/BK4regress10.093%/15.542%versus native;matched
K depth+8.001%and scale residency+4.876%also regress,all6pairs each. Keep native;
normal R482unchanged.102hashes/external retirement pass,no owned GPU work remains.

The [current HCintake](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-HC-R493.md)
identifies a final-normalization ownership difference between the selected Q8
and MoEproducers. A [private shared-fold candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-WAVE-SCALE-PREPARATION-R494.md)
reuses the accepted Q8fold,retaining runtime width,rounding and4barriers. Six
CPU/sanitizer tests and exact23native-function/metadata checks pass. Candidate
VGPR91to77/no spills did not produce a measured speed gain in the
[complete R495 GPU comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-WAVE-SCALE-R495.md):
1.815407to1.815697ms(+0.015974%),only2/6pairs improve. All96full output pairs,
FP64 witnesses,actual16argument graphs,loaded images and independent saved-array
CPU replay pass.29hashes/two external retirement scans pass. Keep the selected
kernel and R482;no model run or unchanged retry. Remaining HCprojection/
writeback boundaries are next;2300PP/37AR remain open.
The [R496 HC-down reuse preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-REUSE-PREPARATION-R496.md)
adds a private 160-feature/64-token tile and a stage-matched control. The
selected kernel remains byte-identical. Five CPU/sanitizer tests pass; the
candidate uses 201 VGPR, 60,928 bytes LDS and no scratch or spills. Source
address counts predict fewer repeated operand loads, not a measured speedup.
The [R497 complete GPU comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-REUSE-R497.md)
now passes all arrays, graphs, loaded images and independent saved-array replay.
The tile loses 27.227% versus selected and 0.934% versus matched BK128; BK128
itself loses 27.079% versus selected. Both private variants remain unselected.
All 73 hashes and external retirement checks pass. R482 remains unchanged;
separate selected HC substages before another geometry trial.

The [R498 HC phase diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-STAGES-PREPARATION-R498.md)
now builds over the complete selected-parent fixture. All 23 normal HC
functions and metadata stay exact; 13 CPU/sanitizer checks pass. Five wave
intervals retain the existing arithmetic and barriers. The
[R499 complete GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-STAGES-R499.md)
now passes all96full array pairs, actual33graph arguments, clock calibration,
instrument bounds and exact saved-array replay. Expert preparation is the
largest wave interval,47.931us median; intervals overlap and are not additive
model costs. Marked operator1.794242to1.717646ms(-4.269%)is an instrument
observation. Test a clock-free compiler-boundary control before attributing
that difference or promoting any path.34hashes/external retirement pass;
normal R482 and selected model PP/TG remain unchanged.
The [R500 clock-free control](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ISSUE-FENCE-PREPARATION-R500.md)
now builds with distinct ISA, original16argument ABI, no timer/stamp work and
all11parent functions exact.12CPU/sanitizer tests pass; actual GPU numerical
and operator timing qualification now pass in the
[R501 complete comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ISSUE-FENCE-R501.md):
1.812073to1.704926ms/call(-5.913%),all6pairs favorable.96full arrays,
737856FP64values,actual32argument graphs,loaded image,30hashes and exact
saved-array CPUreplay/external retirement pass. Next shared C17 model
integration and canonical model comparison; normalR482 remains selected.
No new PP/TG gain is inferred from the component result.
The [R502 shared model integration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ISSUE-FENCE-MODEL-R502.md)
now links the qualified body through the actual C17 selector and HIP entry in
bench/server/captured builds. Twelve normal/sanitizer/entry/build-contract tests
pass. All23existing HC functions/full metadata, the qualified candidate body,
other35GPU images and original C17 bodies stay exact. The historical duplicate
archive-owner link failure is preserved and corrected in the actual core member.
The [R503 model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ISSUE-FENCE-MODEL8K-R503.md)
now verifies actual184HC replacements,all26frontiers/24full128-ID vectors,
148hashes,exact saved-review replay and external release. Observed unprofiled
PP-2.870%/ARguard-1.163%does not admit the private build. Separate traced target
306.322to291.122ms(-4.962%)does not override that loss or identify its cause.
Keep normalR482;isolate module/host routing with a same-binary control before
another performance decision. No samples are filtered or quality narrowed.
The [R504 matched-binary preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-MATCHED-PREPARATION-R504.md)
now retains all24HC functions/full metadata and existing C17 archives exactly.
Both private arms use one process-static C17 policy and the same numerical
module;normal builds have no override. All28normal/sanitizer/entry/CMake tests
pass. Next qualify the same executable/path, profiling actual corpus-walk
suffixes/TG128 separately from throughput. No new GPU/model/default result.
The [R505 matched actual-walk comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-MATCHED-MODEL8K-R505.md)
now passes32frontiers/full128-ID vectors,148hashes,exact replay and16loaded
HCimage checks. PP1600.294to1603.914tok/s(+0.226226%),4/4cell means positive,
6/8cell pairs positive,but aggregate pair signs oppose. ARguard+0.086293%
with unchanged dispatch is not a decode optimization. Retain the small benefit
for full-context qualification;R482remains selected and R503negatives remain.
Actual-walk traces localize long waits at PLEreadiness/upload before input
narrowing;correlate reader/HIP/memcpy timing before claiming their cause.

The following earlier delivery records keep their original measured scope.
The [R468 normal-delivery comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-NORMAL8K-R468.md)
completes canonical C1 AR/noMTP PP2048/chunk2048/TG128 through8K:
1690.954 PP/27.740 AR at2K and1560.796/27.754 at8K. Equal-token PP improves
0.082802%; all four cell means are positive, with opposing aggregate pair
signs. The unchanged-decode guard moves-0.043061%, also with opposing pairs;
it is retained rather than claimed as zero regression or proven non-inferiority.
All26frontiers/24full128-ID vectors,148hashes, exact saved-review replay and
two external scans pass. Actual automatic fixed-HC calls, complete selected
images and unchanged other dispatch geometry pass. No new precision reduction.

The [R467 shared build](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-NORMAL-R467.md)
reuses all36qualified numerical images and the C17 core, changing only the
existing ordinary2048-row HC enqueue.5CTest/sanitizers,60compiled selector
cases and actual CMake target/format fallbacks pass; no new user switch.
The [delivery decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-NORMAL8K-R468-DECISION.md)
retains the R463 same-binary full256K PP benefit and R466 sustained-AR evidence.
The normal R467 build is freshly measured through8K only. Long-context rates
remain historical [R420/R421 measurements](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4-MODEL256K.md):
1374.380 PP/26.625 AR at128K and1276.943/25.433 at256K. They are not relabelled
as a new R467 full curve. Four-query indexer/native mark and accepted early
IQ2/native-late policies remain unchanged. Original precision/task quality,
serving/concurrency and2300PP/37AR remain open; MTP remains paused.
The shared bench/server composition is qualified; no deployment is implied.
The following attention paragraphs record the preparation/diagnosis sequence;
R481 below is the latest completed model measurement.
The [attention epilogue qualification oracle](docs/development/validation/qwen-attention-fixed-shape-epilogue-oracle-2026-10-27.json)
now covers all52synthetic Q/gate/K/V heads, normalization, long/mRoPE positions
and full-head F32/F16 error checks, with2048wrong-array rejections in each
C17/C++20 normal/sanitizer test. Actual GPU arrays/native error calibration,
graph/module/replay and operator timing remain pending; no new speed claim.
Its [complete GPU fixture and bounded method](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-FULL-R470-PLAN.md)
are now host-built with the exact existing numerical object,359424literal
references and rejecting full-array readers. Actual GPU qualification remains
pending; selected R467 and paused MTP are unchanged.
The [first actual attention attempt](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-FULL-R471-FAILURE.md)
fails its literal gate before timing. The failure is externally retired and
preserved; the next host diagnostic saves all arrays and actual discordant bits
without relaxing the gate. No acceleration or normal-default change follows.
The [R473 saved-pair diagnosis](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-GATE-DIAGNOSTIC-R473.md)
now verifies complete native/private bit parity and loaded images for the first
case, with the literal assertion still failed. Small raw-gate differences and
F16 midpoint differences also occur in the native arm. Their arithmetic cause
remains open; an isolated decoding/WMMA/scalar-GPU probe is locally prepared.
This is numerical diagnosis, with no new model rate or accepted quality bound.
The [R475 isolated GPU probe](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-WMMA-ARITHMETIC-R475.md)
now reproduces the native discrepancy in WMMA,while every reconstructed Q8
operand and scalar GPU control is exact. All256final isolated values match
the saved native full operator. Full seven-case specialization qualification
and operator timing remain open; no product numerical change follows.
The [R476 full exact-to-parent method](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-NATIVE-CONTRACT-R476-PLAN.md)
keeps every native/private bit comparison and all seven cases,while reporting
independent mathematical errors honestly. Its unchanged numerical image and
rejecting readers are prepared;actual full GPU timing is pending.
The [R477 incomplete run and R478 fixture correction](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-NATIVE-FULL-R477-FAILURE.md)
retain twelve exact saved pairs from six cases. The last host binding counted
canary rows as logical capacity;its correction preserves every guard and is
checked in four normal/sanitizer CPU modes. A fresh full retry remains required.
That [full R479 retry](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-R479.md)
now passes all seven cases,112arrays/14graphs,27hashes,exact reader replay and
external retirement. At2048rows,the complete operator improves3.999534to
3.907162ms(-2.309584%,all4pairs favorable). Larger shapes include regressions;
the [decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-R479-DECISION.md)
retains favorable shapes for shared-core model qualification with native
fallbacks. No new model PP/TG or normal-default change is claimed.
The [R480 shared attention model preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SURFACE-MODEL-R480.md)
now connects that exact2048-row choice to the real shared C17/executor path.
Five focused CTests/sanitizers,240compiled enqueue cases and the actual CMake
scope pass. The masked bench/server/captured family preserves all24qualified
device functions/full metadata and35other images;the real linked host calls
are verified. Private defaultOFF;actual model dispatch/PP/TG remains pending,
normal R467 unchanged. No additional precision narrowing.
The [R481 actual attention model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SURFACE-MODEL8K-R481.md)
now measures the same R480 binary OFF/ON at canonical PP2048/chunk2048/TG128
C1 AR through8K. PP improves0.135917%overall,both pairs positive;1694.570PP
at2K and1560.810at8K. AR guard-0.024029%has opposing pairs and stays explicit.
All148hashes,26frontiers/24full128-ID vectors,exact CPU replay and external
retirement pass. The target trace saves5.866396ms but its total span rises
2.322886ms due to other-kernel/gap changes;the complete signed ledger is kept.
[Advance to normal automatic delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SURFACE-MODEL8K-R481-DECISION.md)
with native fallbacks;selected normal R467 is still unchanged until qualification.
The [R482 normal attention build preparation](docs/development/validation/qwen-attention-normal-delivery-preparation-2026-10-27.json)
now enables that exact C17 caller automatically on gfx1151,with native other
rows/phases/targets and no compiled diagnostic override.360enqueue cases,
sanitizers and the corrected real CMake mode checks pass. All24device bodies/
metadata,12host bodies and the C17 archive stay exact to the qualified family.
Actual normal model delivery is next;R467 stays selected pending that check.
Earlier checkpoint paragraphs below retain their original historical scope.

The [R447 fixed Q2 caller-surface comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-R447.md)
passes33full output pairs/1056FP64, actual12versus7arguments, graph dependency,
complete loaded modules,28hashes/exact CPU replay/external retirement. Complete
operator latency improves0.3846%uniform/0.6050%sparse in aggregate; order signs
oppose. Preserve the small benefit for common-model qualification; no normal
model/default or PP/TG claim. Native transport/precision and paused MTP stay.

The [R448 shared-source preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-SHARED-R448.md)
uses one numerical entry and existing immutable phase scope without new session
parameters.10normal/sanitizer tests,two current-composition contracts and exact
R447 function/resources pass. Actual model relink/dispatch/throughput remain
unqualified; normal R420 and paused MTP stay unchanged.

The [R449 shared model build](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-MODEL-R449.md)
retains all35original GPU images and adds one R447-exact private numerical
module. Bench/server/captured are linked to the same model archive. Model
runtime/performance qualification is pending; no normal default changes.

The [R450 full model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-MODEL256K-R450.md)
passes all774frontiers,768full unprofiled output vectors,216hashes and exact CPU
replay. Whole-curve PP improves0.488861% with both pairs positive; the AR guard
decreases0.141690% and total core-job elapsed is nearly unchanged. The benefit
is retained for [same-binary diagnosis before delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-MODEL256K-R450-DECISION.md).
Normal R420 and paused MTP remain; the contrary long profile stays visible.

The [R455 frozen guard-isolation scope](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-SAME-BINARY256K-R455-PLAN.md)
uses the same retained R449 executable OFF/ON, keeping the full original256K
corpus protocol.175method/19fresh-state refusals pass; no new kernel, precision
or normal-default change. The frozen plan is not admission or a speed result.

The [completed R455 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-SAME-BINARY256K-R455.md)
passes all 12 cases, 216 hashes, exact CPU review replay and external retirement.
PP changes +0.047544% with opposing pair signs; AR changes +0.031105% with
both pairs positive. The earlier consistent AR decrease does not reproduce;
its cause is not identified. R420 stays selected pending a coherent matched
model gain, with no minimum-gain veto. [Decision and next HC gate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-FIXED-SURFACE-SAME-BINARY256K-R455-DECISION.md).

The [R458 ordinary-AR weight ledger](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-AR-FIXED-BYTE-LEDGER-R458.md)
prices seven reached Q8/F16 groups against retained selected-build traces and
original tensor descriptors. They account for 67.218% of 8K diagnostic kernel
time; the remaining kernels/gaps stay visible. Logical read-cost proxies are
not physical DRAM measurements or a throughput ceiling. No new GPU work,
precision/default/MTP change or speed claim.

The [R457 same-module preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-SAME-MODULE-PREPARATION-R457.md)
co-locates the existing native/private Q2 functions in a separate shared model
build. All43device functions/metadata are exact, other34GPU images and R449
executor/core remain unchanged, and masked preflights pass. No GPU qualification,
speed, AR-cause or normal-default claim. R455 is closed; no R457 GPU scope is
admitted, and further packaging comparison is deferred.

The [R452/R453 HC caller-surface preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-R453.md)
reuses the original numerical body with four pointers and fixed caller scalars.
CPU/sanitizer and exact parent-context ISA checks pass. The [R454 complete
qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-QUALIFIER-R454.md)
is built and CPU-checked; GPU numerics, operator benefit and model integration
remain unqualified. Normal R420 stays selected.

The [R461 shared HC model caller](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-MODEL-R461.md)
is now built into bench/server/captured qualification binaries. Existing C17
eligibility and native fallbacks remain; all35native GPU images are exact.
Actual host links, focused tests and original8K private launch witnesses pass.
Full256K throughput and ordinary-AR guards remain unqualified: R462 stopped
at an unused-image capture requirement; R463 corrects only that scope.
Normal R420 is unchanged.

The [completed R463 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-MODEL256K-R463-DECISION.md)
now passes all12cases,216hashes, exact CPU replay and external retirement.
Whole-curve PP improves0.071110%, with both paired gains positive; preserve it
without a minimum-gain veto. AR changes-0.036627% with opposing pair signs;
the complete signed timing ledger retains its254Koutlier and all other cells.
The AR guard remains the normal-delivery condition; R420 stays selected,
MTP paused. These are measured small changes, not the2300PP/37AR target.

The [R465 sustained-AR diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SUSTAINED-AR-PROFILE-R465-PLAN.md)
stopped before GPU admission at a14/15-file transport mismatch. Its failure
and two clean external scans are retained. [R466](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SUSTAINED-AR-PROFILE-R466-PLAN.md)
restores14files and passes a complete real-binary archive roundtrip,143CPU
refusals/19fresh-state checks. Its [actual completed result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SUSTAINED-AR-PROFILE-R466.md)
now passes all512steps/four128-ID vectors/92hashes, exact CPU replay and
external retirement. Q8dense/completeHC take41.447/20.525% of8Kkernel time;
token-to-token gaps peak3.4us.20phase/364family/3412kernel rows close with
zero unknown time/count. No AR speedup or historical-stall cause is inferred.
Prefill-only HC normal delivery is recommended; R420 remains selected until
that delivery is built/qualified. No new throughput or model quality claim.

The [R460 HC calibration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-ORDER-CALIBRATION-R460.md)
now passes GPU execution, 31 hashes, exact CPU replay and external retirement.
Warmed complete-operator latency decreases 1.809437%, 12/12 pairs favorable
and both first-order means lower. Identical-kernel controls expose an idle/
first-arm interaction; no hardware cause or model PP/TG gain is inferred.
Retain for shared caller integration; normal R420 and paused MTP are unchanged.

The [R459 attention shape preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-R459.md)
propagates existing caller M/K constants through the unchanged numerical body.
All 23 native device functions/metadata and 11 public host bodies remain exact;
the private function removes 83 static packets and its shape argument loads.
No GPU numerical/speed qualification or normal model selection is claimed.

Its [R464 qualifier binding](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-FIXED-SHAPE-BINDING-R464.md)
now passes four C17/C++20 normal/sanitizer CPU tests of borrowed spans and
the exact160-byte graph-argument contract. Complete numerical GPU arrays,
actual graph/module observation and operator timing remain pending; normal
R420 is unchanged; R463 is closed and its remaining AR guard is open.
Its synthetic Q8/F16 data and exact raw-dot reference also pass four additional
C17/C++20 normal/sanitizer CPU tests against independently decoded literal arrays;
complete GPU outputs, normalization/RoPE/KV and graph/timing gates remain open.

The [R456 HC execution method](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-WINDOW-METHOD-R456.md)
now has a [frozen single-fixture scope](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-R456-PLAN.md)
after complete R455 retirement. This is not model inference, GPU admission or
a speed result; normal R420 and paused MTP remain unchanged. The method
adds82CPU refusal checks,16fresh-state checks and complete read-only archive
replay coverage. It reuses R454 without rebuilding the kernel. The subsequent
single GPU fixture/window and its full raw-array collection/exact local CPU
replay now pass. All 120 output pairs/216 FP64/30 hashes and external scans
verify. [Complete operator result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-FIXED-SURFACE-R456.md):
latency improves 1.878420% in aggregate, with opposing order-stratum signs.
Retain the candidate for order calibration; no automatic model/default or
PP/TG claim. Its resumed CPU transfer changes no frozen numerical verifier.

The [R445 cooperative Q2 palette comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PALETTE-STAGE-R445.md)
passes33complete guarded pairs/1056encoded FP64 witnesses, actual graph arguments/
dependency, both complete loaded images and28hashes/exact CPU replay/external
retirement. Uniform latency+0.6008%; sparse-0.5330%aggregate changes sign by
order. Retain that positive and all contrary samples; no stable selector or
normal model change. The [R444 source/CPU/ISA work](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PALETTE-STAGE-R444.md)
moves original rounded palette ownership without extra precision narrowing.
Normal R420/R421 and paused MTP remain.

The [R443 complete SSM B-owner result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-B-STRIPED-R443.md)
qualifies the R442 implementation numerically:22complete guarded array pairs,
44FP64 witness pairs,48timed output pairs, actual graph arguments and complete
loaded images pass. Complete projection-plus-boundary latency regresses9.718%,
0/6favorable with both AB/BA orders slower. All29hashes, exact full-array CPU
replay and external retirement pass. The option stays private; no normal
model performance or precision change. Normal R420 and MTP pause remain.

The [R441 current SSM fragment-lifetime audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-K16-FRAGMENT-R441.md)
finds no compiled allocation benefit: native/private both220VGPR and the same64
WMMA register operands/order; the private body adds four wait/delay packets.
Six CPU/sanitizer CTests and23native/11host identities pass. No GPU run or
speed claim follows this unrealized source hypothesis. Normal R420 stays.

The [R439 Q8 publication-mask preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SCALE-PUBLICATION-R439.md)
groups the five original-half scale stores under one writer mask. Eight CPU/
sanitizer checks pass; all96 native functions and the R438 private function
retain exact instructions/full metadata. Static packets218to199 and VGPR34to33
come with two extra waits; no speed is inferred. Actual full-output GPU and
matched two-shape timing remain pending. Normal R420 and MTP pause stay.
Its [R440 complete comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SCALE-PUBLICATION-R440-PLAN.md)
now links the exact new object and private entry. Three CPU reader groups,
57scope/16fresh-state refusals and unchanged ownership/main flow pass. The
bounded native/private scope is frozen; actual GPU timing remains pending.
The [actual R440 result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-SCALE-PUBLICATION-R440.md)
now passes103exact pairs/76FP64/168timed arrays, actual graphs/arguments/
complete loaded images,26hashes, exact CPU replay and external retirement.
Both shapes regress0.867%/0.954%,0/12favorable each and both order strata slower.
The variant stays private; lower mask/packet counts do not establish speed.

The [R437 original-half Q8 scale preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-COMPACT-SCALES-PREPARATION.md)
prices the actual current ordinary-AR input shapes and implements one private
transport-only instance: one original half-scale publication per K32 block,
instead of four duplicate F32 values. Six CPU/sanitizer checks and96exact native
GPU instruction/metadata invariants pass. LDS2560to1440/VGPR36to34 comes with
175to218static packets; no speed is inferred. Full GPU numerical/graph/image,
matched operator timing and common-model acceptance remain. Original encoded
weights, products/FMA/butterfly, normal R420 and MTP pause stay unchanged.
Its [R438 complete operator qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-COMPACT-SCALES-R438-PLAN.md)
now links the exact existing vector object. Three reader CTests,57scope and
16fresh-state refusals pass;18ownership helpers stay exact. One bounded
two-shape synthetic scope is frozen with equal conditioning and all timing
samples. Actual GPU arrays/graphs/images and performance remain pending.
The [actual R438 result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-COMPACT-SCALES-R438.md)
now passes103exact output pairs/76FP64 witnesses/168timed arrays, actual
graphs/arguments/complete loaded images,26hashes, independent full-array CPU
replay and external release checks. Complete Q8 latency regresses0.676%/
0.575% on the two reached shapes,0/12favorable each and both orders slower.
The private option stays unselected; normal R420/R421 throughput is unchanged.

The [R435 current HC view publication preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-VIEW-PARALLEL-PREPARATION.md)
adapts the retained parallel low/high accumulator publication to the normalized
view actually used by48 prefill calls. The old private selector excludes that
view. Eight CPU/sanitizer checks and all23 exact native GPU bodies/metadata pass;
the added function has28to20 static barriers,256to252VGPR, larger24576to33280LDS
and zero spills. Actual GPU arrays/graphs/images, balanced complete-chain timing
and shared model delivery remain pending. No new PP/AR, quantization, normal
default, GPU admission or MTP change is claimed.
Its [R436 complete-chain qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-VIEW-PARALLEL-R436-PLAN.md)
now compiles with three exact images;323reader/57scope/16fresh-state refusal
controls and unchanged ownership helpers pass. One bounded synthetic scope is
frozen against verified R434, without actual GPU qualification at this checkpoint.
The [actual R436 result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-VIEW-PARALLEL-R436.md)
now passes135full array pairs/960FP64 summaries, actual arguments/graphs/three
loaded images,28hashes, exact full-array CPU replay and external release checks.
Complete-chain latency3.120115to3.129057ms(+0.287%),3/6favorable with opposing
order strata, does not qualify a benefit. The variant stays private. No model
PP/AR change follows; selected R420 and paused MTP remain unchanged.

The private [R427 mask observer](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-OBSERVER-PREPARATION.md)
is implemented and CPU/static qualified: C17 ownership, ordered read-only
mask snapshots, preserved original HIP arguments/results, three focused CTests
including sanitizers, and an independent complete-count reader. All35 R420
numerical GPU images remain exact; only the R426-qualified diagnostic counter
is added to the private client. The subsequent [R428 model diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-OBSERVER-R428.md)
now qualifies both matched C1 walks through256K, all48 real mask records,
172,032 counters and actual loaded attention/counter images. All57 hashes,
unchanged CPU replay and external release scans pass. Source work on those real
masks prioritizes a private one-query prefill attention candidate: at256K it
would reduce WMMA-call count48.612% while increasing logical K/V requests1.5366x.
These are source-work counts, without a measured alternative-kernel speedup.
No normal default, precision or MTP route changes; R420 measured rates remain.

The [R429 private one-query body](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-SINGLE-QUERY-PREPARATION.md)
now compiles against the shared numerical implementation. Two C17 CPU/sanitizer
tests pass; all seven native kernels retain exact instructions and metadata.
The candidate's lower static register/LDS allocation is not a measured speedup.
Its subsequent GPU component result is below; original-model admission and
normal selection do not follow compilation. R420 measured rates stay unchanged.

The [R430 component qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-SINGLE-QUERY-QUALIFIER-PREPARATION.md)
is implemented and compiled with both exact images. Two CPU/sanitizer tests,
independent C++/Python FP64 oracles and47 rejecting controls per mode pass;
four real mask inputs through256K are hash-verified.
The [R431 actual GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-SINGLE-QUERY-R431.md)
passes23 numerical records/101,117,952 elements,96 device/wall samples, complete
loaded images,30 hashes, exact local replay and external release checks. The
one-query operator regresses44.569%/20.226%/2.425%/5.875% at8K/32K/128K/256K
on actual masks, in both pairs. It is excluded from normal selection; R420 and
the accepted indexer improvement remain unchanged. No new model PP/TG is claimed.

The [R432 native-tile/current-cost audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-NATIVE-TILE-WORK-R432.md)
prices all48 real masks without losing K/V reuse. QK-only fully-masked-row-tile
pruning could remove1.299%..3.423% of source WMMA calls, before predicate cost;
this is not a kernel or speedup. Reattribution of the exact selected R420/R421
saved traces leaves zero unclassified work. Routed experts and HC together own
52.145% of the final8K prefill chunk; ordinary-AR Q8/HC dominate the single cold
diagnostic decode step. Next inspect those larger exact-shape callers and prior
negative variants before another candidate. No new GPU profile/rate, precision,
normal default or MTP change; R431 remains the latest verified GPU release.

The [R433 Q2-down code-reuse preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-REUSE-PREPARATION.md)
implements one private temporal-reuse axis in that larger prefill family.
Retaining the same32 raw code bytes over two BK2 stages reduces source requests
from760 to440 bytes per output row, without changing arithmetic or storage.
Eight CPU/sanitizer tests pass; all42 native functions/metadata remain exact.
The candidate uses104 rather than96 VGPR, identical18560 LDS bytes and no spill.
Actual GPU numerics, graphs, loaded-image identity and full operator timing are
qualified by R434 below. Source-byte reduction is not a performance gain; normal R420,
model rates and MTP pause remain unchanged.

The [R434 component plan](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-REUSE-R434-PLAN.md)
binds that exact native/private pair into a compiled full-output qualifier.
The reader rejects76 deliberately bad CPU records; keeper55 and fresh-state16
refusal controls pass. Actual graph checks include all twelve borrowed arguments
and both complete loaded images. Fresh R431 closure/registry/KFD/boot/model-stat/
RAM/storage/thermal checks pass; one bounded synthetic scope is frozen, without
an actual GPU result at this checkpoint. Normal selection and model rates stay.

The [R434 actual component result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-REUSE-R434.md)
passes33 complete bit-identical arrays/1056 FP64 witnesses, three changed-input
graphs, all twelve arguments and both full loaded images. Operator latency
changes2.930275to2.947547ms(+0.589%) for uniform routing and2.925541to2.949280ms
(+0.811%) for skew routing, with only2/6 favorable pairs each. Ranges/order
interaction remain visible; no positive model/default admission follows.
All27 hashes, exact independent full-array CPU replay and two external scans
pass. The .157 workload is closed/released; selected R420 rates and MTP pause stay.

The subsequent private [R409 HC fixed-width fixture](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-FIXED-WIDTH-R409-FAILURE.md)
stops at its first normalization-scale mismatch, before timings. It is not
selected. All20 artifact hashes and independent retirement checks pass;
the failed workload and its exit1 remain preserved. R406 was retained then.
A corrected private candidate must retain the runtime normalization divisor
and pass the unchanged complete-array gate before any speed claim.
The [R411 retry and R412 diagnosis](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-RUNTIME-NORM-R411-FAILURE.md)
show that restoring the runtime divisor alone is insufficient. The saved
first-case residuals match, but one scale differs by one ULP. Exact device
code and a bounded CPU reconstruction identify lost intermediate F32 rounding
in two tail chunks. The failed GPU workload is strongly closed; all20 hashes
and independent retirement checks pass. No timing result is claimed.
The [R413 private correction](docs/development/validation/qwen-hc-moe-rounded-sums-preparation-2026-10-26.json)
anchors those rounding boundaries. Eleven native functions remain identical;
eight CPU/sanitizer checks and masked identity pass. Its [R414 GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ROUNDED-SUMS.md)
now passes96 complete array pairs,32 timed-array checks, changed-input graphs,
FP64 diagnostics and exact loaded images. Complete-operator latency improves
1.822466to1.736835ms (-4.699%), all six pairs and both order strata favorable.
All28 hashes, exact frozen CPU replay and external closure pass. Accept for
shared model-delivery preparation; actual model launch and PP/TG remain pending.
R406 remained the selected normal build at that checkpoint.

The [R415 shared model preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ROUNDED-SUMS-MODEL-PREPARATION.md)
now connects that qualified function through the existing HIP entry used by
bench and server. Only the HC object changes; all 23 parent HC functions and
34 other GPU images remain identical. The new function matches R414 exactly.
All 13 CPU checks pass, including ASan/UBSan/LeakSanitizer and shared caller
composition. Actual model launch and matched throughput remain pending;
the retained R406 reference and MTP pause are unchanged.
The [R416 full256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ROUNDED-SUMS-MODEL256K-PLAN.md)
completed all twelve commands, 774 frontiers and 768 complete output vectors.
All 216 hashes, exact frozen CPU replay and external closure pass. Full-curve
PP changes 1377.529 to 1376.384 (-0.0831%); both pairs are negative. The
[delivery decision](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-ROUNDED-SUMS-MODEL256K-DECISION.md)
retains R406 and restores its native shared HC source entry. All 23 native
HC function bodies and AMDGPU metadata match the selected object; 13 focused
CPU/sanitizer/composition checks pass. The private fixed-width candidate and
every positive and negative cell remain available for later investigation.
No model gain or context-specific promotion is claimed.

The [R417 attribution of saved R406 profiles](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-CONTEXT-COSTS.md)
separates all 243,189 dispatches and 140 prefill chunks. In the final chunk,
indexer score+mark grows from 113.106 ms at 128K to 232.948 ms at 256K,
accounting for 96.575% of that profile's kernel-time increase; attention WMMA
stays near 232–233 ms. This is attribution, not a new throughput result.
The [R418 private four-query preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4-PREPARATION.md)
now implements that P07 hypothesis with the same F32 expressions and exact
native selection. Its rebuilt two-query control is byte-identical to R406;
the four-query function retains 164 VGPR and zero scratch. Five CPU checks,
including ASan/UBSan/LeakSanitizer, and independent ownership checks pass.
Its [R419 GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4.md)
now passes all 26 cases, 164 complete array comparisons, 1008 timed-array
checks, changed-input graphs and three actual loaded images. Complete
score+mark latency improves 29.345/16.352/6.629/4.197% at8K/32K/128K/256K;
all 48 measured rounds and both order strata favor four-query reuse.
All29 hashes, unchanged frozen CPU replay and independent closure pass.
Shared model preparation was accepted; R421 below completes its model launch
and PP/TG qualification. R419 itself did not change the selected reference.

The [R420 shared model preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4-MODEL-PREPARATION.md)
now connects that exact four-query function through the same bench/server
entry. C17 owns the common span checks and two/four launch plans; HIP shares
one arithmetic body. Both compiled widths match their qualified device code
and metadata. The other 34 GPU images remain exact. All ten CPU checks pass,
including sanitizer, 81,840 binding combinations per mode and shared source
composition. The R421 result below completes model launch and PP2048/TG128
through 256K. Retained R406 binaries remain unchanged.

The [R421 full-model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4-MODEL256K.md)
completes its frozen six profiles, two full process warmups and four ABBA
corpus walks through 256K. Actual four-query launches, unchanged unrelated
geometry and all outputs pass. Its independent CPU replay exactly matches
the saved review; both external scans and all 216 hashes pass. The selected
8K..256K envelope gains 0.571% PP, paired +0.397/+0.746%. The full 256K
diagnostic span is slower despite the indexer saving; its complete signed
ledger remains visible, with no assigned cause or adjusted throughput.
The [explicit delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-REUSE4-MODEL256K-DECISION.md)
selects the already-built R420 shared products and retains R406.

The separate [R422 sparse-attention grouping audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QUERY-GROUP-AUDIT.md)
prices a later one/two-query hypothesis against the selected four-query body.
Smaller groups can reduce matrix work when masks differ, but lose K/V reuse
when masks agree. Source/ownership checks pass; no candidate, timing or
selector change is claimed, and the completed R421 evidence is unchanged.
The [R423 integer-counter preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-UNION-PREPARATION.md)
provides a private C17/HIP primitive for the missing overlap evidence. Both
CPU/sanitizer modes pass; R426 below qualifies its GPU execution. The model
hook and original-model overlap remain pending.
The [R424 full-counter fixture preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-UNION-QUALIFIER-PREPARATION.md)
adds a compiled complete-array/graph fixture and an independent bitset oracle.
CPU rejecting checks pass; R426 completes synthetic device qualification.
The [R425 complete-run reviewer](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-UNION-RUN-REVIEW-PREPARATION.md)
binds the frozen executable/image, command exit, graph arguments, full arrays
and resource closure. Both CPU CTests pass, including 58 rejecting run controls.
These are method checks; original-model overlap remains pending.
The [R426 actual counter plan](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-UNION-R426-PLAN.md)
was frozen against verified R421 retirement. Its [actual qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-MASK-UNION-R426.md)
now passes all 35 full records/7,798 counters, masks/guards, three changed-input
graph replays and exact loaded image. All 23 hashes, unchanged complete CPU
replay and two external scans pass. No original-model overlap or performance
is assessed. The selected R420 products remain unchanged.

The prior R393 [normal-default comparison through16K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-NORMAL16K.md)
confirms automatic BN128 ordinary prefill at2K..8K, with native fallback beyond8K.
PP2048/chunk2048/TG128/C1AR measures1677.477to1685.263PP at2K and1535.085to
1538.908at8K. All52frontiers/full unprofiled output vectors and actual selected
modules/per-chunk launches pass;182hashes/exact CPU replay/external closure
verify. Later native guards vary-0.190..+0.105%; no causal late effect is claimed.
No additional precision reduction; original precision/task quality, wider
context, serving/concurrency and2300PP/37AR stay open. MTP remains paused.
Earlier checkpoint paragraphs retain their original artifacts and numbers.

The [private late-context qualifier preparation](docs/development/validation/qwen-iq2-feature-context-preparation-2026-10-26.json)
keeps the accepted early producer in both comparison arms and changes only
eligibility after8K. All15CPU tests and exact1241-function GPU image checks
pass; no numerical object, normal default or model performance result changes.
The [R397 full2K..256K same-binary late-only method](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-CONTEXT256K-R397-PLAN.md) replaces a
failed geometry checker: R396model256K exits0, review1on staleY160limit; the
original C17route proves315. Failure/hash/retirement evidence is retained.
The [completed R397 curve](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-CONTEXT256K.md)
now retains all 128 depths, four measured walks and two full warmups. Above8K,
all124 PP cells and both pairs per cell favor the extension: observed gains
0.418..0.997%, including1354.747to1368.249PP at128K and1257.556to1266.322
at256K. All774frontiers/full output vectors,214hashes, exact CPU replay and
external closure pass. Retain this positive candidate for shared normal
delivery; that delivery was pending and R393 stayed selected at that checkpoint. Early
same-path drift and the contrary256Kprofile timing remain explicit, so the
whole throughput difference is not attributed solely to IQ2. No context cells
or slow samples are dropped, and no new precision reduction is introduced.
The [R398 normal-delivery preparation](docs/development/validation/qwen-iq2-feature-context-normal-preparation-2026-10-26.json)
now implements that full envelope in the shared C17 selector. Bench and server
are linked with the same 34 GPU images/1241 functions as R393; only the host
executor and context policy were rebuilt. All15 focused CPU/source checks,
including five sanitizer executions, pass. At preparation time, no-override
model delivery and its matched comparison were still pending. The completed
R399 result below leaves the qualified runtime reference unchanged.
The [completed R399 normal-build comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-CONTEXT-NORMAL256K.md)
verifies all 12 processes, 774 frontiers, 216 hashes, exact CPU replay and
external closure. The selected R393 control measures 1693.327 PP / 27.737 AR
at 2K, 1361.905 / 26.600 at 128K and 1262.599 / 25.414 at 256K.
R398 improves whole-curve aggregate PP by 0.125%, but its two paired changes
are +0.338% and -0.087%; 8 of 124 late cells are negative, including -1.013%
at 60K. The unchanged early-path guard moves -0.386%. Retain the candidate
and all samples without promoting R398 normal delivery: R393 stayed selected then.
This decision uses the contradictory pairs and regressions, not a minimum
gain cutoff. The older R397 gains remain separate evidence.
The [current stage and logical-weight intake](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-LATE-STAGE-INTAKE.md)
keeps shortHC/Q8SSM separate from late attention/indexer work. Retained exact
indexer carry needed current normal-delivery qualification; no new gain
or default follows from that source audit. Original HC weights are F16; Q8
SSM/attention stacks retain original code/scale rows. The four matrix families
are priced from tensor shapes, not kernel names. The [current Q8 source/ISA audit](docs/development/validation/qwen-current-q8-specialization-2026-10-26.json)
confirms SSM already fixes M/K in machine code; attention still reads its
host-guarded dimensions at runtime. That later hypothesis is unbuilt; the
prepared HC qualification remains next, with no new performance claim.
The [R404 wider HC-down token
tile](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-WIDE-TOKEN-PREPARATION.md)
is now privately compiled with native and matched BK128 controls. Six CPU
tests, including ASan/UBSan/LSan, and two masked preflights pass;
VGPR143 versus138, LDS34816 versus50688,
zero spills. Its [R405 GPU result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-WIDE-TOKEN.md)
is numerically exact to both controls but slower in every measured pair:
native0.745159 to1.110249ms (+48.995% latency), matched0.927191 to1.123847ms
(+21.210%). Both order strata regress. Keep native; this instance does not
advance to model integration. Requested bytes are not measured DRAM.
The [R405 component method](docs/development/validation/qwen-hc-down-tokens-method-2026-10-26.json)
prepares both reference comparisons, with unchanged numerical images,
post-measurement loaded-module capture and 51 CPU rejection checks. Its
[bounded GPU scope](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-TOKENS-COMPONENT-PLAN.md)
was executed after the independently verified R403 release. Both fixtures,
frozen review and independent full-array CPU replay pass; all48 hashes verify
(46 local artifacts, two remotely retained arrays), as do two external scans.
The first metadata transfer timed out before any bytes and was resumed without
repeating GPU work. No normal dispatch change or HC model-speed claim follows.
The separate [R408 fixed-width HC preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-FIXED-WIDTH-PREPARATION.md)
specializes the current register-even producer's already-guarded hidden2560
dimension. The original numerical body, buffers and four barriers remain
unchanged. Static packets fall2945to2129, while VGPR rises91to103; all eleven
common functions and the argument layout stay exact. Eight CPU checks,
including ASan/UBSan/LSan, and the masked fixture identity pass. GPU numerics
and timings remain pending; no model/default change or speedup is claimed.
Its [R409 component method](docs/development/validation/qwen-hc-moe-fixed-width-component-method-2026-10-26.json)
now passes 49 CPU rejection checks, an exact seven-file stage roundtrip and
the masked fixture identity. The bounded keeper preserves all 18 owner helpers,
retirement, launcher and driver. It remains a local method draft until R407's
verified closure and a fresh live lookup; no second GPU window is admitted.
The [R400 current indexer preparation](docs/development/validation/qwen-indexer-carry-current-preparation-2026-10-26.json)
now links the retained carry kernel into the current bench/server composition.
Eight CPU tests, including four sanitizer checks, and complete native-image /
retained carry instruction checks pass. This prepares a private OFF/ON
comparison after R399; it changes no normal default and supplies no new GPU
performance or task-quality result.
The [R401 comparison method](docs/development/validation/qwen-indexer-carry-current256k-method-2026-10-26.json)
passes 143 full-method refusals, 29 trace controls and publication checks against
all 128 saved R397 rate cells. It compares the same current executable with
carry OFF/ON, preserving full-context IQ2 and complete score plus mark costs.
The initial local report-key failure is retained. R399 has closed without
normal promotion. Resolve the comparison's unaccepted R398 base and perform
a fresh predecessor lookup before plan freezing; no R401 GPU work has started.
The [R402 qualified-base preparation](docs/development/validation/qwen-indexer-carry-qualified-preparation-2026-10-26.json)
resolves that source/build mismatch: the shared normal C17 policy again uses
qualified IQ2 at 2K..8K and native IQ2 beyond 8K. The private full-context
extension remains available. Fifteen CPU/source checks, including five
sanitizer tests, and all three masked products pass. Only the normal C17
policy function changes; every GPU image is identical to R400. The initial
CTest-summary parser failure and successful resume are both retained.
R393 was the selected runtime at that preparation checkpoint. A fresh carry
OFF/ON comparison on this qualified base was still required then.
The [R403 frozen qualified-base comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-CARRY-QUALIFIED256K-PLAN.md)
now binds the R402 executable to the completed R399 release and its control
output vectors. The CPU method passes 143 scope/record refusals, 31 trace
controls and complete publication checks. It preserves early IQ2 and native
late fallback in both carry arms. Paired 8K/16K/256K traces and complete
PP2048/TG128 warmup/ABBA walks retain every depth and score plus mark cost.
The [completed R403 result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-CARRY-QUALIFIED256K.md)
now verifies all 12 commands, 774 frontiers, 210 hashes, exact CPU replay and
external closure. Carry improves every selected 8K..256K cell in both pairs:
125/125 cells, 250/250 paired observations, +0.563% equal-token aggregate PP.
At8K PP1542.215 becomes1554.001; at256K1260.857 becomes1267.787. Unchanged
2K..6K and AR guards remain separate, as do contrary whole-profile spans.
R403 accepted shared automatic-delivery preparation and retained R393 until
the no-override route and native fallback could be verified. No historical
R299/R397 time is reused as a new measurement or new decode gain.
The [R406 shared automatic-delivery preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-CARRY-NORMAL-PREPARATION.md)
now builds normal bench/server with the accepted 8K..256K carry selector.
All 42 CPU checks, including 21 ASan/UBSan/LSan executions, pass. Only the
shared host executor changes; all 35 GPU images match R402 exactly. Other
targets and unsupported request shapes retain native fallback. R407 now
verifies actual GPU launches without a diagnostic override and matched
performance; the current normal reference is R406 as recorded above.
The [R407 frozen comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-CARRY-NORMAL256K-PLAN.md)
now covers automatic launches and complete PP2048/TG128 warmup/ABBA walks
through256K against the retained qualified control. Its CPU method passes175
scope/record refusals and31 trace refusals; no GPU result is claimed at freeze.

Historical R361/R362 qualification selects the [normal HC Q8 delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-NORMAL8K.md).
Automatic ordinary PP2048prefill on gfx1151retains the qualified2K..256Krange;
normal delivery improves1671.201to1681.606PP at2K and1528.822to1537.336at8K,
all8adjacent pairs favorable. ARguards have mixed signs around27.7t/s.
Actual48producer replacements, native outputs/other dispatches,148hashes,
exact frozen CPUreplay and external retirement pass. Shared bench/server
build: `build/q2-hc-q8-register-even-normal-r361`. No HCoverride is needed.
MTPoptimization stays paused; cache256K/serving/concurrency/task-quality and
broader2300PP/37AR gates remain open. Earlier checkpoint paragraphs retain
their original source/products and decisions; they are not current selection.

[R372 clean-build recovery](docs/development/validation/qwen-clean-build-recovery-2026-10-25.json)
restores the exact qualified captured reference at
`build/references/R361/synapse-lie-bench-captured`. The complete replacement
bench/server build at `build/q2-product-recovery-r372` preserves all1240native
device bodies/ABI/resources. Its [fresh four-arm model check](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-HALF-ONLY-FOUR-ARM8K.md)
now measures1679.308PP at2K and1534.949at8K, versus the same-run exact R361
reference1679.104/1533.808. All native outputs pass; small mixed-pair rebuild
differences do not establish an algorithm speedup. No older result is reassigned
to this rebuilt artifact. The private half-only publication option staysOFF:
matched ON/OFF prefill regresses0.101..0.167% across2K..8K.

The [current recovered cost intake and Q8 row-pair experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-ROW-PAIRS-COMPONENT.md)
retain exact native arithmetic without additional weight quantization or
activation narrowing. Complete GPU arrays/FP64/actual graphs/loaded modules
and CPU replay pass, but the two-row instance is2.30/2.60%slower at both
reached shapes and stays unselected. Current model defaults remain unchanged.

The [SSM direct B-fragment qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-REGISTER-B-COMPONENT.md)
passes complete GPU arrays, FP64 witnesses, actual graph/module binding and
independent CPU replay. Its complete operator regresses from 4.790 to 10.654 ms
(+122.414%, all six measured pairs slower), so it stays private and unselected.
The native cooperative B path and model defaults remain unchanged.

The [native16 Q2 component qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-NATIVE-TAIL16-COMPONENT.md)
preserves complete parent outputs without new precision conversions, but the partitioned native
kernel composition regresses5.825..7.524%across both synthetic slot layouts and
full/prepared timing routes. All24measured pairs lose; it stays unselected.
Actual graphs/modules,31hashes, frozen CPU replay and external closure pass.
The distinct [parallel-output Q8 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-PARALLEL-PAIRS-COMPONENT.md)
keeps two native waves per output row and uses two independent reducers in
one128-thread CTA. Actual complete outputs, FP64 witnesses, graphs, loaded
images and independent CPU replay pass. It regresses1.477/1.939%latency in
all24measured pairs and stays unselected. No new weight/activation narrowing
or normal model change; strong/external closure and all28hashes verify.

The [larger-feature IQ2 gate/up candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-PREPARATION.md)
is now CPU/static prepared:128output features per eight-wave CTA, original
encoded weights and numerical expressions, both token widths without spill.
The [two mixed-route qualifiers](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-QUALIFIER.md)
now build with nine CPU CTests/sanitizer and whole-image checks passing.
[BN128 mixed-route GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE128-COMPONENT.md)
now passes 435 complete/reference pairs, 1632 FP64 witnesses, actual graph/module
checks, all 35 hashes and exact independent CPU replay. Complete 48-operator
latency falls from 227.435 to 221.556 ms (-2.585%), all six measured pairs favorable.
Retain BN128 for model qualification. The independent
[BN64 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE64-COMPONENT.md)
passes the same complete numerical/replay gates but regresses 4.866% in all
six pairs; keep native BN64. These widths have separate performance decisions.
Normal model selection is unchanged; no model PP/TG or quality gain is claimed.
[The private shared model binding](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-MODEL-PREPARATION.md)
now builds bench/server with the accepted BN128 candidate. All 1240 original
GPU functions/images and the candidate's qualified machine code remain exact;
CPU phase/refusal and sanitizer checks pass; normal automatic delivery remains pending.
The [fresh four-arm original-model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-MODEL8K.md)
now measures PP 1675.215 to 1683.804 at 2K and 1533.355 to 1542.271 at 8K,
matched private OFF/ON. All 32 within-block prefill pairs favor the candidate;
the four depths improve 0.513..0.584%, with native outputs and decode preserved.
619 hashes, exact frozen CPU replay and external closure pass. Accept this
producer for shared automatic delivery on the tested 2K..8K ordinary-prefill
envelope; the normal-build/context gate remains to be delivered. No additional
precision conversion or whole-model target completion is claimed.
Normal model defaults and existing native16 use at other shapes are preserved.
The [normal shared delivery preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-NORMAL-PREPARATION.md)
now builds the automatic BN128 selector for this measured2K..8K envelope,
with native fallback elsewhere. CPU/sanitizer/source checks and exact native/
added GPU machine-code audits pass. Its [actual no-override model acceptance and native fallback through16K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-FEATURE-WIDE-NORMAL16K.md)
now pass; the preparation itself carries no separate throughput or quality claim.


The [closed-evidence retention record](docs/development/validation/qwen-closed-evidence-retention-cleanup-2026-10-25.json)
documents local obsolete-transfer removal and lossless cold storage of old raw
traces. Summaries, failures and numerical arrays remain online. To replay an
archived raw trace, restore its original path with the recorded `restore.py`
command; every compressed payload was decompressed and SHA256-verified before
its online copy was removed. Current builds and active scopes are excluded.

The [private paired-wave IQ2 preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-PAIRED-WAVE-PREPARATION.md)
shares gate/up activation fragments in four waves, preserving the original
arithmetic and barrier/global-store policy. [Complete component qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-PAIRED-WAVE-RESULT.md)
now passes GPU arrays/FP64/graphs/images, exact independent replay and external
retirement for both widths. BN64 latency improves0.650/0.049% across the two
synthetic cohorts and is retained for a model test; BN128 regresses1.500/0.789%
and staysOFF. Every warm/slow sample remains. No normal model/default change
or new whole-model throughput follows from this component result.
The [BN64 shared model binding](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-PAIRED-WAVE-MODEL-PREPARATION.md)
now passes C17/sanitizer/source and actual whole-image checks with all1239
native functions preserved. The [balanced model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-PAIRED-WAVE-MODEL8K.md)
now verifies87frontiers/390hashes/exact replay/external retirement. All24same-
private PP pairs regress, means-0.51..-0.69%; BN64 staysOFF. Smaller real tail
grids and wide-before-tail context differ from the standalone timing envelope;
the precise internal cause remains open. Selected normal R334 is unchanged.

The [private route-envelope capture](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-ROUTE-CAPTURE.md)
now verifies48original-model maps,35hashes, exact frozen review and48C17CPU
replays, actual native images/output and external retirement. It observes
already synchronized counts/maps without another GPU readback.71.692%of real
tail descriptors have only1..16useful rows, unlike the earlier synthetic load.
Actual mixed-operator reproduction remains open; no new throughput is claimed.

The [real-map mixed component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-MIXED-COMPONENT.md)
now completes both GPU component commands and frozen remote review 0, with
unchanged numerical objects, all60local artifact hashes, exact complete CPU
replay and verified external retirement. Complete48operator latency rises
227.511to234.814ms(+3.210%),all six measured pairs slower; normal R334 and
the existing paired-wave OFF decision stay unchanged. Every failed/partial
transport is retained. No new model throughput or quality is claimed.

The [compact original-Q8 SSM component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-COMPACT-Q8-RESULT.md)
now passes11cases/22full-array pairs/44FP64witnesses, diagnostic and actual
timing graph bindings, loaded images,27hashes, exact saved-array CPU replay
and external retirement. Despite smaller LDS49152to36864bytes/zero scratch,
complete projection+convolution latency4.768297to5.083800ms(+6.617%),0/6pairs
favorable. This exact private instance stays unselected; no model benchmark
or default change follows. All eight warm/measured pairs remain; broader
operand reuse/larger-K work and P01remain open.

The [private HC Q8 producer preparation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-PREPARATION.md)
reuses the existing normalized-row register/LDS permutation in a different
current-parent producer. All22native HC bodies/ABI/resources remain exact;
four C17 normal/sanitizer checks and static refusal/parser checks pass.
The new entry is private. The [complete-chain qualifier](docs/development/validation/qwen-hc-q8-register-even-qualifier-2026-10-25.json)
now builds with all five numerical images intact; four focused CPU/reader/
sanitizer tests pass. It uses matched producer host launches and records actual
graph arguments/dependencies. [R352 complete component qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-COMPONENT.md)
now verifies120GPU output pairs/15CPU reconstructions,960FP64summaries,
graphs/images,35hashes, exact CPU replay and external retirement. Complete
chain latency3.239573to3.186439ms(-1.640142%),5/6favorable measured pairs,
retains every warm/slow sample. Keep this positive component for the shared
model gate; no model PP/TG or normal default change follows yet.
The [shared private model binding](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-MODEL-PREPARATION.md)
now builds bench/server/captured clients from one executor. C17 lifetime/
selector tests and complete static binding pass: all1239native functions stay
exact, with one R352-identical producer added.
[R354actual model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-MODEL8K.md)
now passes26frontiers/148hashes, exact CPU replay and external retirement.
PP1671.164to1682.429at2K(+0.674%) and1529.532to1539.621at8K(+0.660%);
all8adjacent PP pairs improve. Keep the positive prefill instance and every
small negative AR guard(-0.022..-0.165%depth means).
[R355balanced normal/OFF/ON discriminator](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-THREE-ARM8K.md)
now completes85frontiers/357hashes/exact replay/external retirement. All24
same-private and24total PP pairs improve; total means+0.532..0.627%. The
earlier uniform ARnegative sign does not reproduce in balanced order; mixed
signed guards remain. Keep the prefill instance and proceed to supported-
context/default delivery; normal R334and broader targets remain unchanged.
[R357full same-private OFF/ON qualification through256K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-REGISTER-EVEN-MODEL256K.md)
now passes768frontiers/114hashes/exact frozen CPU replay and current-run external
retirement. All128depth means improve PP,126have both pairs positive;
full-curve1362.047to1368.198t/s(+0.452%),256K1257.436to1261.427(+0.317%).
Both small negative pairs remain. AR+0.159%is a guard, not a causal decode gain.
The initial post-collection checker addressed old R332; its exit1is retained,
then only its two path constants are corrected for the current-run scans.
No model rerun/reviewer change. Supported-context measurement is closed;
normal-product delivery remains open, without a fitted context cutoff.

The earlier [R334/R335 normal HC delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EVEN-NORMAL8K.md) remains the retained control,
over the accepted IQ2 wide path and direct original row reader. The new
[private IQ2 epilogue experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-LIVE-EPILOGUE-RESULT.md)
now passes full GPU numerical/image checks, independent replay and retirement
for both widths. Complete-operator latency regresses 0.865/1.008% for BN64 and
1.639/1.569% for BN128 across the two component cohorts, so both remain OFF.
All warm/slow samples and the initial image-packaging failure are retained;
whole expected-image binding now catches that fault before stage. The normal
build and the small ordinary-AR timing guard from R335 remain unchanged.

The [normal automatic HC view](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-NORMAL.md)
is admitted for qualified gfx1151 ordinary C1 PP2048. Against the unchanged
original build, normal PP improves1633.644to1658.307t/s at2K(+1.510%) and
1496.051to1516.999at8K(+1.400%); all8adjacent pairs improve, with disjoint
observed PP ranges. AR stays about27.7t/s with small mixed-sign guard changes.
All26jobs,83hashes, exact native output IDs, actual automatic launch,
independent replay and external release pass. Both front ends share the same
caller and numerical module; no new precision conversion or user switch.

The [exact indexer register-carry candidate](docs/development/validation/qwen-indexer-carry-shared-integration-2026-10-24.json)
now has a shared C17/HIP bench/server binding for ordinary prefill at 8K–256K.
Its instructions and resources match the numerically qualified component;
the selected native modules and normal reader remain unchanged. The
[complete PP2048/TG128 comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-CARRY-MODEL256K.md)
now verifies all1024 original-model frontiers,131 hashes and an exact CPU replay.
Across512 measured ABBA points, PP840.232to844.507t/s is+0.509%, with adjacent
pairs+2.844%/-1.902%; AR is-0.214%. All128 depths and separate warmups/profiles
are retained. The targeted score/mark kernels save about8–9ms at selected
8K..256K depths, while larger read-service variation remains. This closes the
model comparison, not normal admission or the major prefill-decline remedy.

A [private asynchronous row-batch candidate](tools/qualification/row-async/README.md)
now completes the [matched original-model curve through 128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL128K.md).
Across 256 measured ABBA points, PP is 1108.701 to 1183.555 t/s (+6.752%);
AR is 27.225017 to 27.218111 (-0.025367%). Both full-curve PP pairs improve,
but four contexts regress and individual runs show substantial history
variation. All 103 hashes, exact review/replay, outputs, loaded images and
external closure pass. The same saved pair now also completes the
[full 256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL256K.md):
512 measured points plus 256 separate warmup points, all 103 hashes and the
exact CPU replay pass. Full-curve PP is 809.894 to 867.703 t/s (+7.138%), with
both paired aggregates positive; 124 of 128 depths improve. At 256K PP is
679.983 to 728.666 t/s (+7.159%). AR aggregate is +0.226%, but the first
candidate has substantial 2K/4K losses, retained with every other sample.
The complete envelope is measured; history/AR interference assessment and
normal admission remain open. The selected product above is unchanged.
A [complete wakeup diagnostic through32K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAKEUP-MODEL32K.md)
now reproduces roughly one second of exposed row-read service, with510,369
exact prefill read associations. Most wakeups are scheduler-forwarded; observed
compressed-read completion stacks do not attribute all latency to decompression.
A byte-identical private backing has passed full byte comparison and independent
hashing. The [complete same-binary32K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/EXACT-ROW-BACKING-MODEL32K.md)
passes all96frontiers,103 hashes, exact CPU replay and external closure. PP is
1494.596 versus1495.291t/s (+0.046%), AR27.700 versus27.686. Both paths are fast
in this history, so this result qualifies the binding but does not establish
the slow-service remedy. Full256K coverage follows before normal admission.
The original R304 checker failure remains retained.
The [complete256K ABBA comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/EXACT-ROW-BACKING-MODEL256K.md)
now reproduces the severe control slowdown and improves PP852.515 to1274.660t/s
(+49.518%), with AR26.539 to26.569 and identical native outputs/numerical module.
All128 depth averages improve; both pairs improve at118 depths. Initialization
required95.368GiB of extra disk. The earlier
[normal creation/reuse qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/NORMAL-ROW-STORAGE-MODEL256K.md)
and its costs, slower first-load points and corrected metadata-checker failure
remain retained.

The current [direct-original path through256K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DIRECT-ORIGINAL-ROW-STORAGE-MODEL256K.md)
uses no extra ngram copy. Owner-authorized offline filesystem preparation
decompresses only the original ngram range in place; the complete147207127040-byte
GGUF hash, inode and timestamps remain identical. The same normal shared C17
bench/server owner detects uncompressed extents and reads the original directly,
with zero copy/verify/scratch and no changed cache inventory. All128 physical
prefixes/native output vectors, loaded numerical images,37 artifact hashes,
exact CPU replay and external closure pass. One complete C1 PP2048/TG128 walk
measures1261.206 aggregate PP/26.308 AR; PP is1268.656 at128K and1181.882 at256K.
This is integration qualification, not another matched ABBA speedup. Both
redundant95.368GiB payloads are retired after qualification; historical/current
builds and all original receipts remain. No quality/MTP claim follows.
The [repeated 2K–8K check](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DIRECT-ORIGINAL-AA8K.md)
measures PP1656/1559/1534/1517 tokens/s on the same original-source build,
with four measured processes after two declared warmups and no extra payload.
The earlier slow curve remains retained; cold-start cause is not isolated.

The [private read observer](tools/qualification/read-wait/README.md) now also
qualifies [255,240 actual prefill read associations through16K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-QUALIFIED16K.md),
with zero missed hooks or records. This fast execution does not reproduce the
long service stall; it closes the call-coverage check, not the performance remedy.
The [saved wait trace now has verified kernel ranges](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READ-WAIT-SYMBOLS-128K.md):
the dominant reader suspension waits for a locked file-cache page. This uses
matching kernel build/BTF identities and explicit symbol bounds; upstream
completion and the historical capture gaps remain open. The historical slow
capture and the new fast execution remain distinct diagnostic evidence.
The [private wakeup-stack extension](tools/qualification/read-wait/README.md)
passes CPU/sanitizer and historical replay checks, plus [live private-file
qualification](docs/development/validation/qwen-read-wakeup-private-target-2026-10-24.json):
262,150 independently associated reads and all34 hashes pass. The original
collection-path error remains retained with successful external-only recovery.
The complete original-model32K diagnostic is linked above; remaining upstream
attribution limits and the performance remedy stay explicit. No product default changes.

The [lossless row-history comparison through 128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-HISTORY-MODEL128K.md)
completes 512 points, unchanged independent review/replay, 84 verified hashes
and external retirement. A private 1M-slot cache reduces whole-reader calls
11.656% but adds 326.8125 MiB: measured PP improves at 30 depths and loses at
34, while AR loses at 52 of 64 depths. At 128K PP improves 7.408%; at 2K and
64K it falls 2.412% and 3.206%. Positive contexts remain qualified evidence for
phase/layout follow-up; the global larger-cache default is not admitted.
These full-128K process/page histories differ from the short-walk scope above.

The private [HC-down tile](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BALANCED-TILE.md) and [stage-width](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-STAGE128.md) experiments pass exact GPU numerical checks but increase complete-operator latency by 9.576% and 22.279%. Both remain disabled; the selected normal product above is unchanged.

The private [SSM token-reuse variant](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TOKEN-REUSE.md)
also passes full GPU numerical checks and independent replay but raises
complete-operator latency9.984%, despite halving logical weight-load payload.
The separate [register-owned SSM operand](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-REGISTER-A.md)
removes A LDS traffic but raises complete latency8.510%, also with exact GPU
outputs. Both remain unselected; no model-throughput gain is claimed.

The [IQ2 direct-group producer](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-DIRECT-COMMIT.md)
passes exact GPU numerical checks and reduces complete wide-tile operator
latency by 3.913%/4.010% for uniform/skewed routes. Shared C17 bench/server
integration and actual-model launch checks pass. The [matched comparison through
128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-DIRECT-COMMIT-MODEL128K.md)
passes386jobs,95hashes,identical independent replay and external retirement:
PP improves at49depths and loses at15. At128K1342.783becomes1349.352t/s;
at2K1657.593falls to1123.776t/s,with both candidate samples slower. Preserve
the positive contexts,but defer normal admission until this initial penalty
is attributed and corrected; neither module loading nor readiness is proven.
The [private context selector](docs/development/validation/qwen-iq2-context-policy-build-2026-10-23.json)
now builds in the shared C17 bench/server path. It tests the total physical
frontier, including a restored prefix, rather than the chunk size alone.
CPU/sanitizer checks and unchanged numerical modules pass; the diagnostic
64K–128K interval now has [actual boundary and model evidence](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-CONTEXT-COMMIT-MODEL128K.md).
All514model jobs,95hashes,unchanged independent replay and external release
pass. Target latency falls2.411%at33/33eligible profiled frontiers; large
unprofiled gains also appear where the new entry is absent,and paired samples
reverse. Preserve the selector and component without promoting that confounded
model interval. Local launcher143and collector1remain explicitly recorded;
read-only recovery verified the saved data without a model rerun. NormalR223
is unchanged.
The [full256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-CONTEXT-COMMIT-MODEL256K.md)
now completes128depths and1024points across the retained diagnostic and new
performance windows:512measured,256declared warmup,256diagnostic. Actual
64K–256Kselection,all native output IDs,69new hashes,unchanged CPUreplay and
external closure pass. Selected target latency falls2.646%at97/97eligible
profiled contexts. Whole-model PP improves69depths and loses59; at256K,
673.640becomes585.682t/s(-13.057%),with both pairs slower. The interval's
aggregate+0.999%does not justify enabling its regressing cells; normalR223
remains selected. The [original cross-stream observer failure](docs/development/validation/qwen-iq2-context-model256k-gate-failure-2026-10-23.json)
remains exit1; independent per-stream replay reuses its256saved diagnostic
points without rerunning their inference. Full curves,samples and limits are
retained; no small-benefit veto or inferred bandwidth ceiling.
The [saved-trace gap audit through 256K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-PREFILL-GAP-ATTRIBUTION-256K.md)
now localizes over 83% of uncovered device time at the HC-to-PLE boundary.
That bracket alone does not identify I/O or host cost. The old embedding-based
window also extends beyond the exact core prefill scope. A private C17 observer
passes normal and sanitizer checks, with identical numerical modules. Its
[actual GPU scope qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PREFILL-BOUNDARY-SCOPE-PROTOCOL.md)
now passes eight exact synthetic output arrays and complete marker/copy
correlation checks. The failed first profiler attempt remains recorded.
The [same-history TG128 attribution through256K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PREFILL-PREPARED-256K.md)
now completes both128-frontier walks, with all native output vectors intact.
Across eight actual prepared regions per arm, measured reader waits cover
98.345/98.938% of device idle time. The six selected IQ2 targets improve2.750%,
but much larger host-readiness variation dominates the observed span. CPU copy
is about1.1ms and the correlated20MiB DMA about0.8–1.2ms; no precision change
or inferred bandwidth ceiling is justified. All56hashes and external closure
pass. A frozen reviewer priority-label mistake remains exit1; a separate
read-only corrected CPU replay passes without rerunning inference or changing
the saved evidence. This is diagnostic attribution, not a new throughput
reference or normal-default promotion.
The [phase-aware encoded-row cache candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PHASE-ADMISSION.md)
is now implemented privately in the shared C17 reader,at unchanged cache/pool
size. Its large-prefill admission preserves the more reusable2gram head range,
while small decode requests and all cache lookups retain their behavior.
Both clients link with identical whole GPU modules;32normal and32sanitizer
checks pass. The full256K address simulation predicts fewer row misses,not
measured speed. Original-model timing and normal-policy admission remain open.
The [partial256Kmodel window](docs/development/validation/qwen-row-phase-admission-model256k-partial-2026-10-23.json)
validates both warmups and control-a before an observer-channel BrokenPipe;
384saved jobs/55hashes and external retirement verify separately. A fresh
[journaled continuation](docs/development/validation/qwen-row-phase-admission-model256k-continuation-checkpoint-2026-10-23.json)
now has all three new walks complete/model0/case-review 0. The
[closed comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PHASE-ADMISSION-MODEL256K.md)
verifies67new/55prior hashes,exact CPU replay and external retirement. The
observer gap remains explicit. Whole-curve PP-1.403%/AR-0.279%does not support
global admission;favorable PPcontexts through128K are retained for a bounded
policy qualification. A separate [slot-address audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CACHE-SLOT.md)
retains small mixed serial improvements without mistaking them for live speed.
The [private per-request retention primitive](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-REQUEST-RETENTION.md)
now passes42normal/42sanitizer CPU tests;normal reader/stage objects and ABI2
are unchanged. The [shared C17 context selector](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-RETENTION.md)
now passes69normal/69sanitizer tests and links into both private clients with
unchanged numerical modules. Its [complete256Kcomparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-RETENTION-MODEL256K.md)
retains a2.449%midrange PPbenefit but a10.239%loss at256K;normal admission
remains open. The [actual readiness diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CONTEXT-READINESS-MODEL256K-RESULT.md)
localizes the observed later timing shift inside reader service,with owner
resume below37us. A [prospective capacity profile](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CAPACITY-ENVELOPE.md)
now passes63normal/63sanitizer CPUchecks and actual common bench/server
linkage. It leaves larger capacities native from creation. The normal reference
has now been reproduced byte-for-byte; a prospective128KABBA comparison plus
historical-capacity8Kguards is frozen,not yet admitted. Original-model/default
qualification remains pending. NormalR223 is unchanged.
The [separate narrow-tile qualifier](docs/development/validation/qwen-iq2-narrow-commit-build-2026-10-23.json)
passes CPU/static and sanitizer checks only. Its GPU correctness and timing
remain unqualified; the selected normal build is unchanged.

The private [query-pair indexer](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-QUERY-PAIR.md)
passes exact full score/mask and graph checks with independent saved-array
replay. Complete score+mark latency improves33.571%at8K and12.449%at32K,
but increases5.211%at128K. These are synthetic operator measurements, not
model tokens/s. Favorable contexts are retained; a qualified shared selector
and actual-model comparison remain pending. The normal product is unchanged.

A [distinct SSM wave-partition qualifier](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WAVE-PARTITION.md)
now preserves the native CTA tile, eight waves, arithmetic and160-byte kernel
ABI while changing feature/token ownership. Ten CPU/sanitizer controls and
all native device-body checks pass. [GPU qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WAVE-PARTITION-RESULT.md)
now passes exact arrays/FP64/graphs/images,27hashes and CPU replay/external
closure, but complete latency increases14.129%,0/6favorable. This instance
stays private; fewer static LDS reads do not establish a speedup.

The [HC register-even normal delivery build](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EVEN-NORMAL.md)
now shares C17 context/override eligibility with IQ2 and one bench/server
executor. Thirteen focused CTests, sanitizer checks and actual-policy
comparisons pass; prior GPU bodies and the qualified numerical body are exact.
[Actual normal delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-REGISTER-EVEN-NORMAL8K.md)
now verifies46HC prefill replacements, exact native outputs/images and all148
hashes/replay/external closure. PP improves0.341..0.501%through8K,8/8pairs.
AR dispatch stays native, but the measured AR means are0.136..0.219%lower;
that guard remains under investigation. This is an admitted bounded prefill
component, not an AR gain, complete HC observer or2300PP/37AR target closure.

The [full128K HC view confirmation](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-128K.md)
passes512jobs,83hashes, independent replay and external closure. The complete
HC target improves at all64depths (−9.761%aggregate GPU latency), with exact
native output IDs. All51positive/13negative PP cells and48positive/16negative
AR cells remain in the tables. Strong process/page-history variation means the
large PP means are not the isolated kernel gain. Normal automatic delivery is
separately admitted above after its actual-model launch/guard qualification.

The [original-model HC view comparison through 8K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW-MODEL8K.md)
passes 26 jobs, 83 hashes, independent replay and external retirement. All eight
PP pairs improve: at 2K, 1634.830 becomes 1657.481 t/s (+1.386%); at 8K,
1498.949 becomes 1516.418 t/s (+1.165%). Native output IDs and decode dispatch
are identical. Separate traces verify 48 new complete HC triplets and an exact
kernel-delta ledger. The full128K comparison and normal automatic delivery
above extend that retained positive result.

The [exact HC normalized-view component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-Q8-NORMALIZED-VIEW.md)
reduces complete producer/down/mix latency from 3.644 to 3.301 ms (−9.414%),
with all six measured pairs favorable and exact output arrays. It removes an
intermediate F32 store by reconstructing the same F32 values; existing F16/Q8
publications remain unchanged. Independent replay, 20 hashes and external
retirement pass. Shared model integration and token/s qualification through8K
pass separately above; full128K and normal automatic delivery are now qualified.

The [selected numerical-stage ledger](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SELECTED-STAGE-LEDGER.md)
binds actual Q8/F16 work, wave geometry and static resources. It separates
long-context attention growth from host readiness and logical weight payload
from physical memory traffic; it claims no hardware ceiling or new speedup.
Eight retained native regions through256K independently reconcile13,236 GPU
dispatches. At the observed192K..256K depths attention/indexer is the largest
numerical stage; indexer score+mark grows117.464to231.386ms from128Kto256K,
while residual-WMMA attention remains near217ms. R293's separate full256K
asynchronous-reader comparison is complete above; no new default is inferred.
The [three-arm indexer qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-FLOAT-CARRY256K.md) now passes all
24 numerical cases, changed-input graph replay and complete saved-array CPU
review through256K. Exact F32 register carry reduces complete score+mark time
by36.320%,20.332%,6.172%and2.579%at8K,32K,128Kand256K respectively;
all12 native/carry rounds at each depth are favorable. Original F16 key values,
F32 queries, arithmetic order and stable masks are preserved. All29artifact
hashes and external retirement verify. These are synthetic operator timings;
shared model selection and original-model PP/TG admission remain pending.

The [service-aware PLE comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-SERVICE-CREDITS-128K.md)
closes512original-model jobs and89verified artifacts through128K. The private
32/64-credit policy improves29prefill cells and loses35; every favorable result
and AR guard is retained. It remains diagnostic, with normal32readers selected.
No numerical precision, model, benchmark or production-default change follows.

The [bounded PLE parallelism comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-PARALLELISM-128K.md)
completes 512 original-model jobs through 128K, independent review/replay,
85 verified artifacts and external retirement. With identical numerical kernels
and output IDs, 64 readers improve mean PP in 61 of 64 contexts; at 128K,
631.968 becomes 807.101 t/s (+27.712%). The three early negative PP means,
strong sample reversals and small AR losses remain visible. These results
require a qualified service-aware selection policy before global promotion;
the selected production default remains 32 readers.

The [upload/runtime residency audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md#13-r215-separates-upload-initial-cache-state-and-later-residency-loss)
completes two further 128K diagnostic walks and 41 verified artifacts. Weight
upload preserves every initially resident PLE page and makes no observed
`DONTNEED` call. More than 99.75% of later missing-page reads were already cold
after upload. Yet 14.84–18.88% of the actually requested pages are absent again
at process exit, so a repeated walk is not guaranteed to stay warm. Exposed
readiness totals 23.310–31.282 s; the PP remainder is 93.125–93.437 s. No
numerical/default change or throughput gain is claimed. Dense/HC execution
and long-context attention remain separate measured priorities.

The [actual-file readiness diagnostic through 128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md#12-original-model-filemap-attribution-through-128k)
completes 204 original-model jobs across two bounded windows, with independent
review/replay, 53 artifact hashes each and external retirement. Across three
128K walks, diagnostic prefill totals vary 97.425–133.591 s; subtracting the
same-request exposed row-readiness intervals leaves 93.282–93.905 s. One
captured walk inserts 16.647 GiB of file-cache pages while returning about
623 MiB of useful rows. These are cumulative cache insertions, not SSD bytes
or a measured decompression cost. The separate 8K diagnostic is fully resident.
Numerical kernels/defaults stay unchanged; TG1 diagnostic rates are not a
throughput qualification. All 16 proposal families remain open, with readiness,
dense/HC compute and long-context attention treated separately.

The underlying [private-file instrument qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md#11-qualification-found-a-false-zero-trap-in-filesystem-attribution)
distinguishes Btrfs subvolume `stat` identity from the superblock device used by
filemap events, avoiding a filter that silently observes nothing. Physical
block service, decompression time and causal observer overhead remain open.

An [independent 128K stability audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md#8-r212-stability-and-measurement-boundary-audit)
rechecks all 512 retained jobs and separates repeated-walk variation, checkpoint
costs and core timing boundaries. It starts no new GPU work and changes no
production default; file service and dominant numerical costs remain distinct
optimization priorities.

The [buffered NORMAL/RANDOM comparison through 128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-RANDOM-BUFFERED-128K.md)
now completes all 512 original-model jobs, independent review/replay and 85
verified artifacts. RANDOM is executed on the intended private descriptor but
has mixed PP results (27 positive/37 negative depths) and mostly negative AR
results (8 positive/56 negative). Favorable 32K/64K PP cells remain retained;
the 128K PP regression is 32.493%. Production remains NORMAL. All numerical
modules and native output IDs match. This closes one access-advice experiment,
not the missing-page service problem or the 16 open proposal families.

The [read-residency diagnostic through 128K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-RESIDENCY-128K.md)
now links the exposed PLE prefill stalls to missing filesystem pages: 1,309,591
of 1,309,593 reads lasting at least 1 ms observed a missing page immediately
before the call. At 128K, reader service is 1.571–1.599 s and the consumer waits
1.548–1.580 s; median absent-page reads take 2.477–2.686 ms versus 0.320–0.330 us
for resident pages. Both diagnostic walks pass all 128 original-model jobs,
native IDs, independent review, 34 collected hashes and external closure.
This measures filesystem file-page residency, separately from encoded-row and
transformer KV caches. Device, decompression, page-lock and readahead costs
inside the slow reads still need separation. Production defaults are unchanged;
instrumented TG1 rates are not performance evidence. The existing 16 proposal
families remain open; the R02 buffered-access comparison above does not remove
the slow-read service or establish a physical bandwidth limit.

A separate [HC up/mix publication component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MIX-PARALLEL.md)
preserves exact outputs and reduces complete operator latency1.717%/1.470%
in its two prefill modes,6/6favorable comparisons each. The shared bench/server
caller passes original-model qualification through128K. The HC target is faster
in all64traced cells, but whole-model PP is mixed (37positive/27negative cells),
so the candidate stays default OFF. A separate [PLE diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/PLE-DEPENDENCY.md)
localizes99.452% of the summed dependency gaps before row readiness; actual
CPU/GPU copies each take roughly1ms. The subsequent [reader-service audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-SERVICE.md)
finds actual read calls in progress during99.970% of submitted-to-ready time,
with sharp process-to-process variance and sampled compressed PLE extents.
Exact row-address planning through128K shows little intra-chunk locality.
Filesystem service, decompression and scheduling still need discrimination;
no throughput gain or I/O-policy change is inferred. A [bounded cache-first candidate](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-CACHE-FIRST-128K.md)
passes CPU contracts and the complete128K model comparison:512jobs,80hashes,
exact native outputs and external closure. Cache hits rise0.347->0.588%, but
PP has37positive/27negative depth cells and AR18positive/46negative cells;
production selection stays OFF. A [deeper retained-evidence audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/READINESS-DEEP-AUDIT.md)
separates GPU cost, concurrent read stalls and a cache-retention hypothesis;
address simulations are explicitly separate from performance evidence. It also
reconciles2048 historical AR steps and128 current-module steps through128K:
Q8/HC dominate numerical decode, and99.824%of historical replay gaps fall inside
one HIP Graph launch. Initialization and after-token setup remain separate from
sustained replay; neither thread reduction nor a current speedup is inferred.
[Complete128K result](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MIX-PARALLEL-128K.md).

The ordinary2048-row gfx1151 prefill path also reuses the deferred MoE
normalization for the next attention injection. Exact component/model outputs
and normal-default launch checks pass. Two matched windows retain small PP
gains through8K: +0.685–0.748% in the repeated confirmation and +0.405–0.757%
in final same-binary delivery. Decode keeps its previous path. No new F32-to-F16
conversion occurs. [Tables, samples and limits](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-NEXT.md).

The qualified gfx1151 ordinary-AR prefill path now fuses HC norm publication
with the adjacent injection, preserving the original arithmetic and C17
single-use handoff. Four matched samples per mode measure2K PP1612.384 to
1633.300tok/s (+1.297%); final default launch checks pass. MTP retains its
native route and GDN window8 remains OFF. The [complete tables and limits](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/README.md#unprofiled-confirmation-and-ar-prefill-admission--r103r104)
retain earlier mixed results and the separate row-readiness attribution.

The later [Q8 fixed-K and F16 HC pipeline experiments](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/DENSE-GEOMETRY.md)
pass complete-output checks but regress component latency; both are excluded
from normal compilation. The final unchanged-default corpus walk records
1638.180PP/28.072TG at2K and1495.947PP/28.067TG at8K. This is a delivery guard,
not a new speedup; larger ordinary-AR and prefill optimization remains open.

The [current-parent SSM grid-order comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-GRID-ORDER.md)
passes complete numerical checks but has mixed model timings, so native SSM
remains selected. The [remaining proposal inventory](docs/development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md#proposal-reconciliation-including-unimplemented-mechanisms--october21)
separates unimplemented mechanisms, retained experiments and qualification gaps.

The [lossless local Q8 panel experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PANEL8.md)
passes numerical checks but increases complete SSM latency by2.205%; it remains
excluded from model selection and introduces no production mirror allocation.
The [current-input delivery-lifetime experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-LIFETIME.md)
also passes exact outputs but is12.810%slower despite fewer VGPR; it remains
excluded, preserving all native device/public host functions.

The [larger-feature SSM reuse comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-FEATURE-REUSE.md)
halves source input-load payload but increases complete operator latency by
32.406% with bounded compiler scheduling and65.024% with the original spilling
image. Both pass complete numerical/graph checks and remain diagnostic-only.
The selected product and its normal native SSM route are unchanged.

The [two-wave Q8 decode component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-COOPERATIVE.md)
preserves exact output bits and reduces complete operator latency by1.954% and
2.194% on the two reached stacked-input shapes,12/12favorable pairs each.
This positive is retained; these component measurements preceded the shared
executor and model qualification below.
The later [shared-executor/model qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-MODEL.md)
now verifies both callers,48actual AR launches and native prefill/MTP exclusion.
Through8K,ordinary decode improves28.06->28.27–28.28tok/s(+0.747..0.779%),with
16/16favorable pairs and exact outputs. PP variations overlap. The small
positive is retained. The [normal-default delivery](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-K-PRODUCT.md)
now passes actual AR/MTP selection and output checks without a diagnostic
selector. Paired delivery returns ordinary AR to28.27tok/s; slower first-delivery
samples remain an open timing anomaly, not a hidden exclusion or new gain.

The [Q2 paired-code transport experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-PAIR-LOAD.md)
also passes exact full-output/graph checks, but complete latency rises5.192%
and2.938% on its two routing distributions. It remains qualifier-only and
leaves the selected product unchanged. Fewer requested source bytes are not
an observed bandwidth or throughput improvement.

The separate [Q2 activation-store liveness experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-LIVE-ACT.md)
passes complete numerical, graph and non-padded-tail qualification. Its small
skew-routing means remain retained; pair-order effects leave the component
performance decision uncertain. The [shared-model comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-LIVE-ACT-MODEL.md)
verifies actual ordinary-prefill launches and native MTP exclusion. PP means are
negative at2K/4K/8K and slightly positive at6K. All observations remain retained;
the candidate stays diagnostic-only and the selected normal product is unchanged.

The [IQ2 half-wave operand diagnostic](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-HALFWAVE.md)
passes device full-array, independent FP64, graph and refusal checks. Complete
component latency rises0.989%/1.310% on uniform/skew routing, with0/6 favorable
pairs in each. It remains diagnostic-only, with no model selector or promotion.

The [optimization direction audit](docs/development/Q2-HOT-KERNEL-DONOR-OPTIONS-2026-10-20.md#direction-audit--october21)
distinguishes complete stage attribution from the still-unverified resource
bottleneck. Larger fixed-path mechanisms and current-composition long-context,
concurrency and task-quality qualification remain open.
The subsequent [resource-counter audit](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/RESOURCE-DIAGNOSIS.md)
passes known-work scalar controls but finds inconsistent raw counter data in
the selected-model trace. Those ratios cannot establish a model bottleneck.
The selected inference binary is unchanged; this is diagnostic progress,
with no new throughput claim.

The [HC-down/SiLU/narrow component](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-CHAIN.md)
preserves exact F32/half outputs and reduces synthetic operator latency by1.861%.
The [normal shared-core integration](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PRODUCT.md)
now passes38original-model jobs, exact outputs, MTP compatibility and default
AR/MTP launch/exclusion traces. Its small prefill improvement is retained:
6K1539.761->1541.435 and8K1520.317->1524.128tok/s,4/4adjacent pairs favorable
at both frontiers;2K is effectively unchanged. Decode/MTP keep native routes.
The [readiness-tail diagnosis](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-LAUNCH-READINESS.md)
and larger dense/expert optimization remain open; server HTTP is not newly qualified.

The shared-core corpus walk now uses
[automatic temporary checkpoints and replay](docs/development/DS4-BENCH-CACHE-PARITY-2026-10-20.md),
independently of serving cache quotas. The matched original-weight
[AR/MTP256K qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-core-256k/README.md)
is retained with its CPU contracts and shared-core command/input identities.

The optional [GLM53 integration](docs/GLM53-CORE-INTEGRATION.md) builds both
`synapse-lie-bench` and `synapse-lie-server` against the current C17 core.
Its C17 session separates matrix routing, prefill, decode and MTP; both
clients link the same executor. Its numerical profile remains opt-in. A bounded original-weight C1 and Chat
HTTP witness passed; broader model quality and performance qualification
remain open.
An internal Qwen MTP cache-replay candidate now links to both clients. Its
C17 state checks,210 synthetic GPU K/V prepare cases,10 original-weight
cache replays and PP2048 capacity checks pass. Shared-core continuation passes two full8K walks after the C17
frontier-binding repair. The current internal native candidate preserves full predictor
history. A matched C1 retry-interval diagnostic recovers normal-corpus decode
from27.1–29.9 to29.7–31.6tok/s; the repetitive guard remains83.4–83.7tok/s
with an observed0.07–0.19% decrease. All48 original-Q2 jobs match retained AR
IDs. Prefill cost, broader quality and the full throughput objective remain
open; this is not a default change. See the [current qualification record](docs/development/MTP-GUFO-COMPATIBILITY-2026-10-18.md).
The current ordinary-AR optimization campaign retains the original SSM path:
two numerically qualified tile/scratch candidates regress unprofiled prefill
(2K1588.406 versus1538.239/1525.414 tok/s). Selected-launch attribution closes
their added kernel cost; neither is promoted. See the [SSM result](evidence/q2-ar-prefill-recovery-20261019/r15-prefill-ssm-scratch/REPORT.md).
A separate same-area SSM aspect also passes exact-output GPU qualification,
but regresses2K prefill1587.267→1545.225 tok/s and remains OFF. Both clients
retain the original kernel; the [measured comparison](evidence/q2-ar-prefill-recovery-20261019/r21-prefill-ssm-aspect-normal/REPORT.md)
keeps every sample and separate AR guard.2300PP/37AR remains open.
The separate Q2 down BK4 stage also passes complete-output/FP64 qualification,
but regresses2K prefill1585.760→1534.223 tok/s and remains OFF. Its [model and
attribution record](evidence/q2-ar-prefill-recovery-20261019/r26-q2-stage4-normal/REPORT.md)
preserves the profile-reviewer failure and separate offline correction.
The separate AR Q8 cooperative-input candidate is also numerically qualified,
but regresses ordinary decode at every measured context (2K27.9757→27.7392
tok/s). It remains OFF. The [three-arm comparison](evidence/q2-ar-prefill-recovery-20261019/r31-ar-q8-shared-normal/REPORT.md)
separates eight-wave grouping from input reuse; selected-launch attribution
locates both added costs in the reached Q8 kernels. MTP remains paused.
The following [register-row AR comparison](evidence/q2-ar-prefill-recovery-20261019/r35b-ar-q8-register-normal/REPORT.md)
also retains native:2K27.9320 native versus27.8963/27.7437 tok/s for2/4outputs
per wave. Complete-array numerical checks and actual launch attribution pass,
but fewer load instructions yield no throughput gain. Both variants stay OFF.
A separate plain SSM-output tile also passes full numerical qualification,
but its [R40 model comparison](evidence/q2-ar-prefill-recovery-20261019/r40-prefill-output-normal/REPORT.md)
regresses2K prefill1588.373→1578.326tok/s and all4–8K cells. R41 verifies
36 selected prefill-only calls and target cost69.576→77.011ms. It remains OFF.
Confirmed small improvements have no minimum percentage for admission;
context-specific positive signals remain eligible for scoped confirmation.
The automatic singleton Q8 lookahead now uses depth10 in its existing
K2560/M16384-or13312 AR envelope. The [balanced current-product comparison](evidence/q2-ar-prefill-recovery-20261019/r51-ar-lookahead-balanced-normal/REPORT.md)
retains AR gains of0.092/0.111/0.130% at4K/6K/8K and an inconclusive2K result.
All numerical/output witnesses pass; prefill variability remains an open guard,
with every slow sample retained. No prefill gain is attributed to this change.
The [current-native planar vocabulary component](evidence/q2-ar-prefill-recovery-20261019/r54-planar-vocabulary-ordered/REPORT.md)
passes complete-output/FP64 checks and reduces component latency2.260% in6/6
pairs. The [R76 original-model comparison](evidence/q2-ar-prefill-recovery-20261019/r76-planar-model-balanced/REPORT.md)
now measures0.317–0.387% AR gains through8K in all16 adjacent pairs; prefill is
mixed. R77b selects the mirror only for ordinary decode and keeps native
final-prefill logits. R78 verifies the C1 phase dispatch; the [R79 final-build
comparison](evidence/q2-ar-prefill-recovery-20261019/r79-planar-decode-balanced/REPORT.md)
retains small AR gains of0.090–0.300% through8K. The8K PP increase is observed
but not attributed to the unchanged prefill path. One immutable675430400-byte
mirror is counted per supported model. Optimization is paused for original
Terminal Bench Mini; a matched corpus-walk through256K is requested afterward.
Multi-session singleton fallback remains outside this C1 qualification.
The [floating-path experiments](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/README.md)
implement and numerically qualify GDN window8 and HC norm/next-injection fusion.
GDN8 remains OFF; HC's later unprofiled confirmation admits the scoped AR
prefill default described above. The separate [lossless planar SSM trial](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-PLANAR.md)
passes exact-output checks but adds2.455% complete-operator latency. It is
excluded from production compilation. The final default-build corpus walk
records1636.463PP/27.976TG at2K; this is a delivery check, not a new gain claim.
The [target-cost audit](evidence/q2-ar-prefill-recovery-20261019/r55-dominant-cost-audit/REPORT.md)
keeps priority on the much larger prefill and ordinary-AR deficits.
The [refactoring roadmap](docs/development/REFACTORING-ROADMAP-2026-10-14.md)
tracks the remaining common engine, HTTP, state and numerical-selection work.
The C17 Qwen text tokenizer owns vocabulary, byte-BPE, literal prompt segments,
token text and stop/control metadata. It shares ranked BPE with GLM and is
selected by default in new ICU/native-chat configurations. The original-model
text/tool-history, reasoning-close and MTP comparison preserves bench/server
IDs and finish behavior. Selected Vision prompt assembly is C17-owned, while
the provider Prompt wrapper and private Gufo Model/Session ownership remain
transitional; this is not complete Gufo retirement.
Selected Qwen sessions now borrow that same C17 stop-token decision during
decode; the standalone provider retains its native fallback. The transitional
Model skips its duplicate C++ tokenizer when all C17 text methods are supplied;
standalone callers still construct the original tokenizer. Model/Session and
numerical forward ownership remain transitional.
The selected Qwen isolated-batch admission and failure decisions now use C17;
the C17 controller also walks active peers in request order and fixes the
common model only after a peer passes its live cancellation check. Provider
callbacks still read session facts and perform unchanged numerical work.
For decode batches, C17 freezes included rows and logit offsets before the
forward; the provider borrows that plan for the same HIP call and results.
The physical MTP batch-width and per-session draft-length/acceptance controllers
also run in C17. The selected Qwen neural mode still overrides the native
Gufo policy with DS4 short cycles; imported device leaves do not establish
complete predictor/controller/state equivalence. The [circuit and full-model
wave audit](docs/development/MTP-GUFO-COMPATIBILITY-2026-10-18.md#whole-execution-circuit-re-audit--r182r183-october19)
records the concrete missing paths and measured specialization priorities.
C17 orders selected batched MTP head/body rounds and checks
post-head cancellation. C17 resource slots now own the selected Qwen native
session, executor and device-model close/destruction lifetimes, including
failed-close retry; C++ borrows typed views for unchanged numerical calls.
The optimized Qwen model also borrows trunk and MTP weight-binding wrappers
from C17 resource slots. GGUF catalog and tensor metadata were already C17;
the weight-wrapper change affects their retirement order, not tensor values.
Proposal sampling, GPU forward/MTP work and the outer provider Model/Session
objects remain transitional.
The selected LIE adapter's Qwen session now borrows its model under the C17
model-root loan; standalone Gufo sessions keep their own `shared_ptr` pin.
The selected adapter's outer-model holder is also owned by a C17 resource
slot before load; the adapter borrows `Model*`, retires reactive preparation
before model close and retains failed closes for retry.
Its published sequence now similarly lends a slot-owned session holder to
construction and borrows `Session*` until checked close, before returning the
model-root loan. A partial session stays attached when construction fails.
This does not retire the provider Model or Session classes.
The selected vision image path uses C17 for PNG/JPEG RGB8 decoding, EXIF
orientation, and image-aware Qwen prompt rendering with image offsets and a
stable-prefix boundary. The C17 request scope owns physical token IDs,
ordered image grids, resized RGB8 and cache identities. The optimized
provider borrows request views; its prepared prompt and numerical consumer
remain transitional. The C17 Vision input owner retains the committed grid
layout for restoration and snapshots; snapshot bytes stay unchanged.
Flash-Next native and compact snapshot grids are decoded by C17 without a
temporary provider layout allocation. Compact GPU payload lifetime and restore
remain transitional.
The selected Qwen model's load-stage order and first-error stop now belong to
C17; the reader, vision, tokenizer and GPU operations still use provider leaves.
Phase E is transferring Qwen numerical boundaries without changing their
algorithms. The owned SmallGemm/HC HIP extraction has passed130 original-kernel
bit-parity cases, including graph replay. A separate original Qwen C1 witness
preserves all IDs against the saved control and exposes the same40-entry Dense
plan through bench and HTTP. Wider operator retirement remains under
qualification; these checks establish no model quality or throughput result.
The selected request sampler now stores its mutable history, DRY, grammar and
draw state, adjusts reporting logits, routes full-row sampling and supplies the
reached MTP proposal-verification RNG under one C17 owner. Selected Qwen
decode, batch and MTP calls use a LIE request adapter over that owner; Gufo
still supplies immutable configuration, grammar masks and numerical sampling
leaves. Generic Gufo callers and the format-only Qwen path retain the provider
sampler. This host-checked transfer is not an original-model or performance
qualification.
The selected post-forward Qwen decode commit now publishes host tokens,
statistics and draft length through C17; proposal verification, rollback and
device execution still run through the transitional Session/provider path.
The next owned HIP boundary covers activation narrowing/widening, SiLU,
SwiGLU and sigmoid multiplication.252 original-kernel bit/tail checks and a
separate original Qwen bench/HTTP C1 comparison pass; fused and recurrent
operators and model/session ownership remain transitional.
Qwen's Q8 activation layout, launch shape and scratch-cache identity policy
are also owned C17, with preserved GPU quantization/SwiGLU kernels.168 bit/tail
cases and original C1/C2/reactive checks pass. Scratch arenas and the remaining
model executor still have transitional ownership.
The selected dense Q8 WMMA, HC down and shared gate/up kernels also use owned
HIP source and a C17 launch plan.114 GPU cases with171 exact-bit reports and
an original bench/HTTP C1/C2/reactive witness pass, including a1025-token C1
comparison. The remaining operator/model owners stay in phase E;
these functional checks establish no throughput or broad quality result.
The shared F16 ordinary/fused projection template and its HC/SSM/RoPE
helpers now use owned HIP and a C17 geometry/device-view contract.150-case
GPU qualification and original bench/server C1/C2/reactive witnesses pass.
The preserved failed first fixture led to distinct HC projection/inject thread
counts. BLAS/Lt handles and the exact-shape plan cache now use a common C17
resource owner and a private ROCm bridge; the fixed HC BK256 body is owned HIP.
Checked close retains failed resources for retry. Final model-root ownership
and its legacy destructor failure policy remain open; numerical RoPE checks
do not qualify the complete vision pipeline.
Q8 vector projections and shared Q8_1 row quantization also use owned HIP
and C17 layout/launch policy.252 component cases cover gated, token-wave,
integer-WMMA, HC, padding and strided routed inputs with exact bit parity.
This preserves the selected algorithms; scratch/graph/model owners remain
transitional and these checks establish no throughput result.
The next HC launch/state extraction builds locally and passes focused CPU/
sanitizer checks. Its GPU and original-model acceptance are pending; the
accepted Q8 vector products above remain the qualified checkpoint.
Attention preparation, F32-query/F16-key indexer and scalar/WMMA attention
also have owned HIP modules and C17 launch policy. Local source/geometry,
sanitizer and common bench/server link checks pass; GPU/model qualification
is deferred until the phase E implementation is complete.
PLE convolution/injection and GDN recurrent kernels now also use owned HIP
and C17 launch/rollback descriptors.2,620 host comparisons preserve original
launch order, batched layouts and snapshot rules; local builds and seven
normal/sanitizer checks pass. GPU/state/graph/model acceptance remains deferred
to final E qualification. Model/session/root allocation remains transitional.
Routed IQ2/Q2/Q4/Q5/Q8 expert kernels, scaled/packed activation paths and
compaction also have owned HIP with C17 format/launch policy.10,863 host-only
original/actual-dispatch comparisons and eight normal/sanitizer tests pass;
both products build. Arithmetic/route/tail/graph/model GPU qualification remains
pending at the final E gate, alongside the remaining model/root dependencies.
Embedding/grouped RMS, router/MoE epilogues and MTP hidden operations also use
owned HIP/C17 launch contracts. Generic argmax/gather/top-64 selection now has
a model-neutral C17 candidate layout and pass planner. Local original-dispatch,
sanitizer and product-build checks establish source integration only; final E
GPU/model qualification and Model/Session/MMQ retirement remain open.
The pinned [MTP device inventory](docs/development/MTP-GUFO-COMPATIBILITY-2026-10-18.md)
now includes all thirteen hidden/embedding, selection and reduced-vocabulary
leaves plus fourteen shared sampling/speculative leaves. All27 have owned HIP
bodies and C/HIP launch bindings. R153 provider and R154 bench/server/capture
builds pass; every reviewed kernel has a defined symbol in all three products.
The shared provider entrypoints forward into the owned C ABI. Its legacy
workspace allocator remains isolated adapter debt.

The thirteen dedicated leaves previously passed472 fixed-operand GPU cases and
612 expected launches. The shared extraction now also passes996 fixed-operand GPU cases and5346
reference/owned launches. The connected FP64 penalized verification caller
now also passes eight original-Q2 AR/MTP greedy jobs with matching128 IDs
and observed neutral/penalized launches. Full sampled/resume/C2/cancellation
and performance admission of the combined changes remain open. Source migration
and linkage therefore do not establish complete runtime or state acceptance.
The current HC verifier candidate shares F16 weight reads across two to eight
F32 rows through C17 admission and the shared executor. Its numerical templates
preserve the original arithmetic. A fixture linked to the actual provider
objects passes420 cases,1120 full-output comparisons and14 graph comparisons.
Matched core corpus walks use PP2048/TG128 at2K/4K/6K/8K. Normal MTP measures
30.878/32.076/30.673/29.709tok/s; the corresponding parent measures
30.915/31.637/30.039/29.703. The small2K decrease is retained. Repetitive MTP
measures94.477/94.795/94.765/94.760tok/s versus83.495/83.777/83.678/83.731,
about13.2% higher, with prefill within0.09%. All48 model jobs preserve the128
retained AR output IDs. These results do not establish the35/116 targets,
task quality or full sampled/state acceptance. A separate matched trace verifies
the selected HC launches: target HC time falls295.622→135.357ms, and family
deltas plus gaps reconcile the device span. See [progress](docs/PROGRESS.md).
The subsequent router candidate also reuses existing F16 projections across
verifier rows2..8, preserving the per-row top-k/shared expert path. Exact
product-module fixtures pass84 cases/seven graph cases.48 matched normal and
repetitive core jobs retain128 AR output IDs: normal MTP31.354/32.690/31.288/
30.161tok/s and repetitive99.696/100.026/100.014/100.000tok/s at2/4/6/8K.
The isolated gains are1.35–1.96% and5.45–5.51%; small negative prefill deltas
up to0.289% remain recorded. A separate profile verifies router6144→816calls
and90.317→28.939ms. This candidate remains opt-in; full performance targets,
sampled/state and task-quality gates remain open. See the
[implementation and qualification report](evidence/refactor-e09-v-mtp-corpus-20261018/r234-router-rows-candidate/REPORT.md).
The shared Q8 verifier chain is subsequently grouped across2..8 rows using
its original kernels. An exact-product whole-chain fixture passes84 cases and
21 changed-operand graph replays. Matched48-job core walks measure normal MTP
31.957/33.518/32.094/30.714tok/s and repetitive107.455/107.736/107.799/
107.738tok/s, with all128 retained AR IDs identical. Relative gains are
1.84–2.60% and7.61–7.95%; small PP decreases and AR4K variation are retained.
Separate profiles verify the selected grouped launches. Global defaults and
broader acceptance remain unchanged; see the [shared Q8 qualification](evidence/refactor-e09-v-mtp-corpus-20261018/r240-shared-q8-candidate/REPORT.md).
The subsequent top-k caller groups the original independent blocks for the
actual top-10 model. Matched core walks measure normal MTP
32.138/33.835/32.423/30.959tok/s and repetitive110.772/111.133/111.052/
111.006tok/s at2/4/6/8K. All128 AR witness IDs match. The separate trace
verifies6144→816 top-k launches and33.951→4.741ms; prefill declines and AR6K
variation remain recorded. Only the isolated greedy C1 gate closes; global
defaults and broader gates stay open. The initial incorrect top-8 admission
is retained as a rejected integration attempt in the
[top-k qualification](evidence/refactor-e09-v-mtp-corpus-20261018/r245b-topk10-rows-candidate/REPORT.md).
The owner has now paused further MTP work and resumed original Qwen Q2 prefill
and ordinary AR optimization. Two fresh AR corpus-walk traces pass eight model
jobs and retained output-ID checks. The [current attribution](evidence/q2-ar-prefill-recovery-20261019/r1-current-profile/REPORT.md)
separates measured kernel costs and the retained unprofiled baseline. The
[first SSM output-tile experiment](evidence/q2-ar-prefill-recovery-20261019/r6-ssm-tile-normal/REPORT.md)
passes exact-product numerical checks but regresses measured prefill, so it
stays OFF. The subsequent [Q8 AR workgroup-geometry comparison](evidence/q2-ar-prefill-recovery-20261019/r9-ar-q8-row-waves-normal/REPORT.md)
also regresses slightly despite complete numerical parity, so both candidates
remain OFF. The [encoded-load lookahead test](evidence/q2-ar-prefill-recovery-20261019/r13-ar-q8-lookahead-normal/REPORT.md)
also completes with exact numerical parity and verified launches, initially
without a stable overall AR gain. Current-parent confirmation R42/R46/R51
subsequently retains depth10 as described above; depth2 stays OFF.
Prefill/AR targets remain open.
The routed vector decoder also uses owned six-format HIP dots/grouping,
fixed-Q2 down and wave64 grouped kernels, with C17 launch/scratch contracts.
13,736 host dispatch/scratch comparisons and ten normal/sanitizer checks pass;
both products build. GPU arithmetic/graph/model acceptance is deferred; final
Model/Session ownership remains open. Shared MMQ and arena preparation follows
below; neither source extraction alone completes GPU qualification.
Expert route maps and their per-executor state now also belong to C17. Typed
MMQ calls carry their own row/column limits, replacing two process-global hints.
Original map/host-call comparisons and sanitizer checks pass; final E GPU/model
qualification remains pending.
MMQ shared-memory layout now has one C17 implementation consumed by Qwen and
GLM. Qwen's original tile-width and tiled/stream-K grid policy also uses C17
plans. MMQ numerical bodies now share an owned HIP module. Temporary arena and
LIFO metadata use one explicit C17 owner per Qwen Executor, replacing the global
context registry. HIP glue retains the original allocation/drain sequence;
GLM retains its existing C17 fixed workspaces. Source/allocation/sanitizer checks
are preparation only. Final model/session/graph ownership and checked retirement
remain open; compilation does not qualify GPU execution.
Shape warmup, captured/executable graph handles and retirement now also have
a model-neutral C17 owner. Qwen keeps the original eager/capture/replay order;
checked rollback and vision invalidation retain failed handles. CPU event and
sanitizer checks and both client builds pass; final model/session/allocation
roots and GPU/vision qualification remain open.
The identical Qwen/GLM MMQ matrix-fragment implementation also has one owned
HIP header. Private adapter aliases preserve the numerical consumers; final
GPU arithmetic and graph qualification remains part of E.
Twenty-two identical packed-word unpack/dot helpers now also share one HIP
module across Qwen/GLM MMQ and the owned vector ports. Both GLM IQ2 rounding
variants are preserved; compiler/source checks do not qualify GPU arithmetic.
The MMQ activation quantizer and its D4/DS4/D2S6 packed layouts also share one
owned HIP implementation, with original launch geometry and rounding preserved.
Final numerical and graph acceptance remains pending.
Encoded HIP weight layouts and codebooks now also have shared owners. Qwen and
GLM use the same declarations and table bytes through private aliases; no
additional model format is admitted by this refactoring.
Common HIP reductions/scalar helpers and23 compiled format geometries now also
have shared owners. C17 prepares constant-division metadata; HIP types remain
inside the adapter. Source/compiler/host checks pass; final E GPU/model and
performance acceptance remains pending.
The22 encoded-format dot wrappers and Q4 fragment now share one owned HIP
module, also reused by existing Qwen vector ports. Base and ordered IQ2 keep
separate arithmetic paths. Full MMQ numerical templates are shared as well;
runtime retirement and final numerical qualification remain open.
The GLM index selector has a C17 strategy resolver consumed by its HIP
launcher. Ordinary GLM matrix routes are also resolved once from admitted
GGUF tensor types at session open; broader kernel selection and model-path
qualification remain in that roadmap. The same planner selects the existing
specialized mHC and KDA low-rank decode projections. One C17 catalog builder
now supplies the session's immutable role/phase selections.
The GLM provider also publishes that admitted matrix plan through a tagged
snapshot copied by the shared core; bench and server can inspect the same
selection without calling the provider from client threads. The snapshot is
static selection evidence, not a GPU launch trace. The direct core bench
includes it in `core_ready`; the management listener exposes it at
`/actuator/llm/kernel-plan` through one shared JSON projection.
The server and canonical core bench now share an explicit
[model-profile loader](docs/guides/MODEL-CONFIG.md); no profile is loaded by
default.
Both clients also treat a provider model-close error reported by the stopped
core as a failed process exit; the native core bench records a failed terminal.
The direct core bench accepts `--chat-file` for OpenAI text/tool Chat requests
and data-URL images with an admitted vision model.
It uses the server's C parser, Chat-to-core conversion and multi-choice
admission for `n=2..8`, with a reproducible seed required for sampling.
Reports identify this single-request cohort
separately from independent `--users` and from raw text or physical tokens.
Chat `max_tokens` must fit the configured generation ceiling, as on the server.
Only an explicit `--tg` overrides that shared ceiling. The synthetic
bench/server contract compares physical prompt IDs, output IDs, finish and
retirement for text, choices, tool history, reasoning and image mapping;
original-model feature parity remains separately tracked in the roadmap.
Bounded [original-weight client checks](docs/development/validation/refactor-original-client-parity-2026-10-15.json)
now match physical/output IDs and retirement for Qwen C1/n=2 and GLM C1.
The [current feature suite](docs/development/validation/refactor-original-features-2026-10-15.json)
also matches bounded Qwen RAM/C2/MTP/image and GLM embedded-MTP client paths;
durable restart, combined MTP/vision and broader qualification remain open.
The shared [state/cache contract](docs/reference/STATE.md) keeps generic
storage independent from Qwen payload interpretation; the GLM provider
explicitly refuses unsupported prefix-state caching.
OpenAI model list and detail responses share one protocol projection.
Stored-response objects, tool-call JSON, request options and live JSON/SSE
decoration now share a dedicated OpenAI wire module; libuv transport stays in
the server.
The optional OpenAI steering extension has a separate request and record
module, including plan validation and the retained-choice control endpoint.
The shared core retains compatible inactive GPU sessions, including a single
resident slot. It matches physical history before RAM/SSD lookup and feeds only
the new suffix. Live residency is separate from optional host/disk checkpoints;
zero RAM cache does not mean zero resident device state. The current provider
binding supports plain Qwen AR; unqualified feature/provider combinations keep
the fresh-sequence path. See the [session contract](docs/reference/STATE.md#resident-gpu-sessions).
The owner-fork session/origin headers and `--kv-cache-priority` extension have
been withdrawn at the owner's request. No application header assigns a slot.

The [HTTP event ownership contract](docs/development/HTTP-REQUEST-LIFECYCLE.md)
keeps one event-loan and cancellation transition for Chat and Responses while
the core retains output-credit policy.
The retained steering route lends a typed, stack-only request view to its
handler; libuv connection and record ownership remain with the HTTP transport.
The configured `--request-timeout-ms` budget applies separately to HTTP receipt
and complete-request execution. Progressing uploads can exceed five seconds;
an expired incomplete request returns HTTP408 with a structured phase/time/
byte-count diagnostic. Pending writes retain their event loans through closure.
See the [deadline contract](docs/reference/ABI.md#http-receipt-and-execution-deadlines--october-23-2026)
and [independent CPU qualification](docs/development/validation/http-deadlines-core-integration-2026-10-23.json).
Actuator telemetry registration and projection are isolated from the HTTP
transport in a C17 module. That module also owns HTTP metric handles and
worker observation counters; the transport reports request and lifecycle
events through a narrow borrowed view that does not expose libuv connections.
Bench and server share the core's
[queue pickup and executor timing](docs/reference/HTTP.md#per-request-executor-timings)
snapshot; queue pickup is separate from prefill and decode work.
For fixed-continuation quality diagnostics, `synapse-lie-bench --suite score
--help` describes teacher-forced scoring through the shared executor. It reports
raw-token NLL and conditional perplexity, separately from throughput. See the
SP16 scoring note in [DGX Spark](docs/DGX-SPARK.md).

The December 16 Spark service runs the shared C17/CUDA executor at
`http://192.168.5.156:8000/v1` with model `qwen3.8-flash-next-lie`.
The original Q2 profile admits up to eight sequences, with a configured
262,144-token context and a 32,768-token output limit. Use greedy sampling
(omit temperature or set it to zero). This profile disables cross-request
KV retention. Each active generation still has its own KV state.
[Serving checks and limits](docs/PROGRESS.md#december-16--spark-q2-serving-at-eight-slots).
At 12:42 UTC on December 16, 19 completed requests averaged 1,628.23
computed prompt tokens/s over executor prefill time. The eight-slot build
uses generic QSA even with a single active prompt. The earlier deep QSA
results above apply to the single-slot configuration.
[Serial prefill qualification](docs/DGX-SPARK.md#serial-prefill-with-multiple-state-slots).

Synapse LIE is a local GPU inference engine with an OpenAI-compatible HTTP API
and a command-line benchmark tool. Its shared C17 core manages reactive
scheduling, concurrent requests, cancellation, metrics and prompt caching.
At eight users the default policy assigns one prompt at a time, including
the suffix of a partial cache hit. The owner keeps its turn across
asynchronous waits. Up to eight eligible sequences can decode together.
With the default cold-exclusive scheduler, a cold prompt runs through all
its chunks after the current decode batch drains. Ready generations resume
between cold prompts. A validated partial hit takes its own prefill turn
without pausing decode. The [scheduler contract](docs/reference/ABI.md#scheduling-and-trace-abi-1)
also describes FAIR, SWEEP and the diagnostic traces.
The current numerical backend is an embedded Gufo adapter using C++ and HIP,
with owned [C17 sampling, grammar and schema components](docs/development/C17-SAMPLING.md),
a [native C17 Qwen text renderer](docs/guides/USAGE.md#chat-template), and
[C17 n-gram row preparation](docs/reference/ABI.md#row-preparation-abi-1) with bounded staging.
The [owner readiness contract](docs/reference/ABI.md#owner-preparation-abi-3)
binds Qwen row preparation and bounded next-chunk prefetch to the core.
CPU checks pass; original-model GPU qualification remains pending.
Model modules declare their [reasoning format](docs/reference/ABI.md#model-declared-reasoning-format)
for the shared parser and complete forced-close path. The C17 text path keeps
literal message content separate from model control tokens, including cache reuse.
The [native tool grammar compiler](docs/reference/ABI.md#native-tool-grammar-construction)
now shares format selection between the core, prompt renderer and sampler.
Supported strict tools use native calls; other supported schemas retain JSON
constraints. [Schema limits](docs/reference/ABI.md#shared-tool-format-policy-abi-1)
apply consistently to direct-core clients, rendering and sampling.
This integration passes CPU checks; original-model qualification remains pending.
Tool parsing preserves literal tags inside quoted JSON arguments, including streaming.
Gufo still owns model execution and controller state. The current
[backend roadmap](docs/BACKEND.md#current-roadmap) covers executor ownership,
reactive prefetch, upstream improvements and the remaining qualification.

The shared core offers opt-in SSD expert streaming for providers that
implement the region API. Server and the core benchmark suites use the
same admission and cache owner. The DeepSeek V4.1 provider is selected
with `LIE_DEEPSEEK41_RUNTIME=ON` and uses `--ssd-streaming` in both clients.
Short original-weight bench and HTTP inference passed on AMD Strix Halo.
[DeepSeek V4.1 integration](docs/development/DEEPSEEK-V4.1-KERNEL-INTAKE.md).

**Development status:** text inference is tested with Qwen3.8 Flash Next
(Unsloth UD-Q4_K_XL) on AMD Strix Halo (`gfx1151`) and Strix Point (`gfx1150`).
The Antirez Q4 export passed the Strix Halo core bench and HTTP smoke.
The qualified PP2048 MXFP4 down path uses four rows per wave and the
original Q8_1 activations. The separate F16 MXFP4 route stays opt-in.
[Antirez Q4 results](docs/PROGRESS.md#november-26--exact-mxfp4-prefill-on-antirez-qwen-q4).
The `LIE_QWEN_MXFP4_MMQ_DIAGNOSTIC` build option selects an experimental
gfx1151 prefill projection for the original Q4 geometry. It uses the
existing Q4 gate and up stages and the half-rounded Q8_1 scale in the
matrix tile layout. The diagnostic build uses a distinct prefix-cache
numerical identity.
[MXFP4 matrix prefill results](docs/PROGRESS.md#november-26--antirez-qwen-q4-mxfp4-matrix-prefill).
The shared Qwen build profile also supports the opt-in
`LIE_QWEN_Q4_MXFP4_WIDE_DOWN=1` route. With WMMA attention,
`LIE_QWEN_Q4_WIDE_MIXED_TILES=1` adds the shared 128/64-token expert map
at PP2048. The original Q4 measured 1462.731 prefill and 25.990 AR
decode tok/s at C1. The mixed tiles reproduce the wide output IDs in
that comparison. The wide route still needs quality qualification
against the reference.
With those options, `LIE_QWEN_Q4_WIDE_PAIR=1` selects the
Gufo-derived paired Q4_K gate/up kernel on gfx1151 for the same original
expert shape. It measured 1467.944 tok/s at PP2048 (+0.62% versus its
matched control), with identical generated IDs for the four requests.
On gfx1151, `LIE_QWEN_GDN_PREFILL_FUSED=1` selects the shared
Gufo-derived GDN prefill fusion for convolved 16-key-head/48-value-head
F16 output. Its original Q4 PP2048 check measured 1498.540 tok/s
(+1.73% versus its matched control), with identical generated IDs.
[Gufo GDN prefill fusion results](docs/PROGRESS.md#november-26--gufo-gdn-prefill-fusion-on-original-q4).
The same HIP executable reaches the shared Q2/Q4 attention, GDN and
dense kernels. The original Q4 has Q4_K gate/up and MXFP4 down
projections and a separate F32 MoE reduction by default. With the
packed HC panel and both MXFP4 wide options, `LIE_QWEN_Q4_DEFER_RESIDUAL=1`
lets the first 2048-token chunk defer the F32 attention residual and finish
it with the F32 MoE reduction. When the next layer has the half down chain
and the raw F16 mixer, this path keeps the half norm and reconstructs the
F32 norm in the shared normalized-view mixer. The MoE reduction prepares
the next layer's F32 injection partials on the same stream when its
projection matches the fused shape.
The comparison uses ordinary C1 AR prefill with prefix cache off.
[Deferred Q4 residual comparison](docs/PROGRESS.md#original-q4-single-chunk-comparison).
The selected MXFP4 wide down path specializes the C17-validated
M2560/K640 shape at both tile widths. Its paired original-model
trace measured 181.425 to 173.604 ms for the projection. Whole
prefill throughput was within the run spread, with identical output IDs.
[Fixed MXFP4 geometry results](docs/PROGRESS.md#fixed-mk-for-mxfp4-wide-down).
[Exact post-MoE normalization results](docs/PROGRESS.md#november-26--exact-deferred-post-moe-normalization-for-q4).
[Q4 shared prefill results](docs/PROGRESS.md#november-26--antirez-qwen-q4-shared-prefill-build-profile).
The same executable measured 1035.314 tok/s with default dispatch and
1553.536 tok/s with the five Q4 and GDN options above. The two arms
produced different output IDs. The optimized profile remains opt-in.
[Matched Q4 dispatch comparison](docs/PROGRESS.md#default-and-selected-q4-dispatch-on-the-same-executable).
Within that profile, MXFP4 down now uses one E8M0 scale per matrix lane
and preserves the F32 output. Two original-model comparisons measured
1548.458 to 1556.044 prefill tok/s pooled, with identical generated IDs
between the two wide kernel implementations.
[MXFP4 row-scale results](docs/PROGRESS.md#mxfp4-down-with-one-e8m0-scale-per-lane).
The integrated PP2048 C1 comparison measured 1539.242 tok/s for original
Q2 and 1559.091 tok/s for original Q4 with that profile. Separate GPU
traces verify identical launch signatures for WMMA attention, SSM
Grid4 and fused GDN across the two models.
[Integrated dispatch and timings](docs/PROGRESS.md#shared-dispatch-on-the-integrated-q2-and-q4-build).
The paired Q4_K route now specializes the admitted M640/K2560 geometry.
With the same integrated profile, the matched original-Q4 comparison
improved PP2048 from 1555.533 to 1567.969 tok/s with identical output IDs.
The later diagnostic composition of the GDN-to-SSM handoff, HC dimensions
and MXFP4 down barriers measured 1586.991 prefill and 26.0035 AR decode
tok/s on the original Q4 at C1 PP2048/TG128 with prefix cache off. It
reproduced the same 128 output IDs in every request.
[Composed Q4 measurement](docs/PROGRESS.md#composed-q4-prefill-and-observed-expert-counts).
An isolated expert-major gate/up launch later raised the measured
Q4 prefill from 1583.579 to 1598.330 tok/s at the same C1 geometry,
with the same generated IDs and the existing MXFP4 down kernels.
[Isolated gate/up comparison](docs/PROGRESS.md#expert-major-gateup-with-the-existing-mxfp4-down).
The tracked C17/HIP route reproduces the gain in the composed
profile and measures 1595.131 tok/s at C1 PP2048/TG128.
[Tracked gate/up comparison](docs/PROGRESS.md#tracked-c17-and-hip-gateup-integration).
The CMake-built provider measured 1581.386 prefill tok/s with
expert-major gate/up in the selected Q4 wide profile (+0.754%).
The first ordinary 2048-token prefill chunk selects this gate/up
schedule automatically within that profile on gfx1151. Full continuations
at prefixes 2,048, 4,096 and 6,144 also use it.
[Standard provider comparison](docs/PROGRESS.md#expert-major-gateup-on-the-standard-q4-provider).
[Continuation gate/up comparison](docs/PROGRESS.md#keep-mixed-width-gateup-on-continued-q4-prefill).
The internal `LIE_DIAG_Q4_MIXED_SHORT_TAIL=1` override uses a
32-token gate/up body for short tails while keeping the original
64-token descriptor stride. On the original Q4, the private image
measured 1598.410 prefill tok/s and the integrated override measured
1583.396 tok/s. Both reproduced the same generated IDs.
[Original short-tail comparison](docs/PROGRESS.md#original-q4-short-tail-gateup-comparison).
[Integrated short-tail comparison](docs/PROGRESS.md#tracked-short-tail-gateup-in-the-wide-q4-profile).
[Fixed gate/up results](docs/PROGRESS.md#fixed-mk-and-packed-fragment-exchange-for-paired-q4_k-gateup).
The gfx1151 fused-GDN profile also selects Panel16 for full, aligned
Q2 AR chunks through 32K. The initial comparison measures 1780.674
prefill tok/s at 2K and 1644.078 tok/s at 8K. The late continuation
measures 1551.173 prefill tok/s at 32K, up 1.42%, with identical
full-logit hashes and generated IDs. Set `LIE_DIAG_QWEN_LATE_GDN_PANEL16=0`
to restore the 8K boundary or `LIE_DIAG_QWEN_Q2_GDN_PANEL16=0` to use
the original Q2 recurrence for every chunk.
The gfx1151 guarded Q2 batch decoder also combines original Rows4
expert-down launches across target rows. The C8 comparison measures
91.25 AR and 88.16 MTP aggregate decode tok/s with exact output IDs.
Use `LIE_DIAG_QWEN_BATCH_Q2_DOWN_ROWS=0` to compare scalar submission.
Within the gfx1151 guarded Q4 AR batch route, ordered Q4_K gate/up
and MXFP4 down group the routed slots across two to eight decode rows.
Each row retains its router, shared expert and epilogue. At C8 and 8K,
ordered gate/up increases aggregate decode from 68.29 to 72.34 tok/s
with grouped down in both arms. Projection checks match bit for bit
and all generated IDs match. `LIE_DIAG_QWEN_Q4_NARROW_GROUPED_GATE=0`
selects scalar gate/up. `LIE_DIAG_QWEN_Q4_NARROW_VECTOR_DOWN=0`
restores scalar routed submission for that geometry.
At capacity 262,273 the gfx1151 Q4 C1 planner automatically selects
the wide profile for aligned 2,048-token chunks ending at or before
8K. At capacity 4,096 only the initial full chunk qualifies.
The [automatic selector](src/models/qwen_moe_vector.c) entered in
`912c8b9ec`. The two late MTP exclusions for Panel16 and deferred HC
were already present in `44d251d5d`.

With the Q4 profile explicitly selected on the gfx1151 tagged-WMMA
provider, GDN/SSM Panel16 and deferred HC remain eligible on ordinary
full AR chunks through 256K. These individual kernel limits do not
extend the [automatic profile](tools/qualification/row-backing/residency/late/profile/README.md).
In the original Q4 cold 256K comparison, Panel16 raises prefill from
1396.89 to 1409.43 tok/s with deferred residual active in both arms.
The F32 attention provider retains the Panel16 limit at 32K.
Use `LIE_DIAG_QWEN_LATE_GDN_PANEL16=0` or
`LIE_DIAG_QWEN_Q4_LATE_RESIDUAL=0` to restore the earlier boundary for
the corresponding path.
[Early continuation qualification](docs/PROGRESS.md#retain-fixed-ssm-gdn-and-hc-in-continued-q4-prefill).
The gfx1151 WMMA bench and server provider selects the compact final
layer automatically under the qualified wide Q4 profile for the initial
2,048-row ordinary prefill. It preserves full K/V and indexer state and
builds the final expert map on the GPU from the last token's ten routed
IDs. Set `LIE_DIAG_QWEN_Q4_COMPACT_FINAL=0` to use the complete final layer
or `LIE_DIAG_Q4_DIRECT_LAST_ROUTE=0` to use the earlier compact route map.
The optional `LIE_QWEN_Q4_DOWN_BM256=1` controls the narrow MXFP4 down tile
independently.
[Automatic compact final-layer qualification](docs/PROGRESS.md#automatic-compact-final-route-in-the-wide-q4-profile).
The same Q4 prefill profile passes the FFN norm to its fixed HC-down
projection in 32-token F16 panels. The paired handoff uses the existing
allocation and applies to the initial full chunk. Set
`LIE_DIAG_Q4_HC_FFN_PANEL32=0` to select row-major input.
[FFN panel qualification](docs/PROGRESS.md#emit-hc-down-f16-panels-directly-from-the-ffn-norm-producer).
For the initial ordinary PP2048 chunk with context capacity 4096,
`LIE_QWEN_Q4_PP2048_EPILOGUES=1` enables the experimental 16-token
BN128 MXFP4 output transpose and register SwiGLU in the shared Q8 pair.
The FFN mixer uses packed-only output when both operands are prepared
and the router and expert bindings match. Set
`LIE_DIAG_QWEN_Q4_PACKED_FFN=0` with the experimental epilogues disabled
to restore F32 output publication.
[Q4 epilogue comparison](docs/PROGRESS.md#compose-the-exact-q4-output-epilogues).
On the same initial Q4 prefill geometry, the selected BN64 and BN128
MXFP4 projections read padded activation columns from the first allocated
row. Padded results are discarded by the original slot map. Set
`LIE_DIAG_QWEN_MXFP4_PAD_ALIAS=0` to restore the nullable reads.
[Matched prefill and decode results](docs/PROGRESS.md#native-pp2048-with-the-two-padding-read-kernels).
With the qualified Plane128 profile selected, the shared provider
chooses packed dense V and the compact terminal tile for the initial
ordinary Q4 PP2048 chunk at context capacity 4096. The original Antirez
Q4 measures 1702.523 prefill and 26.106 AR decode tok/s on Strix Halo
in the C1 core corpus walk with TG128 and prefix reuse off. The preceding
explicit-selection run measured 1702.509 prefill tok/s. Both windows
match full initial/restored logits and generated IDs against ordinary V.
[Repeated Q4 PP2048 comparison](docs/PROGRESS.md#shared-packed-v-on-the-selected-q4-terminal-route).
[DeepSeek V4.1 Flash-1017](docs/development/DEEPSEEK-V4.1-KERNEL-INTAKE.md)
has a native gfx1151 provider linked into bench and server. The model
generated tokens using the original GGUF directly from USB4, including
through Chat Completions and Responses. The PP2048/TG128 comparison
with the pinned DS4 build recorded phase throughput and an output-text
divergence after the first token.
[DeepSeek V4.1 USB4 comparison](docs/PROGRESS.md#november-26--deepseek-v41-original-pp2048tg128-on-usb4).
The stage comparison verified the BF16 query boundary on the original model.
[DeepSeek V4.1 layer comparison](docs/PROGRESS.md#november-26--deepseek-v41-query-b-bf16-before-rope).
The ordered Q8 output projection matches the saved reference outputs
for the tested single and paired inputs.
[DeepSeek V4.1 ordered Q8 and original-model results](docs/PROGRESS.md#november-26--deepseek-v41-ordered-grouped-q8-projection).
Original Q2/IQ2 weights also pass the current Strix Halo
[functional checks](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#current-q2-and-native-walk-qualification--october-8),
including incremental prefill, state restoration and two-user batch output parity.
The complete retained Q2 optimizations are now enabled by default; their
[integration and measured comparison](docs/Q2-MAIN-HANDOFF.md) distinguish the
new runtime from the earlier format-only qualification.
The HTTP server supports native contexts up to 262,144 tokens and up to eight
active sequences.
Explicit [YaRN profiles](docs/guides/CONTEXT.md) extend the configured limit to
1,048,576 tokens. Strix Point completes **1,048,448 physical prefill tokens and
128 output tokens** with the native core bench's explicit fixed-token EOS policy.
The [1M results and reproduction command](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#physical-1m-context-and-fixed-generation)
include prefill, decode, durations and memory. The
[long-context recall protocol](docs/development/protocols/LONG-CONTEXT-RECALL-GPU-PROTOCOL.md)
defines quality checks through 1M. The
[native 8K, 128K and near-256K recall checks](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-recall-8k-128k-and-near-256k)
pass both cold turns at each size on the `90a88455`/r68 runtime. The newer r70
runtime also passes both cold turns with YaRN4 through near-1M physical inputs,
seed 77; [all current-runtime rows](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime)
include prefill, decode and TTFT. Other seeds/profiles,
MTP and matched performance comparisons remain under qualification.
The experimental [long-context sparse WMMA option](docs/guides/BUILD.md)
extends the prefill workspace through 1M; its original-weight correctness and performance
qualification remain pending.
Experimental [MTP](docs/development/MTP.md) and
[vision](docs/development/VISION.md) share model-neutral C core contracts and
can be configured together. Recorded original-weight functional checkpoints
cover HTTP, RAM/SSD checkpoints and reactive cancellation. The integrated
sampler/vision runtime passes the recorded GPU functional checks; quality and
performance gates remain open.
An earlier Qwen Q2 embedded-predictor checkpoint of the exact one-draft verifier
matches AR output IDs at physical 2K and 8K C1/TG64 and matches the saved
scalar AR prefix for two MTP sessions at 2K. That correctness-first route is
slower than AR in the recorded C1 samples; [the limited receipt](docs/development/validation/refactor-e09-v-mtp-exact-q2-2026-10-18.json)
also preserves a separate C2 batched-AR output-drift failure. Serving and wider
qualification remain open.
The newer [Qwen MTP head delivery](docs/development/MTP-GUFO-HEAD-2026-10-18.md)
automatically selects the qualified reduced proposal head with `--mtp`; Qwen
uses its embedded predictor. Its C1 PP2048/TG128 walks preserve all output IDs
through 8K and measure 37.3–37.9 TG tok/s on repetitive inputs, about 33–35%
above matched AR. Sampled correction, RAM restore, C2 and bench/HTTP checks
pass in the recorded scope. Normal 6K/8K decode still trails AR by about 2%;
prompt lookup, wider verification and the full phase-E gates remain open.
The [current refactoring delivery](docs/development/validation/refactor-client-delivery-2026-10-15.json)
adds matched Qwen RAM/SSD restart, C2, MTP, image and joint image/MTP client
witnesses, plus original GLM MTP preservation. Its unchanged-reference Q2
phase-end guard retains IDs/logits and records both rates and variation. These
bounded checks do not retire the Gufo model/session dependency or establish
broad model quality.

The [original-weight OpenAI control gates](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-http-ar-and-mtp-gates)
pass 37 checks in both AR and MTP on Strix Point, including tools, automatic
output budgets and retained Responses lifecycle. The corrected integer validator
also passes [66 additional JSON/SSE checks in each mode](docs/development/validation/output-schema-integer-point-gpu-2026-10-06.json).
The receipts identify the tested runtime and limits. The current runtime also
passes 71 original-weight transition checks in
[AR](docs/development/validation/tool-transitions-ar-point-r5-2026-10-07.json) and
[MTP](docs/development/validation/tool-transitions-mtp-point-r2-2026-10-07.json):
Chat and Responses JSON/streaming, greedy/DS4/filtered sampling, multiple calls,
reversed-result correlation, stored stream replay and invalid-history refusal.
Each run also passes five baseline controls. Wider quality and performance
qualification remain pending.

The unchanged [Terminal Bench Core-19 smoke](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md#terminal-bench-core-19)
passes 1/1 task on Strix Point. The stopped UD-Q4 run has seven passes and two
agent timeouts among nine completed tasks; the Q2 first-task diagnostic finishes
but fails its verifier. See the [failure analysis](docs/development/CORE19-FAILURES.md).
Chat/Responses support reasoning history and configurable output, default
16,384 tokens. The latest original Mini Core-19 Q2 run passes its first two
tasks; the owner stops it during the third, leaving the suite incomplete.
Repeated reasoning and empty answers remain under
[investigation](docs/development/CORE19-FAILURES.md). Shared-core
[diagnostics](docs/guides/USAGE.md#token-loop-diagnostics) report exact repeated
token periods, completion state and prefill call shapes.
An optional shared-core [reasoning budget](docs/guides/USAGE.md#thinking-and-output-limits)
bounds the thought phase and evaluates the model's complete closing separator;
original-weight qualification of the full separator remains pending.

[Build](docs/guides/BUILD.md) · [Usage](docs/guides/USAGE.md) ·
[Benchmarks and graphs](docs/benchmarks/README.md) · [Changelog](CHANGELOG.md)

[Benchmark usage](docs/guides/BENCHMARKS.md) explains each workload, timing scope
and the core report's prefill-dispatch fields.

The current source adds shared executor dispatch snapshots to the public
benchmark, using the kernel diagnostic's formatter and explicit counter lifetime.
The combined CUDA server/bench build and113 synthetic DS4 dense/HC/cohort cases
pass in `evidence/qwen38-ds4-integration-20261014-r18/analysis.json`; original-model
cohort and combined performance acceptance remain open. The candidate defaults
and the frozen `.156` deployment are not changed by these numerical checks.

## Features

- Chat Completions and Responses, with JSON/SSE, multiple choices, token
  probabilities, constrained JSON output and configurable temperature/top-k/top-p/min-p.
  Greedy decoding (`temperature: 0`) is the default.
  Optional [repetition and DRY controls](docs/guides/USAGE.md#repetition-and-dry-penalties)
  use llama.cpp flag names and run in the shared C17 sampler.
  Unsupported top-level request fields are named in `error.param`.
- Stored Responses, conversation continuation and cancellable background jobs;
  history and resource limits live in the shared C core.
- Function calls, incremental arguments and tool results through the standard
  OpenAI protocol; [agent clients](docs/guides/AGENT-CLIENTS.md) can connect
  directly over HTTP. The C17 tool-history path preserves decoded argument
  lengths and raw non-string JSON spelling across parser, core and replay.
- Shared C17 [output events](docs/reference/EVENTS.md) for HTTP and direct clients:
  text, incremental function arguments, validated tool calls and typed turn
  completion, with output credits and cancellation.
- Native GPU decode batching, driven by sequence readiness and output credits.
- Experimental [MTP verified bursts](docs/development/MTP.md),
  with `--mtp` for a model containing its predictor and complete predictor
  checkpoints. Model admission rejects a missing or incompatible predictor.
  Original-weight checkpoint and cancellation checks pass; paired MTP/AR
  measurements are available in the [Strix Point benchmarks](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md).
  Broader quality and replicated performance gates remain open.
- Experimental [vision image inputs](docs/development/VISION.md),
  with explicit model configuration and semantic RAM/SSD cache binding.
  F16/Q8_0 projector weights are decoded once in C for the BF16 GPU encoder.
  MTP and vision can run together through the same core and cache.
  Native core bench accepts Chat image data URLs through the shared HTTP Chat
  parser and records decoded image identity and placement.
  Original-weight image/cache and combined checkpoint checks pass; quality and
  performance qualification remain open. Strix Point direct-core AR and MTP
  vision gates also pass with the copied Q8 projector and exact output IDs.
- Idle live KV sessions are retained inside the `--max-active` device-slot
  budget by default. Serialized RAM snapshots default to automatic sizing from
  complete observed state and available host memory (`--kv-cache-ram-mb auto`).
  [Original-Qwen C1 AR/MTP checks through8K](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/AUTO-RAM-CACHE.md) qualify cold/full/partial reuse.
  Explicit `--kv-cache-ram-mb 0` disables snapshots; optional disk persistence uses `--kv-disk-dir` and
  explicit budgets. RAM, SSD and resident sessions reuse only exact physical token prefixes;
  cache selection never rewrites the prepared prompt. See the shared
  [cache policy](docs/reference/CACHE-DS4-POLICY.md) for historical qualification
  and the current canonical-token invariant.
- The shared HIP model owner selects buffered table I/O automatically for
  qualified gfx1151 BF16/160 rows, preserving other formats and explicit I/O
  requests. [Original-Qwen qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-IO-PRODUCT.md)
  records C1 PP2048/TG128 gains through8K and MTP cold/hot compatibility.
- Fresh Spark builds select the qualified DS4 GDN decode and small-row HC
  writeback paths; prefill retains its separately selected implementation.
  Explicit CMake diagnostic overrides are preserved. See SP16/SP17 in
  [the Spark roadmap](docs/DGX-SPARK.md) for performance and quality scope.
- For exact-token diagnostics, `synapse-lie-bench --prompt-ids FILE` accepts
  whitespace-separated nonnegative vocabulary IDs instead of `--prompt-file`.
  It bypasses tokenization, preserves chat special IDs and labels evidence
  `explicit-token-ids`. The file must cover the requested physical context.
- `synapse-lie-bench` defaults to an [advancing raw-corpus walk](docs/guides/BENCHMARKS.md#corpus-walk-prefill-and-decode-through-context):
  DS4-style context flags, serial prefill and native reactive decode at
  `--concurrency 1..8`. It records separate prefill/decode durations and
  writes validated CSV with `--csv` and exports JSON, CSV, SVG and PNG with
  `--graphs`. The
  legacy `ds4-walk` alias retains its historical C1/natural-EOS contract;
  synthetic C1/C2 fixture results are not GPU performance evidence. Separate
  `--suite corpus-walk-core` walks physical IDs through the shared bench/server
  core for matched AR/MTP checks; it has a distinct measurement contract.
  `--kv-cache-ram-mb 0 --kv-live-session-cache off` disables every reuse tier
  without another policy flag; a cache-OFF walk records full-prefix work at
  each point.
  The shared `core` suite also accepts the thirteen literal
  [`--prompt-type` catalog entries](data/bench/README.md#literal-single-prompt-catalog),
  with per-entry provenance/licenses and actual prompt counts.
  Shared-core sampling controls and optional live prefill progress remain
  available. Its native
  [long-context recall preset](docs/guides/BENCHMARKS.md#long-context-recall-and-continuation)
  records exact retrieval and continuation results.

See the [usage guide](docs/guides/USAGE.md) for API limits and configuration.
It also explains [native steering-bank preparation](docs/guides/USAGE.md#directional-steering)
from paired prompts; original-weight learned quality remains under qualification.

An omitted or null output limit uses the available context up to the engine's
advertised 4,096-token output ceiling. `/v1/models` reports both limits;
explicit positive output budgets remain exact.

## Requirements

| Component | Requirement |
| --- | --- |
| System | Linux, a C17 compiler, Make, Ninja, CMake 3.21 or newer, and pkg-config. |
| C libraries | OpenSSL Crypto, json-c, llhttp, libcurl, libyaml and libpng development files; ICU `uc` and Zstandard for the default configuration. |
| Event loop | **libuv 1.52.1 is included** and linked statically. A system-library option is available. |
| GPU backend | AMD Strix Halo or Strix Point: C++20 and ROCm/HIP libraries. DGX Spark engine build: ARM64, CUDA 13+ and `nvcc`. |

Server, benchmarks and graphs run without Python. Development tests also use
C++20 and Python for in-tree host-fixture generation. The default host build
and tests do not require an upstream Gufo checkout; source compatibility
fixtures are opt-in with `LIE_GUFO_SOURCE_TESTS=ON`.
`libsynapse-core` is not currently linked. Detailed dependencies and build options are in the
[build guide](docs/guides/BUILD.md).

## Build

From a fresh checkout, with the dependencies above installed:

```sh
make strix-halo
```

The programs are in `build/strix-halo/`. Use `make strix-point` for Strix Point;
its programs are in `build/strix-point/`. The command fetches the pinned provider
source, builds the HIP backend and LIE, and reuses a verified provider on repeat
builds. It does not download model weights. See [build instructions](docs/guides/BUILD.md)
for dependencies, advanced options, the Gufo comparison control and CPU tests.
**Spark Q2 quality status (October 13):** the GGUF GDN folded-decay and
head-mapping correction passes40 serial GPU numerical cases and restores
coherent text on four fixed2048-token recipe checks. Task acceptance remains
partial: two answers truncate at512, one contains a reasoning error, and the
copy-quote case omits the memo rewrite. Broad quality, corrected-path matched
performance and shared-Q8 promotion remain open; see the
[qualification evidence](docs/PROGRESS.md#sp16-gdn-correction-passes-cuda-text-coherence-restored--october-13-2026).

The additional DS4 cuBLAS F16/Q8/F32 prefill import is integrated into the
C17 model owner, workspace planner and phase dispatcher as an internal
qualification candidate. CUDA numerical and combined performance acceptance
are pending; its presence is not a new throughput result.

On DGX Spark, `make spark` builds `synapse-lie-server`, the public
`synapse-lie-bench`, its report tool and the separate
`synapse-lie-kernel-bench` diagnostic for SM 12.1 into `build/spark/`. The public
benchmark and HTTP server link the same CUDA executor through the C17 core.
The historical `.156` deployment used an earlier qualified binary. See the
[current qualification notes](docs/DGX-SPARK.md) for availability and scope.
The model's FFN
subgraph includes typed HC readout, routed/shared MoE and grouped HC write-back;
the source now adapts Spark's 16x64 Tensor Core tiles to original IQ2_XXS
gate/up and Q2_K down weights, with fused gate/up and grouped prefill routing.
Q8_0 and wide native F16/F32 projections have Spark-derived Tensor Core
prefetch/split-K paths; BF16 projections share their planned split-K scratch.
The optional adapted Q8 K64 dense-decode profile can be selected with
`make spark SPARK_Q8_K64_DECODE=ON`; it remains off by default pending CUDA
and model qualification.
The TensorFold W8A8 E4M3 dense-prefill route is now selected by default under
a bounded 4096-MiB sidecar budget. It stages original Q8 weights lossily for
eligible prefill calls; guarded and scratch-limited calls retain Q8, and
decode remains Q8. The four-prompt bounded text check found no new observed
task failure, but broad quality remains open. The public SP17 core benchmark
has completed one actual 2048-token corpus prefill and 32 reactive decode
steps. This is a functional check; SP17 production-policy acceptance remains
open. See the [SP17 record](docs/PROGRESS.md#sp17-partial-automatic-defaults-and-public-core-benchmark--october-14-2026).
The [Spark performance roadmap](docs/DGX-SPARK.md#performance-gap-analysis-and-roadmap--2026-10-12)
records the selected-path comparison, dominant expert/layout costs and fixed
implementation steps. FP8's changed generated state can also change measured
TG; its prefill-only dispatch does not establish a decode-kernel regression.
SP02 provides lossless IQ2_XXS/Q2_K expert packing in 32-row GPU operand
tiles with bounded per-layer CUDA sidecars; original tensor views remain
available. SP03 now binds the IQ2 gate/up pair to prefill when admitted with
`--packed-gate-up-prefill on`; its retained qualification used original-IQ2
decode. A fixed-route
CUDA test agrees bit-for-bit and the 8K model trace cuts gate/up GPU time by
44.6%. The extra 20.76 GB and one unexplained slow unprofiled run keep the
candidate opt-in until the integrated default-policy gate. See the
[SP03 record](docs/DGX-SPARK.md#sp03-completed-packed-iq2-gateup-prefill--october-13-2026).
SP04 now binds the lossless Q2_K down tile to prefill with
`--packed-down-prefill on`; its retained qualification used original-Q2_K decode.
The original GGUF down slice passes bitwise/raw/oracle comparison, and a
matched 8K CUDA trace reduces down GPU time by 26.98% over 192 calls.
The 15.85 GB sidecar and single unprofiled 8K comparison keep this selector
opt-in until the integrated default gate. See the
[SP04 record](docs/DGX-SPARK.md#sp04-completed-packed-q2_k-down-prefill--october-13-2026).
SP06 separately selects lossless packed gate/up or down decode with
`--packed-expert-decode off|gate-up|down|both`. The combined SP01–SP06
all-feature 8K/C1/TG256 comparison passes with identical output tokens:
median prefill 887.701→888.194 and decode 8.114→9.120 tok/s. This is an
opt-in 8K result; longer contexts and automatic policy remain SP16/17.
The subsequent [SP01–SP06 correction](docs/DGX-SPARK.md#sp01sp06-correction-review--october-13-2026)
loads a single lossless expert representation when both phases use packed
operands, avoiding 34.10 GiB of duplicate raw GPU weights. Mixed-phase policies
retain their raw fallback. It also fixes actual packed launch capacities,
removes padded decode groups, reuses quantized register fragments and admits
registered fused Q8 projections into the existing opt-in FP8 prefill cache.
Seven ASan/UBSan tests and the complete CUDA fixture pass. Matched 8K/C1,
KV8, TG256 medians improve **887.753→1018.771 PP (+14.76%)** and
**9.107→9.319 TG (+2.33%)**. Sampled CUDA process peak falls76.70→44.43 GiB.
Expanded FP8 prefill changes output tokens; quality/default acceptance remains
open, so this is an end-to-end performance result, not an isolated TG gain.
SP05 sizes expert async stages from the packed IQ2/Q2 bytes and fixes the
shared-Q8 dynamic-memory allocation when packed prefill and shared fusion
run together. On `.158`, a matched 8K all-compatible-feature benchmark keeps
the faster 3/2-stage wide shape: median prefill is 887.49 tok/s for the
SP04 control and 886.69 tok/s for the final policy, with the same 32 output
IDs. The [SP05 record](docs/DGX-SPARK.md#sp05-completed-source-expert-launch-policy--october-13-2026)
includes the enabled options, short-route numerical tests and exact receipts.
SP01 now adds resolved per-trial dispatch/FP8/graph diagnostics and both
PP-only and PP-through-first-sample rates to the direct bench. The
[current 8K CUDA profile](docs/DGX-SPARK.md#sp01-completed--resolved-execution-profile-2026-10-13)
confirms native K32 decode, prefill-only FP8 and stable graph reuse; its
section timings are profiling evidence, separate from throughput benchmarks.
Q8_0/F16 HC up projection and ordered stream mixing now share a Tensor Core
kernel, with an optional intermediate for numerical inspection. A complete
model CUDA trace confirms3,104 native F16 fusion calls and zero separate HC
mixes across two2K/TG16 trials; the checkpoint's original F16 bytes stay intact.
Within-layer HC writeback also produces the next FFN normalization in its
launch. These paths compile/link on DGX Spark with CUDA 13.0.88/SM121;
Five preceding numerical GPU fixtures pass; the expanded HC upmix fixture
also passes18 exact Q8/F16 cases, including M2048 and exceptional source values.
The Q2 runtime also exposes an optional nonblocking single-request sampling
adapter over the shared GPU sampler; complete request penalties, grammar,
logprob and MultiDecoder cohort sampling remain open. TensorFold's request/KV
memory policy and original `Constraint._window` controller are restored as
separate C17 APIs, distinct from text-prefix caching and byte-level grammar.
Their host builds and focused CPU checks pass; XGrammar-enabled and CUDA
acceptance remain pending.
The current model trace confirms Tensor Core paths, cross-CTA split-K,
within-layer write/norm, GDN, QSA, PLE and52 successful decode graph replays.
Runtime ABI7 also supports up to16 independent request States while sharing
the model, workspace and queue; execution remains one slot at a time until
native cohort scheduling is connected.
F32 BM128 now uses two prefetch stages and its pipelined variant executes in
the model. The IQ2 short-row gate/up kernel's missing cooperative-load barrier
is corrected; distinct gate/up regression and filtered GPU racecheck pass.
Initial and post-PLE HC partial sums are now produced by the shared CUDA
reduction; all four2K/8K TG16 trials pass exact token repeatability. Inter-layer
grouped MoE write/next norm now executes46 fused edges per forward:26 GPU
equivalence cases pass, and all four2K/8K outputs preserve the preceding
checkpoint's exact tokens. Shared Spark LaneTile/ldmatrix/register-MMA now
executes in Q8/native BM16 and IQ2/Q2 short-route kernels:17,044 calls in the
model trace. These short-row paths now decode original weights directly into
lane registers and use swizzled activation staging: thirty GPU comparisons
pass bitwise, shared memory falls by16/24 KiB per CTA, racecheck passes and all
four2K/8K outputs stay exact. Ordered cluster split-K now executes8,310 Q8
and1,440 native F32 calls, removing9,750 standalone reducer launches from the
same profiled trials;104 component comparisons and filtered racecheck pass.
Native F16's32-slice matrices retain the buffered path. BM128/grouped prefill
now also executes register-weight reuse and swizzled activations:1,132 calls
in the model trace. Dense prefill now selects source-default128x128/eight-warp geometry with12 MiB
L2 bands; grouped experts use64x128/eight warps and64-route items. All12 dense
shape variants pass192 bitwise GPU comparisons. Grouped16/64-route checks,
65-row/137-column tails, both filtered racechecks and all four2K/8K model
checkpoint outputs pass. The new wide geometry executes all1,132 prefill calls
and reduces their CUDA blocks by 49.94% versus N64, with zero reported
local-memory spill (F16 N320 tails reduce blocks by 40%).
Optional N256 variants are fixture-qualified; normal inference uses tile0.
The numerical dispatch checkpoint is `07497b8b`. The subsequent shared C17
controller skips the unused vocabulary head on intermediate prefill chunks:
CPU/sanitizer/target-host checks and CUDA relink pass, an8K trace confirms all
three intermediate heads are omitted, and two8K/TG256 outputs preserve the
preceding checkpoint exactly. The matched8K N64/wider128 comparison preceding
this controller change improves median prefill from453.803 to505.804 tok/s
(11.459%); decode remains similar at8.797/8.865 tok/s. These results use
synthetic physical IDs, not prose/reference quality. See the
[all-trial timings and limits](docs/PROGRESS.md#dgx-spark-antirez-qwen38-path--october-12-2026).
The subsequent IQ2 read-only codebook adaptation preserves all six 8K/TG256
outputs and improves matched median prefill from 506.549 to 544.360 tok/s;
decode medians are 8.606/9.066 tok/s with overlapping trial ranges. The original
GGUF header confirms Q8 dense, IQ2/Q2 experts, F16 HC, F32 auxiliaries and two
native BF16 embedding tables. Seventy-three small F32 auxiliary tensors have
explicit derived BF16 runtime views; compressed matrix sources stay intact.
The same progress record distinguishes active hardware mechanisms from the
remaining quantized GEMM/routing/rounding differences against the Spark source.
The subsequent Q8 algorithm adaptation now passes numerical GPU checks:
K32 integer-dot/scale decode and single-BF16-operand prefill, 192 prefill-shape
comparisons and 104 cluster/buffered comparisons. Original Q8 bytes stay intact;
original-model quality and separate PP/TG performance remain unqualified for
this arithmetic. IQ2/Q2 now also pass separate phase oracles: K32/K16
integer-dot/scale/bias decode, single-BF16-operand grouped prefill, and aligned
plus unaligned fused gate/up. The runtime now propagates an explicit prefill or
decode phase through all48 layers, PLE and the final head, including one-row
prefill chunks. Q8 prefill uses an unsplit K chain; decode retains its separate
split-K/cluster policy. CPU/sanitizer and CUDA component checks pass; the
original-model functional qualification is recorded in the progress document.
Decode now retains F32 routed/shared down outputs until the source CUDA
eleven-slot weighted HC combination and BF16 residual FMA; prefill retains its
preceding BF16 path. All42 HC GPU cases and the2048+1/TG4 model transition pass.
The subsequent prefill correction also adopts the ordered eleven-slot/FMA
combination while keeping BF16 down storage. Both phases' plain/fused HC
entries now pass42 comparisons against the generic Spark CUDA kernel;
the deliberate prefill rounding change alters functional output IDs.
Independent PP/TG performance acceptance and original-reference quality remain
open; a gain in either phase selects only that phase's optimized path.
Expert decode now also uses32-column warp units, two register stages, original
IQ2/Q2 vector payload loads and direct paired stores. Independent phase oracles
and the2048+1/TG4 checkpoint pass; the retained prefill bodies are unchanged.
The grouped16 decode candidate now reuses original expert weights across
routes and uses occupancy capacities prepared once by the C runtime. Select
it independently with `synapse-lie-bench --backend antirez-q2 --expert-decode grouped`;
`direct` remains the default until a decode gain is qualified. All23 grouped
decode comparisons are bitwise equal to direct decode, including odd strides
and F32/BF16 outputs; the2048+1/TG4 model checkpoint preserves all four IDs.
Separate PP/TG acceptance remains open; prefill retains its existing path.
A gain confirmed only for prefill selects that path while decode retains its
qualified baseline; the corresponding rule applies to a decode-only gain.
Inconclusive results remain pending, and neither phase rejects a gain in the other.
Eligible Q8 decode now also uses four asynchronous K32 stages and direct
register/ordered-cluster epilogues, reading original34-byte blocks in place.
All21 new-path and24 retained-fallback comparisons are bitwise exact;
Q8 prefill and cluster/capture checks pass, and the2048+1/TG4 checkpoint
preserves all four IDs. Source row/split policy and independent speed
acceptance remain open; prefill retains its preceding implementation.
The subsequent Q8 ABI6 adaptation closes runtime row/split policy: workspace
decode uses source16/32/64 tiles, ordered clusters/buffers and source K32
slice selection. It passes648 original-planner comparisons,61 independent
decode oracles and104 cluster/buffer cases. Prefill remains separate;
split-order changes alter the short model checkpoint's last token.
Full-model reference parity, quality and performance
acceptance remain open. Resident weights retain their original encoding. See the [dispatch audit](docs/PROGRESS.md#imported-path-dispatch-snapshot-verified).
SP07's ABI7 adds a separately budgeted, lossless Q8 code/F16-scale plane for
decode while retaining those original bytes for prefill. The adapted K32
Tensor Core path is the direct benchmark default; `--packed-dense-decode off`
is a diagnostic raw-path override. On the original model at C1/8K/TG256,
the same-binary comparison keeps all output IDs identical, changes median
decode from 9.299 to 10.259 tok/s (+10.33%), and leaves prefill within 0.1%.
The packed planes add 3.56 GiB. Exact-head and full test evidence is in the
[SP07 roadmap result](docs/DGX-SPARK.md#sp07-completed-packed-dense-q8-decode--october-13-2026).
SP08 adds separately admitted packed joint Q8 decode views for GDN and QSA.
At C1/8K/TG256, the same-binary original-model comparison keeps all output
IDs identical, changes median decode 10.309→11.441 tok/s (+10.98%) and leaves
prefill within 0.04%; the sidecars add 1.92 GiB. Selected decode fusion uses
this path by default; `--packed-joint-decode off` retains the raw diagnostic.
[SP08 result](docs/PROGRESS.md#sp08-closed-packed-joint-gdnqsa-decode--october-13-2026).
An SP10 M1/N1 native F32/F16 candidate passes isolated numerical checks and
reduces paired F32 operator time 7.34→2.10 ms per 512 calls. In the original
8K/C1 model comparison it raises decode 11.441→11.685 tok/s (+2.13%) with
identical generated IDs. A later exact-order N4/K10240 F16 decode route keeps
all 256 generated IDs identical in three paired original-model trials and
raises median decode 11.482→12.428 tok/s (+8.24%). Prefill retains the prior
kernel. Other HC/native shapes remain under qualification; see the
[SP10 comparison](docs/PROGRESS.md#ds4-shared-kernel-comparison-q2-decode-gap--october-13-2026).
The subsequent [direct DS4 decode import](docs/PROGRESS.md#direct-ds4-native-decode-import--october-13-2026)
selects vector/split8 N4 and fused HC F16/Q8 up/mix, with their MIT source
and license retained. Numerical checks pass; the matched synthetic-ID
8K/C1/TG256 comparison improves median decode 12.570→13.350 tok/s (+6.20%),
with prefill 1021.094→1020.935 tok/s. Generated IDs differ; natural-language
quality remains open. Greedy token differences alone do not reject a kernel.
The subsequent [DS4 routed-expert import](docs/PROGRESS.md#direct-ds4-routed-expert-decode-import--october-13-2026)
selects `moe_mv` for C1 IQ2/Q2 and shared-Q8 decode, preserving the original
or losslessly packed weight values. Fixed-route numerical checks pass;
the matched all-feature 8K/chunk2048/TG256 comparison improves median decode
13.351→18.693 tok/s (+40.01%), with prefill1019.305→1020.556 tok/s.
Generated IDs differ; broader model quality remains open.
The [complete chunk2048 prefill comparison](docs/PROGRESS.md#complete-ds4-moe-prefill-comparison-at-chunk2048--october-13-2026)
tests gate/up, down and shared Q8 together with all compatible features.
The [HC prefill import](docs/PROGRESS.md#sp11-closed-direct-ds4-hc-prefill-selected--october-13-2026)
is automatic for native F16: fixed2048-token prompt/chunk PP improves1008→1109
tok/s (+9.98%), with TG19.72 tok/s and unchanged decode dispatch. The slower
DS4 TF32 fallback stays unselected. Peak optimization now uses only fixed2K;
longer-context work is deferred, and text quality remains a separate gate.
The [native DS4 projection import](docs/PROGRESS.md#direct-ds4-native-projection-import-qualified--october-13-2026)
selects original F16/F32 decode for HC-down, router and GDN rates. The complete
8K/chunk2048 comparison reaches19.29 TG versus18.84, with PP stable near1020;
synthetic timing inputs do not establish natural-language quality.
The [direct dense-Q8 import](docs/PROGRESS.md#direct-ds4-dense-q8-import-qualified--october-13-2026)
passes numerical/graph checks and selects DS4 on measured shapes; joined
inputs/head retain faster Spark kernels. The output projection drops
4.449→4.114 GPU ms/token, but the complete 8K/chunk2048 comparison shows
no overall gain: PP1019.408→1019.532, TG18.844→18.715 tok/s. Using the direct DS4 MoE path for prefill reduces median PP1020.772→166.052 tok/s;
the selected implementation therefore keeps Spark prefill and DS4 decode.
SP12's original Q8→FP8 staging now passes a 32,768-byte fragment and
512-scale GPU check plus 2,176 activation bytes and 17 row scales; operator,
logit and text quality remain to be tested.
The shared Q8 expert can now join routed gate/up/SwiGLU and down with
`--shared-experts separate|prefill|decode|both` (default `separate`). Prefill
and decode are independent candidates; enabling one never enables the other.
Component/functional qualification is tracked in the progress document;
the completed 8K comparison observes635.365/7.621 PP/TG token/s with separate
shared experts, and635.659/7.965 with decode-only fusion (+4.51% TG).
Prefill-only fusion observes633.060 PP token/s (−0.36%), so the selected
performance candidate is `--shared-experts decode`, preserving separate prefill.
These are three-measurement medians after one warmup, actual8192 prompt tokens,
capacity262144 and255 timed decode calls from256 outputs. Changed cross-arm
greedy outputs, sequential arm order and missing reference-quality/long-context
acceptance limit the conclusion; the default remains separate.
See [complete samples and phase graph](docs/PROGRESS.md#dgx-spark-antirez-qwen38-path--october-12-2026).
The recurrent
GDN branch binds source-typed projections around the shared CUDA
GDN chain, and a single-branch HC write-back is available for recurrent outputs.
The recurrent layer entry point composes HC, GDN, write-back and FFN for the 36
recurrent layers. The QSA branch composes five original Q8_0 projections,
BF16 row packing, bounded prompt windows, compact attention partials and the
Q8_0 output projection for the 12 attention layers. Its C17 layer entry point
adds HC readout, guarded attention HC write-back and the complete FFN subgraph
under one sticky device status. The metadata-ordered 48-layer scheduler now
inserts PLE at its declared layer; the C17 forward composition performs direct
Q8_0/F16/BF16/F32 embedding lookup, decoder submission and final no-injection
HC/vocabulary projection. It still requires pre-bound per-layer workspaces and
caller-owned row-ID, pinned-output and scratch buffers for the active-state PLE
stage, which plans physical IDs and submits the bounded SSD gather. Its result
binder checks the active state generation before connecting staged rows to the
forward descriptor. The workspace arena reserves the device WORDS plane through
PLE consumption. A transactional binder maps original typed GGUF views into all
48 HC/GDN/QSA/MoE descriptors plus PLE Q8_0 key/value and BF16 convolution
weights before submission. The forward queues an OR of embedding, PLE,
recurrent GDN, MoE and QSA gate status words into one completion word. Model
startup classifies TensorFold cscale and binds derived F32 gamma values for HC,
QSA and PLE while retaining raw GGUF weights. A C17 runtime now owns active
hybrid-state windows, cache admission/commit, graph storage, reusable workspace
and asynchronous SSD PLE gathering, and exposes committed final logits to its
caller. Decode reuses immutable weight descriptors prepared at startup; the
workspace owner reuses its validated private layout while checking every
buffer lookup. State/cache/loan checks remain per window. The
`synapse-lie-bench --backend antirez-q2` source now drives that
runtime with pre-tokenized physical IDs, defaults to 256K context, 2K prefill
chunks and 256 greedy outputs, and writes PP/TTFT/decode measurements as JSONL.
`--gdn-projection separate|prefill|decode|both` independently selects the
concatenated typed GDN input projection (default separate). The new path
loads adjacent raw qkv/z/b/a views into one owning allocation. The actual Q8/F32
model uses two typed projections plus pack; homogeneous Q8 needs one projection.
Host contracts, eight mixed/homogeneous GPU shapes and original-model functional
execution pass. Fusion changes greedy output; reference-quality and independent
phase performance acceptance remain open.

Native multi-request QSA now binds the original Q8 projections to the Spark
AttnStep storage/controller, with per-slot cache/position loans and full
preflight before submission. Native Q8/F32 GDN projections now bind around the
Spark retained pending-cycle owner, including accepted-prefix convolution.
Focused host composition and ASan/UBSan checks pass. These adapters have not
been compiled or run on the GPU; the MultiDecoder controller, request
prefix/memory policy and complete sampling binding remain in progress.

`--qsa-projection separate|prefill|decode|both` independently selects the
new original-Q8 packed attention input path (default separate). It replaces
five projections plus pack with one projection, without converting weights.
Host contracts pass; CUDA/model and phase-performance qualification are pending.

`--ple-read-ahead on|off` controls the new next-chunk PLE futures (default on).
The runtime forecasts exact physical rows before the current gather, retains
four pinned output/scratch slots, and reuses Spark's depth-two cache and separate
future/direct lanes. Host ownership/EOS fixtures pass; original-model GPU and
performance acceptance are pending. `off` retains the preceding gather path.

The direct Antirez Q2 benchmark also accepts `--sessions 2..16`. It repeats the
physical-token prompt across independent States, prefills those States serially,
then runs collective decode with per-slot GPU sampling. `--temperature`,
`--top-k`, `--top-p`, `--min-p` and `--seed` select the shared sampler profile;
temperature zero retains the GPU argmax path by default. JSONL records the
profile, aggregate token counts and session-major outputs. This exercises the
current cohort runtime from the direct client; it does not enable HTTP batching
or claim GPU performance until the updated CUDA client is built and qualified.

`--io-workers 1..64` controls SSD PLE read participants (default4;64 selects
the native Spark profile and16 the source fallback). With read-ahead enabled,
maximum total I/O threads is N+1: two dispatchers and N-1 shared gather helpers.
With it disabled, the FIFO worker and N-1 precreated helpers total N. Numerical
submission remains on one owner. Pools are fixed per runtime/trial and reused
across its tokens; stacks, keys and staging are charged before model allocation.
Plan/trial records expose participants, maximum threads and requested stacks;
read-ahead trials also expose cache hits/misses/duplicates. The earlier matched8K
comparison found no gain for64 on repeated IDs, so4 remains default. This reader
is independent of optional SSD KV persistence.
The physical-token client requires no tokenizer; MTP and vision are not bound.
Greedy sampling uses the original BF16 GPU
argmax and reads back only its winning index. Strict host syntax and CMake
configuration pass. The earlier CUDA client builds on DGX Spark and accepts the
Q2 checkpoint's header metadata; its `--plan-only` mode validates memory
geometry without loading weight payloads. Qwen metadata admission now passes
through a shared borrowed C17 contract before the Q2 tensor catalogue binds
weights; the catalog still enforces the checkpoint's exact context, predictor,
RoPE, attention schedule and PLE table profile. Full-model Q2 forwards now run
on Spark at 2K/32, 8K/32 and 64K/1 input/output sizes, including a 64K prompt
with 256K cache capacity. These are single samples, so numerical parity,
quality and stable comparative PP/TG performance remain unqualified; HTTP
integration also remains open. `make spark` compiles targets only; it does not
run a model or build the HTTP server.

## Run

Download all four **UD-Q4_K_XL** GGUF shards from the
[pinned model revision](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66/UD-Q4_K_XL)
into one directory, then pass the first shard:

```sh
build/strix-halo/synapse-lie-server \
  --model /path/to/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --model-id qwen3.8-flash-next \
  --host 127.0.0.1 --port 8000 --context 262144 --max-active 1
```

In another terminal:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"temperature":0}'
```

Use the [usage guide](docs/guides/USAGE.md) for streaming, Responses, Pi,
concurrency, RAM/SSD cache settings and troubleshooting.

Add [`--debug-timings`](docs/guides/USAGE.md#prefill-and-decode-rates) to print
readable prefill/decode speeds and weighted lifetime means on stdout. The
management API exposes those same shared-core measurements.
Use [`--debug-loops`](docs/guides/USAGE.md#token-loop-diagnostics) to show the
period and extent of exact token repetitions. Detection reports by default;
automatic cancellation requires explicit `--loop-detection stop`.
With `--loop-detection close-reasoning`, the core can close a repeating
reasoning segment and let the same request continue into its visible answer.
Set `--loop-max-period` to the longest exact cycle to check, up to 2,048
tokens. The default is 256.

Use `--debug-pipeline` for prefill call sizes, cache work and waits, or
`--diagnostics` for API counters without additional stdout logging.
For reproducible empty-answer investigations, the optional
[`--debug-request-dir`](docs/guides/USAGE.md#request-replay-diagnostics) retains
request bodies and the core's physical token IDs in a private directory.
Add `--debug-sampling-dir DIR --debug-sampling-initial-only` to record the
first target draw for each observed job. [Sampling diagnostic modes](docs/development/SAMPLING-TRACE.md#optional-first-target-anchors).

`--prefill-chunk N` selects up to 32,768 prompt tokens per call. Reserve a larger
`--prefill-capacity N` at startup to change the chunk live through the shared
engine or the [management endpoint](docs/guides/USAGE.md#context-and-concurrency).
Requests already admitted retain their chunk. The default remains 2,048 tokens;
larger reservations require more scratch. See the [qualification status](docs/BACKEND.md)
for tested configurations and remaining acceptance gates.

## Benchmarks

| Model | Platform | Results and graphs |
| --- | --- | --- |
| Qwen3.8 Flash Next, UD-Q4_K_XL | AMD Strix Halo (`gfx1151`) | [Complete tables and graphs](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/README.md). |
| Qwen3.8 Flash Next, UD-Q4_K_XL | AMD Strix Point (`gfx1150`) | [Complete tables, graphs and physical 1M](docs/benchmarks/models/qwen3.8-flash-next/strix-point/README.md). |

The results page brings together context-depth, multi-user and full-prefill
measurements. Each section states what was measured and how it relates to
Gufo's protocol. Use the [benchmark guide](docs/guides/BENCHMARKS.md) to reproduce
workloads or generate graphs from existing results.
The native `http-curve` client reproduces Gufo's calibrated cached-conversation
curve through 128K; `http-multi` measures prepared concurrent sessions. Both
save complete request evidence and generate CSV, JSON, SVG and PNG in C.
See [commands and measurement scopes](docs/guides/BENCHMARKS.md).

## Documentation and support

The [model catalog](docs/guides/MODELS.md) separates engine support, offline
conversion recipes and coding-agent qualification.

Start with the [documentation index](docs/README.md): building and using the
engine, agent setup, model/context support and benchmark results have separate guides.
The [technical reference](docs/reference/README.md) specifies current APIs, state
and metrics; [development](docs/development/README.md) contains plans and validation.

The [lie-agent guide](docs/guides/LIE-AGENT.md) covers the C17 terminal agent,
HTTP/direct inference, persistent tmux project sessions, trusted TypeScript
plugins, MCP client, CodeMode, finite discovery and local SSE observation.
The agent inference backend is selected at compilation with
`-DLIE_AGENT_BACKEND=REMOTE|NATIVE`; see the [build guide](docs/guides/agent/BUILD.md).
`--build-info` identifies the variant; sessions cannot switch it at runtime.
The first alpha was integrated into develop at `05f380c9f`; current
compile-time variants have their own target acceptance. The
[support matrix](docs/guides/LIE-AGENT-ALPHA1.md) identifies the exact archives
and qualified runtime/model. The complete native archive requires the recorded
runtime image; ICU77 is absent on the unmodified Pop!_OS test host. The private target installation passes operational postflight, including
owned SSH closure and same-folder reattach. Public source/tag/package
distribution remains pending.

The compile-time variants pass eight controlled original-weight C17 task cases
through native/HTTP and individual/CodeMode tools under the owner-approved
final-correctness and cost criterion: 9 successful patches, 33 model requests
and 87,967 observed prompt/completion tokens. Seven also pass the retained
single-patch criterion; its HTTP failure remains recorded. Both real-model
tmux detach/reattach pilots pass. This scope establishes no broad coding
quality or general speed gain. The [audit index](docs/development/validation/README.md)
separates current acceptance from earlier test compositions and failures.
The [agent history](docs/development/agent/HISTORY.md) preserves dated progress
without mixing old gate status into the user instructions.
The optional [private decompression qualification tools](tools/qualification/DECOMPRESSION.md)
observe metadata through bounded, owned links. They are separate from product
binaries and original-model performance measurements.

Maintained by [Synapse Linux](https://github.com/synapse-linux).
First-party code is [MIT licensed](LICENSE); bundled and linked components retain
[their own licenses and attribution](third_party/README.md).

### CUDA Qwen core binding status

With `LIE_CUDA_KERNELS=ON` and `LIE_CORE_ONLY=OFF`, the existing HTTP server
and general benchmark link the same owned C17 Qwen executor. Admission, loaded
resources and numerical runtime are shared components; HTTP contains no model
forward. This composition is under qualification, not a deployed endpoint.
The initial binding admits one active sequence, native RoPE and KV8. It supports
Qwen GGUF text/chat tokenization, greedy and temperature/top-k/top-p/min-p GPU
sampling, EOS and cancellation. Prefix snapshots, constrained grammar,
penalties/logprobs, MTP and vision are not yet bound. The original benchmark
path remains available as `synapse-lie-kernel-bench` in the full composition.
See `docs/PROGRESS.md` for build/test status and remaining serving work.

<!-- HC phase dispatch development status -->
The Spark Qwen4Exp HC writeback selector now carries the explicit inference
phase: the selected small-row optimization applies to decode, while short
prefill tails retain their prefill path. This revision is host-contract checked;
CUDA qualification remains pending. See [development progress](docs/PROGRESS.md).

The DS4 HC F16-to-Q8 derived-weight path is now connected to startup ownership
and phase-specific HC consumers as an internal, disabled diagnostic. CUDA
numerical and model acceptance remain pending; it does not modify the GGUF.

The shared KV policy preserves an eligible stable chat anchor exactly and
uses the full prompt length for the cold-capture limit (`0` disables the cold
waypoint). RAM/SSD retention utility and protected-victim selection have one
C17 owner; retention priority is separate from GPU slot/queue selection. See
[cache policy](docs/reference/CACHE-DS4-POLICY.md).

Phase-E engine refactoring now places selected Qwen graph, scratch and
device/pinned-resource lifetime behind C17 contracts shared by bench/server.
The final model/session and vision ownership migration remains in progress.
Compiler and CPU sanitizer checks do not qualify the new path on the GPU;
see the [refactoring roadmap](docs/development/REFACTORING-ROADMAP-2026-10-14.md).

The vision input migration also places integer image positioning and
descriptor/position transfer-source lifetime in C17. Encoder and complete vision
GPU qualification remain pending; text-only tests do not establish vision support.
The selected Qwen image resize now uses a C17 owner for the original uint8
bicubic coefficients and pixels. C17 also owns the cumulative image-prefix
SHA-256 byte stream used by the vision cache. The selected vision prompt now
gets its token IDs from the owned C17 tokenizer in one pass. C17 renders the
image-aware chat template and owns marker placement, image-token budgets and
the stable-prefix boundary. C17 also selects PNG/JPEG decode, EXIF orientation
and RGB8 resize for the selected image path. The transitional provider still
stores the prepared prompt and lends its final pixel vector to the HIP encoder.
CPU token/pixel/hash parity tests do not qualify image inference.
Image batch placement, UTF-8 boundaries, ordering and aggregate budgets are
validated in the shared C17 vision input layer before the Qwen adapter copies
image bytes. The decoder and complete prepared-prompt owner remain open.

Selected vision projection/attention calls also use C17 matrix policy and plan
lifetime. The former owning Gufo Lt planner is no longer linked into this Qwen
product. Encoder/frame/embedding allocations, its nonblocking stream and BLAS
handle, and queued host staging now use C17 resource owners. The nine vision
kernel families now live in LIE HIP modules, with C17 launch geometry and the
original encoder `-O2` options. Published parent close is checked; outer
reader/weight metadata, unpublished creation cleanup and complete engine
retirement are pending. These are CPU/build
preparations, not vision GPU qualification.

The shared C17 core also retains failed sequence/model releases and their host
storage. It exposes owner-side release retry and keeps errors visible; bench
and server exit nonzero on blocked shutdown. CPU lifetime/reactive fixtures
cover this contract. Published Qwen/GLM roots now use the shared C17 ordered
release plan before destroying their children. Failed GPU/session/mapping or
caller-stack release retains the owner for checked close. Final C17 model/
session/reader ownership and actual GPU fault qualification remain part of E.

The selected Qwen construction path now publishes partial model/session owners
before GPU creation. Its bounded weight-upload queue, readers, duplicated
descriptors and pinned/stream lifetimes are implemented in C17; HIP leaves
perform SDK operations only. The original sixteen readers, FIFO32, 16MiB
chunks and direct-I/O rules remain unchanged. CPU fault/byte-copy fixtures
cover this boundary; they are not original-weight or GPU qualification.
Legacy convenience constructors and final reader/model ownership remain open.

Selected Qwen n-gram construction and model retirement now use checked C17
row-reader/stage close. Failed joins or releases retain storage for explicit
retry, including partial admission; legacy void destroys remain fail-fast.
Synthetic BF16/IQ4_NL byte-oracle and lifetime tests cover this boundary.
Mapped GGUF/model/session ownership and phase-end GPU qualification remain open.

Qwen mapped readers and GLM catalog/payload resources now share a C17 read-only
file-mapping owner. Selected Qwen single/split creation and GLM admission retain
partial parents; failed unmap/close stays visible and checked retirement can
resume. Open flags, parser/tensor views and numerical dispatch are preserved.
Decoded Qwen metadata and tensor descriptors now belong to C17, with borrowed
views retained by the single/split reader. The core shares encoded block
geometry between Qwen and GLM. The mapped reader/shard tree is also C17-owned;
its private C++ facade holds one opaque pointer. The selected Qwen `Model`
retains trunk and predictor reader handles in C17 and lends nonowning facades
to unchanged tensor consumers. Original Qwen GGUF configuration validation and the
48-layer/MTP tensor-role catalogue are owned by C17; the private C++ model
receives borrowed views. Final model/session ownership and vision construction
remain open. CPU temporary-file and sanitizer checks are not
GPU/model qualification.
The selected Qwen adapter now keeps its target/predictor/projector file
witnesses and duplicated identity descriptors in one C17 owner. It verifies
the ordered file set after load and checks size, timestamps, device and inode
before SSD identity and Vision preparation. The provider still owns its outer
model and session lifetimes; this file policy does not qualify inference.
GLM buffer descriptors, registration/view bookkeeping and retained LIFO list
retirement are also C17-owned. HIP keeps the existing SDK operations and
numerical kernels; no device algorithm or default is changed by this extraction.
Persistent Qwen token/logit/MTP-verification storage and frontier/stat fields
now have a C17 host owner. Borrowed C++ views preserve the existing callers;
the outer session/forward control remains transitional until phase E closes.
The version-14 Qwen session snapshot host envelope is prepared and validated
in C17, preserving its native binary layout. MTP policy interpretation and
the executor payload stay with the transitional engine; this host extraction
does not qualify model restore or change the persisted format.
The selected optimized Qwen Vision sidecar path now publishes its encoder
before opening and validating the GGUF reader, so a failed load retains the
partial owner for checked close. The optimized sidecar metadata, 334 tensor
descriptor shapes/types and mapping bounds are now checked by the C17 core;
its HIP path only opens the retained reader and consumes accepted weights. Format-only keeps its legacy reader path;
neither path has vision model-quality or GPU-fault qualification yet.
The selected optimized sidecar encoder now also uses a C17 resource slot for
checked close and holder destruction. The slot is established before opening
the optional sidecar, so a partial encoder remains available for retryable
close. Its HIP algorithm and the format-only path are unchanged.
The optimized Vision prompt now obtains RGB8 image views directly from its
C17 request scope when the encoder needs them; it no longer retains a second
provider image-view vector. The selected LIE path also prepares rendered text,
ordered images, grids, identities and stable-prefix tokens in C17 and borrows
the original encoded image bytes, without a second C++ byte copy. Standalone
provider preparation is unchanged. This does not qualify image inference.
Qwen Reset/Sync/Evaluate and their prefix/chunk/host-publication sequence now
run in C17 with the original selected reset/MTP/forward leaves. Decode/batch and
the complete model/session lifecycle remain transitional; this is no GPU gate.
The selected Qwen n-gram table's close/destroy lifetime is also held by a C17
resource slot. The row reader and Executor keep their existing work and borrow
the same table; failed row close remains retryable. This does not retire the
outer Model or qualify original-model inference.
The Q2 format-only provider now also compiles with the C17 row reader and state
bridge selected. This is a source/build compatibility repair, not a model or
throughput qualification.

<!-- HC wave-scale qualification -->
The HC prefill scale-ownership component passes complete numerical qualification
and improves N2048 latency by 1.281409% on gfx1151. Its automatic integration
is limited to this prefill shape; ordinary decode retains its native path.
The [qualification receipt](evidence/q2-ar-prefill-recovery-20261019/r69-hc-wave-scale-nan/REPORT.md)
distinguishes this component result from the [full-model comparison](evidence/q2-ar-prefill-recovery-20261019/r71-hc-wave-scale-model/REPORT.md),
whose PP timing is variable. A [separate trace](evidence/q2-ar-prefill-recovery-20261019/r72-hc-wave-scale-profile/REPORT.md)
verifies48selected prefill calls and no decode use.
A [readiness diagnostic](evidence/q2-ar-prefill-recovery-20261019/r73-prefill-stall-diagnostic/REPORT.md)
localizes one additional580ms prefill delay to waiting for input rows; the
actual copy remains near1ms. This observation changes no production kernel
and does not establish the underlying I/O cause or a throughput gain.
A [same-binary row-cache comparison](docs/Q2-PLE-CACHE.md#current-c17-comparison--october20-r74)
now covers48unprofiled core jobs. It retains a positive6K prefill result but
mixed other contexts, so the larger shared capacity remains private OFF.
Prefill and ordinary decode are evaluated independently; accepted HC remains
prefill-only with its native decode fallback.

The private [HC publication experiment](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-HALF-ONLY-COMPONENT.md)
passes complete GPU output/FP64/graph/image checks while preserving original
arithmetic and the existing half output. It omits only unobserved F32 stores.
Mean component latency improves0.923%, with an order-dependent sign. Actual
model composition and admission remain pending; the normal product is unchanged.

The [private HC model route](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-HALF-ONLY-MODEL-PREPARATION.md)
now shares its exact numerical entry across the model and component qualifier.
Both clients build with a default-OFF C17 observer/consumer gate. Original-model
launch and performance acceptance remain pending; the selected product stays.

R506 PLE diagnostic preparation: private C17 wait/upload observer, ten cases
in three normal/sanitizer/CPU-marker tests, original return/loan contracts
and all36GPUimages unchanged. Actual-model HIP/memory-copy correlation remains
open; no speed or GPU qualification claim. NormalR482 remains selected. See
`docs/development/validation/qwen-ple-wait-diagnostic-preparation-2026-10-28.json`.

R507 actual PLE correlation passes8frontiers/69hashes/exact review replay.
All eight20MiB transfers bound through real HIP→HSA ancestry, pointers/stream
and25rejecting controls. Owner waits are hidden before preceding GPU completion;
observed0.328–0.335ms gap mostly H2Dcopy,12–15us residual. Historical long gaps
not reproduced/cause open. No throughput/default change;normalR482selected.
Receipt: `docs/development/validation/qwen-ple-wait-profile8k-2026-10-28.json`.

R508full256K HCqualification method prepared:166CPUrefusals,19fresh-state
controls,24unchanged ownerhelpers. Exact R504binary/pathOFF/ON,no PLEobserver.
Two fullwarmups/fourABBA walks PP2048/TG128 atall128frontiers,plus separate
continuous256K/TG1 profiles. No new performance/default result yet. See
`docs/development/validation/qwen-hc-moe-matched-model256k-method-2026-10-28.json`.

R509normal HCdelivery prepared only:39CPU tests,actual C17/16argument entry,
normal policy independent of diagnostic environment;24numerical bodies/metadata,
35other images and core/matrix unchanged. Shared bench/server/capture built.
No root CMake activation or normal-default/new GPU result;R508full256K and
normal delivery qualification remain. Receipt:
`docs/development/validation/qwen-hc-moe-normal-delivery-preparation-2026-10-28.json`.


R510 prepares an exact2048-token SSM projection variant without changing the
normal selector or numerical formats. Six CPU tests (normal and ASan/UBSan/LSan)
pass. All24 existing device functions/full metadata and12 native host entries
are byte-identical. The private variant keeps48 KiB LDS/220 VGPR/no spills after
correcting an initially observed compiler promotion to64 KiB LDS. Complete GPU
arrays/FP64/graph/image and matched operator/model timing remain pending; fewer
static instructions are not a measured speedup. R482 remains selected and the
active R508 benchmark is unchanged. Receipt:
`docs/development/validation/qwen-ssm-full-token-preparation-2026-10-28.json`.


R511 prepares the complete SSM verifier over the exact R510 image:15 CPU CTests
pass, including full-ABI graph/refusal parsers and ASan/UBSan/LSan. The shared
complete-array/FP64/timing oracles and GPU helper source remain exact. Five
private2048 cases and six native-only tail controls are distinguished; all25
invalid bindings will be checked on poisoned output buffers before timing.
No GPU numeric/timing qualification or normal selection is claimed. Receipt:
`docs/development/validation/qwen-ssm-full-token-qualifier-2026-10-28.json`.


R508 full256K is closed and verified:PP+0.130773% mean, paired signs oppose;
retain for normal HC delivery, keep R482 selected. Indexer reaches13.19% of the
last256K chunk. R512 SSM is a verified negative under independent CPU analysis:
+4.833714% latency/0of6 favorable, OFF; original metadata-review1 retained.
Normal HC delivery and long-context indexer analysis remain. Results:
`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-MOE-MATCHED-MODEL256K-R508-DECISION.md`;
`docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json`.

R878 prepares an unselected SSM prefill weight-cache-policy candidate. Actual
CPU binding/sanitizer and helper-only gfx1151 compiler checks pass; complete
HIP/GPU numerical qualification and timing remain pending. The original Mini
and queued normal Q8 delivery are unchanged. See
[the source and remaining gates](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-PREPARATION-R878.md).

R879 connects that candidate to the original complete SSM verifier and an
unlinked native-policy control. The22CPU checker tests pass; full HIP build,
GPU output qualification and timing are pending. No normal default changes.
[Verifier and acceptance work](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-QUALIFIER-R879.md).

R880 adds the masked SSM build/link procedure, with7CPU method tests passing.
Actual HIP compilation, fixture linking and GPU timing remain pending; the
active Mini and queued normal Q8 delivery retain priority.
[Build procedure and remaining gates](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-BUILD-METHOD-R880.md).

R881 packages the same SSM experiment with its exact native code artifacts.
Independent unpacking,29CPU checker cases and two host recorder executions
pass; complete HIP compilation and device qualification remain pending.
[Capsule evidence and checklist](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-SOURCE-CAPSULE-R881.md).

R882 adds independent SSM build/compile/link/image review, with7CPU method
tests passing; actual HIP build and GPU gates remain pending.
[Review method and limits](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-INDEPENDENT-REVIEW-R882.md).

R883 connects the SSM capsule/reviewer to the preserved bounded build lifecycle.
Eight final CPU method tests and48transport refusals pass;actual freeze returns
wait75 before target contact. Mini and normal Q8 delivery retain priority.
[Execution kit and remaining device work](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-WEIGHT-STREAM-BUILD-KIT-R883.md).

R889 refreshes that same kit against the successful R886 normal artifact and
the actual R888/R890 retirement order. Twelve CPU unit cases,48 transport
refusals and54 Mini-retirement refusals pass. The original numerical capsule
and18 lifecycle helpers remain exact;31 actual SDK/system prerequisites replace
141 inherited pins. All four numerical code inputs remain capsule-bound.
The actual freezer waits before SSH for the requested Mini; HIP/GPU qualification
and timing remain open. No SSM build, model gain or default change is claimed.
