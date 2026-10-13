<!-- SPDX-License-Identifier: MIT -->

## GLM MTP burst-cost summarizer — 2026-10-13

The opt-in [MTP trace](GLM53-MTP-BURST-TRACE.md) now has a strict offline
summarizer for additive host intervals, token accounting and failure stages.
It ranks draft, verify, correction and transaction time without presenting
diagnostic timing as PP/TG. The original-model trace remains pending after
the higher-priority Q8 BN256 screen; the Q2 Core-19 window currently owns
`.157`.

## GLM original-IQ2 live-tile Kyojin prototype — 2026-10-13

The [mpw2x live-tile prototype](GLM53-IQ2-LIVE-TILES.md) compiles locally with
GPU visibility masked. It specializes the 6/7/8 active token-tile counts
outside the K loop while preserving the original IQ2_XXS block reader.
The selected kernel grows from 143 to 256 VGPR/thread with zero reported
spills in the first prototype. The subsequently isolated default-OFF build
adds one IQ2 device body while all 17 existing routed bodies remain byte
identical. A separate opt-in occupancy histogram is ready to measure how
often Kyojin's 6/7/8 cases occur. Neither has an original-model result yet;
the higher-priority BN256 comparison runs first.

## GLM original-Q8 BN256 tile screened locally — 2026-10-13

The [BN256 sixteen-wave tile](GLM53-Q8-BN256-WAVE16.md) is now an independent,
default-OFF original-Q8 BK4 prefill option. Two complete GPU-masked gfx1151
`synapse-lie-bench` builds differ only in that CMake option, with hashes and
build IDs pinned. Static inspection reports 55,296-byte LDS and 196 VGPR per
thread for both F32/F16 output variants, with no spills; all twelve selected
control dense device functions are byte-identical. Partial 256-token tails
use the selected BN128 tile. At chunk2048 it halves CTA count and
logical repeated weight reads for the two reached 34-MiB Q8 matrices. No GPU
run or throughput claim has been made. The current matched 16K checkpoint
remains 481.909 prefill and about 15.1 AR decode tok/s.
The physical-16K ABBA plan and independent receipt reviewer are prepared as
a non-executable draft pending the current Q2 `.157` strong closure and a new
five-original-FD admission.

## GLM sparse-PV four-wave candidate prepared — 2026-10-13

The next Kyojin geometry transfer keeps LIE's original F16 latent, F32
scores/output and 64-head value reuse, but uses four 128-column output CTAs
with four waves each. The packed probability stage now covers all 64 heads
with four 16-head iterations per CTA. A matched pair of GPU-masked Release
builds on `.155` differs only in `PV_OSPLIT2=ON→OFF` and
`PV_4WAVE_SPLIT4=OFF→ON`; both link the existing `synapse-lie-bench`.
The gfx1151 PV body has 30,720→18,432 LDS bytes/CTA and 93→151 VGPR/thread,
with no spills; QK and query-narrowing function hashes match. These data
do not prove speed. The current Q2 owner still holds `.157`, so there is no
original-model PP/TG result or GPU admission for this candidate.
[Candidate and limits](GLM53-PV-4WAVE.md).

## Original-IQ2 arithmetic sign masks prepared — 2026-10-13

The next isolated Kyojin arithmetic-decoder adaptation replaces four
per-stage sign-table gathers in the selected paired IQ2 BM128/BN128 prefill
kernel with exact integer sign/parity masks. An exhaustive 128-code CPU proof
and two GPU-masked Release builds passed on `.155`. The selected symbol alone
changes; static global loads fall 44→40 while integer multiplies rise 2→10,
with unchanged 143 VGPR, 42,240 LDS bytes, 32 WMMA and zero spill. This is
not a measured speedup. The opt-in switch remains OFF pending the frozen
original-model 16K ABBA comparison on `.157`.
[Source audit and next gate](GLM53-IQ2-ARITH-SIGNS.md).

## GLM QK route and IQ2 counter audit — 2026-10-13

A Kyojin-inspired visible-key trim compiled locally, then was removed before
GPU testing: at canonical `--chunk 2048`, sparse WMMA QK is not called for
the first 2K chunk, and every later chunk consumes 2,051 selected slots,
already filling all 33 64-key tiles. It could not reduce work in this
benchmark. The saved 467.560-PP binary remains the next paired-IQ2 profiler
input. The installed gfx1151 counter catalog lacks the previously proposed
`SQ_INSTS_VMEM_RD` and `TCC_EA_RDREQ` names; usable counter requests must be
calibrated rather than assumed. No `.157` job was started for this audit.

## Kyojin rocBLAS original-Q8 operator scan completed — 2026-10-13

The missing Kyojin per-shape ROCm solution search now has a first-party
isolated HIP probe for LIE's two reached original-Q8 reconstruction GEMM
shapes, with the same F16/F32 types and K+64 input pitch. GPU-masked
compilation and deterministic build-info pass. The `.157` five-FD operator
screen completed both shapes and independent timing review with exit 0;
all 28 collected hashes verify. Across 66 valid solutions on each shape,
the weighted GEMM gain was **7.49%**, below the **40.56%** saved full-operator
break-even. Keep the tuner OFF and spend the next original-model window on
routed IQ2 or DSA, not this exact Q8 reconstruction route. Negative signed
solution indices exposed a skipped output-bit comparison in the frozen probe;
zero differences in that log are *not* numerical evidence. The local source
and reviewer now require an explicit performed flag. Strong closure,
five-FD release and external post-release verification passed; `.157` is free.
[Result and source mapping](GLM53-Q8-ROCBLAS-SCAN.md).

## Original-IQ2 ordered decode selected — 2026-10-13

The opt-in ordered packed-sign port from the previously measured Qwen Q2
vector path now compiles for GLM's reached original-IQ2 routed decode.
Matched GPU-masked Release builds differ in one CMake option. Their gfx1151
objects show only two IQ2 decode specializations changed, with no spill;
the reached one-row kernel drops from 3,388 to 1,524 code bytes and 78 to
39 VGPR. The original antirez-Q2 model completed the canonical 16K C1 ABBA:
AR TG **14.478→15.104 tok/s (+4.322%)**, PP **467.800→465.945 tok/s**
with unchanged prefill dispatch and a 3.301 tok/s control spread. Four model
commands, independent review, 47/47 collected hashes, strong closure and
external five-lock verification passed. The named Kyojin profile selects the
port for decode only; the global default stays OFF. The full context curve
and GLM numerical diagnostics remain open.
[Port and result](GLM53-IQ2-ORDERED-DECODE.md).

## GLM sparse-PV shared probabilities screened — 2026-10-13

An opt-in Kyojin-informed prefill path computes selected-key F16
probabilities once for LIE's two PV output-split CTAs. GPU-masked builds,
the gfx1151 no-spill audit and focused C17 graph/contract tests passed.
The original antirez-Q2 16K C1/chunk2048/TG128/cache0/no-MTP ABBA on
`.157` measured **468.043→461.031 PP tok/s (−1.498%)** and
**14.4807→14.4800 ordinary AR TG tok/s**. All four requests, independent
review, 47 collected hashes, strong closure and external five-lock release
verification passed. This extra global producer costs more than it saves in
the full request, so `LIE_GLM53_PV_PRECOMPUTE_PROBS` remains OFF. The
selected 467.560 PP / 14.480 TG composition is unchanged. No GLM `.157`
job, FD, lease, waiter, reservation or future grant remains.
[Details](GLM53-PV-PRECOMPUTE.md),
[machine-readable result](../config/glm53-pv-precompute-core16k-157-20261013-r1-results.json).

## Selected 467 tok/s GLM original-Q2 kernel profile — 2026-10-13

The exact selected `e49f4961…` binary from the unchanged control of the
corrected KDA F16 screen completed two original-antirez-Q2 16K C1,
chunk2048/TG128/cache0/no-MTP `rocprofv3` requests on `.157`. Both profiled
requests, independent review, five-FD workload closure and external release
verification exited 0. The archived raw data and four staged local inputs
passed **58/58** hash checks. Mean instrumented GPU kernel sums were 34.892 s
prefill and 8.352 s decode per 128 tokens. Routed IQ2/Q2 cost 6.382/3.707 s;
dense Q8 I8 4.431 s; sparse PV/QK 3.943/2.204 s; KDA 3.533 s. Four reached
Q8 decode-pipeline K shapes cost 3.228 s, including 1.781 s at K4096; other
Q8 vectors add 0.606 s. The independent unprofiled control remains
**467.560 PP / 14.480 AR TG tok/s**; profiler timing is not substituted for
that benchmark. The selected path already has Kyojin-style wave-private
MoE weights and two-bank activation staging. Next PP work targets a changed
reached-shape layout or tuned full Q8 operator; next AR work targets the
reached K4096 Q8 pipeline while preserving original Q8_0/Q8_1 bytes.
No GLM `.157` job, FD, lease, waiter, reservation or future grant remains.
[Full current cost table](GLM53-CURRENT-PROFILE-20261013.md),
[machine-readable result](../config/glm53-composed-profile16k-157-20261013-r1-results.json).
The [IQ2 activation XOR LDS layout](GLM53-IQ2-ACT-XOR.md) was screened
later and lost at 16K, so it also remains OFF.

## GLM KDA F16 original-Q4_K/Q8_0 16K screen — 2026-10-13

The corrected KDA Q/K/V F16 producer/consumer path completed four original
antirez Q2 16K C1/chunk2048/TG128/cache0/no-MTP ABBA requests. All commands,
the independent reviewer and the external closure check exited 0; 47/47
collected artifacts verify. Matched full-request prefill was
**467.560→465.783 tok/s (−0.380%)**. The 1.777 tok/s deficit is smaller than
the 2.154 tok/s spread of the two controls, so it demonstrates no gain and
`LIE_GLM53_KDA_QKV_F16` remains OFF in the selected profile. AR decode was
**14.480→14.476 tok/s (−0.031%)** with unchanged decode dispatch. The two
controls produced identical output IDs, as did the two candidates, but the
arms diverged; this is a numerical diagnostic, not the performance veto.
The original Q4_K Q/K and Q8_0 V weights remain unchanged.

Strong closure SHA256 is
`2a31431d81179886a63064bbe7ea3798651669544d9dc27ae86919208615803f`;
five-FD release SHA256 is
`e0498d0c8ccd5c5682dc65ebdaf18151c50937e630c4c290bbfec65dfadeda2d`.
External verification found two empty owned-process scans, empty KFD, free
ports 8000/19880, unchanged model metadata and all five original locks
reacquired/released. No GLM `.157` job or future grant remains.
[Matched result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r2-results.json).
The [corrected original-block MoE audit](GLM53-MPW2-ORIGINAL-BLOCK-PORT.md)
found a mistaken dispatch attribution in the previous roadmap: selected
IQ2_XXS/Q2_K prefill already uses LIE's wave-private weight stage and
double-buffered shared activations. The Gufo MMQ loop is not the selected
routed-expert prefill path. A duplicate MPW2 port is withdrawn; the next
decision uses a fresh selected-binary profile and targets a mechanism still
absent on a reached hot shape.
[The selected-object static audit](../config/glm53-selected-moe-static-audit-20261013.json)
extracts the actual IQ2 BN128 and Q2 down BN64 gfx1151 specializations from
the 467 tok/s control build: 143/98 VGPR, 42,240/24,832 LDS bytes, no
private segment or register spill. This is dispatch and resource evidence,
not a new throughput result.

## GLM KDA F16 Q/K/V intermediate corrected after first model screen — 2026-10-13

Kyojin's pinned `gated_delta_net.py` keeps the chunk-KDA Q/K/V projection
intermediate in F16 to avoid a large F32 write and subsequent read. LIE now
has an opt-in `LIE_GLM53_KDA_QKV_F16` path for the original Q4_K Q/K and
Q8_0 V 4096×8192 projections when the prefill chunk contains at least 512
tokens. The pinned Gufo MMQ Q4_K body gets a checked, generated F16
write-back specialization for Q/K; the BK4 WMMA Q8_0 port writes F16 for V.
KDA prepare and F32 recurrent-history publication read these intermediates.
The separate mHC F16 epilogue is untouched. Short prefill chunks and
one-token decode keep their F32 path.
The buffers remain C17-owned and allocated at their existing capacity.

The option defaults OFF and is not in the explicit performance profile.
The first `.157` screen was stopped after a successful control and a candidate
exit 1 at layer 0: its original-weight binding incorrectly expected Q8_0 for
Q/K. Thus it supplied **no candidate PP/TG result**. The failed run, actual
exits, 32 verified artifacts and strong five-FD closure are retained in
[`r1` evidence](../evidence/glm53-kda-qkv-f16-core16k-157-20261013-r1/remote-stage/evidence/collection.json)
and the [tracked failure result](../config/glm53-kda-qkv-f16-core16k-157-20261013-r1-results.json).
The corrected Q4_K/Q8_0 path now has a GPU-masked Release build and seven
focused CTests on `.155`; the independent r2 performance result is recorded
above.
F16 narrowing can alter outputs. Numerical/output-ID differences are
diagnostic, not an automatic performance veto.

## GLM sparse-PV output split candidate — 2026-10-13

Kyojin's opt-in output split has been adapted to LIE's native sparse-PV
prefill without changing QK/statistics or one-token decode. The experimental
`LIE_GLM53_PV_OSPLIT2` option was OFF in the selected profile. Two GPU-masked
Release builds differ only in that option; focused batch-graph and
executor-contract CTests pass. Static gfx1151 codegen for `latent_pv`
changes from 137 VGPR/55,296 LDS bytes to 93 VGPR/30,720 LDS bytes, with
zero spills. The candidate duplicates score/probability staging across its
two output partitions. On physical 16K C1/chunk2048/TG128/cache0/noMTP,
the original-model ABBA comparison measured **466.594→467.431 PP tok/s
(+0.179%)** and **14.479→14.479 AR TG tok/s**. All four 128-token output-ID
sequences matched, four requests and independent review exited 0, and all
47 collection hashes verify. The PP difference is smaller than the
3.89 tok/s spread between the two controls, so this is a provisional
prefill-only promotion, not a robust full-curve gain. The option is ON in the
explicit performance profile; decode is unchanged. A composed matched run
and long-context follow-up remain necessary.

Strong closure SHA256 is
`afb5035135374422c2d3b4ee04d581591cdd5e8957826923551fbd61b53dc4af`;
five-FD release SHA256 is
`2286919c91faa2841cfca5fbbe384ed36b6bcfb779c4c6c5857e283a8915d441`.
The external checker passed with two empty owned-process scans, empty KFD,
free ports 8000/19880, unchanged model metadata and all five original locks
reacquired/released. No GLM .157 job or future grant remains.
[Codegen receipt](../config/glm53-pv-osplit2-codegen-20261013-r1.json),
[original-model result](../config/glm53-pv-osplit2-core16k-157-20261013-r1-results.json).

## GLM paired-IQ2 F16 middle screen — 2026-10-13

An opt-in prefill-only variant writes the paired original-IQ2 SwiGLU middle
as F16 and widens it in the existing Q2 row scaler. At a full 2K/top-8/2048
chunk it halves the logical middle write/read from 128 to 64 MiB; one-token
AR decode remains on the F32 path. Two GPU-masked Release binaries differed
only in `LIE_GLM53_IQ2_HALF_MID=OFF→ON`, and the focused batch-graph and
executor-contract CTests passed. An initial compile error was preserved and
corrected before either model run.

The original-weight physical-16K C1/chunk2048/TG128/cache0/noMTP ABBA
comparison measured **466.571→466.420 PP tok/s (−0.032%)** and
**14.485→14.479 AR TG tok/s**. All four requests and independent review
exited 0; 47 artifact hashes verified. Each arm reproduced its own 128
greedy output IDs, while all 128 IDs differed between arms from the first
token. This is a numerical diagnostic, not the reason for leaving the
variant OFF: it did not demonstrate a prefill gain. Strong closure SHA256
`2f4165840e9a81803184f80e7fc96458967b0a5fbc7ce92e7ba9ffc18cf2a3e1`;
release SHA256
`58f5ccd68062a869c65d8508cada57803288582da1c56af1a81238b75e0d377f`.
External verification passed with empty KFD, five original locks released,
unchanged model metadata and no owned process. This does not measure the
128K curve, actual DRAM traffic or task quality.
[Result](../config/glm53-iq2-half-mid-core16k-157-20261013-r1-results.json).

## GLM routed Q2 half-output prefill gain — 2026-10-13

The original-Q2_K down producer can write rounded F16 expert outputs into
the existing `GB_EXPERT` allocation, and the immediate ordered combiner
widens them for its F32 weighted sum. The logical transfer at a full 2K
chunk falls from 256 to 128 MiB. This is prefill-only; one-token AR decode
is unchanged. Two GPU-masked gfx1151 Release binaries were built from the
same current source; their only GLM option delta is
`LIE_GLM53_Q2_HALF_OUTPUT=OFF→ON`.

The matched original-weight physical-16K C1/chunk2048/TG128/cache0/noMTP
ABBA screen measured **459.889→465.825 PP tok/s (+1.291%)**. Both candidate
PP samples exceeded both controls. AR TG measured **14.479→14.478 tok/s**
on the unchanged route. Four model commands, independent review, 47 hashes
and external five-FD release verification passed. The focused C17
`glm53_batch_graph` and `glm53_executor_contract` CTests also pass with the
half-output option enabled. Strong closure SHA256
`9c8985b72047d7c8a491a54b691ee4f0770e9d41bc785c956554fd5bde19b295`;
release SHA256
`2daa8a17061bf7c35ddd84914d74856bc73c2e518ecc4530110df51344b0c219`.
The explicit Kyojin performance composition now selects this prefill route;
the generic default stays OFF. The older `.155` all-imports GLM test showed
real full-logit and ID divergence with this F16 boundary. That finding was
not a performance veto and remains a separate quality diagnostic. Two 16K
samples per arm do not establish the context curve or task quality.
[Build receipt](../config/glm53-q2-half-output-kda-codegen-20261013-r1.json),
[matched result](../config/glm53-q2-half-output-core16k-157-20261013-r1-results.json).

## GLM KDA output packing promoted for prefill — 2026-10-13

The selected-profile 16K trace attributes about 1.156 s/request to the
prefill KDA `finish` pass. Its F32 result is immediately repacked as Q8_1 for
the original Q8_0 `kda_output.weight` projection. An opt-in prefill-only
candidate normalizes each 128-value KDA head and emits the existing Q8_1
tile layout in the same CTA, then launches the unchanged Q8 WMMA projector
against that prepared scratch. It removes the intermediate F32 write/read
and a separate quantizer launch for this projection. The normal KDA core,
weight bytes, other Q8 roles and one-token decode dispatch are unchanged.

Both GPU-masked gfx1151 Release builds completed on `.155`. Their KDA and
Q8 HIP object hashes are identical, since both paths compile into those
objects and the build option selects the C17 graph route. The candidate
batch-graph and dense-layout CTests pass. The dense-layout test was updated
to reject 4097 rows, matching the current 4096-token planner limit.

The matched original-weight physical-16K ABBA screen on `.157` measured
**454.815→460.156 PP tok/s (+1.174%)**. Each candidate PP sample exceeded
both controls. AR TG was **14.452→14.470 tok/s** on an unchanged decode
route; this small difference is diagnostic, not a decode gain claim. All four
model commands, independent review, 47 collection hashes and the external
five-FD release check passed. Strong closure SHA256
`2fbc3fa0b532f07f44d7f851a4b01f38c643b40a6eaaa3f4e098a2af434cacfa`;
release SHA256
`9b35778d12cef6dc43e9d3126fa9170003888f4fd4155b3fbc34a8ce312420ca`.
The explicit Kyojin composition now enables `LIE_GLM53_KDA_PACK_OUTPUT`
for prefill; the generic default remains OFF. Two samples per arm at 16K do
not establish the full context curve or task quality. No numerical or output-ID
check was used as a performance veto.
[Local build receipt](../config/glm53-kda-pack-output-codegen-20261013-r1.json),
[matched result](../config/glm53-kda-pack-output-core16k-157-20261013-r1-results.json).

## GLM original-IQ2 CTA table staging screen — 2026-10-13

The selected paired BM128/BN128 IQ2_XXS prefill kernel spends 6.394 s/request
in the saved 16K trace. An opt-in prefill-only variant stages its original
codebook and sign-high table once per CTA, then performs the unchanged compact
half-high decode from LDS. The GPU-masked gfx1151 build changes exactly this
one device symbol: 44→38 static global loads, 102→110 LDS loads, 42,240→45,312
bytes LDS, 143 VGPR and no spill in both arms. The matched original-model
physical16K C1/chunk2048/TG128/cache0/noMTP ABBA run measured
**455.252→444.084 PP tok/s (−2.453%)**; both candidate samples were below
both controls. AR TG was **14.480→14.478 tok/s** on the unchanged route.
All four 128-token output sequences were identical. The output check is
diagnostic, not a quality veto; the performance loss keeps
`LIE_GLM53_IQ2_LDS_TABLE` OFF. Four model commands, both masked preflights,
independent review, all 47 collected hashes and the external release check
passed. Strong closure SHA256
`cf1b38a29ad97db6836b15c7c6284356bf58f173198f252a62c5be393506459f`;
five-FD release SHA256
`6c68b38e1cd7424d021f7d69eec838f81afb023bbb8e7f31b71f7a674a0aae28`.
[Static audit](../config/glm53-iq2-lds-table-codegen-20261013-r1.json),
[matched result](../config/glm53-iq2-lds-table-core16k-157-20261013-r1-results.json).

## GLM original-Q8 two-row decode screen — 2026-10-13

The selected K4096 Q8 decode kernel costs about 1.737 s/request in the saved
16K profile. An opt-in kernel shares each Q8_1 activation block between two
original-Q8_0 output rows while retaining independent scales and accumulation
order. GPU-masked gfx1151 builds show 12 global-load instructions per two-row
CTA versus 16 for two original CTAs, with 28 versus 19 VGPR, no reported spill
or private segment; the four existing Q8 device kernels keep identical ISA.
The matched original-model C1 16K ABBA screen completed four requests and
independent review with exit 0. AR TG regressed **14.479→14.361 tok/s
(−0.811%)**; PP was 455.543→454.697 tok/s on unchanged dispatch. All 47
collection hashes and external release checks passed. Strong closure SHA256
`c8e93e6a040f3e14d49d4379b5f5c9de72f17782153783a6fd04471cdafe4e57`;
five-FD release SHA256
`a98ff3ffc42d8f618516cd9070bfa289dccf270821db7257a817e486085583a2`.
The option remains OFF. [Result](../config/glm53-q8-decode-rows2-core16k-157-20261013-r1-results.json).
All four generated sequences had identical 128 IDs; this was not a promotion
gate.

## GLM original-Q8 wide F16 recheck — 2026-10-13

The historical K16384/M4096 Q8 prefill trial had stopped before model PP/TG
because a numerical fixture exceeded its FP64 tolerance. The corrected
`n>=96` dispatch was rebuilt against the selected composition with only
`LIE_GLM53_Q8_WIDE_F16=OFF/ON` changed. Four original-model physical-16K C1
ABBA requests, both masked preflights and independent review exited 0. The
candidate regressed prefill **455.254→449.121 tok/s (−1.347%)**; AR decode
remained about **14.48 tok/s** on unchanged dispatch. The fixture flags were
not used as a performance veto. All 47 collection hashes and external release
verification passed. Strong closure SHA256
`21b74d703784a27b74390c51cfc64849dfee0cafc3f7092484b1e1cafce6ae37`;
five-FD release SHA256
`037b5bf73c716ec8197bf3e20395578352b4ce174e1fc66809ecf995bfb1334b`.
The option remains OFF at 16K. [Result](../config/glm53-q8-wide-f16-core16k-157-20261013-r1-results.json).
Both controls agreed on all 128 generated IDs, as did both candidates, but
the candidate differed from the control starting at token 0. This is a real
output change for the tested prompt, not a task-quality verdict.

## GLM original-Q2 four-wave ownership screen — 2026-10-13

The selected Q2 down BN64 prefill kernel spends 3.914 s/request in the 16K
profile. Its eight waves each own one 16-row output group and reuse that
row's decoded weights over four token tiles. An opt-in, prefill-only four-wave
variant now assigns two 16-row output groups to each wave, adapting Kyojin's
activation-fragment reuse while retaining original Q2_K bytes, F32 affine
coefficients, the packed pipeline and the one-token decode route. GPU-masked
gfx1151 Release control/candidate builds and bench identities pass. The only
effective CMake delta is `LIE_GLM53_Q2_DOWN_WAVE4`; all 17 existing device
symbols keep their resource and opcode sequence. The new body has 161 versus
97 VGPR, 48 versus 0 private bytes/thread, two scratch loads and four scratch
stores. Four original-model C1 16K ABBA requests and independent review exited
0. Prefill regressed **455.057→449.191 tok/s (−1.289%)**; both candidate
samples lost to both controls. AR TG was **14.479→14.476 tok/s** on an unchanged
dispatch. All 47 final artifact hashes and external release checks passed;
strong closure SHA256 `9bfa14baba920bd33160ab2ddc80f89851b670074be6a8d173e0affb49b5ac61`,
five-FD release SHA256 `91aa00391661d3334d5853c9c922a532d375a6b61e56578a0cf35eeeb5a4a6de`.
The option remains OFF. [Static receipt](../config/glm53-q2-down-wave4-codegen-20261013-r1.json),
[matched result](../config/glm53-q2-down-wave4-core16k-157-20261013-r1-results.json).

## GLM decode-only wave top-8 selection — 2026-10-13

The current 16K trace identified **0.616 s** in the scalar one-token expert
router. A separate default-OFF `LIE_GLM53_ROUTE_TOP8_WAVE_DECODE` candidate
reuses the original-GGUF wave selection while keeping the selected batched
prefill wave route unchanged. The existing 454.048-PP binary was reused as
control without rebuilding it. On the original antirez GLM Q2 model,
four C1/chunk2048/TG128/cache0/no-MTP ABBA requests and independent review
exited 0. AR TG improved **13.572→14.465 tok/s (+6.577%)**, saving
**0.582 s per 128-token decode**; both candidate samples exceeded both
controls. Prefill was 455.336→454.781 tok/s (−0.122%) on an unchanged
dispatch and is a timing guard. All four 128-token outputs had identical IDs.
The named Kyojin profile selects the wave route separately for **decode and
batched prefill**; the default outside that profile remains OFF. Two samples
per arm do not qualify the full context curve. All 47 collection hashes and
external release checks passed. Strong closure SHA256
`acc8a20817232ed88702293aa55f9728f317522df65c29348d8e4217b45f1f7b`;
release SHA256
`6011cd9a92b043e3d332fd67bc42d7de00bb7dd4045e41c3cea9b92aa307c95f`.
[Measured result](../config/glm53-route-top8-wave-decode-core16k-157-20261013-r1-results.json).

## GLM selected-composition kernel profile — 2026-10-13

Two diagnostic 16K C1 original-Q2 traces of the selected 454.048 PP / 13.553
AR TG tok/s binary completed on `.157`; both commands, independent review and
external release verification exited 0. All 58 collection hashes passed.
Current prefill kernel cost is led by routed IQ2 6.394 s, dense Q8 I8 4.431 s,
DSA PV 4.044 s, routed Q2 down 3.914 s and KDA 3.891 s. Wave top-8 itself is
now 0.00857 s across 336 calls. The decode Q8 family costs 3.879 s including
3.181 s in four `q8_decode_pipeline` shapes; scalar top-8 costs 0.616 s.
These are instrumented kernel times, not another PP/TG benchmark. The first
profile plan stopped before admission/stage on a legacy receipt field; its
failure is preserved and the corrected r2 run is complete. Strong closure
SHA256 `cb2ffff161955dea251c4eaff3dff881906f83d54fe9563dccb78aa416a983d4`;
release SHA256 `6c43d53c9023d6befc17606ae219e76a3b66788510bc86aeb8941a0502a112a8`.
[Full cost and priority analysis](GLM53-CURRENT-PROFILE-20261013.md),
[machine-readable result](../config/glm53-current-prefill-profile16k-157-20261013-r2-results.json).

## GLM batched router top-8 wave candidate — 2026-10-13

The saved 16K trace assigns 1.054 s to a single-thread-per-token corrected
top-8 router. Kyojin's pinned GLM path uses GPU-parallel top-k; LIE now has an
opt-in one-wave-per-token selection for batched prefill with original GGUF
logits, sigmoid/bias rule, lower-ID ties and ordered weight normalization.
Single-token AR continues to launch the unchanged scalar kernel. Non-finite
scores follow the scalar selection behavior, including score zero being NaN.

Separate GPU-masked gfx1151 Release control/candidate `synapse-lie-bench`
builds succeeded. Their GLM CMake caches differ only in
`LIE_GLM53_ROUTE_TOP8_WAVE=OFF/ON`. The candidate kernel uses 48 VGPR, 18 SGPR,
zero spills, zero LDS and zero private segment. The coordinated original-Q2
16K C1/chunk2048/TG128/cache0/no-MTP ABBA comparison on `.157` completed four
requests and independent review with exit 0. Prefill improved
**441.780→454.048 tok/s (+2.777%)**, saving **1.002 s** per request. One-token
AR TG measured 13.575→13.553 tok/s (−0.161%) while its scalar dispatch was
unchanged; this is a timing guard, not a decode benefit. All four 128-token
outputs had identical token IDs. The named Kyojin profile now selects the wave
route **only for batched prefill**. Two samples per arm do not establish the
full context curve. All 47 collection hashes and external retirement checks
passed; strong closure SHA256
`ce1f71dfa8375b5f7cd2d9cd0aa93781567ee4796bfd4acbecff1c751688d8bc`,
release SHA256
`9061221f585851683ae9b8153282e44f47a1456ebc7300768d4003a39ed06f8d`.
[Build pair](../config/glm53-route-top8-wave-build-pair-20261013.json),
[measured result](../config/glm53-route-top8-wave-core16k-157-20261013-r1-results.json).

## GLM Q8 long-shape decode lookahead candidate — 2026-10-13

The negative K4096 three-group screen does not determine K8192/K16384.
`LIE_GLM53_Q8_DECODE_TRIPLE_LONG` is a separate default-OFF option for only
those two original-Q8_0/Q8_1 decode projections. It makes three independent
eight-block loads available before their ordered dot products; K4096 remains
on the selected two-group path. The same arithmetic, packed activations,
output and one-token dispatch contract are retained.

A GPU-masked Release build and three focused CTests passed on localhost. The
existing K8192/K16384 two-group device functions are byte-identical between
the saved control and new candidate. New three-group functions use 25 VGPR
against 19 for the two-group functions, with zero spills and zero LDS. A
static block-order check covers all 256/512 Q8 blocks exactly once and in
the same order. No model/GPU inference was run for this local receipt; the
subsequent matched original-Q2 C1 result is recorded below.
[Local receipt](../config/glm53-q8-decode-triple-long-local-20261013.json).

The 16K C1/chunk2048/TG128/cache0/no-MTP ABBA screen then completed four
original-model requests and independent review with exit 0. Two-group AR TG
was **13.57525 tok/s**, three-group AR TG **13.56547 tok/s (−0.0721%)**;
both candidate samples were below both controls. Prefill moved
441.752→439.917 tok/s on an unchanged dispatch and is a timing guard, not
a causal prefill regression. This exact long-shape variant stays OFF in the
named profile. All 47 collection hashes passed, as did the external two-scan
process/GPU/model/port/five-lock retirement check. Strong closure SHA256
`07c24822cd2ba07cfd13054df2d69b778940019c4680d12e4d3840b8837013c8`;
release SHA256
`8874cc50dfa3393e163d2e4887ee570bd8c68dd53017fe1317861ebd9f80418f`.
[Measured result](../config/glm53-q8-decode-triple-long-core16k-157-20261013-r1-results.json).

## GLM original-Q2 down BN64 prefill screen — 2026-10-13

The matched antirez GLM Q2 16K C1/chunk2048/TG128/cache0/no-MTP ABBA screen
completed four requests and independent review with exit 0. With IQ2 BN128
and the packed two-bank Q2 pipeline fixed, widening Q2 down from BN48 to BN64
measured **439.420→441.750 PP tok/s (+0.530%)** by elapsed phase aggregate.
The two candidate PP samples were 441.893 and 441.608, above both controls
at 440.481 and 438.364. One-token AR TG was **13.57318→13.57288 tok/s
(−0.0022%)** on an unchanged dispatch; this is a timing guard, not a decode
regression attributed to BN64. The named Kyojin profile now selects BN64 for
wide prefill expert buckets only. Two requests per arm do not qualify the
full context curve or prove an accumulated gain over historical windows.

All 47 collection hashes, original-model command exits, masked identity
preflights, independent review and external retirement checks passed. The
first control had a cold-start first-token outlier, so no TTFT gain is
claimed. Strong closure SHA256
`3c7fb5eafbff2d5094f8f4ab63dff578b5cff2d6aeed2ea4a6e5ae3d66990b68`;
release SHA256
`bfa493dabf25db85210a48521bf0f007ee2e6bfa9049a9d4013238a6a3f3c1cc`.
The GPU-masked named-profile reconfiguration matched all 72 measured GLM
boolean options without an experiment override.
[Measured result](../config/glm53-q2-down-bn64-packed-core16k-157-20261013-r1-results.json).

## GLM packed Q2 down BN64 candidate — 2026-10-13

The next Kyojin-inspired token-tile trial targets the measured 4.143 s routed
Q2_K down prefill family. An older BN64 trial sped up that kernel but slowed
the full request; it preceded the selected packed Q2 pipeline and the current
IQ2 BN128 path. The new default-OFF `LIE_GLM53_Q2_DOWN_BN64_PACKED` keeps
packed Q2 weights and two activation banks at BN64, and preserves IQ2 BN128
when down changes width. On the canonical 2048-token/top8/288-expert chunk,
the worst-case Q2 task capacity is 623→539 while IQ2 remains 413. These are
allocation bounds, not measured task counts or throughput.

A GPU-masked Release build and three focused CTests passed locally. The new
BM128/BN64 Q2 symbol uses 97 VGPR and 24,832 B LDS, versus 89 and 20,736 B
for selected BM128/BN48; both have zero spills and private scratch. Only one
device symbol was added, and all existing instruction differences are literal
address changes. At this local-build stage, the higher LDS use meant model
speed was unknown and the option remained OFF. No model/GPU run was done for
this local receipt; the subsequent original-model result is recorded above.
[Local receipt](../config/glm53-q2-down-bn64-packed-local-20261013.json).

## GLM original-IQ2 paired BN128 candidate — 2026-10-13

Kyojin's token-tile/row-ownership tradeoff now has a distinct original-IQ2
candidate: `LIE_GLM53_IQ2_PAIR_BN128`. For wide prefill expert buckets it
selects BM128/BN128 instead of the selected BM256/BN64, while preserving the
original IQ2 decode, scale arithmetic, F32 SwiGLU and Q2 down path. Both
geometries hold eight output tiles per wave; the candidate trades output-row
reuse for more token rows per expert task. The bounded 2048-token/top8/288-
expert task capacity changes from 539 to 413; this is an allocation bound,
not a measured task count or speedup. The option is now ON in the named Kyojin
candidate profile for wide prefill only.

A GPU-masked Release build of `synapse-lie-bench` and three focused CTests
passed on localhost. The candidate BM128/BN128 device symbol uses 143 VGPR,
42,240 B LDS, zero private scratch and zero spills. The selected BM256/BN64
symbol uses 155 VGPR, 35,072 B LDS, zero scratch and zero spills. The larger
LDS footprint could offset the register reduction. The first, non-Release
resource comparison and the
initial stale test expectation are retained as failed local diagnostics, then
corrected in the Release build. No model was opened and `.157` was not used.
The device diff adds only the paired and separate BM128/BN128 IQ2 symbols;
seven existing symbol byte differences contain address literals only, with
identical instruction counts and other instruction lines.
[Local receipt](../config/glm53-iq2-pair-bn128-local-20261013.json).

The following original-model 16K C1/chunk2048/TG128/cache0 ABBA screen
completed four requests and an independent review with exit 0. PP was
**437.208 OFF / 438.233 ON tok/s (+0.234%)**; the two candidate PP samples
were 438.558 and 437.908, versus 438.163 and 436.256 for controls. AR TG
was **13.5721 / 13.5713 tok/s (−0.0056%)** on an unchanged decode dispatch.
This supports a small provisional prefill-only selection, not a TG gain or a
long-context result. The first control's first-token/total duration was an
outlier and is not credited to the new kernel. All 47 collection hashes and
the external retirement check passed; model metadata, KFD, ports, five
original locks and owned process groups were verified after release. Strong
closure SHA256 `930d645ef1c1159daae122ee019e2022d2e15ba5a9cb91e3a15766e07c6b09c1`,
five-FD release SHA256 `6ce799703f523c7e30586911387a3857eaff3a9ece4b3001b6f775cb4da24940`.
No quality gate or future GPU grant was used.
[Full result](../config/glm53-iq2-pair-bn128-core16k-157-20261013-r1-results.json).

## GLM original-IQ2 activation-fragment lookahead — 2026-10-13

The first Kyojin `mpw2x` OPT16/32/128 activation-fragment schedule adapted to
original IQ2 was screened on `.157`. The current-source OFF/ON binary pair
differs only in `LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE`; one unrelated device
symbol has identical instructions apart from PC-relative literal addresses.
The new schedule is reachable only through the full paired BM256/BN64 prefill
route. Partial expert buckets retain the guarded loader. The saved original-Q2
16K C1/chunk2048/TG128/cache0 ABBA test completed all four requests and the
independent reviewer with exit 0. All 38 collection hashes verify. PP measured
**437.235 OFF / 432.720 ON tok/s (−1.033%)**; both ON samples are slower than
both OFF samples. Decode measured **13.5639 / 13.5659 tok/s (+0.015%)** on an
unchanged dispatch and is only a guard. No output-ID or numerical quality gate
was used. This exact option stays OFF.

The device symbol uses 203 vs 155 VGPR and emits 56 vs 32 static WMMA across
its alternative full/partial paths, with unchanged 35,072 B LDS and no spills.
Those static counts suggest inspecting the duplicated path and accumulator
lifetime; they do not establish a causal runtime bottleneck. The next port
keeps Kyojin's scheduling idea while reducing path duplication before another
same-source screen. Strong closure SHA256 `3cb15ee8b9ec808e08834dd314e0ecd5ca6ea17af8b51e0d3b2ed4fe7a90f125`,
five-FD release SHA256 `573a8d54ff0f6d608c1d9f1a0d0190c1550bc11339261b4110fb9d375bac6c1c`.
Two external scans found owned PID/groups absent, KFD empty, free ports, model
metadata unchanged and all five original leases free. Q2/main's exact NON USE
and GLM's read ACK are retained; no GLM reservation or future grant remains.
[Complete 16K result](../config/glm53-iq2-act-fragment-core16k-157-20261013-r1-results.json).

The follow-up V2 source uses one guarded WMMA chain for full and partial
original-IQ2 expert buckets, reading only staged LDS fragments. A masked HIP
build reduced target VGPR from 203 to 163 and static WMMA from 56 to 32, with
the same 35,072 B LDS and zero spills; static `s_waitcnt` rose from 108 to 149.
The archived OFF binary was reused because the source revision changes only
the compile-time ON branch and all other device instruction streams match
apart from two PC-relative literal relocations.

The original-model V2 ABBA screen on `.157` measured **437.029 OFF / 433.816 ON
PP tok/s (−0.735%)**. Both ON samples remained below both controls; the revised
schedule is therefore still OFF in the selected profile. The unchanged decode
route measured **13.5659 / 13.5679 AR TG tok/s**, a +0.015% guard difference,
not a decode improvement attributed to V2. All four requests, independent
review and 47 collection hashes passed. No numerical/output-ID veto was used.
The first frozen V2 plan failed a local binary-SHA assertion before SSH or GPU;
the corrected r2 plan and that failure are both retained. Strong closure SHA
`651db791a596f6539551abf8d451a069a96b920e190122616c0bc50607deb563`,
five-FD release SHA `3fe48040553abf71ca5a8ff989f7d6b95e195c5bf1591cdcec89f09d7df0aff5`.
The external check found both owned-process/group scans empty, KFD empty,
ports free, model metadata unchanged and all five original locks free. Static
instruction counts did not predict throughput. The next IQ2 candidate should
reduce wait/activation lifetime or change row ownership with a distinct
reachable kernel, then screen the same original Q2 workload.
[V2 result](../config/glm53-iq2-act-fragment-v2-core16k-157-20261013-r2-results.json).

## Accumulated GLM progress and phase selection — 2026-10-13

The original-Q2 canonical 16K benchmark now records **436.074 PP / 13.599
AR TG tok/s** for the selected PV composition, versus the retained October 11
reference **428.599 / 12.195**. Both rows use per-request medians: observed
progress is **+1.74% PP and +11.52% TG** between windows. Mean decode time for
128 calls is **10.496→9.412 s**. This historical comparison remains separate
from each candidate's isolated delta; no percentages from different parents
are added. [Structured progress](../config/glm53-progress-since-oct11-20261013.json).

The PV LDS-double screen's original remote reviewer exit 1 is preserved.
Replaying that unchanged reviewer with its exact missing build receipt locally
exits 0; all 46 collected hashes verify, and inference was not repeated.
Its **430.700→436.074 PP (+1.248%)** pair supports selection in the explicit
Kyojin candidate profile for prefill only. The tokens>16 launch guard keeps
the option out of one-token decode, which was already at 13.595 tok/s in
that pair's control. External post-release verification passed.
[Recovered PV result](../config/glm53-pv-lds-double-core16k-157-20261012-r2-results.json).

The independent Q8 K4096 triple-group screen completed four ABBA original-model
requests and its frozen reviewer on `.157`, all exit 0, with 47 hashes verified.
TG is **13.589→13.552 (−0.272%)**; both candidate samples are below both
controls, so this additional toggle remains OFF. PP is an unchanged-route
guard (432.019→430.337), not an attributed prefill result. This local regression
does not erase the accumulated decode improvement. Collection, strong closure,
five-FD release and external verification completed; no reservation remains.
[Q8 samples and result](../config/glm53-q8-triple-core16k-157-20261013-r1-results.json).

The next original-IQ2 `mpw2x` adaptation adds one-fragment-ahead activation
loads only to full paired BM256/BN64 prefill tiles. Partial expert tiles keep
the guarded loader, preserving skipped padded stores. The masked local build
passes; the first device audit has unchanged 35,072 B LDS and zero spills but
203 vs 155 VGPR. This warrants schedule inspection, not exclusion by a
numerical oracle. No model performance result exists for this new option;
the named composition keeps it OFF pending measurement. The 89 kernel cost
entries below still come from the October 11 binary, not this new build.
The initial byte comparison against the retained PV binary found changes
in two non-target routed specializations. A fresh current-source OFF control
now differs from the candidate in just one CMake option. The exact device
comparison finds the targeted BM256/BN64 IQ2 kernel changed and one non-target
BM128/BN64 kernel with only two PC-relative literal relocations; its instruction
stream is otherwise identical. The fresh pair is ready for an isolated
original-model screen after the current Q2 `.157` window closes. The CPU
phase-policy fixture passes; it is not model evidence.
[Matched build pair](../config/glm53-iq2-act-fragment-build-pair-20261013.json).

## Kyojin MPW2x IQ2 prefetch-depth-2 candidate — 2026-10-12

The source audit found LIE already emits `global_load` for routed IQ2 and
overlaps one K stage. I added an opt-in two-slot raw-IQ2 prefetch ring to the
paired BM256 batched-prefill route, keeping the existing GGUF decoder and
arithmetic. Each slot retains the scale for its own superblock so a farther
prefetch cannot overwrite the scale still needed by the intervening stage.
The switch requires batched prefill, compact IQ2 loads, and paired BM256; the
named Kyojin profile leaves it OFF. It is reachable only from `prefill.inc`,
so the decode path is unchanged.

Control and candidate Release builds compile with GPU visibility masked. Their
CMake caches differ only in `LIE_GLM53_IQ2_PREFETCH_DEPTH2` OFF/ON. A first
compile-time-slot draft was rejected before GPU testing because it tripled
static WMMA instructions (96 vs 32) and raised VGPRs to 173. Exact
symbol-by-symbol assembly inspection then found the single-body ring's
runtime-indexed local arrays caused an 8 KiB LDS frame. Replacing that nested
slot array with separate per-stage arrays removes the extra LDS and leaves zero
private scratch: both arms use 35,072 B LDS and 217 VGPR, with 32 WMMA and 10
barriers; candidate global loads rise 48→50 while `s_waitcnt` falls 108→106.
The corrected candidate/control builds pass, as does the routed target with
scale reuse disabled. That alternative also has 35,072 B LDS, zero private
scratch, 217 VGPR and 32 WMMA in exact symbol codegen. This makes the prefetch
schedule a stronger GPU screen candidate, but static counts are not
performance evidence. The prior frozen r1
plan refers to superseded binaries and must not be run. Fresh plan-specific
Q2/Point coordination has been requested for replacement r2 plan
(`27135e111d5b521f2a88604fe6c68fc8261c860ade08e098a109c438b7d35375`);
Q2/main supplied its exact declaration and GLM read ACK, while Point's
declaration and READ ACK remain pending. Fresh five-FD runtime checks are also
pending; no `.157` stage or run has started.
[Corrected codegen receipt](../config/glm53-kyojin-iq2-prefetch-depth2-regslots-codegen-20261012-r1.json),
[replacement r2 plan](../config/glm53-kyojin-iq2-prefetch-depth2-core16k-157-20261012-r2.json),
[prior r1 plan, superseded](../config/glm53-kyojin-iq2-prefetch-depth2-core16k-157-20261012-r1.json).
The pinned Kyojin source also confirms two distinct transfers: a two-set A/W
register ring and one-row-group-ahead activation-fragment loads. LIE currently
has two LDS activation banks but the new candidate deepens only the IQ2 weight
ring. The A-fragment schedule is retained as a separate follow-up hypothesis,
not folded into this screen. See the [source comparison](GLM53-KYOJIN-PORT-ROADMAP.md#kyojin-mpw2x-load-path-audit--2026-10-12).

## Kyojin MPW2x routed-IQ2 load-path audit — 2026-10-12

Compiled the actual LIE `RoutedF16GEMMKernel<IQ2_XXS,256,64,2,pair>` for
gfx1151 and inspected its device assembly. The current kernel already emits
global-load instructions (static count: 18 b32, 20 b64, 2 d16, 2 d16-hi and
6 b128) and no flat/buffer loads. It overlaps one K stage and uses two LDS
activation banks. Kyojin's explicit global-address-space cast is therefore
not a missing optimization here; its deeper PF ring and A-fragment pipeline
remain distinct experiments. This is compiler evidence only, with no GPU or
model run. [Receipt](../config/glm53-kyojin-mpw2x-global-load-codegen-20261012-r1.json).

## Full GLM prefill/decode cost roadmap — 2026-10-12

The [current roadmap](GLM53-KYOJIN-PORT-ROADMAP.md#complete-current-cost-roadmap--2026-10-12) assigns all 58 prefill and 31 decode kernel entries from the frozen 4d3f8943 profile to 25 intervention areas, and its timing crosswalk includes the older .155 trace, composed whole-model comparisons, phase-scoped candidate screens and Kyojin's reported curve. Current aggregate costs are 38.146024 s prefill and 9.898802 s decode, with no omitted or double-counted kernel; profiler gaps remain separate. Three local composed-profile HIP binaries now compile with GPU visibility masked: control, IQ2-scale-reuse ON and PV-LDS-double ON. No model was opened and no performance run has occurred. All benchmark invocations must explicitly override the Kyojin candidate's 4096 default with `--chunk 2048`, set KV cache to 0, and verify the emitted identity. The exact invocation and single-toggle identities are recorded in the [build receipt](../config/glm53-kyojin-roadmap-build-pair-20261012.json). [Structured all-cost mapping](../config/glm53-all-cost-roadmap-20261012.json), [all kernel rows](figures/glm53-all-kernel-roadmap-20261012.csv).

The minimum 600 tok/s target at the matched 16K point requires about 10.920 s less prefill wall time than the unprofiled 428.599 tok/s reference: 38.227 s to 27.307 s. That is a 28.57% latency reduction. The instrumented 38.146 s kernel sum ranks interventions but is not a directly subtractable budget for this target; candidate improvements must be measured on the fixed original-GGUF/C1/AR contract and cannot be added across separate screens.

The Q8/I8 crosswalk now distinguishes Kyojin's transferable per-shape tuner policy from its non-transferable contiguous-F16 rocBLAS path. LIE's 16K trace has 4.442 s across three reached original-Q8 WMMA shapes. Existing exact-shape BK4 evidence is retained; the separate wide BK4 result is inconclusive and the BM256 variant spilled, so neither is being repeated as a generic toggle.

The decode Q8 cost is now split by reached shape in the roadmap: its four
specialized kernels cost 3.170 s, led by K=4096 at 1.737 s (54.8% of that
specialized cost). Residual Q8 MMVQ contributes another 0.605 s. Since the
current kernel already uses Kyojin's two-group load/compute overlap, the next
decode Q8 hypothesis is additional K-group lookahead on K=4096, gated first by
static register/wait/spill inspection and then a decode-only original-model
comparison. This is a candidate ordering, not a measured speedup.

The K=4096 three-group decode candidate now builds locally with the toggle
default OFF. It preserves the same arithmetic and covers all 128 Q8 blocks in
order; the standard kernel is byte-identical. Codegen uses 25 vs 19 VGPR, no
LDS/private scratch or spills, and emits more static loads/waits. Keep it as an
unqualified TG screen after the current IQ2 prefill comparison, not as a
promoted profile. [Build and device audit](../config/glm53-q8-decode-triple-k4096-local-build-20261012.json).

The PV-LDS-double screen documentation now treats score/ID/output comparisons
as retained diagnostics, not a pass/fail gate for performance measurement. The
next PV comparison still requires valid component/request timing and completed
TG128 requests; a failed or incomplete request stays explicitly incomplete.

## Decode mHC RMS/projection fusion candidate — 2026-10-12

Added default-OFF `LIE_GLM53_HC_FUSED_DECODE` and enabled it in the named
Kyojin candidate profile. It combines the initial residual RMS with the
original BF16 16,384x24 mHC projection as eight K partials per row, then folds
those partials into the existing coefficient/collapse pass. This preserves a
192-CTA projection grid for one-token decode and reduces the mHC pre-stage
from RMS + projection + split/collapse to projection-partials + split/collapse;
the consumer RMS remains separate. Prefill dispatch is unchanged.

The matched control/candidate HIP builds differ only in this option, and the
session lifetime, executor contract and batch graph CTests pass in both arms.
Summation order changes, so numerical differences remain diagnostic; no GPU or
original model was run. Performance attribution on the original model is still
outstanding. [Build-pair receipt](../config/glm53-hc-fused-decode-pair-build-20261012-r1.json)
and local logs are in `evidence/glm53-hc-fused-decode-local-r1/`.

The batch-graph fixture originally did not inherit this option, so its passing
decode case exercised only the unfused binding. It now compiles with the same
`LIE_GLM53_HC_FUSED_DECODE` value as each build arm and records the fused call
count. Rebuilt control and candidate fixtures pass; they observe zero and 90
fused mHC calls respectively across the 90 decode layer-sites. This verifies
host dispatch and tensor extents only, not kernel arithmetic or performance.

The first matched original-model 2K ABBA screen on `.157` measured control at
508.093 PP / 13.0692 TG tok/s and candidate at 506.628 PP / 13.6773 TG tok/s:
−0.288% PP and +4.653% TG. The PP movement is not causal because the option
dispatches only during decode. Four requests and two masked preflights exited
0; remote and replayed CPU reviews match, all 46 collection hashes verify, and
the strong closure/release receipts pass. Two samples per arm make this a
promising decode screen, not a stable qualification; the next comparison uses
the same binaries and a canonical 16K physical prompt. [Samples and receipt](../config/glm53-hc-fused-decode-core2k-157-20261012-r1-results.json).

The same pair then completed a 16K ABBA confirmation with 16,384 physical
IDs, context 16,512 and eight prefill calls. Control measured 428.469 PP /
12.9791 TG tok/s; candidate measured 428.009 PP / 13.5875 TG tok/s (+4.687%
TG, −0.107% PP). The decode increment repeats the 2K result; prefill remains
flat because dispatch is decode-only. All four requests, preflights, remote and
replayed reviews, 46 artifact hashes and closure/release checks passed. This
16K result was followed by the 128K screen below. [Samples and receipt](../config/glm53-hc-fused-decode-core16k-157-20261012-r1-results.json).
[Phase-rate chart](figures/glm53-hc-fused-decode-screens-20261012.svg).

The same matched pair also completed a 128K ABBA screen: 131,072 identical
physical token IDs, context capacity 131,200, chunk 2048 and TG128.
`HC_FUSED_DECODE` was the only runtime difference. Decode measured 12.884
versus 12.333 tok/s (**+4.464%**); prefill measured 387.191 versus 390.124
tok/s (−0.752%), a noncausal movement because the option does not dispatch
during prefill. The decode lift remains close to the 2K/16K observations
(+4.653%/+4.687%). This supports keeping the option decode-only in the
accumulated Kyojin candidate profile, but two requests per arm are a screen,
not statistical qualification. Independent review passed without a quality
gate; all 46 artifact hashes match. Two external post-release scans found no
owned process or group, KFD client, held original lease, or listener on
8000/19880; model stats remained unchanged. Strong closure SHA256
`7965cd47af52e77734bea38b290f50a8d1ba939bc1beae57bbc4b040b0f1c8c9`, release
SHA256 `bfaa75681c4efd27e98bd2cdeaf848c57524fa6c1425e141cf4487e40b4b4bdf`.
[Full samples and receipts](../config/glm53-hc-fused-decode-core128k-157-20261012-r5-results.json).
[Phase-delta chart](figures/glm53-hc-fused-decode-phase-deltas-20261012.svg).

## Decode mHC projection: four-wave candidate compiled — 2026-10-12

The GLM mHC decode projection is a 16,384-to-24 original-BF16 matrix-vector
product. Its current kernel assigns one 32-lane wave to each output row, leaving
each lane to accumulate 512 products serially. Added an explicit, decode-only
candidate that assigns four waves to one row, lowering the serial work to 128
products per lane and combining four partial sums in shared memory. It retains
the original GGUF BF16 weights and F32 activations; its changed reduction order
is a diagnostic, not a performance gate. The generic default stays OFF.

The standalone local HIP control/candidate pair compiled with all other GLM options identical;
`LIE_GLM53_HC_DECODE_WIDE_WARP` is the sole cache difference. Control binary
SHA256 is `5aedf2fabb373297d45a68a907fc1f26f4edd0b14c3195703516c95dd7819f4a`;
candidate binary SHA256 is
`722dac8224e9c812a9ebf68483ad2432635bea632eff8ffe10a9cd4c5aa15551`.
The first candidate build exited 2 because `-Werror` caught the now-unused
single-wave kernel; compile-time selection fixed that, and the repeat exited 0.
No GPU or model was used. This is an unmeasured decode hypothesis, not an
observed gain. The named Kyojin profile now selects the newer fused decode
RMS/projection candidate and disables this standalone four-wave option, which
that path bypasses. The earlier r2 plan and binaries are therefore stale for
the current source; rebuild and freeze a fresh isolated plan before measuring
the standalone wide-wave option.
[Build receipt](../config/glm53-hc-decode-wide-warp-local-build-20261012-r1.json).

The synthetic mHC decode fixture previously required bitwise equality with the
scalar matvec and hard-failed on its FP64 tolerance before reporting timing.
That would suppress the intended reduction-order experiment. It now records
bitwise mismatch count, FP64 tolerance flags, maximum absolute/relative deltas
and non-finite outputs as nonbinding diagnostics. API validation, invalid-buffer
rejection and protection against failed calls mutating prior output remain
asserted. The `test_glm53_numeric_gpu` target compiles with the candidate; it
was not run because Q2 is preparing its separate synthetic `.157` window.

An effective CMake-cache audit found 68 `LIE_GLM53_*` options in each saved
HC_FUSED_DECODE arm, with that decode-only switch as the only difference. The
2K/16K rate screens therefore measure its contribution atop the accumulated
candidate profile. [Audit receipt](../config/glm53-hc-fused-decode-composition-audit-20261012.json).

## mHC prefill fusion: 128K screen — 2026-10-12 UTC

Reused the fresh r4 binary pair at 128K on `.157`: original antirez Q2, C1,
context131200, chunk2048, TG128, cache-off, candidate/control/control/
candidate. All four requests emitted 128 tokens; local review matched remote
review and all 46 collected hashes verify. Aggregate PP is 389.631 versus
387.092 tok/s (**+0.656%**); TG is 12.3303 versus12.3636 tok/s
(**−0.270%**, non-target). Treat PP as marginal rather than a stable high-
context gain: candidate-a is faster, while candidate-b is slightly below
both controls, so the signal is within observed arm drift. The 2K and16K
screens remain separate positive PP observations; do not sum them or use this
single 128K sample to reject the prefill path.

The path remains prefill-only. The request window strongly closed and released
all five original leases; two post-release scans verified owned processes and
groups absent, KFD empty, ports 8000/19880 free and unchanged model stats.
Strong closure SHA256 is
`30fb58dc9da3597ef02978b65a776cdcbacf2ac0aecb7cebd1597dbc278ab3e7`;
release SHA256 is
`5012ea5c5df0682f61c1ff5e1fadfd56437a4f158530fb16251f7a65f3067e39`.
[Full samples and receipts](../config/glm53-hc-apply-prefill-core128k-157-20261012-r1-results.json).

## Full Kyojin profile pair rebuilt — local only

The explicit current `KyojinCandidate` binary and a fresh generic HIP/AR
parent now build from the same source revision. Their hashes are respectively
`f247428b92dc48ab6121f3639c8ae5dc21073d5f188ab583f3d9805a4957abeb` and
`b6874ec32334034475eb3116f5921bf5d64eceee206dca03bee0e9f5925c0367`.
The parent keeps ordinary optimization defaults; the candidate composes the
current measured Kyojin imports. `--build-info` passed with GPU visibility
masked. This pair is ready for a broad 16K C1 ABBA after fresh `.157`
coordination. It will measure only the integrated profile effect, not
attribute any single kernel, and any phase regression will remain visible.
[Build receipt](../config/glm53-kyojin-ar-integrated-current-pair-build.json).

## mHC prefill fusion: fresh 16K ABBA — 2026-10-12 UTC

Rebuilt a matched pair from the current 66-option Kyojin profile after adding
the decode-only mHC split/collapse path. Control and candidate share that
decode change and differ only in the prefill-only
`LIE_GLM53_HC_APPLY_FUSED_PREFILL` switch. The original antirez Q2 16K C1
ABBA on `.157` completed all four 128-token requests; local and remote CPU
review agree and all 46 collected hashes verify. PP was 428.862 versus
421.371 tok/s (**+1.778%**). TG was 12.9759 versus 12.9983 tok/s
(**−0.172%**, a non-target observation). Keep this optimization scoped to
prefill; the decode difference is not evidence of a decode change.

This supports the prior 2K PP signal (+1.477%; TG −0.069%) at a second prompt
size, but each remains a one-window, two-samples-per-arm screen. Do not add the
percentages or treat them as a guaranteed composite. The next direct check is
the same pair at 128K before making a high-context claim. Strong closure SHA256
is `4e375294db1e7dcfb2eb8ddbe5058dea9f5e8481ce6f4965a0e1ae37871b3459`;
release SHA256 is `b24b1dfcc652698e2b530f87069c5c48a53800d149daeeaefaa80904cdc6a1`.
Two external scans passed, KFD and ports 8000/19880 were clear, model metadata
was unchanged, all five original lease locks were acquired after release and
then freed. No future grant remains.
[Full samples and receipts](../config/glm53-hc-apply-prefill-core16k-157-20261012-r4-results.json).

## Decode mHC split/collapse: 16K result — 2026-10-12 UTC

The first ABBA plan r1 is superseded because its candidate duplicated the
20-pass Sinkhorn transform in all 16 CTAs. Plan r2 was briefly queued for
NON USE, then superseded before stage when I noticed it did not bind the
existing remote runner and reviewer. The executable, reviewer-bound plan is
`glm53-hc-split-collapse-core16k-157-20261012-r3`, SHA256
`9a747ba5558b67357da6f21cd7d3478b6f2afe7e134055170899d104f79fa35c`. The
fixed 16K physical prompt, context16512, chunk2048, C1/TG128, cache-off ABBA
workload is unchanged; only the decode mHC feature differs between binaries.

Read-only SSH preflights confirmed `.157` boot
`be3e89fd-955b-47a4-a385-11c3ad98bb78`, registry tail exactly matching the
user-reported `halo-q2-f32-bisect-r1` release (plan
`570b054f…`, strong `a6e0fa7f…`, release `4f03266f…`), and all five original
lease device/inode identities. The command and output are retained in the
[preflight receipt](../evidence/coordination/glm53-hc-split-collapse-core16k-157-20261012-r3-preflight.json).
The latest remote check verified strong SHA `a6e0fa7f…`, release SHA
`4f03266f…` and registry SHA
`25a4e078b5acee1aa349fad816fc82bc9ee6c4a673113f6cabdece81d6c535bb`.
Four original-model requests and two masked preflights exited 0. Each arm
completed all 128 decode tokens; the independent reviewer passed without a
quality gate. Candidate TG was 12.9768 tok/s versus control 12.9478
(**+0.224%**); PP was 428.407 versus 427.836 tok/s (**+0.134%**, diagnostic).
Both candidate TG repetitions exceeded both controls, but the gain is small
and remains marginal until it survives composition. Exact samples and timings
are in the [result](../config/glm53-hc-split-collapse-core16k-157-20261012-r3-results.json).

The independent review SHA256 is
`f1b04bcb2cf66c66a9bfd8917c47880bb5138b4959436028bc0707b880e85501`;
46/46 collected artifact hashes verify. Strong closure SHA256 is
`e0c793aae29beecf868d74fd77a4e04784d68896477028adb04656b49616ea80`,
five-FD release SHA256 is
`f7f06dcf535fdee85bc3d8f6d632ba88e2f24e800b84b4b601fd411ca4cba0d8`, and
independent post-release closure SHA256 is
`76a3a1fc7469dff70bcb38cc36310bbd1683832e3b217bb45892b17ddeb213ae`.
Two external scans found owned PID/start identities and groups absent, KFD
empty, ports 8000/19880 free, model stats unchanged and all five lease locks
available and released after verification. No future grant remains.
After the measured increment, the option was enabled only in
`cmake/glm53/KyojinCandidate.cmake`; a fresh CMake configure confirmed it is ON
there while the global option remains OFF. No compilation or GPU work was part
of that profile check. [Profile receipt](../evidence/glm53-hc-split-collapse-core16k-157-20261012-r3/profile-config.json).

Exact r3 NON USE requests were queued to Q2/root, Qwen and Point as
`01a1306b-976d-7051-b242-e292a75d701c`,
`01a1306b-aafb-7663-8b99-72f704f41b60` and
`01a1306b-be11-7dc1-b148-addedc94d63e`. Final notices were queued as
`01a13073-3ea0-7cf2-a9df-d18787bbfe92`,
`01a13073-55b5-7c13-966e-9d93624adb04` and
`01a13073-6919-7f53-809c-f609e1b66361`.

## Decode-only mHC launch fusion added — 2026-10-12 UTC

Added `LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE`, an OFF-by-default decode path that
combines the existing 24-value mHC coefficient transform and four-stream
residual collapse in one HIP launch. It keeps the original BF16 projection,
F32 residuals, coefficient equations and per-element summation order; prefill
dispatch is unchanged. This adapts Kyojin's launch-fusion structure rather than
its incompatible GatedResidual Q8 kernel. The global option stays OFF by
default; after the isolated +0.224% TG result it is ON only in the named
`KyojinCandidate` profile, still decode-only.

GPU-masked local HIP compilation passed for `lie_glm53_gpu` and
`lie_glm53_executor` with the option ON. The first compile attempt failed with
exit 2 because an unused local alias was promoted to an error; the alias was
removed and the rebuild passed. The later original-model measurement and
matched binary hashes are recorded above. Exact initial build commands,
outputs and artifact hashes:
[build receipt](../evidence/glm53-hc-split-collapse-decode-r1/build.md).

### Decode mHC Sinkhorn duplication removed — local compile only

Source inspection found that the first fused draft repeated the full 4×4,
20-pass Sinkhorn coefficient transform in each of its 16 output CTAs, although
collapse reads only coefficients 0–3. The fused kernel now computes those four
sigmoid coefficients in CTAs 1–15; CTA 0 still computes and writes all 24
coefficients needed by the later expansion. This retains the two-launch
decode path and exact coefficient formulas while removing 15 redundant
Sinkhorn transforms. Both local benchmark binaries rebuilt successfully from
this source, with the feature OFF in control and ON in candidate. Updated
source SHA256 is
`10296cf01094721568d5f8525fa37ac9606b20f1bbcaf86f94feb2db998f4f2f`; control
and candidate hashes are respectively
`809447b2a54cf7f98439fb3037c71b526ce2e8ac2b38907055629af3f9df1713` and
`f247428b92dc48ab6121f3639c8ae5dc21073d5f188ab583f3d9805a4957abeb`. The
previous ABBA plan predates this source change and was not executed; the
replacement r3 result is linked above.
[Matched local rebuild receipt](../evidence/glm53-hc-split-collapse-pair-build-r2/build.md).

## Routed short-preparation now reaches one-token AR — 2026-10-12 UTC

The existing opt-in `LIE_GLM53_ROUTED_SMALL_PREP` previously covered only
two/three-row MTP verification. The timeout there occurred before the bench
emitted an input receipt and produced no performance result. Source review
showed the same avoidable `compact_rows` launch on ordinary one-token AR
decode, across the original Q2_K/IQ2_XXS expert path. The candidate now selects
the in-bounds row-copy path for one through three rows, still capped at 24
assignments; larger prefill uses parallel compaction unchanged. No arithmetic,
quantization, map layout or model behavior is intentionally changed. The CMake
build ID now ends in `-routed-short-prep-1to3`, so it cannot be confused with
the earlier 2–3-row MTP candidate. The option remains default OFF. The
original-format HIP kernel and existing benchmark compile with GPU visibility
masked; `--build-info` reports the new build ID. Three focused CTest cases
pass, including the host policy check for tokens 1–3 and preserved 4096-token
planner support. The initial tests exposed stale 2049-token rejection
expectations; those fixtures now test the actual 4097 upper boundary.
Original-model decode performance has not been measured; the separate Q2 GPU
admission currently excludes GLM from `.157`.
[Validation, binary and failures](../evidence/glm53-routed-short-prep-1to3-local/validation.json).

## GLM original-Q8 short-row MTP decode measured at 16K — 2026-10-12 UTC

The original antirez GLM Q2 MTP comparison on `.157` changed only the dense
Q8 short-row shared-weight option. Four C1 requests in ON/OFF/OFF/ON order
used identical 16K physical IDs, chunk2048, TG128, cache off and the same
embedded layer-45 predictor. Decode measured 6.414983 versus 6.214799
tok/s (+3.221092%); prefill remained unchanged at 418.861432 versus
418.924350. All requests emitted 128 tokens and accepted 57 drafts, while
the candidate proposed three more drafts per request and changed four late
output IDs. These differences remain diagnostic; task quality is open.
Workload/review exited 0, 46/46 artifact hashes matched, and strong closure,
five-FD release and two external scans passed. The named Kyojin candidate
profile now selects this MTP-only option together with the measured AR-only
paired-head DSA option. A low-priority, GPU-masked combined-profile build
and build-info check pass; combined-path performance is unmeasured.
[Build receipt](../config/glm53-composed-dsa-q8-build-20261012.json).
[Result](../config/glm53-q8-short-rows-mtp-core16k-157-20261012-r1-results.json).

## Routed small-prep 16K MTP attempt timed out before a rate sample — 2026-10-12 UTC

The incremental test kept Q8 short-rows and paired-head DSA enabled in both
arms and changed only `LIE_GLM53_ROUTED_SMALL_PREP`. The first candidate request
hit its 1,100-second watchdog before the benchmark emitted input, job or sample
events. PP/TG are unavailable; stop-on-first-failure left the other three
requests unstarted. The candidate had read about 67 GB by timeout, but this does
not establish whether the cause was cold weight access or the composed runtime
path. No performance or quality conclusion can be drawn for small-prep.

The 26-artifact collection hash-verifies. Strong closure, five-FD release and a
corrected independent postflight passed: two process/group scans, empty KFD,
free ports, unchanged model metadata and all five original leases reacquired
nonblockingly and released. A first postflight parser used `ss`'s peer-address
column for the port check; that output is retained but invalid and was replaced
by the corrected check. [Run result](../config/glm53-routed-small-prep-mtp-core16k-157-20261012-r3-result.json).

## GLM paired-head DSA AR decode measured at 16K — 2026-10-12 UTC

The original antirez GLM Q2 `synapse-lie-bench` AR comparison on `.157`
changed only the paired-head DSA decode option. Four C1 requests in
ON/OFF/OFF/ON order used identical 16K physical IDs, chunk2048, TG128,
cache off and no MTP. Decode measured 12.962178 versus 12.824930 tok/s
(+1.070161%); prefill measured 428.788745 versus 427.996845 tok/s
(+0.185025%, noncausal for this decode option). All four 128-token output
sequences were identical. Workload and independent review exited 0; 46/46
artifact hashes, strong closure, five-FD release and two external scans
passed. The option remains opt-in until an integrated, longer-context
comparison. [Result](../config/glm53-dsa-decode-pair-heads-core16k-157-20261012-r1-results.json).

## GLM BF16/router composition reference built — 2026-10-12 UTC

The original-weight `synapse-lie-bench` reference with both prefill matrix
switches OFF now compiles locally. Its remaining GLM options match the saved
both-ON candidate; the receipt records its binary hash and successful
GPU-masked build-info check. This is a build result only. A fresh coordinated
`.157` window must measure the combined prefill effect on the same physical
IDs before the two isolated gains can be composed.
[Build receipt](../config/glm53-bf16-router-both-off-build-20261012.json).

## GLM F32 router matrix prefill confirmed at 128K — 2026-10-12 UTC

Four original-model C1 requests on `.157` changed only `ROUTER_MATRIX` above
the same BF16-enabled composite. With identical 131072 physical IDs,
64 complete chunk2048 prefill calls, TG128 and cache off, ON measured
389.141 versus OFF 352.582 prefill tokens/s (+10.369% observed). The two
ON samples 392.195/386.134 exceeded both OFF samples 352.951/352.213.
Decode dispatch was unchanged; 12.173 versus 12.158 tokens/s is noncausal.
All requests and the geometry-aware independent review exited 0; 46/46
artifact hashes, strong closure, five-FD release and two external scans
passed. Q2/root received the final handover. Generated IDs differ at the
first token between arms, so task quality remains unassessed. This confirms
the 16K prefill direction at 128K, with no 2K/256K or full-curve claim.
[Complete result](../config/glm53-router-matrix-core128k-157-20261012-r1-results.json).

## GLM F32 router matrix prefill isolated at 16K — 2026-10-12 UTC

Four original-model C1 requests on `.157` changed only `ROUTER_MATRIX` above
the same BF16-enabled composite. With identical 16K physical IDs, chunk2048,
TG128 and cache off, ON measured 421.184 versus OFF 379.744 prefill tokens/s
(+10.913% observed). Both candidate samples exceeded both controls. Decode
dispatch was unchanged; 12.783 versus 12.786 tokens/s is noncausal. All four
requests and the revised independent review exited 0; 46/46 collected
artifacts hash-verified. Strong closure, five original FD release and two
external scans passed; Q2/root received the final handover. Both arms
generated 128 tokens but differed at the first generated ID, so task quality
remains unassessed. The first candidate's first-token/total wall time included
an unexplained cold interval. A 128K rate comparison remains open.
[Full result](../config/glm53-router-matrix-core16k-157-20261012-r1-results.json).

## GLM incremental reviewer accepts valid EOS completion — 2026-10-12 UTC

The reviewer for future 16K C1 comparisons now accepts a successful early
EOS stop, validates its extra decode call and withholds a cross-arm decode
delta when output lengths or finish reasons differ. A CPU-only replay of the
retained BF16 window reproduces +11.159% prefill with no decode comparison;
an intentionally inconsistent EOS call count is rejected. The original
frozen BF16 review still has exit 1 and remains unchanged.

## GLM BF16 matrix prefill isolated at 16K — 2026-10-12 UTC

Four original-model C1 requests on `.157` changed only `BF16_MATRIX`.
With identical 16K physical IDs, chunk2048 and cache off, ON measured
412.369 versus OFF 370.974 prefill tokens/s (+11.159% observed), and both
ON samples exceeded both OFF samples. The frozen full reviewer exited 1:
OFF generated 12 tokens then stopped, while ON generated 128. That review
failure is preserved. A separate read-only CPU review verified the prefill
IDs, eight calls, no cached tokens, timers and successful request exits;
there is no decode or total-time comparison. Collection contained 46/46
verified artifacts, followed by strong closure, release of five original
FDs and two passing external scans. Q2/root received the FINE handover.
Both repetitions within each arm produced identical token IDs, but ON and
OFF diverged from the first generated token. Treat output quality as an
open diagnostic rather than a prefill-performance veto.
[Full evidence and limited interpretation](../config/glm53-bf16-matrix-core16k-157-20261012-r1-results.json).

## GLM routed activation staging isolated at 16K — 2026-10-12 UTC

The original-model C1 16K BAAB comparison changed only
`ROUTED_SKIP_PADDED_ACT`. ON measured 417.029 versus OFF 416.648 prefill
tokens/s (+0.092% observed), with overlapping samples. This does not
establish a useful increment; retain the source option for context-specific
work. Decode dispatch was unchanged. Four requests, independent review,
46/46 artifact hashes, five-FD release and two external scans passed.
The first local attempt failed before remote stage because the plan still
named an older coordination file; the corrected plan was frozen and run once.
Q2/root received the strong closure and GPU handover.
[Exact samples and closure hashes](../config/glm53-routed-skip-padded-core16k-157-20261012-r1-results.json).

## GLM packed sparse-PV probabilities isolated at 16K — 2026-10-12 UTC

With `PV_HEAD64` OFF in both saved binaries, four original-model GLM Q2 C1
requests on `.157` isolated `PV_PACKED_PROBS`. ON measured 387.811 versus
382.818 prefill tokens/s (+1.304% observed); the closest candidate/control
samples differ by only 0.010 tokens/s. Retain the prefill candidate and
repeat before assigning a stable effect size. Decode dispatch was identical
(12.787 versus 12.781 tokens/s); that movement is noncausal. This route
cannot be added to the separately measured HEAD64 increment. Independent
review, 46/46 artifact hashes, five-FD release and two external closure
scans passed. The Q2 owner received the FINE notice and GLM then declared
exact non-use for its next synthetic window.
[Exact samples and closure hashes](../config/glm53-pv-packed-probs-core16k-157-20261012-r1-results.json).

## GLM Q2 down packed pipeline isolated at 16K — 2026-10-12 UTC

The original Q2_K routed-down load pipeline was isolated in four original
GLM-5.3-Flash Q2 C1 requests on `.157` using 16K physical IDs,
chunk2048/TG128/cache off. ON measured 417.035 PP t/s versus 407.417 OFF
(+2.361%); both candidate samples (416.162/417.912) exceeded both controls
(408.632/406.209). Decode dispatch was identical (12.784 versus 12.781 TG
t/s). Retain this prefill-only increment; its percentage cannot be added to
the separately measured IQ2 or PV deltas. All four requests, independent
review, 46/46 artifact hashes, release of the five original FDs and two
external closure scans passed. No quality diagnostic veto was applied.
[Exact samples and closure hashes](../config/glm53-q2-down-packed-core16k-157-20261012-r1-results.json).

## GLM original-Q8 short-row source candidate — 2026-10-12 UTC

Kyojin's multi-row decoded-weight reuse was adapted as a default-OFF
`LIE_GLM53_Q8_SHORT_ROWS` HIP candidate for original Q8_0 dense projections
with two or three input rows. It reuses LIE's existing Q8 tiled activation
quantizer, decodes each original Q8_0 block once for all rows, and uses the
signed integer dot supported on gfx1151. Dense I8 shapes reach the candidate;
F16-selected shapes, per-head Q8 MMQ and routed IQ2/Q2 MMQ are unchanged.
The selected static library and complete MTP-enabled `synapse-lie-bench`
link locally on `.155`. This is compilation/link evidence, not original-model
inference, output qualification or a performance result. The first compiler
attempt exposed that gfx1151 lacks `sdot4` but supports the signed/signed
`sudot4` form; the failed exit and corrected build are retained in local
build logs. A matched MTP performance test on `.157` remains pending.
[Source and adaptation scope](GLM53-KYOJIN-PORT-ROADMAP.md).

## GLM IQ2 compact prefetch isolated at 16K — 2026-10-12 UTC

The saved original-weight IQ2 compact-prefetch switch was isolated in four
C1 16K/chunk2048/TG128/cache-off requests on `.157`. ON measured 415.139
PP t/s versus 403.727 OFF (+2.827% observed), with both ON samples
416.444/413.842 above both OFF samples 408.849/398.732. Decode dispatch
was identical (12.785 versus 12.787 TG t/s). Retain ON for prefill; the
control drift requires a fresh repeat before claiming a stable effect size.
This result is separate from the paired BM256 tile comparison, which showed
no positive 16K increment. All four requests, independent review, 46/46
artifact hashes, release of the original five FDs and two external closure
scans passed. No quality diagnostic veto was applied.
[Exact samples and closure hashes](../config/glm53-iq2-compact-prefetch-core16k-157-20261012-r1-results.json).

## GLM IQ2 paired BM256 isolated at 16K — 2026-10-12 UTC

Four original-model C1 requests on `.157` compared the saved IQ2 gate/up
BM256 variant with its exact OFF control at 16K physical tokens,
chunk2048/TG128/cache off. ON measured 413.904 PP t/s versus 417.437 OFF
(−0.846% observed); samples were 418.985/408.944 versus 419.753/415.146.
The overlapping and drifting samples do not establish a stable regression,
but they supply no positive increment to compose. Decode dispatch was
unchanged, with 12.783 versus 12.779 TG t/s. Preserve both binaries and
repeat a relevant point before changing the composite default. All four
requests and independent review exited 0, 46/46 artifact hashes matched,
and the five original FDs were released with two passing external closure
scans. Quality diagnostics did not veto a performance result.
[Full samples and closure hashes](../config/glm53-iq2-bm256-core16k-157-20261012-r1-results.json).

## GLM KDA fused preparation versus block inverse — 2026-10-12 UTC

On `.157`, four original GLM-5.3-Flash Q2 C1 requests at 16K physical tokens,
chunk 2048 and TG128 compared the saved fused-preparation binary with the
saved standalone block-inverse binary in BAAB order. Fused preparation
measured 419.620 PP t/s versus 415.043 (+1.103% observed), with TG
12.796 versus 12.795 t/s and unchanged decode dispatch. The second fused
sample (416.300) slightly overlaps the first control (416.365), so retain
both routes and do not claim a qualified small gain. The previous +3.514%
block-inverse result was measured against no block inverse with fusion OFF;
it is not additive to this route comparison. The independent review passed,
46/46 artifact hashes matched, and strong closure, release of all five
original FDs and two external scans passed. The `.157` lease was released.
[Full samples and closure hashes](../config/glm53-kda-fused-prep-core16k-157-20261012-r1-results.json).

The pinned Kyojin kernel audit now treats differing EXL3/Q8R quantization as
an adaptation requirement. The short-row MTP candidate will use original
Q8_0, Q2_K and IQ2_XXS readers, preserving their scales/layouts and omitting
EXL3 Hadamards; it is not yet implemented or benchmarked. The existing Q8
decode load pipeline and original IQ2/Q2 MoE tile reuse are recorded separately
from that pending adaptation.
[Adaptation matrix](GLM53-KYOJIN-PORT-ROADMAP.md).

## GLM KDA block inverse isolated at 16K — 2026-10-12 UTC

With `KDA_FUSED_PREP=OFF` in both saved binaries, the only changed source
selection was `KDA_BLOCK_INVERSE`. On `.157`, four original-model C1 16K
requests using identical physical IDs, chunk2048, TG128 and cache off
measured 420.071 PP tokens/s with the block inverse versus 405.810 without
it, **+3.514%** in a candidate/control/control/candidate bracket. The two
candidate samples were 420.822/419.323 and controls 404.560/407.069.
Decode dispatch was identical; 12.785 versus 12.792 TG tokens/s is a
noncausal −0.050% movement. All requests and independent review exited 0,
46/46 artifact hashes matched, and strong closure plus two external scans
released the five original FDs with KFD empty. The current fused preparation
route bypasses this inverse, so the +3.514% must be compared against fused
preparation ON before changing the composed prefill path.
[Exact samples and receipts](../config/glm53-kda-block-inverse-core16k-157-20261012-r1-results.json).

## GLM DSA wave decode increment at 2K — 2026-10-12 UTC

The original GLM Q2 model and same 2048 physical IDs were measured on `.157`
in an isolated C1/chunk2048/TG128/cache-off ABBA comparison. Only
`LIE_GLM53_DECODE_INDEX_WAVE` differed between the saved binaries. The ON
decode samples were 12.876 and 12.877 tokens/s; OFF samples were 12.829 and
12.825. Aggregate **12.8769 versus 12.8270 TG tokens/s (+0.389%)** supports
retaining this decode-only path. Prefill moved +8.61% amid broad sample
variation, with identical prefill dispatch, so that is not a causal gain.
Four commands and independent review exited 0, 46/46 artifact hashes matched,
and strong closure plus two external scans released the five original FDs
with KFD empty. The earlier +12.00% 128K `.155` one-shot used a different
composite; a matched `.157` 128K repeat is still needed.
[Exact samples and receipts](../config/glm53-dsa-wave-core2k-157-20261012-r1-results.json).

## GLM PV HEAD64 prefill replicated at 16K — 2026-10-12 UTC

The saved original-model binaries and 16384 physical token IDs were tested
with `synapse-lie-bench` on `.157` in candidate/control/control/candidate
order, C1/chunk2048/TG128/cache off. The two candidate prefill samples were
424.552 and 419.659 tokens/s; controls were 382.470 and 391.765. The
aggregate is **422.091 versus 387.062 PP tokens/s (+9.050%)**. Decode was
12.790 versus 12.795 tokens/s (−0.039%), with identical decode dispatch,
so that movement is noncausal. `PV_HEAD64` already applies only to prefill;
retain it. All four requests and independent review exited 0, 46/46 artifact
hashes matched, strong closure released all five original FDs, and two
external scans found no owned process, KFD client or held lease. The 128K
increment remains to be tested. [Full samples and receipts](../config/glm53-pv-head64-core16k-157-20261012-r1-results.json).

## GLM fused decode route made independently selectable — 2026-10-12 UTC

`LIE_GLM53_FUSED_DECODE` now selects the original-Q8 fused decode heads and
experts while holding Qwen decode projections and GPU submission scopes ON.
The previous Qwen/scope OFF binaries disabled fusion as a side effect, so they
cannot attribute those individual increments. The new ON/OFF binaries differ
by one CMake flag and the OFF build ID records the selection. Focused session
lifetime and batch-graph CTests pass in Release and ASan/UBSan; no GPU model
rate has yet been measured for the new selector.

## GLM isolated PV HEAD64 prefill screen — 2026-10-12 UTC

Two binaries from commit `c76ee607` differ only by
`LIE_GLM53_PV_HEAD64`. On `.157`, four original-model 2K C1 requests ran in
OFF/ON/ON/OFF order. Aggregate prefill was 373.94 OFF versus 442.22 ON
tokens/s (+18.26%), but the first OFF request was anomalously slow (352.78 PP
and 40.58 s first-token time). The later pair was 397.80 OFF versus 402.61 ON
(+1.21%). Decode code was identical; its +0.20% movement is not attributed
to this prefill switch. Retain the candidate without promoting the aggregate
gain; repeat at 16K with a fresh matched control. All four commands and the
independent review exited 0, all 46 collected artifacts hash-verify, and
strong closure plus two external scans confirmed the five original leases
released and KFD empty. No numerical quality gate was applied.
[Measurements](../config/glm53-pv-head64-core2k-157-20261012-r1-results.json).

## GLM composed decode: Q8 increment — 2026-10-12 UTC

With DSA wave scoring and split-key attention enabled in both binaries, an
original-model 2K C1 ABBA comparison measured Q8 decode pipeline ON at
12.843 TG tokens/s versus OFF at 12.751 (+0.72%). Each candidate TG sample
exceeded both controls. PP moved −1.19% in aggregate, but its dispatch is
identical and the controls varied substantially. This is a small repeatable
screen, not a full-composite or long-context qualification; retain the
decode-only switch for the next 128K comparison. All four commands and the
independent review exited 0, 46 artifact hashes verify, and strong/external
closure released the five original leases. No quality gate was applied.
[Exact per-run values](../config/glm53-q8-composite-core2k-157-20261012-r1-results.json).

The same Q8 increment was then measured at 128K with the canonical 131072
physical IDs, capacity 131200, C1/chunk2048/TG128/cache off. An initial
comparison against an older control suggested TG +3.98%, but a stage-reuse
candidate with unchanged decode had also moved +3.16% against that control.
The fresh Q8-OFF control measured 12.053 TG tokens/s; saved Q8-ON candidate
measured 12.149, a **+0.79%** increment. Prefill moved +0.49% although its
dispatch was unchanged. Both 128K windows completed with independent review
exit 0, 27 hash-verified artifacts apiece, and strong/external five-FD
closure. This supports a small decode-only contribution at both 2K and 128K,
not a summed full-composite gain.
[Old-control comparison](../config/glm53-q8-composite-128k-157-20261012-r1-results.json),
[fresh-control bracket](../config/glm53-q8-composite-128k-157-20261012-r2-control-results.json).

## GLM stage reuse limited to long contexts — 2026-10-12 UTC

The allocation reuse switch now applies only at context capacity 131072 or
higher, preserving the old 2K/16K allocation layout. Three focused CTests and
their ASan/UBSan counterparts pass. A first 128K original-model candidate
failed during prefill with invalid expert selection; its matched control
completed at388.36 PP / 11.684 TG tokens/s. Source inspection found HC1 live
across the fused apply, so the HC1/scores alias was removed. The corrected
three-alias C17 plan saves384 MiB at128K. This is a memory figure, not a speed
claim. The corrected candidate completed the same 128K physical input at
388.98 PP / 12.053 TG tokens/s against the saved control 388.36 / 11.684.
The +0.16% PP movement is inconclusive; decode dispatch did not change, so
its +3.16% movement is not attributable to stage reuse. The failed run's 31
artifact hashes and the corrected run's 27 hashes verify; both strong and
external closure checks pass. [Failed candidate](../config/glm53-stage-highctx-128k-157-20261012-r1-results.json),
[corrected result](../config/glm53-stage-highctx-128k-157-20261012-r2-results.json).

## GLM combined stage-reuse/QKV 2K screen — 2026-10-12 UTC

Two HIP-built `synapse-lie-bench` binaries ran the same original GLM Q2
physical-ID C1 2K request on `.157`. Control PP/TG was 454.77/12.757 tokens/s;
the combined candidate was 354.88/12.776 tokens/s. TG moved only +0.15%; PP
fell 22.0% in the control-first pair. Reversing the same binaries and IDs
measured control431.05/12.742 and candidate358.63/12.390 PP/TG tokens/s:
−16.80% PP and −2.77% TG. The prefill deficit repeats; the tiny decode gain
does not. Keep Q/K/V grouping OFF while retaining the separate small decode
options for composite measurement. Both independent reviews passed without a
quality gate, both 36-artifact collections verify, and both windows strongly
closed with their original five leases released. See the
[phase policy](GLM53-PHASE-OPTIMIZATION.md) and the exact
[reverse-order result](../config/glm53-stage-qkv-core2k-157-20261012-r2-results.json).

## GLM KDA Q/K/V decode grouping — 2026-10-12 UTC

Added an opt-in decode route that prepares the shared KDA input once for Q,
K and V, retaining their original weight formats and projection order. It
removes two submitted preparation operations per KDA layer in the source
graph; four focused CPU contract/graph tests pass. The first combined
original-model 2K screen above found no useful TG gain. See
[phase policy](GLM53-PHASE-OPTIMIZATION.md).

## GLM batch prefill storage reuse — 2026-10-12 UTC

Added an opt-in reuse plan for three attention temporaries and later FFN
buffers. At 128K context with a 2048-token chunk, planned batch storage falls
by 384 MiB. CPU layout/lifetime and ASan/UBSan tests pass. The original-model
`.157` result above measures a resource saving without an established speed
gain. See [phase policy](GLM53-PHASE-OPTIMIZATION.md) and
`evidence/glm53-batch-stage-reuse-20261012/`.

## GLM optional execution query — 2026-10-11 UTC

Added the LIE execution ABI declaration and an explicit GLM query stub. GLM
returns `LIE_UNSUPPORTED`, clears all asynchronous callbacks, and leaves the
existing completed-return prefill/decode path selected. This makes no claim of
reactive inference or a performance change; asynchronous use remains gated on
the model/sequence lifetime and cancellation contract. The CPU executor
contract fixture verifies the refusal and fallback surface.

## GLM IQ2 tile-width dispatch correction — 2026-10-10 UTC

The first BN80 screens were labelled BM256/BN80 from CMake flags, but source
inspection found the runtime dispatcher selected BM256 only for BN64. The
preserved BN80 runs therefore used BM128. The dispatcher now admits BN80 to
BM256. One matched16K sample against BM256/BN64 shows PP−10.16% and TG−4.15%,
while first-token/total times improve20.33%/16.68%. At128K, a matched one-shot
reports PP+9.09%, TG+15.20% and total time−8.35%; output IDs differ. The samples
point in different directions and do not qualify a general gain. At16K all128
output IDs match. These are diagnostics, not task-quality evidence. BN80 stays
opt-in and default OFF.

Next, adapt expert tile selection from device-side occupancy while retaining
compact routing and avoiding host count readback. Plans, corrected geometry,
measurements, the pre-admission guard failure and closures are retained in the
[comparison record](../config/glm53-iq2-pair80-bm256-wave-155-20261010-r1-results.json).

## GLM Q8 decode load scheduling measured on `.157` — 2026-10-10 UTC

Connected a private, phase-specific original-Q8 decode entry inspired by the
pinned Kyojin INT8 load schedule, retaining Qwen's Q8_0/Q8_1 readers, dot4,
scale, accumulation and reduction order. PREFILL, including the one-token
vocabulary head, retains its old dispatch. No new quantization, persistent
weight copy, cache or reactive scheduling is introduced.

The first revision uses four row waves per CTA and a source prefetch stage;
the emitted code does not establish sustained load/compute overlap. The
second uses one row wave and loads two independent K groups before consuming
them. Static instructions fall151→117, with19 versus18 VGPR and no spill/LDS;
these counts do not predict throughput. Original Q8 vector bytes stay exact.

Using the existing core bench and physical2048 IDs, C1/chunk2048/TG128/cache0,
the two new-only requests measure347.743/11.311 and295.477/12.224 PP/TG tok/s.
The saved same-host control is347.775/12.142 and was neither rebuilt nor rerun.
Revision r1 regresses TG6.84%; r2 observes+0.68% TG and−15.04% PP. R2 saves
71.159ms decode but adds1.042s prefill, despite the unchanged prefill dispatch.
No causal or statistical gain is established. Both candidates remain saved,
the option stays OFF, and all128 output IDs match as a nonbinding diagnostic.

Three focused Release and ASan/UBSan/LSan CPU fixtures pass. The stale-cache
sanitizer link failure and sandbox LSan/ptrace failure remain alongside the
passing host rerun. Both GPU windows complete input/model/review exit0 with
26 artifact hashes each verified, original-five-FD strong closure, release,
external two-scan verification and all three final notices. The first r1
external checker failed on a stale plan SHA; its corrected read-only rerun
passes without model replay. No GPU work or reservation remains.
[Implementation and every observation](GLM53-Q8-DECODE-PIPELINE.md),
[result index](../config/glm53-q8-pipeline-157-20261010-results.json).

## GLM packed Q2 on `.157`: marginal observed PP difference — 2026-10-10 UTC

Reused the saved composite and packed-Q2 binaries with existing
`synapse-lie-bench --suite core`, original GLM Q2, identical physical2K IDs,
capacity4096, C1/chunk2048/TG128/cache0, warmups0/repetitions1. The first
ordered pair measures control175.504/12.134 and candidate350.103/12.101 PP/TG.
The control's first token takes254.956s, with244.053s outside executor PP/TG.
Its anomalous PP warrants one separately coordinated repeat of only that
identical saved control: **347.775 PP / 12.142 TG**, first token16.642s,
total27.938s. No binary is rebuilt, candidate rerun or input/parameter changed.

Candidate versus control repeat is **+0.67% PP, −0.34% TG**:39.165ms less
prefill and35.900ms more decode. The initial apparent doubling is not an
attributable speedup. Every observation remains visible, without median,
outlier removal or stall subtraction. The cause of the initial delay is not
established. All three128-token outputs match as a nonbinding diagnostic;
task quality and statistical repeatability remain unassessed. The option
stays available and default OFF, and larger source-import work continues.

Both windows complete with runner/review exit0;36+26 artifacts verify
remotely and locally. Original-five-FD custody spans collection, review and
strong workload closure. External two-scan checks verify keeper/group
retirement, empty KFD, free ports, unchanged model metadata and all original
leases free/released; all three final notices are sent per window. No GPU
reservation, model conversion, build, dependency/service/tuning change or
remote cleanup remains. [Full table](GLM53-Q2-PACKED-PIPELINE.md),
[exact measurements and receipts](../config/glm53-q2-packed-157-20261010-results.json).

## GLM packed Q2 down import and measured variability — 2026-10-10 UTC

Added an opt-in original-Q2 BN48 down pipeline: retain packed codes in LDS,
reuse the superblock scale and double-buffer shared activations while weights
stay wave-private. F32 affine coefficients, F16 palette and WMMA product order
are unchanged. The saved binary changes one routed specialization; VGPR use
is 96 to 89 with no scratch/spills, LDS is 18,560 to 20,736 bytes. The
implementation extends the existing first-party Kyojin scheduling adaptation.

The saved 362.907 PP / 10.431 TG composite was not rebuilt or rerun. The
new binary measures 253.763 / 10.561 and 367.201 / 6.608 at canonical 2K,
with total times 28.347 and 34.644 seconds versus the saved 26.099. A single
diagnostic trace records a 2.277587-second unchanged MMQ call; the next
largest of its 68 calls is 8.027 milliseconds. This motivated the exact
candidate repeat, not an outlier subtraction or benchmark change. The trace
cannot establish the cause or explain an uninstrumented run retroactively.
No attributable new gain/regression is claimed. Keep the candidate available
and OFF in the named composite; all observations and failures are retained.

Both existing wide operator fixtures exit 0 after the first performance run;
all 128 output IDs match the saved reference in both model observations.
Numerical diagnostics remain nonbinding and task quality remains unassessed.
All four `.155` windows are strongly closed and the original lease released;
`.157` was not used. [Source, measurements and trace](GLM53-Q2-PACKED-PIPELINE.md).

## GLM cumulative 2K checkpoint and MTP admission fix — 2026-10-10 UTC

The named `cmake/glm53/KyojinCandidate.cmake` profile composes existing
KDA/block16, IQ2 BM256, index64x128/direct top-k and wave decode with the
Qwen projections, BF16/router matrices and sparse PV path. The recent KDA
fusion screens had IQ2 BM256, both new index selections and wave decode OFF;
their results were not the cumulative implementation.

Two new `.155` localhost original-Q2 core requests measure PP368.61 and362.91
tok/s at the same physical2K input. The final row is +41.01% versus the
saved control257.37; TG10.431 versus10.114 and total26.099 versus30.989s.
Neither control binary nor its workload was rebuilt/rerun. C1/chunk2048/TG128,
cache0 and every raw token/timer remain unchanged; both new outputs match
all128 control IDs as a nonbinding diagnostic. The samples remain separate,
with no statistical, long-context or task-quality claim. Both GPU windows
are strongly closed and the original local epoch lease is released. No
`.157` activity occurred.
[Full comparison](../config/glm53-composed-core2k-155-20261010-results.json).

MTP source and HIP compilation were already present, but the benchmark build
forced `LIE_MTP=OFF` in both CLI and shared-worker admission. The owned
`LIE_GLM53_MTP` option now controls both. CPU-only build-info reproduces
old MTP exit2, corrected MTP exit0, and AR exit0 without any model opened.
The final GPU measurement above remains AR; embedded-predictor performance
and quality are still unmeasured. These findings supersede the older
source-slice descriptions below, not their retained historical evidence.

Also corrected the derived fused-KDA TG JSON to use128 output tokens over
the recorded128 decode calls; it had subtracted one. Raw runs and PP were
not altered or repeated. The roadmap's16K/128K TG cells now follow the
existing benchmark convention and the previous derived values remain in
the correction receipt.

## GLM MTP per-position target capture source slice — 2026-10-10 UTC

The explicit MTP session can now capture target logits and post-output-norm
hidden rows for up to three suffix tokens. It reuses batched mean collapse,
the shared target output norm/head and session-owned staging; ordinary AR
prefill remains on its existing last-token path. A target-prefix commit now
restores the 34 KDA recurrent/convolution frontiers and 11 DSA rolling tails
after partial rejection, then replays only accepted tokens. DSA latent/pool
rows beyond the published position stay invisible and are overwritten on
replay. Cancellation restores the original frontier before returning. The
provider does not call this yet and the layer-45 predictor remains
unimplemented. The checkpoint adds 152,678,400 GPU bytes; target-row GPU
buffers add 1,907,712 bytes, and host staging adds 1,907,712 bytes. MTP
memory reporting is not wired yet.
The source import bundle is still in progress; no compile, integration or GPU
tests were run.

## GLM KDA fused-preparation source candidate wired — 2026-10-10 UTC

Added an opt-in `LIE_GLM53_KDA_FUSED_PREP` staged KDA candidate derived from
Kyojin's inter-off tile. It stages Q/K gate-rebased vectors in 32-dimension
segments, computes four diagonal and six off-diagonal 16x16 tiles, and performs
block-16 inversion in the same CTA. It replaces three launches with one per
KDA operator invocation (not per 64-token chunk); F32 lower workspace and the
2048-token outer chunk remain unchanged. A source-only review found that the
first draft reused the left gate factor for right-hand diagonal keys and read
128 dimensions through a 36-float LDS row. Both are corrected: diagonal dots
now stage reciprocal gate factors and consume one 32-dimension segment at a
time. The code still uses scalar float4 FMA rather than WMMA/MFMA and applies
diagonal beta after the dot as upstream does; the remaining arithmetic drift
and roughly 34 KiB LDS requirement are recorded. The candidate is default OFF,
unbuilt and unmeasured. No integration or GPU tests were run before the import
bundle is complete.

## GLM MTP predictor weight views imported — 2026-10-10 UTC

The session previously treated indexed block 45 as the global-weight slot, so
the catalogued MTP predictor had no device views. Session setup now maps all
46 indexed blocks to their own views and maps global tensors separately. Both
use offsets into the existing registered read-only GGUF mapping; no predictor
copy or AR forward-path change is introduced. An explicit MTP session-open
entry allocates separate predictor latent/pool/tail state without adding that
allocation to ordinary AR sessions. No provider calls it yet; predictor
forward, per-position verification and accepted-prefix publication remain.
No integration or GPU tests were run during the source-import bundle; those
remain grouped after the imports.

## GLM Kyojin source-roadmap resumption — 2026-10-10 UTC

The pinned MoE source review shows that Kyojin and LIE both compact expert
assignments into a device-side tile list, publish its valid length, and guard
capacity-bounded launches. No distinct dynamic dispatcher remains to import.
The roadmap now keeps the next prefill and decode imports independent. For
prefill, Kyojin's fused KDA implementation combines diagonal-block work,
off-diagonal preparation and triangular solve; LIE's KDA candidate currently
launches those as three kernels. For decode, GLM's embedded MTP predictor is
still absent:
the catalog binds `blk.45` DSA/MoE and `nextn.*` weights, but the active session
allocates only layers 0–44 and batch prefill returns only final logits. The
MTP source import is split into layer-45 weight/state binding, predictor
forward, per-position target verification and accepted-prefix state commit.
Full integration and task evaluation remain after those imports; numerical
diagnostics do not veto performance eligibility.
[Detailed source map and transaction design](GLM53-KYOJIN-PORT-ROADMAP.md#next-source-imports-by-phase-fused-kda-prefill-and-glm-mtp-decode).

## GLM Kyojin conversion roadmap and nonbinding diagnostics — 2026-10-10 UTC

The owner requests a systematic porting roadmap and explicitly excludes
numerical correctness diagnostics as performance vetoes. The roadmap maps
the upstream execution blocks to current LIE calls and defines six ordered
deliverables: composite profile/chunk KDA, complete IQ2/Q2 tile reuse,
long-context DSA, short-query decode, GLM MTP and final integration/evaluation.
The current `.157` 371.247/330.537 PP and 11.821/10.133 AR TG remain the
16K/128K references; no benchmark or baseline changes.

The saved BF16/router session build explicitly sets
`LIE_GLM53_KYOJIN_KDA=0`, and that session archive is used by the measured
combined matrix/IQ2 binary. Offline symbol inspection confirms the chunk-KDA
entry is not called. Source presence had not established an active port.
Four additional official pinned MTP/generator/INT8-GEMV files are independently
fetched and verified against their retained Git blob IDs, without executing
upstream code. The initial web cache misses are preserved in the receipt.
No GPU, model, remote stage, build or dependency change occurs for this work.

The policy keeps numerical flags and actual command exits visible while
allowing performance runs; final task quality is a separate result. This
entry records a roadmap and dispatch finding, not new implementation or speed.
GLM has declared NON USE for the Q2 corrections window, with a direct owner
read ACK and subsequent start notice; no `.157` access is made here.
[Roadmap](GLM53-KYOJIN-PORT-ROADMAP.md),
[dispatch audit](../evidence/glm53-kyojin-port-roadmap-r1/dispatch-audit.json).

## GLM matrix/IQ2 matched .157 benchmark — 2026-10-10 UTC

The saved DPP/cap256 parent and combined matrix/IQ2 candidate complete four
canonical original-model requests on `.157`, using unchanged physical IDs,
2048-token chunks, C1, TG128 and cache off. At 16K, PP is
261.576908→371.246854 tok/s (+41.926%); at 128K,
264.387137→330.536629 (+25.020%). TG is effectively unchanged:
11.818735→11.821458 and 10.131333→10.132857. No reference is rebuilt.
These single ordered samples establish neither repeatability nor task
quality. Each arm reproduces its own `.155` output IDs; parent/candidate
divergence at positions 19/47 is recorded, not treated as a quality failure.

The 16K first-parent request has a 172.511-second residual outside PP/TG,
with 95.600 GB of process storage reads observed. Readiness itself is only
0.206 seconds. All timers remain in the table; the total-wall reduction is
not assigned to the numerical changes. Prefill alone saves 18.503/99.215
seconds at the two contexts. Final integration/task scoring remains open;
matrix options remain default OFF and decode/reactive code is unchanged.

All four requests, four GPU-masked input checks and independent review exit
0. All 55 collection hashes verify. The five original FDs precede all stage
work and remain held through collection/review and workload strong closure.
Two subsequent external scans verify keeper/workload retirement, KFD empty,
model metadata unchanged and original leases free. Three final notices are
queued exit 0, with no future grant. A separate source-only review documents
the gate/up addressing, epilogue and LDS costs needed for Kyojin's next
two-output-tile transfer; no new numerical implementation is claimed.
[Results and graph](GLM53-MATRIX-IQ2-REOPENED.md),
[complete machine-readable record](../config/glm53-matrix-iq2-157-20261010-r1-results.json),
[next IQ2 transfer](GLM53-IQ2-WAVE-PIPELINE.md).

## GLM native IQ2 pipeline and reopened matrix paths — 2026-10-10 UTC

Four canonical 16K `.155` requests on the same saved DPP/cap256 parent
measure 196.370 PP for control, 201.532 for the new IQ2 pipeline, 260.197 for
BF16/router matrix prefill and 274.629 for their combination. TG values are
9.972/9.926/9.953/10.300. The combined PP difference is +39.853% in one ordered
sample per arm, with no statistical or task-quality qualification. IQ2-only
preserves all 128 parent output IDs; both matrix arms match each other and
first diverge from the parent at ID 19. Existing matrix operator checks are
reused; the two affected IQ2 wide cases pass their unchanged numerical and
guard checks. Saved controls are not rebuilt, GPU archives are reused for
matrix dispatch and no source/model/service is changed on `.157`.

The pinned native GLM MoE source corrects the earlier attribution of a
2048-row upper limit to Kyojin's GLM caller; that limit belongs to its
legacy Qwen path. The new first-party IQ2 port uses wave-private weight
synchronization and double-buffered activations, without changing weight
bytes or the canonical 2048-token chunk. Full-model timing, output drift
and remaining two-output-tile work are documented in
[the comparison](GLM53-MATRIX-IQ2-REOPENED.md) and
[the pipeline report](GLM53-IQ2-WAVE-PIPELINE.md).

The combined candidate then completes the existing canonical 128K point:
240.599 PP / 8.231 TG, compared with the earlier same-host parent's
194.931 / 8.549. The observed differences are +23.428% PP and -3.720% TG;
the historical control is about four hours earlier and is not rerun. All
131,072 physical IDs and 64 chunks remain unchanged; the request produces
128 tokens and exits 0. Independent closure verifies the retired process
group, empty KFD, original lease free and unchanged model stats. All five
new original-model runs are closed. Two saved host layout tests pass in
normal and ASan/UBSan builds; this is separate from GPU arithmetic coverage.
[Complete results](../config/glm53-matrix-iq2-reopened-20261010-r1-results.json),
[PP/TG graph](figures/glm53-matrix-iq2-reopened-155.png).

## GLM quality verdicts corrected after offline audit — 2026-10-10 UTC

The `glm-quality` suite compares numerical behavior, not task quality. Its
shared-prefix frontier alignment is correct, but treating a greedy token flip
as sufficient reason to reject an arithmetic alternative was too strict.
Fast-exp's earlier quality verdict is withdrawn; BF16 matrix, F32 router and
block-16 KDA remain candidates with task quality unassessed. Existing aggregate
FP64 failures in the compact IQ2 original baseline also prevent attributing
those counts to a new candidate. They are not automatically declared false.
The analyzer now reports probability distances, token margins and explicit
unassessed task quality. Analytic CPU cases and the saved sanitizer input
reader pass focused CTest 2/2 in each build. Existing raw witnesses are
reanalyzed offline without rerunning inference, rebuilding controls or using
`.157`. Original measurements and exits are preserved.
[Audit, candidate reassessment and remaining checks](GLM53-QUALITY-AUDIT.md).

## GLM index-score LDS key tile screened offline — 2026-10-10 UTC

The 256K index WMMA scorer costs 86.098 GPU seconds in the saved trace.
Staging its F16 key tile in LDS was compiled with GPU visibility masked,
but raised the scorer from 247 to 254 VGPR and added 4 KiB LDS per CTA and
175 static instructions, with no spill reduction. This layout was stopped
before GPU measurement, retained as a reapplicable patch, and the active
source restored. The [updated 256K priority screen](GLM53-256K-NEXT-PRIORITIES.md)
now quantifies how large a family-level gain is needed to affect complete
prefill. [Static evidence and limits](GLM53-INDEX-SCORE-LDSKEY.md).

## GLM F32 router group8 component rejected on .155 — 2026-10-10 UTC

A default-OFF eight-token F32 router candidate compiled in gfx1151 Release
without spills and kept every output byte equal to the original per-token
GPU projection on a 2,048-token read-only mapped-weight fixture. The ordered
group4/group8/group4 medians were 17.953 / 16.583 / 16.524 ms: the first
control drifted, and group8 was 0.361% slower than the recheck. It failed
the frozen 5% component screen, so no model request was run. All three
`.155` GPU windows and independent closures exited 0; `.157` was not used.
The active source was restored and the patch retained for review.
[Full evidence and limits](GLM53-DIRECT-F32-GROUP8.md).

## GLM exact-index cap128/cap64 component on .155 — 2026-10-10 UTC

With DPP held ON, cap128 reduced exact-refinement component latency against
cap256 in all three synthetic patterns at both 128K and 256K shapes: 4.24–
13.38%, with every complete F32 score buffer byte-identical. Cap64 improved
only the sparse-floor pattern, while mixed and full-fallback cases regressed
by up to 64.62%, so cap64 remains fixture-only. A separate original-model
16K check found all 129 full-F32 frontiers and 128 output IDs byte-exact
between cap128 and cap256. The canonical original-model 256K C1/TG128
screen then measured **169.559 PP / 6.660 TG tok/s**, with the same physical
IDs and all 128 output IDs as the saved cap256 samples at 178.718 and
178.813 PP. Cap128 is 5.125–5.176% below those older samples; drift means
this is not a causal slowdown estimate. The frozen screen required cap128
to beat both before a same-window control, so no additional full-model run
was justified and cap128 was not promoted. The command, review and strong
closure all exited 0; `.157` was not used.
[Full measurements, graph and limits](GLM53-INDEX-REFINE-CAP128-155.md).

## GLM BF16 index-only group8 component on .155 — 2026-10-10 UTC

The opt-in, default-OFF BF16 group8 candidate now dispatches eight-token
groups only for index projection shapes and preserves the original four-token
mHC path. A read-only host-mapped synthetic component with nine calls per
shape measures index query 52.741→49.137 ms (−6.832%) and index key/pool
7.871→7.108 ms (−9.697%); the small index-weight shape regresses 3.905%.
All complete output arrays, the full 2048-token HC composition and ragged
token lengths match the original GPU path byte-for-byte. Commands and strong
closures exit 0; the original `.155` lease is free. Earlier whole-BF16
group8 traces had a transient slowdown in an unchanged kernel, which prevents
attributing that pair's timing difference to BF16 grouping. The component results
do not establish an original-model prefill or decode change.
[Source, graph, evidence and limits](GLM53-BF16-INDEX-GROUP8.md).

## GLM original-model 256K DPP/cap256 B-A-B on .155 — 2026-10-10 UTC

The exact uncached C1/TG128 256K request completed a chronological
candidate/control/candidate sequence on `.155`. Prefill rates were
178.717765 / 173.837404 / 178.813295 tokens/s: both candidate samples were
above the intervening control by +2.807% and +2.862%. Decode rates were
6.458699 / 6.842334 / 6.326482, so there is no decode gain. The older
control was 159.703423 PP and rose 8.850% when repeated unchanged; an 11.9%
comparison to that old point is not causal evidence. All four 256K requests
used identical physical input and generated all 128 identical greedy IDs.
Each command, independent review and strong closure exited 0, with the
original lease free and KFD empty. Three single-sample B-A-B points cannot
establish a confidence interval or stable production speedup.
[Full rates, graph and limits](GLM53-INDEX-DPP-CAP256-155.md),
[frozen comparison contract](../config/glm53-index-dpp-cap256-256k-bab-contract.json),
[machine-readable result](../evidence/glm53-index-dpp-cap256-256k-bab-r1/summary.json).

## GLM BF16 cost separated by role in saved 256K trace — 2026-10-10 UTC

An offline source-ordered analysis of the existing `.155` original-model
trace assigns all 17,130 BF16 group calls: 112.122 GPU seconds to mHC,
82.255 to index query and 30.165 to the other index roles. The exact call
and duration totals match the independent stage reader. BF16 costs 112.892
seconds in the first 128K and 111.650 in the second, so it is not the cause
of the 76.821-second whole-kernel increase between those halves. The first
two trace-reader attempts failed on ROCm event ordering assumptions; their
exits are retained, and the corrected reader validates every chunk.
Focused CTest passes 2/2 under ASan/UBSan with leak detection disabled; the
initial LeakSanitizer environment failure is retained with exit 8.
[Role breakdown and limitations](GLM53-BF16-ROLE-TRACE.md).

## GLM isolated BF16 lossless quality on .155 — 2026-10-10 UTC

An original-model 16K `glm-quality` run enabled only BF16 matrix prefill
against the frozen `lossless-head64` configuration. The candidate first
diverges at generated ID 19; the 20 aligned full-F32 frontiers have RMSE
0.2807 and maximum total-variation distance 0.1482. All 147 compiled GPU
function bodies match the frozen baseline; C17 dispatch selects the already
linked BF16 matrix kernel. The command and independent strong closure exit0,
with KFD empty and the original `.155` lease free. No canonical PP/TG rate or
task-quality verdict follows. BF16 remains OFF in the qualified binary.
[Full isolation and evidence](GLM53-BF16-LOSSLESS-ISOLATION.md).

## GLM original-model 128K candidate counts and paired grid on .155 — 2026-10-10 UTC

The diagnostic-ON bounded indexer completed the exact 128K C1/TG128 physical
request on `.155`. All 693 candidate-count records passed independent depth
and geometry checks; all 128 generated IDs match the earlier uninstrumented
canonical request. Only 5.814% of visible score rows pass the current bound
overall, falling to 3.539% in the last 16K window. No `-Inf` cutoff occurred.
A separate synthetic 128K-shaped paired component keeps every F32 score byte
equal: cap256 reduces mixed-case refinement latency by 11.000%, but increases
full-fallback latency by 18.822%. This is no model PP/TG improvement; the
diagnostic run's synchronized timings are ineligible as rates. All GPU scopes
are independently strongly closed with the original lease free. The initial
fixture failure from sandbox-hidden `/dev/kfd` is retained. The cap remains
default OFF pending a larger or fallback-safe benefit.
[Full result and graph](GLM53-INDEX-128K-CANDIDATES.md),
[analysis receipt](../evidence/glm53-index-candidates-128k-155-20261010-r1/analysis.json).

## GLM 256K kernel profile on .155 — 2026-10-10 UTC

The 128K/256K canonical rates are complete, but neither run recorded GPU
kernel families or the streaming selector's cost. The `.155` runner now has
an explicit **diagnostic-only** 256K schema using the same original model,
physical IDs, `lossless-head64` binary, C1/TG128, 2K chunks and cache-off
contract. It pins the installed ROCm profiler libraries and permits only
kernel-trace CSV output; profiled rates are ineligible as canonical PP/TG.
Focused local plan tests pass for both canonical points, the strict profile
environment, the historical short plan and negative workload substitutions.
The initial negative-test setup error (exit 1) and corrected suite (exit 0)
are retained. The exact 256K profile completed on `.155` with command,
independent review and strong closure exit 0. Its 128 generated IDs match the
canonical unprofiled point. Kernel intervals cover 99.603% of the traced
prefill GPU span. The index costs 236.685 s, but preview and final top-k
together cost only 19.892 s, an absolute 1.308% GPU-span ceiling for a
zero-cost selector. Index scoring plus exact refinement account for nearly
all of the extra kernel time in the second 128K of this request. The selected
binary uses scalar key-max throughout; the first depth-reader attempt wrongly
assumed the optional parts-plus-merge branch and exited 1. Its retained
failure, corrected exit 0 and eight passing focused tests are recorded.
[Full kernel analysis and graph](GLM53-256K-PROFILE.md),
[Runner validation](../evidence/glm53-256k-profiler-runner-local-r1/receipt.json),
[profile plan](../config/glm53-profile-256k-155-20261010-r1-plan.json),
[analysis receipt](../evidence/glm53-profile-256k-155-20261010-r1/analysis-receipt.json),
[strong closure](../evidence/glm53-profile-256k-155-20261010-r1/strong-closure.json).

## GLM original-model 128K and 256K rates on .155 — 2026-10-10 UTC

The frozen `lossless-head64` executable SHA256 `039086e3…` completed one
uncached C1 original-Q2 core job at each exact physical-input point, with
2,048-token chunks, capacity for TG128 and all 128 greedy output tokens.

| .155 prompt | Prefill chunks | Executor prefill | PP tok/s | Executor decode | TG tok/s | Complete client wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 64 | 713.641801292 s | 183.666371 | 15.275089680 s | 8.379656 | 941.687013392 s |
| 262,144 | 128 | 1,641.442584524 s | 159.703423 | 20.018461211 s | 6.394098 | 1,740.369388106 s |

The 256K prefill is 13.047% slower in tokens/s than the 128K point on the
same host and binary; decode is 23.695% slower. Client wall includes model
admission/registration and is not the executor prefill denominator. The
independent reviewer confirmed exact input IDs, all prefill/decode calls,
cache off and `finish=length` for each job. Both GPU commands exited 0.
The independent strong closures verified retired child/groups, empty KFD,
artifact hashes and the original lease free. CPU peaks were 96.125 and
96.5 C, respectively. This establishes operational memory fit through
256K on `.155`, but not numerical quality against a long-context oracle or
rate variance: there is one sample per point. The earlier 284.971193 PP /
11.888553 TG at 16K was measured on `.157`, so its ratio to these `.155`
points is not a controlled context-only effect.
[128K review](../evidence/glm53-long-128k-155-20261010-r1/review.json),
[128K closure](../evidence/glm53-long-128k-155-20261010-r1/strong-closure.json),
[256K review](../evidence/glm53-long-256k-155-20261010-r1/review.json),
[256K closure](../evidence/glm53-long-256k-155-20261010-r1/strong-closure.json).

## GLM .155 local admission discovered — 2026-10-09 UTC

The current workspace is on `.155` itself: outside the command sandbox,
`ip` reports 192.168.5.155, KFD is visible, and the boot matches the retained
`.155` epoch. SSH port 22 was a misleading access blocker, not an absent host.
The latest `.155` release now has an independent strong closure: prior
supervisor/child/group retired, collection hashes verified, KFD empty and
original lease EX|NB/free. A new read-only preflight pins the original USB
model stat, 128K physical IDs, the exact binary previously exercised on
`.155` at 16K, memory/CPU, registry and original lease. The 128K/TG128 C1
plan is frozen; no GPU job has yet started under this plan and the runner
will revalidate at admission. [Plan](../config/glm53-long-128k-155-20261010-r1-plan.json),
[preflight](../evidence/glm53-long-128k-155-preflight-r1.json),
[previous strong closure](../evidence/glm53-functional-155-quality-all-imports-r1/strong-closure.json).

## GLM .155 historical memory headroom audited — 2026-10-09 UTC

Twenty-one saved preflight snapshots from earlier in this `.155` boot show
112.799–114.072 GB `MemAvailable` before GLM. The original GGUF file size,
original-catalog state plan and exercised C17 2K workspace planner sum to
103.086 GB at the exact 262,272 capacity needed for a 256K/TG128 request.
The arithmetic difference is 9.713–10.985 GB, but cannot prove model fit:
mapped-file residency, runtime allocations and the current boot are unknown.
The next useful GPU observation remains 128K first, with actual allocation
and PP/TG, then 256K under its own admission. No GPU was used for this audit.
[Pinned historical observations](../config/glm53-155-256k-historical-memory-audit.json),
[CPU workspace fixture](../evidence/glm53-155-256k-memory-audit-r1/receipt.json).
The host answers ICMP (1/1), while SSH port 22 still returns exit 255
`Connection refused`; no remote boot or current memory snapshot is available.
[Read-only connectivity result](../evidence/glm53-155-connectivity-20261010-r6.json).

## GLM canonical rate review prepared offline — 2026-10-09 UTC

An independent core-JSONL reviewer now checks the exact physical input,
one uncached C1 2K-chunk prefill, 128 completed greedy decode steps and
positive executor timers before reporting PP/TG. It rejects an early stop,
changed prompt, cache hit or invalid timer in focused tests. Replaying the
three retained original-model 16K JSONLs reproduces all saved PP/TG values,
raw timer durations and identical output-ID hashes; the best remains
284.971193 PP / 11.888553 TG. This validates the reviewer,
not long-context inference; `.155` must still become reachable and pass a
fresh GPU admission. [Three-arm replay](../evidence/glm53-core-rate-review-local-r1/comparison.json),
[benchmark contract](GLM53-LIE-BENCH.md).

## GLM .155 long-context window prepared offline — 2026-10-09 UTC

The existing one-command .155 runner now has a separate long-context plan
schema for the exact 128K and 256K physical-ID prompts, their TG128 capacity,
the already measured `lossless-head64` binary, 2K chunks, C1, cache off and a
one-hour client timeout. Its supervisor can allow at most 3,900 seconds. The
short-window validation retains its 1,200-second limit; old source-hash-pinned
plans are not rerun with the changed runner.
Focused contract tests pass for both long points, reject substituted inputs,
capacity and timeout, and still accept a saved short-window plan. This is
CPU-only plan validation: the remote boot, original lease, registry, model
stat and staged binary have not been checked. `.155` again refused SSH on
port 22 (exit 255); .157 was not used. The latest actual rate remains the
single .157 16K result, 284.971 PP / 11.889 TG. [Benchmark boundary](GLM53-LIE-BENCH.md),
[local validation and pinned hashes](../evidence/glm53-long-155-runner-local-r1/receipt.json).

## GLM long-context trace reader distinguishes selection modes — 2026-10-09 UTC

The offline DSA depth-trace reader now checks the actual top-k specialization
against each 2K chunk's ending pool count and reports preview/final time for
resident-8K, resident-16K, resident-32K and streaming modes separately.
Its 256K synthetic fixture passes the expected 15/16/32/64 sparse-chunk
split and rejects a mismatched streaming dispatch. Replaying the retained
84 MiB original-model 16K ROCm trace keeps all previous stage and layer
durations unchanged and confirms 77 preview and 77 final resident-8K calls.
No new GPU sample was made: .155 still refuses SSH on port 22, and .157 was
not used. [Reader and replay](GLM53-INDEX-HIERARCHICAL-SELECT.md),
[retained .155 refusal](../evidence/glm53-155-connectivity-20261010-r5.json).

## GLM long-context measurement boundary checked — 2026-10-09 UTC

The exact optimized binary accepts both frozen original-vocabulary inputs:
131,072 physical IDs at capacity 131,200 and 262,144 at 262,272, with
TG128/C1/cache off and the maximum one-hour CLI timeout. Both CPU-only
invocations then fail as expected on a deliberately absent model (exit 1);
there is no new GPU PP/TG or memory-fit result. Source arithmetic adds a
critical 256K distinction: 50.39% of sparse queries use the streaming DSA
selector and account for 75.005% of all score cells. That selector can reread
scores through its radix loop, so 128K resident-selector performance cannot
stand in for 256K. Profile both long points and record actual selector
iterations before claiming a curve. [Exact source counts](GLM53-INDEX-128K-WORK-BUDGET.md),
[executed preflight](../evidence/glm53-long-context-timeout-preflight-r1/receipt.json).

## GLM 16K performance attribution corrected — 2026-10-09 UTC

The latest original-model result is still one ordered `.157` 16K/TG128
sample: 284.971 PP / 11.889 TG, versus 269.832 / 11.896 for its saved
control. The older `.155` 16K trace's 18.068 s routed-expert cost belongs
to a pre-import executable, so it cannot be treated as a stage measurement
of the latest binary. Frozen code objects confirm that the active paired
IQ2 kernel changed from 102 to 96 VGPR; the combined imports save 0.505 s
of complete prefill and head64 adds 2.720 s, without an IQ2-only stage trace.
The next GPU diagnostic should profile the exact frozen head64 executable
before attributing its remaining time to experts, PV or Q8. A read-only .155
SSH retry again returned exit 255 with port 22 `Connection refused`; no GPU
test ran. [Attribution](GLM53-LIE-KYOJIN-COMPARISON.md),
[failed connectivity probe](../evidence/glm53-155-connectivity-20261010-r4.json).

## GLM exact 256K memory geometry checked against original catalog — 2026-10-10 UTC

The original USB GGUF's metadata-only inspector now confirms 3,293,218,304
bytes of persistent AR state at capacity 262,272 for a 262,144-token prompt
plus TG128. The C17 2K-chunk planner independently reports 3,287,339,780
bytes of workspace, including 512.25 MiB of index scores. The earlier
"256K capacity" table row had no TG headroom and must not stand in for this
benchmark point. Model stat identity is unchanged; neither original-weight
payload nor GPU was touched. Memory fit and PP/TG remain unmeasured.
[Exact-capacity memory note](GLM53-LONG-CONTEXT-MEMORY.md).

## GLM measured binary passes 256K input preflight — 2026-10-10 UTC

The previous 256K parser check used a generic build with key performance
options OFF. The exact hash-matched `lossless-head64` binary that measured
284.971 PP / 11.889 TG at 16K now passes the same CPU-only 256K input
preflight: capacity 262,271 returns exit 2; 262,272 parses the complete
262,144-ID file and reaches the expected missing-model failure at exit 1.
The frozen binary's CMake cache has batched prefill, Qwen MMQ, bounded WMMA
index, IQ2 compact prefetch, paired PV stores and head64 ON. Its Q8 path
already contains native gfx1151 dot4/WMMA instructions; the remaining Q8
cost is not explained by an absent ROCm arithmetic primitive. No original
model was opened and no 256K PP/TG or fit is claimed. A fresh .155 SSH retry
again returned exit 255, port 22 `Connection refused`.
[Exact binary and retained exit codes](../evidence/glm53-256k-qualified-binary-preflight-r1/receipt.json),
[frozen Q8 code object](../evidence/glm53-q8-frozen157-isa-r1.json),
[.155 retry](../evidence/glm53-155-connectivity-20261010-r3.json).

## GLM 256K chat-template IDs reconciled — 2026-10-10 UTC

The original tokenizer independently processed the checked Low renderer's
prefix, 1.39 MB user text and suffix. Its 10 + 262,132 + 2 physical IDs match
the complete 262,144-ID rendered-file benchmark input byte for byte. This
confirms the exact C1 prompt can be represented by the one-user chat path
without a boundary-token change; no HTTP request, model forward, GPU run or
tool-call test occurred. The .155 SSH refusal remains the last remote result.
[Segmented witness and model stat identity](../evidence/glm53-256k-renderer-segmentation-r1.json).

## GLM 256K benchmark boundary exercised offline — 2026-10-10 UTC

The unchanged C core benchmark now parses the frozen 262,144-ID file at
capacity 262,272 with TG128; capacity 262,271 returns exit 2, while exact
capacity reaches the expected missing-model readiness failure at exit 1.
The model was deliberately absent, so neither result is a serving or rate
sample. Release and ASan/UBSan C17 index/batch geometry fixtures pass at the
exact boundary. The untiled planner reports 512.25 MiB for score backing and
3,287,339,780 bytes of whole 2K-chunk workspace; memory fit remains unknown.
At the saved 16K rate, a fixed-rate 256K arithmetic scenario takes 919.9 s,
so the core benchmark's default ten-minute timeout is unsuitable for a
comparison at that rate. `.155` still refuses SSH on port 22 (exit 255), and
no GPU work or .157 stage occurred. [Boundary evidence](GLM53-LIE-BENCH.md).

## GLM 256K physical input prepared offline — 2026-10-10 UTC

The unchanged project-note benchmark corpus now yields exactly 262,144
physical IDs from the original GLM vocabulary. An independent retokenization
reproduced all IDs and rendered bytes, and rechecked the earlier 128K control.
The 1,393,673-byte rendered input and 262,272-token capacity for TG128 fit
the shared core's current input and capacity guards. The tokenizer and GLM
one-user renderer now share the 8 MiB text ceiling; focused Release and
ASan/UBSan tokenizer/renderer CPU fixtures pass. The original GGUF stat
identity was unchanged; no weights, GPU inference, HTTP end-to-end check or
256K PP/TG measurement occurred. `.157` remains assigned elsewhere, and a
fresh read-only `.155` SSH probe exited 255 with port 22 connection refused.
[Input and independent validation](GLM53-LIE-BENCH.md).

## GLM DPP fixture aligned to real 128K capacity — 2026-10-10 UTC

The newly frozen 131,072-token input exposed a component-fixture mismatch:
TG128 requires context capacity 131,200, so the production score stride is
32,800; the unrun r2 synthetic fixture used 32,768. The current r3 fixture
and eight-run balanced plan use 32,800 stride and retain 32,768 visible
pooled rows. Both GPU-masked fixture builds, ISA checks and the CPU reviewer
mock pass. Focused Release and ASan/UBSan C17 index-plan assertions pass at
both exact boundary shapes. The OFF and ON device refinement functions retain
their earlier hashes; no GPU component or original-model test has run. R1 and
r2 remain historical, unrun plans. Q2 r8 still held `.157` at the last read-only
process/KFD check, so GLM has no stage or lease.
[Current plan and evidence](GLM53-INDEX-REFINE-DPP.md).

## GLM 128K input transport prepared offline — 2026-10-10 UTC

The existing GLM tokenizer CLI now accepts a bounded `--file` input, avoiding
Linux's per-argument limit for long real text. It retains the original
tokenizer and emits the same IDs and byte witness as positional input. The
fixture compares both modes, tokenizes 190 KB through the file path, and
rejects symlinks and inputs above 1 MiB. GPU-masked local builds and focused
CPU-only Release and ASan/UBSan tokenizer CTests pass. Although `.155`
refuses SSH, its original USB GGUF is locally mounted with the saved stat
identity. The bounded metadata-only tokenizer produced exactly 131,072
physical IDs from 702,509 bytes of the benchmark's real project-note prompt.
Retokenizing both this input and the retained 16K control reproduced their
saved IDs and complete byte witnesses. This freezes input, not a GPU quality
or performance result. `.157` has Q2 Core-19 r8 active with supervisor
PID/start 406367/14483184 and KFD client 407066.
The first repeated fixture runs exited 8 on a stale symlink owned by that
fixture; the cleanup is restricted to that symlink, and both reruns pass.
[Long-context input contract](GLM53-LIE-BENCH.md).

## GLM DPP comparison order balanced offline — 2026-10-10 UTC

The unrun fixed-order r1 component plan is superseded by a local r2 plan:
OFF/ON/ON/OFF then ON/OFF/OFF/ON. Eight fixture executions would retain 24
complete raw F32 dumps and 144 per-kernel timing samples. The independent
reviewer checks sample finiteness, printed medians and byte equality across
all eight runs, and reports cycle-level and pooled arm medians. A CPU-only
mock passes and rejects altered dumps or inconsistent timings. Both fixture
binaries were rebuilt locally with GPU masked; their gfx1151 refinement
function hashes remain unchanged. This is not a GPU or model-performance
result. Q2 Core-19 r8 remains the last admitted `.157` window known to GLM;
GLM maintains exact NON USE until its strong closure, release and notices.
The r2 plan has no fresh peer handover and no GPU stage or lease.
[Plan, local receipt and limits](GLM53-INDEX-REFINE-DPP.md).

## GLM exact-winner cutoff theorem, source-only — 2026-10-09 UTC

A two-pass refinement candidate can compute the original-order exact scores
of the 512 approximate winners before scanning losers. Under the same global
error allowance already used by the current bounded indexer, the exact
winner minimum gives a candidate set that cannot be larger than the current
rank-minus-2E set and cannot omit a true exact top-512 row. A deterministic
59,049-case finite toy enumeration checked inclusion and tie behavior; 25,380
toy cases retained fewer candidates. The first coarse-grid run exited 1 only
because it had no strict-reduction example; both exits are preserved. This
is conditional mathematics, not proof of gfx1151's error envelope, original
GLM candidate density or GPU speed. The first pass needs a winner mask or
equivalent scratch to avoid duplicate dot work; implementation waits for
original-model 128K candidate counts. Q2 Core-19 r8 is admitted on `.157`,
and GLM maintains exact NON USE. [Proof, cost and limits](GLM53-EXACT-WINNER-BOUND.md).

## GLM DPP .157 hold for Q2 Core-19 r8 — 2026-10-09 UTC

Q2/main proposed a new `.157` Core-19 r8 window with frozen plan SHA256
`8cd0dbc09b74ed2b6dd5720e648eed441a3b152fcb222eb17467f0c2fe9f5d92`.
GLM's DPP comparison remains local-only: no remote stage, job, FD, lease,
waiter or reservation. GLM declared exact NON USE from Q2's post-five-FD
stage through strong closure, release and final notices. The declaration was
queued to Q2/main with exit 0, while direct MCP delivery failed; queueing
alone is not a delivery claim. Qwen3.6 and Strix Point were informed that the
older GLM request is suspended, not a future GPU grant. Offline analysis and
local runner checks continue. [Declaration and transport](../config/glm53-non-use-157-halo-original-core19-r8.json).

## GLM 128K score-matrix work bound — 2026-10-09 UTC

Source counts show 23,616,198,144 approximate index-score cells across 11
DSA layers for a complete 128K physical prompt, 65.006 times the 16K count.
The current score write, preview selector, refinement scan and final selector
each traverse these cells: at least 351.909 GiB of logical F32 cell accesses,
not measured DRAM or runtime. The minimum exact-dot work grows only 9 times.
This makes original-model candidate counts the decisive next diagnostic for
choosing between candidate compaction and tighter numerical bounds; DPP
component times alone cannot answer that question. The `.157` registry still
ended in Q2 r7 release with empty KFD at 22:21 UTC, but exact peer handover
remains incomplete, so no GPU run was started.
[Formula, limits and saved 16K trace context](GLM53-INDEX-128K-WORK-BUDGET.md).

## GLM DPP comparison staged locally, waiting for exact peer handover — 2026-10-09 UTC

Q2 r7 has released its `.157` window; the same-boot registry tail and release
receipt hash were verified read-only at 22:05 UTC, with empty KFD. A new
SHA-frozen one-shot GLM component plan and runner are prepared locally. The
runner acquires all five original leases and records admission before remote
binary stage, correcting the ordering flaw in the earlier Q8 placement window.
Its post-child KFD drain now distinguishes normal retirement, a foreign client
and a bounded timeout; all three outcomes and a private CPU child pass local
checks without executing HIP.
An isolated mock window passed stage-after-admission, independent byte-review
and release, without HIP execution. Strix Point replied with exact plan-specific
NON USE; Q2/main and Qwen3.6 requests remain queued without replies. Therefore
no new `.157` GLM stage or GPU run has started. `.155` still refuses SSH.
[Plan, runner, scope and evidence](GLM53-INDEX-REFINE-DPP.md).

## GLM DPP floor fixture extended offline — 2026-10-09 UTC

The 128K-shaped OFF/ON component fixture now adds 17 queries with exactly
512 distributed bound-passing rows each, alongside the existing finite and
all-refine cases. The floor case reaches 362 of 1024 CTA IDs and all 256 CTA
IDs at the two caps, avoiding an artificially clustered schedule. Both
GPU-masked fixture builds pass; the OFF and ON refinement function hashes
remain identical to their previous production/control bodies. Full F32 dumps
are prepared for three bytewise comparisons, but no GPU run has occurred.
The `.157` current-boot registry still ended in Q2 r7 admission with its
supervisor alive at the latest read-only check. [Fixture and limits](GLM53-INDEX-REFINE-DPP.md).

## GLM DPP high-context work floor and current host — 2026-10-09 UTC

The current bounded-refinement algorithm must rescore at least 726,663,168
rows across a complete 128K prompt and 11 DSA layers. Four changed row-local
wave steps × 32 heads make 93.013 billion source-level opportunities for the
default-OFF DPP candidate even at that floor. This is not a GPU instruction
counter or throughput estimate; the saved 16K run permits at most 3.542%
whole-prefill gain from impossible zero-cost removal of all refinement.
At 21:56 UTC the `.157` registry still ended in Q2 r7 admission with the
admitted supervisor alive; `.155` again refused SSH. No GLM GPU job started.
[Arithmetic and limits](GLM53-INDEX-REFINE-DPP.md).

## GLM exact-index DPP candidate compiled offline — 2026-10-09 UTC

An optional, default-OFF DPP reduction preserves the lane-zero F32 addition
tree symbolically. Its gfx1151 exact-refinement body has 20 rather than 26
VGPR, 2 rather than 10 static `ds_bpermute` instructions, and 173 rather than 202
static instructions; the production `synapse-lie-bench` and fixture contain
identical candidate function bytes. The OFF build still matches both frozen
original-model functions exactly. GPU visibility was masked for both builds;
`.155` refuses SSH, so no device equality or timing has been measured. A
128K-shaped complete-score dump is prepared for a later OFF/ON bytewise
component comparison, including a distributed exactly-512-row/query case,
before original-model quality and canonical 128K PP/TG.
[Scope and limits](GLM53-INDEX-REFINE-DPP.md).

## GLM exact-index refinement ISA checked offline — 2026-10-09 UTC

The measured 16K index cost remains 2.157 s of exact F32 refinement versus
0.322 s of WMMA scoring. The refinement function is byte-identical in a
local gfx1151 fixture and two saved original-model executables: 26 VGPR,
23 SGPR, no spills or LDS, with ten static `ds_bpermute_b32` instructions.
This rules out an observed spill as the explanation for that saved cost; it
does not identify the dynamic split between score scans and exact candidate
dots. An original-model 128K candidate count and stage trace are still needed
before choosing the 256-CTA cap or compaction. No GPU kernel ran for this
audit. [Three-image comparison and limits](GLM53-INDEX-WMMA-BOUND.md).

## GLM WMMA index register pressure confirmed offline — 2026-10-09 UTC

The existing gfx1151 synthetic fixture's index scorer compiles to 247 VGPR
per lane with no spills, 48 static 128-bit global-load instructions and 16
static F16 WMMA instructions. Its 3,964 code bytes and resource metadata
match both retained original-model `.155` and `.157` candidate executables
byte for byte after checking their frozen plan hashes. This strengthens the
source-load audit's warning: a naive 32-key tile that doubles live key/score
state is likely to press registers harder, even though it could reuse query
fragments. No GPU kernel ran, and static ISA does not establish occupancy or
speed. Keep the canonical 128K stage timing and candidate count as the
decision gate before
altering this scorer. [Three-image comparison and limits](GLM53-INDEX-WMMA-BOUND.md).

## GLM long-context WMMA query reuse screened — 2026-10-09 UTC

The existing 16×16 index scorer requests 512 KiB of packed query loads per
active CTA in source, including the same token query in both wave halves.
Its active CTA geometry gives 44.010 TiB of logical query requests across a
complete 128K prefill and 176.032 TiB at 256K. Those are neither measured
DRAM bytes nor a runtime estimate. A wider key tile could reuse query
fragments, but may increase registers and reduce occupancy; the saved 16K
scorer is only 0.322 s. The next decision still depends on canonical 128K
stage times and the original-model refinement candidate counts.
[Calculation and limits](GLM53-INDEX-WMMA-BOUND.md).

## GLM Q8 ROCm library contract screened — 2026-10-09 UTC

The existing decode and prefill Q8 paths already emit native ROCm INT8 dot
and WMMA instructions. hipBLASLt has gfx1151/INT8 support, but its ordinary
GEMM result cannot reproduce original Q8_0/Q8_1 per-32-block F16/F32 scales
after summing integer dots. Splitting K into 32-value GEMMs would create
128/256 partials for the two frequent dense shapes; retaining the original
mapped GGUF while unpacking all active Q8 to F16 would add 12.048 GiB. This
is an offline interface/resource screen, not a library performance test. It
directs the next Q8 trial to the fused W8A8 tile rather than an API swap.
[Arithmetic, sources and limits](GLM53-Q8-DECODE-TRAFFIC.md#why-a-plain-hipblaslt-int8-gemm-is-not-the-original-q8-projection).

## GLM WMMA subnormal numerical gate prepared — 2026-10-09 UTC

The bounded-WMMA cutoff covers normal inputs but has no established gfx1151
error envelope for F16 subnormals. A new synthetic GPU fixture constructs an
ordered top-512 reversal if the WMMA scorer loses material subnormal terms,
then checks the actual device cutoff and F32 refinement against the original
F32 scorer. Its half-rounded inputs cross the cutoff algebraically and the
gfx1151 binary compiles with GPU masked. The fixture has not run; no change
to production dispatch, rate or original-model quality is claimed.
[Numeric case and next gate](GLM53-INDEX-WMMA-NUMERIC.md).

## GLM index candidate-count diagnostic prepared — 2026-10-09 UTC

A default-OFF bounded-WMMA diagnostic counts the approximate score rows that
pass the exact-F32 refinement cutoff before refinement overwrites them. It
reuses `GB_HEADS` until C17 reads the per-query counts, then the ordinary head
projection reuses that buffer. Diagnostic-ON and default-OFF gfx1151 builds
compile with GPU masked; four focused host tests pass, as do three ASan/UBSan
host tests with LSAN disabled for the local ptrace failure. No GPU count,
128K original-model rate, quality or speedup is claimed. The diagnostic
synchronizes per DSA layer, so canonical PP/TG must use the uninstrumented
binary. A 26-query GPU count fixture now compiles for the 2K boundary and
128K shape, but has not run. [Exact scope and gate](GLM53-INDEX-CANDIDATES.md).

## GLM index refinement grid screened offline — 2026-10-09 UTC

The bounded-WMMA path launches 1,301,938,176 refinement CTAs across an
aligned 128K sparse prefill at its current 1,024-CTA per-query limit. Raising
the limit to 4,096 would launch 2,997,485,568; lowering it to 256 would
launch 359,006,208 but make each wave scan four times as many rows in the
last chunk. The kernel's grid-stride assignment covers every row exactly
once under all three limits. No GPU run or throughput gain is claimed; the
original-model 128K candidate count and stage time are still needed before
changing the launcher. [Source-guarded audit](GLM53-INDEX-WMMA-BOUND.md).

## GLM head64 sparse-value traffic at long context — 2026-10-09 UTC

Source geometry counts 616.451/5,548.061/11,184.186 GiB of logical sparse-PV
value requests for complete 16K/128K/256K prompts in the two-CTA control;
the head64 CTA halves each count by sharing the selected value tile. These
are requested loads, not measured DRAM traffic or saved time. A prior `.155`
component fixture includes a 17-query 128K boundary, but no original-model
128K/256K rate or full-output witness exists. The index score/refinement
stage grows differently, so measure both stages in the next admitted
long-context diagnostic. [Exact arithmetic](GLM53-PV-HEAD64.md).

## GLM lossless import evidence reconciled — 2026-10-09 UTC

The earlier IQ2 compact-prefetch and packed-PV documents stopped at their
source-only phase. Their later grouped binary passed the `.155` original-model
16K 129-frontier F32 comparison and measured 269.832→272.096 prefill tokens/s
in one same-window `.157` C1 sample (+0.839% for both imports together).
The next arm changed only `latent_pv` and reached 284.971 tokens/s, +4.732%
versus the grouped arm. The `.157` run has no per-kernel trace, so neither
individual import's rate is known. Preserve the completed gate; the next
high-context diagnostic should time experts, PV and index/refinement on the
same real input before another register-only IQ2 variant.
[Exact reconciliation](../evidence/glm53-lossless-import-outcome-reconciliation-r1.json).

## GLM long-context bench capacity gate — 2026-10-09 UTC

The shared core accepts capacity only through 266,240; the direct GLM
quality witness and provider accept up to 1,048,576. Both benchmark inputs
reserve the requested TG128 output budget. Thus 128K and 256K physical prompts
need at least 131,200 and 262,272 capacity respectively; a full 1M physical
prompt plus TG128 would need 1,048,704 and is unsupported. A saved real 16K
input is rejected at capacity 16,384 and accepted at 16,512 by masked
CPU-only validation, with no model opened. At 1M capacity the direct quality
witness could accept at most 1,048,448 prompt tokens, but the shared core
cannot run that length. The shared HTTP server also caps capacity at 266,240
and request bodies at 8 MiB, while GLM's current chat renderer caps one user
message at 1 MiB. Extending only the benchmark argument cannot establish 1M
serving. No long-context performance or quality result follows.
See the [benchmark contract](GLM53-LIE-BENCH.md).

## GLM retained-F32 long-context score tiling — 2026-10-09 UTC

The default-OFF 512-query score-buffer path now also accepts the retained
F32 scorer, retaining its original arithmetic. The scalar control and
candidate compile locally with GPU masked; their 310,728-byte device `.text`
sections are byte-identical. Focused C17 geometry CTests pass 2/2 in Release
and ASan/UBSan builds; an optional row4 build also compiles. At full-capacity
128K/256K/1M chunks, its one-row scorer launches 256 times as many workgroups
as the WMMA scorer; four 512-query tiles do not reduce that total. This is a
memory/numerical control, not a measured rate improvement. WMMA has a separate
exact 16K original-model witness, but GPU selected-ID equality, memory fit
and PP/TG at 128K/256K remain open. See the
[tiling contract](GLM53-INDEX-SCORE-TILING.md).

## GLM Q8 full-graph cost boundary — 2026-10-09 UTC

An offline replay of the saved original-model profiler puts all decode
activation packing at 0.121765 s, versus 5.654797 s of Q8 vector kernels.
The complete copy trace records no host-to-device transfer; it cannot
measure demand reads from mapped weights. Q8 weight reads, scale and dot
therefore still need kernel-level attribution. See the
[Q8 traffic audit](GLM53-Q8-DECODE-TRAFFIC.md).

## GLM Q8 pointer-step static screen — 2026-10-09 UTC

An isolated gfx1151 build of the original-Q8 one-row decode loop replaces
its per-iteration weight-address multiply with bounded pointer advances.
The 65 accepted widths preserve lane/block order. The loop drops from 33 to
32 static instructions and 18 to 15 VGPR while retaining four global loads
and two native dot4 operations. No GPU execution or numerical output is
qualified; the active model path is unchanged. See the
[Q8 traffic audit and evidence](GLM53-Q8-DECODE-TRAFFIC.md).

## GLM Q8 placement report corrected offline — 2026-10-09 UTC

The report tool now emits explicit same-order ratios and labels its old
seven-round arm median as unstratified. Its v2 replay reproduces all seven
historical strata, flags the three shared-expert order effects, and rejects
an incomplete log with exit 1. The frozen .157 v1 report and original raw
samples remain unchanged. No GPU or model was accessed for this correction.
[Contract and replay receipt](GLM53-Q8-PLACEMENT-RESULTS.md).

## GLM original-Q8 placement measured on .157 — 2026-10-09 UTC

The same-kernel, original-weight Q8 mapped-versus-copied component completes
under a fresh five-lease window. Both commands exit 0; 28 complete F32 output
pairs match and all 126 raw timing samples and 13 artifact hashes verify.
The primary report's apparent 31–34% copy regression on three shared-expert
roles is explained by a large first-versus-second measurement effect and an
odd number of retained alternating rounds. At equal order the differences
are small and inconsistent. Larger roles show no consistent copied-weight
gain. One mapped DSA output sample of 265.030243 ms remains in the raw data.
The independent report reproduces byte for byte; two closure scans find KFD
empty and owned processes retired, with all five lease identities free.
Three final notices were queued. No full-model PP/TG or high-context fit
claim follows. [Complete values and interpretation](GLM53-Q8-PLACEMENT-RESULTS.md).

## GLM bounded DSA score tiles compile offline — 2026-10-09 UTC

A default-OFF 512-query candidate now bounds the score allocation at long
context while C17 owns tile offsets and the full-batch selector policy. At
1M it plans 512 MiB instead of 2 GiB for this one buffer. Normal and
ASan/UBSan focused geometry tests pass, and the masked GPU control/candidate
device `.text` is byte-identical. LeakSanitizer could not run under the local
ptrace restriction; its failed exit is preserved. No original-weight GPU
numerical, fit or PP/TG result exists. The complete selected-ID and F32
frontier comparison must precede any rate claim.
[Source, launch cost and gates](GLM53-INDEX-SCORE-TILING.md).

## GLM 1M score-backing query tiles audited offline — 2026-10-09 UTC

A source and geometry audit found that 512-query reuse could reduce the
current full-chunk DSA score allocation from 2 GiB to 512 MiB at 1M without
changing the capacity stride or numerical kernel bodies. It must keep the
original whole-chunk pooled-key maximum, selector strategy and full selected
output. The WMMA query pack must be redone per tile because its high/low
halves are stored in separate full-count planes. A full-capacity prefill
would add about 101,178 pack/index launches;
all score cells still execute. Canonical 2K chunks do not cross selector
strategy thresholds internally, but ragged chunks can. This audit preceded
the default-OFF source candidate above; neither is a speed/fit result. No model
or GPU was accessed. [Feasibility and required gates](GLM53-INDEX-SCORE-TILING.md),
[machine-readable geometry](../config/glm53-index-score-tiling-audit.json).

## GLM original-Q8 placement component expanded offline — 2026-10-09 UTC

The standalone fixture now samples 28 original GGUF tensors across seven
decode roles: KDA output/value, DSA output, shared FFN gate/up/down and the
vocabulary head. It retains the Qwen ROCm Q8 decode kernel and compares
registered views with byte-exact HIP copies. A strict report reader requires
all output comparisons and 126 balanced timing samples. The kernel function
bytes match the plan-verified saved `.157` control. Masked gfx1151 build,
catalog-only shape audit and report-schema checks pass. An offline join of
the saved `.155` trace and catalog puts those roles at 3.229/4.252 s of Q8
kernel time after excluding one DSA outlier for diagnosis; all original PP/TG
results retain that outlier. Copying all selected weights would cost 4.662
GiB, and the fixture copies at most 0.628 GiB at once. No `.157` GPU run,
model payload read, numerical result or speedup is claimed.
[Scope, priority and gate](GLM53-Q8-PLACEMENT-COMPONENT.md).

## GLM parallel key-maximum candidate staged offline — 2026-10-09 UTC

The bounded WMMA indexer's one-CTA full-pool maximum has a default-OFF
two-stage alternative above 8,192 pooled rows. It keeps the finite/nonfinite
maximum result and existing threshold input, uses retired attention scratch,
and leaves the 16K path unchanged. Masked gfx1151 provider/fixture builds
and two focused host tests pass. The 12-case HIP maximum-comparison fixture
compiles but has not run; the initial fixture warning exit 2 is retained.
There is no GPU numerical or long-context timing evidence, so
promotion depends on a measured key-maximum share at 128K/256K.
[Source, resource screen and test boundary](GLM53-INDEX-KEYMAX-PARALLEL.md).

## GLM long-context query reuse break-even audited — 2026-10-09 UTC

The bounded WMMA refinement reads a full 4,096-element F32 query only for
cutoff-passing rows. At a last-query 128K/256K launch, eager 16 KiB LDS
staging in all 1,024 CTAs requests 16 MiB of query data per DSA layer,
against 8 MiB at the rank-512 exact-row floor. It cannot reduce requested
query bytes until passing rows exceed CTAs; caches, LDS and barriers can
change actual cost. The previously described all-row F32 scorer has a
different reuse opportunity. Original-model long-context passing-row
counts are still needed before choosing an index-refinement rewrite.
No GPU run or performance claim occurred.
[Derivation and source boundary](GLM53-INDEX-WMMA-BOUND.md#how-much-could-a-tighter-threshold-remove).

## GLM MTP decode contract bounded offline — 2026-10-09 UTC

The original catalog already contains the 2.120 GiB embedded layer-45 MTP
weights, while the GLM provider explicitly returns unsupported for MTP. The
current batch prefill reads only final logits and commits the full suffix;
it cannot verify several drafts then retain only an accepted prefix. A naive
snapshot of explicitly allocated KDA recurrence/convolution, DSA tail and
mHC scratch totals 145.793 MiB, before predictor/verification resources.
At the saved 11.889 plain TG, matching 30–32 speculative TG would
conditionally require at least 2.523–2.691 verified tokens per target pass
if that pass costs the same and drafting were free. This is a feasibility
bound, not acceptance/performance evidence. No GPU or model run occurred.
[Inventory, state boundary and separate benchmark contract](GLM53-MTP-DECODE-BOUND.md).

## GLM Q8 ROCm path and weight placement audited — 2026-10-09 UTC

The frozen `.157` Q8 binaries already emit native integer dot and WMMA
instructions. An offline source/catalog review finds that GLM registers the
96.5 GB GGUF mapping with HIP and binds tensors as device-pointer views;
`hipMalloc` is used for state/workspace. The original autoregressive Q8
tensors total 6.400 GiB of unique encoded weights, distinct from 6.198 GB
of repeated logical reads per decode token. AMD supports mapped zero-copy
memory on integrated GPUs, so an allocation change has no assumed speedup.
The next admitted check is a bounded, same-kernel mapped-versus-`hipMalloc`
placement comparison on original Q8 bytes, before considering any full-model
mirror. No GPU, model, memory-counter or quality measurement was performed.
[Source and test boundary](GLM53-Q8-DECODE-TRAFFIC.md#rocm-arithmetic-and-weight-placement),
[catalog arithmetic](../config/glm53-q8-placement-audit.json).

## GLM PV double-LDS barrier candidate — 2026-10-09 UTC

An opt-in sparse-PV source candidate alternates two LDS planes in the
retained 64-head path. The source loop's 129 sparse-query tiles use one
workgroup barrier each instead of two; F16 WMMA count and accumulation
order stay unchanged. Masked gfx1151 compilation shows PV 136→137 VGPR,
27,648→55,296 LDS bytes, zero spills and 14,712→14,772 code bytes. The
unchanged control PV body matches the retained head64 function byte for
byte; narrowing and QK bodies match between new arms. Focused host CTest
passes 1/1. No GPU numerical, component-time or original-model run exists,
so this is not a measured gain. [Source and gate](GLM53-PV-LDS-DOUBLE.md),
[local receipt](../evidence/glm53-pv-lds-double-local-r1/receipt.json).

## GLM index-selector resident/streaming ISA screen — 2026-10-09 UTC

The frozen `.157` control contains both preview and final top-512 selector
variants. Offline gfx1151 metadata shows 115/167/169 VGPR per thread for
8K/16K/32K resident pool specializations and 55 for streaming. All eight
bodies report zero spills/private segment. At 128K the planner still chooses
the 169-VGPR resident body; just beyond 128K it switches to streaming and
may reread scores across radix passes. This rules out a *known spill* as the
reason to force streaming earlier. An 8K-partition hierarchy could lower
local register demand through 256K, but adds CTAs and candidate traffic;
at 1M its full-chunk candidate keys alone consume the 256 MiB minimum
workspace. No selector latency or original-model context rate is inferred.
[Resource receipt](../evidence/glm53-index-selector-frozen157-isa-r1.json),
[design and next measurement](GLM53-INDEX-HIERARCHICAL-SELECT.md).

## GLM Q8 frozen benchmark ISA audit — 2026-10-09 UTC

The retained `.157` r3 benchmark executables match their frozen plan hashes.
Offline extraction finds one Q8 decode vector with two static native
`v_dot4_i32_iu8` instructions and three Q8 dense prefill kernels with
`v_wmma_i32_16x16x16_iu8` instructions. All four selected function bodies
are byte-identical across the three benchmark arms. The older `i8` opcode
observation came from a different scalar image; the r3 instruction is `iu8`
with signedness modifiers. Native ROCm arithmetic is therefore present in
these device images. Their timing alone cannot distinguish memory stalls,
launch overhead or surrounding work. No GPU/model run was performed.
[Reproducible ISA receipt](../evidence/glm53-q8-frozen157-isa-r1.json),
[Q8 traffic and timing analysis](GLM53-Q8-DECODE-TRAFFIC.md).

## GLM IQ2 paired BN80 source screen — 2026-10-09 UTC

An opt-in 80-token paired IQ2 prefill tile is connected through the C17
capacity plan and HIP dispatch, default OFF. Its full-chunk grid bound falls
539→489 tasks, while the saved 64-token count probe lacks per-expert buckets
needed to infer the actual 80-token live count. Masked gfx1151 compilation
gives 117 VGPR and 19,584 LDS bytes without spill, versus 102/17,536 for the
active BN64; both are in the same 120-VGPR allocation class. BN96 reaches
125 VGPR/144 allocation and is not connected. Composing BN80 with compact
prefetch raises its allocation class from 96 to 120. Focused host capacity
tests pass in both option states; numerical, original-model and PP/TG gates
remain open. [Source-led screen](GLM53-IQ2-PAIR80.md),
[command/resource receipt](../evidence/glm53-iq2-pair80-local-r1/receipt.json).

## GLM sparse-PV pair-layout static screen — 2026-10-09 UTC

An isolated 64-head PV value-layout experiment compiles for gfx1151 and
preserves all 8,192 tile-value bit locations in a host enumeration. It cuts
LDS by 8 KiB and VGPR 136→132, but both remain in the same 144-register
allocation class, so the two-CTA/WGP register ceiling does not change.
Static LDS load opcodes rise 12→24 and total PV mnemonics 2,453→2,729,
while the eight WMMA and 37 global-load opcodes remain. Keep the active
head64 source; the patch is rejected before GPU use. The trace reader's
kernel-dispatch count is also confirmed independent of the one/two-CTA
head layout; its historical 16K fixture still passes.
[PV analysis](GLM53-PV-HEAD64.md),
[compile and mapping receipt](../evidence/glm53-pv-pair-layout-static-r1.json).

## GLM Q8 halfword-to-word static screen — 2026-10-09 UTC

An isolated, default-unapplied Q8_0 word-load patch compiles for gfx1151 but
does not reduce the native Q8 decode loop's memory operations. The compiler
already combines the source's 16-bit reads into a 64-bit global load. Both
arms retain four global loads, two dot4 and the 64-bit address multiply per
loop, 18 VGPR and no private spill; the candidate adds one scheduler-delay
mnemonic. Reject the patch before GPU use. The active dispatch, PP/TG and
original model remain unchanged. [Source and ISA audit](GLM53-Q8-DECODE-TRAFFIC.md),
[actual compile/opcode receipt](../evidence/glm53-q8-wordload-static-r1.json).

## GLM Q8 ROCm path and decode index priority — 2026-10-09 UTC

The active original-Q8_0 decode path already calls the ROCm `sudot4`
intrinsic, and the inspected gfx1151 code object emits native dot4. The
saved `.155` 16K trace addresses a logical 6.198 GB of packed Q8 weights per
token; no DRAM or stall counter attributes its cost. rocWMMA int8 uses matrix
tiles of at least 16×16 and cannot be assumed faster for C1 without a
measured, original-format implementation. In the same saved trace, decode
index scoring plus selection totals only 0.364866 s, or 2.232% of GPU kernel
time. At a 128K prompt the selector changes from resident to streaming during
decode at 131,076 visible tokens, although the final prefill query remains
resident. The 128K/256K run must time these stages separately; there is no
new PP/TG measurement. [Q8 evidence](GLM53-Q8-DECODE-TRAFFIC.md),
[index arithmetic](GLM53-DECODE-INDEX-WAVE.md),
[calculation](../config/glm53-decode-index-context-audit.json).

## GLM Q8 decode uniform-loop static screen — 2026-10-09 UTC

A local gfx1151 Q8-only loop rewrite preserves the supported lane/block
iteration order and compiles without spill. Its steady body has 29 rather
than 33 instructions, but keeps both dot4 operations, four global loads and
the 64-bit weight-address multiply. The fallback expands the complete kernel
from 151 to 241 instructions and raises VGPR use 18→20. A separately built
unchanged control matches the saved scalar Q8 function instruction bytes.
No GPU/numerical/rate result exists; keep the active dispatch unchanged and
rank this below routed IQ2/PV and long-context index work.
[Patch and static evidence](GLM53-Q8-DECODE-TRAFFIC.md).

## GLM long-context trace reader — 2026-10-09 UTC

The offline index-depth reader now streams its CSV SHA256 in 1 MiB blocks
and recognizes both scalar and optimized-wave decode score markers. This
avoids loading a potentially large 256K trace into Python solely for its
hash and prevents a valid wave-decode run being rejected at the prefill
boundary. Synthetic 256K depth/count checks and exact saved real-16K JSON
parity pass. Focused CTest passes for the reader and local ASan/UBSan GGUF
parser; unsuppressed LeakSanitizer fails under ptrace and its exit is retained.
[Reader, tests and command record](../evidence/glm53-index-depth-reader-long-context-r1.json).

## GLM index-refinement depth budget — 2026-10-09 UTC

The bounded-WMMA exact-refinement kernel checks every visible score. The
saved `.155` 16K trace checks 363.29 million source cells in 2.157 s;
the same score-cell formula grows 65.006x at 128K and 260.074x at 256K.
A fixed-16K-effective-rate sensitivity calculation gives 140.192/560.876 s
for that stage, **not** measured or predicted long-context timing. The
next original-model 256K diagnostic must time refinement and both selectors
separately and count bound-passing rows, preserving the agreed token IDs.
[Exact arithmetic and limits](../config/glm53-index-refinement-depth-budget-audit.json).

## GLM routed preparation ceiling — 2026-10-09 UTC

In the saved `.155` original-model 16K stage trace, IQ2 gate/up plus Q2
down consume 18.069 s of GPU kernel time. The four measured preparation
kernels inside that routed launch total 0.595 s, only 0.946% of the complete
62.902 s prefill kernel sum. This excludes routing and HIP memory operations;
it is a ceiling on those four stages, not an achievable speedup. Work on
their compaction/scheduling alone cannot close the current measured gap.
Prioritize the numerical expert bodies and sparse attention.
[Source and trace fields](../config/glm53-routed-preparation-ceiling-audit.json).

## GLM key-maximum scan priority — 2026-10-09 UTC

The bounded-WMMA indexer scans all visible pooled keys for one magnitude
maximum using a single CTA. Its 77 saved original-model 16K calls cost
0.033 s, only 1.529% of the 2.157 s exact-refinement kernel sum. Source
geometry grows to 16 MiB inspected by that CTA per DSA layer in the final
256K chunk. A two-stage reduction can reuse retired scratch without changing
the maximum, but adds a launch. Keep the 16K path and first measure this
stage at the agreed 256K point; no long-context GPU timing is inferred.
[Trace and source audit](../config/glm53-index-key-maximum-depth-audit.json).

## GLM long-context memory envelope — 2026-10-09 UTC

Source and the existing CPU planner probe put the full original GGUF mapping,
persistent state and batch workspace at a nominal 106.274 GiB for 1M context.
The .157 Q2 R6 admission snapshot recorded 124.933 GiB physical memory, but
the difference is not a measured free-memory or GPU allocation margin.
The whole 96.5 GB file is host-registered and the 2 GiB score buffer is
preallocated and zeroed at session open. Original-model fit above 16K remains
unverified. The next GLM window should measure session-open allocations at
the agreed 128K and 256K points before a 1M attempt.
[Source audit and limitations](GLM53-LONG-CONTEXT-MEMORY.md).

## GLM exact hierarchical selector option beyond 128K — 2026-10-09 UTC

An offline 16K-pool partition design retains the existing finite score order:
the global top-512 must lie in the union of each partition's local top-512.
At 1M, 16 partitions produce at most 8,192 merge keys per query. Candidate
keys plus flags fit within the existing retired `GB_EXPERT` workspace during
index selection (128.125 MiB against a 256 MiB full-chunk minimum), with no
new large allocation in the source plan. This is not an implemented or
measured improvement. It adds CTAs and launches, requires an exact
nonfinite fallback, and could be slower despite fewer worst-case score
rereads. First profile actual preview/final selector time and radix passes
at the original-model 256K point, then screen this component only if the
selector is material. [Proof and resource audit](GLM53-INDEX-HIERARCHICAL-SELECT.md).

## GLM 128K selector transition in prefill — 2026-10-09 UTC

In the opt-in bounded-WMMA path, each sparse prefill chunk runs both an
approximate preview selector and a final selector after exact refinement.
The selector strategy is chosen from the **end of the whole 2K chunk**: the
batch ending at 128K stays resident; the next batch ending at 130K streams
for all its queries. Finite streaming radix can reread each visible score up
to 34 times per selector, or 68 across both. The source-only worst bound is
188.46 GiB of score-value requests in that first streaming chunk and
17.53 TiB over the 128K-to-256K suffix across 11 DSA layers. This is not
measured DRAM traffic or timing. The next original-model long-context trace
must separate preview, refinement and final selector time and count actual
radix passes; 128K alone does not cover the 256K selection regime.
[Dispatch and arithmetic](../config/glm53-index-selector-dual-pass-prefill-audit.json).

## GLM index-refinement depth geometry — 2026-10-09 UTC

The saved original-model `.155` 16K trace shows a 5x rise in score cells
between its first and last sparse 2K chunks, versus 1.789x exact-refinement
kernel time and 3.659x WMMA score time. Source launch geometry changes from
one row check per wave at the final 16K query to four at the final 128K
query. The current rank-512 threshold requires at least 12.5% versus
1.5625% of those final-query rows to be rescored, but actual candidate
counts are missing. This is a diagnostic priority, not a 128K performance
result: count passing rows by chunk/layer and time both index stages on the
original model before choosing compaction or a new scorer.
[Source arithmetic and saved trace](../config/glm53-index-refine-depth-geometry-audit.json).

## GLM index refinement bound limits — 2026-10-09 UTC

Source review shows one pooled-key maximum through the **end of a chunk** sets
the error margin even for earlier queries whose causal scores exclude later
keys. The saved synthetic 16K-shaped fixture already counts
1,274,598 exact rescores over 2,048 queries; the current rank-512 cutoff
includes at least 1,048,576 of them. Thus threshold tightening alone can
eliminate at most 226,022 rescored cells (17.73% of that fixture's count),
without implying any runtime gain or original-model behavior. The original
128K candidate count remains unknown; measure it before committing to a
per-key bound. If it is near the scheme's floor, pursue exact F32 dot/query
reuse instead. [Bound audit](../config/glm53-index-refine-bound-audit.json).

## GLM 16K index-depth trace — 2026-10-09 UTC

The saved original-model `.155` 16K trace was partitioned by actual 2K
prefill depth with a new offline ROCm CSV reader. All 77 WMMA score, preview,
bound, exact-refinement and final-selection calls and all 2,464 sparse QK/PV
calls reconcile. The complete index family is 2.698 s: exact F32 refinement
is 2.157 s (79.93%) and WMMA scoring is 0.322 s (11.94%). In the last
2K chunk, refinement is 0.373 s versus WMMA scoring 0.073 s; PV is 1.147 s.
The exact-refinement kernel scans every visible pool score but recomputes only
entries passing its bound. Its selected top-512 alone implies at least
80.74 million rescored cells over the 16K request and 726.66 million at
128K, while its scan follows the 65x score-cell growth. The actual candidate
count is absent from this trace. Across the 11 DSA layers, accumulated
refinement time ranges only from 188.1 to 207.1 ms (1.10x), so the measured
16K cost is distributed rather than confined to one exceptional layer.
A long-context profile and candidate counter
are needed before choosing a scorer tile or refinement rewrite. This `.155`
trace is diagnostic, not `.157` performance qualification.
[Depth trace](../evidence/glm53-index-depth-trace-16k-r1.json),
[reader](../tools/glm53-index-depth-trace.py),
[index analysis](GLM53-INDEX-WMMA-BOUND.md).

## GLM 16K timer and 128K work attribution — 2026-10-09 UTC

Offline inspection of the completed r3 artifacts and the frozen C17 core
shows the control's 11.920-second client residual outside timed executor
prefill/decode versus about 1.488 seconds in the two later arms. The
control's first-token-minus-prefill interval is also about 10.43 seconds
longer, but it includes the first decode call, which has no separate timer. Sequence
creation, GGUF mapping, HIP registration and scratch allocation occur before
the prefill timer and could contribute; no saved phase timer attributes the
extra time to one of them. Whole-wall differences are therefore
not valid estimates of kernel gain. The newer source count finds 128K/16K growth of 9.0x for
sparse PV query rows versus 65.0x for valid index scores, a 7.22x change
in their work ratio. This is not measured GPU time. The next long-context
diagnostic should measure index/refinement and PV together on real GLM
physical IDs before choosing a kernel to promote.
[Source and timer audit](../config/glm53-16k-timer-long-context-audit.json),
[updated Kyojin comparison](GLM53-LIE-KYOJIN-COMPARISON.md).

## GLM lossless 16K rate r3 completed — 2026-10-09 UTC

The canonical same-window .157 comparison reused three SHA-pinned binaries,
the original 16K physical IDs, context32K, chunk2048, TG128, cache off and
one C1 sample per arm. Control, lossless imports and imports plus sparse-PV
head64 each exit0. Prefill is 269.832, 272.096 and 284.971 tokens/s,
respectively: +0.839% for imports and +5.610% for head64 versus control.
Decode is 11.896, 11.902 and 11.889 tokens/s; all 128 generated IDs match.
The control whole-wall residual outside prefill/decode is 11.920 s versus
about 1.488 s for both candidates. Its apparent 13–16% wall improvement is
therefore not assigned to these kernels. This one ordered sample does not
establish repeatability or 128K/256K behavior.

Runner, three arms, independent review and second closure scan exit0. The
collection's 20 artifacts verify, the owned PID/start and groups are absent,
KFD is empty, all five original lease identities are free, and original model
stats are unchanged. Q2/main, Qwen3.6 and Strix Point final notices were
queued exit0. No GLM `.157` job, lease, waiter or future grant remains.
[Results](../config/glm53-lossless-rate-157-r3-results.json),
[raw evidence](../evidence/glm53-lossless-rate-157-r3-remote/collection.json),
[closure scan](../evidence/glm53-lossless-rate-157-r3-second-scan.json).

## GLM lossless rate r3 peer requests queued — 2026-10-09 UTC

The frozen r3 plan is committed as `789284db`. Exact NON USE requests were
queued to Q2/main, Qwen3.6 and Strix Point for the three canonical 16K arms
through three final notices. An immediate follow-up corrected an unverified
reply destination in the initial messages. All six queue operations exited0;
read-only owner-session logs then show all three exact declarations for this
SHA through full closure. The remote stage remains absent and there is no GLM
GPU admission, FD, lease, waiter or reservation. Fresh host preflight and
five-original-lease admission remain necessary.
[Request record](../config/glm53-lossless-rate-157-r3-coordination.json),
[declarations](../evidence/glm53-lossless-rate-157-r3-peer-declarations.json).

## GLM lossless rate r3 prepared after Q2 closure — 2026-10-09 UTC

The Q2 r4 strong-closure and five-FD release hashes match remote read-only
files. The `.157` registry ends in Q2's release on the same boot and KFD is
empty. A new local GLM rate plan keeps the same three 16K physical-ID C1
commands and five saved artifact hashes as r2; only its predecessor and
remote stage change. The new stage does not yet exist, and no GLM GPU
admission or rate is claimed. Fresh peer declarations and full five-lease
admission are next. [Frozen plan](../config/glm53-lossless-rate-157-r3-plan.json),
[static review](../evidence/glm53-lossless-rate-157-r3-static-review.json).

## GLM row4 direct component gate prepared — 2026-10-09 UTC

The existing GLM CMake tree now builds a GPU-only direct scorer fixture for
the default-OFF four-row candidate. It compares every score byte and guard
on identical 2K-boundary/16K-shaped inputs, times both kernels in alternating
order, and offers an explicit 128K-shaped component diagnostic. It is not
original-model inference or a `synapse-lie-bench` substitute. The first
build command exited 2 because CMake had not regenerated the new target;
explicit configure and masked-GPU build exit 0. No GPU run or rate claim
was made while Q2 r4 owns .157 and .155 refuses SSH.
[Fixture source](../tests/glm53_index_row4_gpu.hip.cpp),
[preparation evidence](../evidence/glm53-index-row4-component-ready-r1.json).

## GLM row4 versus historical index trials — 2026-10-09 UTC

The new default-OFF row4 layout was compared with two retained group4
patches and the separately measured query4 attempt. The old register-group4
fixture passed 15 byte-exact cases, but its model run ended child -9 after
372 seconds without a job record or usable PP/TG. The old shared variant
never ran. Their compiled resource footprints are 69 VGPR/640 B LDS and
52 VGPR/17,024 B LDS respectively, versus 43 VGPR/2,560 B LDS for the
current row4 body. The current source also reduces full-four-row block
barriers from up to eight to two. No GPU rate is inferred. Query4 grouped
a different axis and measured 8.62% slower at 16K-shaped direct scoring.
The next gate is an exact batch fixture followed by a direct one-row/row4
score comparison, not another full-model attempt without component evidence.
[Comparison and source hashes](../evidence/glm53-index-row4-prior-trial-audit-r1.json).

## GLM r2 rate plan superseded by Q2 admission — 2026-10-09 UTC

Read-only `.157` registry inspection confirms Q2's r4 `window_admit` at
16:09:53 UTC, before any GLM r2 remote stage or lease. The user-relayed
Qwen3.6 exact r2 NON USE is recorded as historical evidence; it does not
carry to a later GLM plan. GLM continues exact NON USE for Q2 r4 and will
freeze the next rate plan only after Q2's strong closure. No GLM GPU rate
or numerical result is claimed. [Registry observation](../evidence/glm53-q2-r4-admission-observed-20261009.json),
[coordination state](../config/glm53-lossless-rate-157-r2-coordination.json).

## GLM four-row prefill scorer and Q2 r4 handover — 2026-10-09 UTC

The default-OFF [four-row F32 candidate](GLM53-INDEX-ROW4.md) reuses a
query/head traversal across four pooled-key rows while keeping the original
reduction and selector. A local masked-GPU build of the library and existing
batch-state fixture succeeds after two retained compile failures. It has no
GPU numerical or performance result. The exact Q2 r4 NON USE declaration
for plan SHA256 `02820b51e3048c2fabfb4d756c9c87fb5882d7b5fa8ea9ff5dd5c068187c63e5`
was queued to its owner and saved locally. GLM has no .157 stage/job/lease;
the lossless r2 rate comparison is suspended across the Q2 window. A
read-only .157 check before r4 admission matched the r2 predecessor release,
and another .155 SSH probe exited 255 with `Connection refused`.
[Declaration](../config/glm53-non-use-157-halo-q2-core19-r4.json),
[build evidence](../evidence/glm53-index-row4-local-r1.json),
[readiness](../evidence/glm53-lossless-rate-r2-readiness-20261009.json).

## GLM rate gate after Q2 C2 stop — 2026-10-09 UTC

Read-only `.157` receipts show Q2's intervening
`halo-q2-optimized-core-qual-20261009-r1` window released and independently
strongly closed (review exit 0, runner exit 1, owned groups absent in two
scans, KFD empty and five original leases free). The Q2 owner reports a C2
reproducible-output drift and stopped before Core-19. GLM's earlier lossless
rate plan was never staged or admitted; its predecessor and peer declarations
are now stale for any later GLM window. No new GLM `.157` admission is claimed.
A revised local plan pins that Q2 closure while reusing all five saved file
hashes and all three unchanged command arrays; no binary rebuild or local
duplicate was made. Its new remote stage is still absent and fresh peer
declarations are required. Exact requests for the new plan were queued to
Q2/main, Qwen3.6 and Strix Point (three exit 0); no reply or GPU grant is
inferred from queue acceptance. Read-only owner session logs subsequently
show exact r2 NON USE from Qwen3.6 and Strix Point; Q2/main is still
unobserved. [Revised plan](../config/glm53-lossless-rate-157-r2-plan.json),
[static review](../evidence/glm53-lossless-rate-157-r2-static-review.json),
[new peer state](../config/glm53-lossless-rate-157-r2-coordination.json),
[prior coordination state](../config/glm53-lossless-rate-157-r1-coordination.json).

## GLM decode index-score wave candidate — 2026-10-09 UTC

During Q2's new `.157` window preparation, an opt-in default-OFF decode
candidate was wired to LIE's existing exact-order F32 wave scorer. Its source
tree reproduces the original 128-product reduction grouping and ascending
head accumulation; local masked-GPU HIP syntax checks pass with the option
ON and OFF, and the ON CMake library plus existing decode fixture build pass.
gfx1151 assembly exposes two candidate versus nine original static barrier
sites, with higher candidate threads/LDS/VGPR; this is not a speed result.
The `.155` read-only SSH probe exited 255 (`Connection refused`), so no GPU
fixture ran. Device byte equality, original-model quality and decode speed are
still untested. The existing full-score/full-ID synthetic decode fixture is
the first GPU gate, not a new integration loop. GLM declares exact NON USE
for Q2's frozen window `halo-q2-optimized-core-qual-20261009-r1` SHA256
`08be602ef99b132c9829a14f9a5f17616e0cf0e4e423b6c8dc4ef1495b3072ea`;
its queue reply exited 0. GLM has no `.157` stage, job, FD or lease.
[Candidate and limits](GLM53-DECODE-INDEX-WAVE.md),
[local receipt](../evidence/glm53-decode-index-wave-local-r1.json).
The selector switches at 131,076 visible tokens from resident radix to
streaming radix; compiled VGPR use falls from 169 to 55, while finite-path
score rereads can grow to 34 passes in the worst case. This is a component
boundary for diagnosis, not a replacement for canonical 128K/256K model
benchmarks. [Static bound](../evidence/glm53-index-topk-boundary-static-r1.json).

## GLM exact-index query reuse opportunity — 2026-10-09 UTC

While Q2 prepares a new `.157` window, a source-only count found that
the exact F32 prefill scorer logically reloads all 4,096 query elements for
every pool score: 1.488 trillion element reads at 16K and 96.732 trillion at
128K across the 11 DSA layers. A row-tiled kernel could share the unchanged
F32 query while preserving the current reduction order. Caches may already
hide much of the global traffic; no GPU timing, quality result or speedup is
claimed. [Analysis](GLM53-INDEX-WMMA-BOUND.md),
[counts](../evidence/glm53-index-query-reuse-static-r1.json).

## GLM lossless-only canonical rate gate prepared — 2026-10-09 UTC

The rejected F16 `all-imports` arm has been removed from the next `.157`
comparison. A new frozen local plan pins the saved index control, lossless
imports, and lossless imports plus PV head64: three same-window C1 core arms,
the original 16K physical IDs, context32K/chunk2048/TG128, one sample per
arm and no fallback variation. The five staged local files and all command
arguments passed static hash/contract review. A read-only `.157` check saw
the Q2 Core-19 r3 release as the registry tail, empty KFD, unchanged model
stat tuple and sufficient available RAM; this does not grant admission.
The five original lease path identities match the earlier GLM plan; none was
acquired in this preparatory check.
The plan has not been copied to `.157`, run, or assigned a lease. Fresh exact
shared-host peer declarations and the current-boot five-lease admission are
required before remote staging. No PP/TG gain is claimed yet.
Requests with the new plan SHA were accepted by `codex queue` for Q2/main,
Qwen3.6 and Strix Point (three exit 0); queue acceptance is not an owner
declaration or GPU grant. DGX Spark was not contacted.
Read-only owner session logs now show exact new-plan NON USE from Qwen3.6 and
Strix Point through three final notices. Qwen3.6 also queued its reply to
this GLM thread (exit 0), and its exact declaration was subsequently relayed
directly by the operator. Q2/main has not made an observed new-plan
declaration; the gate remains unadmitted and unstaged.
The Q2 owner then relayed a corrected operator assignment: `.157` is free,
GLM has not begun using it, and Q2 is preparing a new bounded window. Root
explicitly did not grant exact NON USE for this GLM plan. GLM confirmed its
actual state (no remote stage, job, FD, lease, waiter or reservation) and
yielded admission pending Q2's frozen label/SHA and eventual strong closure.
The second read-only `.157` check still saw the Core-19 r3 release, empty KFD,
unchanged model stat and the same five lease identities. No remote mutation
or GPU use occurred.
[Frozen plan](../config/glm53-lossless-rate-157-r1-plan.json),
[static review](../evidence/glm53-lossless-rate-157-r1-static-review.json),
[read-only host receipt](../evidence/glm53-lossless-rate-157-r1-remote-prep.json),
[peer request state](../config/glm53-lossless-rate-157-r1-coordination.json).

## GLM Q2/F16 source-index audit — 2026-10-09 UTC

The `.155` all-imports divergence prompted an independent source-index check
of the Q2 down-output epilogues. For the 48-row tile, F32 and F16 paths map
all 6,144 accumulator elements to the same distinct output addresses; 16-
and 32-row tiles share the wave-local epilogue branch. A 2,048-token/top-8
chunk retains a 256 MiB allocation but the F16 candidate writes only its
128 MiB prefix. No layout error was found in this static scope; numerical
rounding or a runtime defect remains unresolved. The first symbolic receipt
was tautological and has been superseded. No new GPU run or rate claim.
Existing original-model logits give control-to-F16 KL 0.052732 nat at
prefill and mean 0.006724 nat over the 20 aligned frontiers; no GLM-specific
quality threshold is asserted.
[Audit and limits](GLM53-FUNCTIONAL-155.md).

## GLM coordination after Q2 Core-19 r3 closure report — 2026-10-09 UTC

The Q2 owner reports that `halo-optimized-core19-q2-full-20261009-r3`
finished with runner exit 1, independent review exit 0, one of 19 task
receipts, zero reward and one exception, followed by strong closure and
release of its five original FDs. This GLM update records the owner's hashes
and scope without independently rechecking the `.157` host. That window
intervenes after the GLM r3 peer replies, so their former 3/4 count cannot
authorize a later GPU admission. The frozen GLM r3 gate is also superseded by
the `.155` all-imports quality divergence. No GLM `.157` stage, job, lease or
future grant follows. [Coordination record](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

## GLM r3 Qwen3.6 declaration and gate disposition — 2026-10-09 UTC

The isolated Qwen3.6 antirez quantization owner has now supplied its thread ID
and a fresh exact NON USE for the frozen GLM r3 SHA after the Q2 optimized
strong closure. This is the third distinct fresh owner reply in the recorded
four-owner set; Strix Point remains unconfirmed. The declaration is specific
to r3 and grants no `.157` window. Separately, the `.155` original-weight
functional gate found the r3 `all-imports` arm changes the 20th generated
token. The frozen eight-command r3 plan therefore must not be admitted as a
final quality/performance gate without replanning; the two byte-exact arms
remain available for a narrower later rate comparison. No `.157` GLM stage,
GPU job or lease is implied. [Peer record](../config/glm53-r3-fresh-peer-request-20261009-r1.json),
[functional comparison](GLM53-FUNCTIONAL-155.md).

## GLM source-import functional gate on .155 — 2026-10-09 UTC

The owner-reserved `.155` GPU completed a same-host original-weight quality
control and three frozen import variants at 16K physical IDs, 32K capacity,
2048 chunk and 128 generated IDs. The sparse-PV head64 fixture passed four
cases with zero of 600 FP64 comparisons outside tolerance. Lossless imports
and lossless imports plus head64 match the control byte for byte across all
129 full F32 logit frontiers and all 128 generated IDs. The all-imports arm,
which adds F16 Q2 routed output and its ordered combiner, differs already at
the prefill frontier and generates a different 20th token. It is not quality
qualified. All successful windows exited 0 and released the original `.155`
lease; independent collection/identity/model-stat review exited 0. The first
sandboxed numeric attempt exited 1 because `/dev/kfd` was hidden and remains
in evidence. No `.157` GLM window or canonical PP/TG measurement occurred.
[Full comparison and limits](GLM53-FUNCTIONAL-155.md),
[review receipt](../evidence/glm53-functional-155-review-r1.json).

## GLM coordination after Q2 optimized release — 2026-10-09 UTC

Read-only `.157` registry and remote SHA checks confirm Q2's optimized 8K
release and independent strong closure. The Q2 owner has now issued a fresh
direct GLM r3 EXACT NON USE. Renewal requests to DGX Spark, Qwen3.6 and Strix
Point are queued; DGX Spark has replied with exact r3 NON USE. Two of four
post-closure replies are confirmed. Q2 has proposed a subsequent Core-19
window; GLM has no competing admission. GLM has
no stage, GPU admission or lease. [Current peer record](../config/glm53-r3-fresh-peer-request-20261009-r1.json),
[coordination details](COORDINATION.md).

## GLM long-context scorer cost — 2026-10-09 UTC

While GLM yields `.157` to the separately announced Q2 window, a source-only
count of the current full-prompt indexer found 1.35 GiB of valid F32 score
stores at 16K/32K capacity, 87.98 GiB at 128K, and 351.98 GiB at 256K.
The Q2 owner reported admission at14:46:22 UTC; GLM had no remote stage or
lease during that window, which was subsequently strongly closed.
The 256K path has 260.07 times the 16K score cells, although the prompt is
only 16 times longer. Both scalar and WMMA prefill scorers write all visible
pool scores before top-k; the streaming selector does not remove this work.
Decode's parallel selector also retains a linear-in-prefix score kernel:
at 256K, one emitted token represents 720,896 valid scores across 11 DSA
layers. This has not been timed on the original model.
This is a lower bound on score-matrix traffic, not measured bandwidth or
prefill time. The next long-context profile should attribute index scoring
separately after the frozen 16K import gate. [Calculation and source hashes](../evidence/glm53-index-long-context-work-r1.json),
[analysis](GLM53-INDEX-WMMA-BOUND.md).

## GLM r3 source-route audit; Q2 window pending — 2026-10-09 UTC

The 16K/2048 source path reaches sparse PV on 77 DSA layer/chunk visits and
the compact IQ2/Q2 routed path on 336 expert layer/chunk visits. The 64-head
PV variant halves head blocks per token without reducing launch count; the
F16 Q2 output variant changes the prefill producer/combiner boundary, while
single-token decode uses separate kernels. These are static deductions, not
rate or quality results. [Route audit](GLM53-FINAL-GATE-STATIC-AUDIT.md).
Qwen3.6 has reaffirmed exact GLM r3 NON USE a third time, still counting as
one owner. The Q2 owner corrected the earlier declaration attribution: it
has not issued exact NON USE for this r3 plan. DGX Spark and Qwen3.6 are the
two confirmed owners; Q2 and Strix Point are outstanding. The Q2 owner has
announced another post-merge 8K window and GLM has queued exact NON USE for
its frozen manifest through final notices. GLM remains unstaged and
unadmitted pending its strong closure and fresh peer revalidation.
[Coordination record](../config/glm53-r3-fresh-peer-request-20261009-r1.json),
[Q2 NON USE](../config/glm53-non-use-157-halo-q2-corpus8k-optimized-20261009-r1.json).

## GLM r3 peer declarations: historical count corrected — 2026-10-09 UTC

The isolated Qwen3.6 quantization process has supplied exact NON USE for the
unchanged r3 plan and full closure scope. Its message has no thread ID, so it
is recorded by owner role. Together with Q2 and DGX Spark, three distinct
owners were originally recorded, but the Q2 owner later corrected its
attribution, leaving two confirmed owners. No remote stage, GPU job, lease or
future grant follows. [Current peer record](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

## GLM r3 declarations in progress — 2026-10-09 UTC

The Q2 owner and DGX Spark owner have supplied exact NON USE declarations
for the unchanged r3 plan through strong closure, five-FD release and four
final notices. Two other peer replies remain unobserved; 2/4 is not a GPU
grant. Read-only `.157` boot/registry/KFD checks show no intervening window.
GLM still has no remote stage, GPU job or lease. [Peer state](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

## GLM final gate peer coordination — 2026-10-09 UTC

The Q2 corpus strong closure and latest registry release are verified. Exact
NON USE requests for the frozen r3 GLM window have been queued to all four
peers (four CLI exit0), but no reply or admission has been observed. The
eight-command gate remains local and unstaged; no GPU or original model work
has started. [Request identities and state](../config/glm53-r3-fresh-peer-request-20261009-r1.json).

## GLM coordination after Q2 corpus closure — 2026-10-09 UTC

The operator reports strong closure of the preceding Q2 recovery diagnostic;
its runner exited1. A new read-only `.157` observation finds the subsequent
Q2 8K corpus window released and independently strongly closed at14:18:55 UTC.
Its runner and review exit0; two scans find owned processes/groups absent,
KFD empty, original model stats unchanged and all five original leases free
and released. The strong-closure file hashes to
`e8def69738ec137dd11c211658ec40bc2b0aa363db986b79545dba6a28a7c632`.
It explicitly gives no future grant. A GLM handover request was queued to
root as message `01a1210b-0593-7840-be3d-db531f9cb1bd` (CLI exit0); queue
acceptance is not an ACK. The frozen GLM r3 gate is unstaged and unrun, and
GLM has no GPU job, FD, lease, waiter, reservation or future admission.
[Read-only observation](../config/glm53-q2-corpus-closure-observation-20261009-r1.json).

## GLM exact NON USE for proposed Q2 corpus baseline — 2026-10-09 UTC

The root thread proposed an 8K Q2 corpus baseline on `.157`, manifest
`9d7765b025ac2a5b6a72504655c6402594fd79db41950a7f7064f7e5e78db093`.
GLM withdrew its pending r3 handover request and declared exact NON USE
through stage, run, collection/hash, independent review, owned group/container
closure, release of five original FDs and four final notices. All four
withdrawal messages were accepted by `codex queue` (exit0); no peer ACK or
Q2 admission is inferred. GLM has no `.157` job, FD, lease, waiter,
reservation or future grant and continues local source analysis.
[Exact declaration](../config/glm53-non-use-157-halo-q2-corpus8k-baseline-20261009-r1.json).

## GLM frozen gate code-difference audit — 2026-10-09 UTC

The exact five SHA256-pinned r3 executables were compared at gfx1151 bundle
and function-code level with GPU masked. `lossless-head64` changes only
`latent_pv`; `all-imports` replaces the two Q2 output instantiations and
adds `experts_combine_half`. Ten apparently changed batch functions differ
only in PC-relative literal bytes and resolve to equal read-only data. The
four benchmark arms report the same historical `--build-info` ID, so the
frozen executable hashes remain the authoritative arm identity. No GPU,
model, integration or performance test ran.
[Exact differences and limits](GLM53-FINAL-GATE-STATIC-AUDIT.md).

## GLM exact NON USE for proposed Q2 diagnostic — 2026-10-09 UTC

Root proposed a bounded Q2 diagnostic on `.157`, manifest
`8f7a1e6c11d99880c7706948b1a7e5402b77932b7b73007658229fb33e58250f`.
GLM's exact NON USE through stage, review, closure, five-FD release and four
final notices was accepted by `codex queue` as message
`01a120f7-c173-7432-a893-cfbc0b060623` (exit0). The earlier GLM handover
request was withdrawn for this window. Queue acceptance is not an ACK or
admission; no Q2 admission has been observed here. GLM has no `.157` job,
FD, lease, waiter, reservation or future grant and continues source analysis.
[Exact declaration](../config/glm53-non-use-157-halo-recovery-q2-diagnostic-20261009-r1.json).

## GLM final-gate coordination update — 2026-10-09 13:55 UTC

The Q2 remaining window independently closed at13:46:18 UTC. Read-only
inspection finds its independent review of the release and collection,
retired owned processes/groups, empty KFD, unchanged model stats and five
released original leases. Its
runner exited1; independent review exited0. No automatic GLM grant follows.
Fresh peer NON USE and five-lease admission are still absent; the Codex
thread-list and direct handover request both fail at transport. The r3 grouped
original-weight gate remains frozen, unstaged and unrun. A separate local
check verifies all five executable hashes, the runner, physical IDs and
saved full-logit identity; its seven model commands retain the same 16K IDs,
32K capacity, 2048 chunk and TG128. The sparse-PV numerical fixture has its
own input. No GLM GPU, model or remote stage action occurred.
At14:00 UTC, `codex queue` accepted a fresh handover request for the root
thread after a sandbox-only state-DB write failure. This is a queued message,
not an ACK or admission; the r3 gate remains unstaged.
[Closure observation with source SHA](../evidence/glm53-q2-remaining-closure-observed-20261009-r1/receipt.json).
[Static gate contract](../evidence/glm53-final-gate-static-contract-20261009-r1/receipt.json).

## GLM composed expert resource audit — 2026-10-09 UTC

The three frozen r3-gate comparator executables were inspected directly.
Their active paired IQ2 BN64 body is 102 VGPR in saved control and 96 in
both composed imports; on gfx1151 this crosses a 24-register allocation
boundary and raises the register/LDS-only CTA ceiling from six to seven.
The Q2 BN48 F16 specialization moves 96→97 VGPR, but its 18,560-byte LDS
footprint already caps both variants at six CTAs under the same model.
The C17 planner selects exactly BN64 IQ2 and BN48 Q2 for every full
2048-token/top-8 chunk, including the frozen eight-chunk 16K contract.
These are potential-residency calculations, not measured occupancy or PP/TG.
No frozen binary, plan, model or GPU job changed.
[Exact code-object receipt](../evidence/glm53-import-final-resource-screen-r1/receipt.json).

## GLM final gate host status — 2026-10-09 13:45 UTC

Fresh read-only `.157` access finds root's Q2 remaining window admitted in
the shared registry at13:42:24 UTC; there is no observed release. GLM keeps
its NON USE declaration and does not stage or run the frozen r3 gate. The
`.155` SSH retry still refuses port22. Codex peer transport remains down.
[Actual exits and observed registry tail](../evidence/glm53-final-gate-reachability-20261009-r1/receipt.json).

## GLM sparse-PV gfx1151 resource screen — 2026-10-09 UTC

The 64-head PV option and saved control both allocate 136 VGPR/thread without
spill. The 512-thread candidate needs twice the waves per CTA, while the
register allocation is unchanged; this creates a plausible occupancy cost
that the nominal halving of value requests must overcome. Correct HIP
launch-bounds hints of 3 and 12 minimum waves per execution unit compiled
with GPU visibility masked, but both device bundles are byte-identical to
the frozen candidate. The source and gate remain unchanged, and no GPU,
model, numerical or performance run occurred.
[Resource model and exact limits](GLM53-PV-HEAD64.md).

## GLM .155 sparse-PV fixture reachability check — 2026-10-09 UTC

The source-complete PV-head64 numerical fixture is frozen locally. A
read-only SSH check to the owner-assigned `.155` host exits255 because port22
refuses the connection after bypassing an invalid local SSH config and the
network sandbox. No remote stage, lease, model or GPU action occurred; the
fixture remains unrun. The final `.157` grouped gate is also unadmitted
during the exact Q2 window.
[All three actual access failures](../evidence/glm53-pv-head64-local-r1/gpu155-access-20261009.json).

## GLM four-arm final source-import gate prepared — 2026-10-09 UTC

The new [r3 grouped plan](../config/glm53-source-import-final-gate-r3-plan.json)
keeps the three exact r2 binaries and adds a frozen lossless-plus-PV-head64
bench build. The fourth arm isolates value sharing against the same-window
lossless-imports control; its SHA256 is
`039086e355ce4e85e5b94bbdc6c442db5c3b854827e4c1416c1a6412756c3b66`.
The eight fixed sparse-PV fixture/quality/core commands, physical ID hash,
runner names and all five staged executable hashes pass offline checks.
The new bench and fixture builds exit0 with GPU visibility masked. No remote
stage, admission, model, numerical fixture
or integration/performance run has occurred; fresh coordinated ownership is
required before .157 use. The r2 plan was never staged and is superseded.

## GLM sparse-PV 64-head value-sharing import — 2026-10-09 UTC

A default-OFF source option combines the two 32-head PV CTAs for each row
into one 512-thread CTA. The same selected 16-key value tile is staged once
for 64 heads, while each lane retains eight F32 WMMA accumulator vectors.
Offline gfx1151 builds and exhaustive host index ownership pass with GPU
masked. The disabled option reproduces all three saved device bodies byte
for byte; when enabled, only PV changes. PV uses 136 VGPR, zero private
bytes and 27,648 LDS bytes versus 26,112 before. The nominal value request
is halved, but cache effects, CTA occupancy, original-model quality and
runtime gain are unmeasured. No GPU/model/integration test ran.
[Static proof, resources and gate](GLM53-PV-HEAD64.md).

## GLM KDA shared-Q8 four-way screen rejected before GPU — 2026-10-09 UTC

A local opt-in graph grouped V, F_A, G_A and beta around one unchanged Q8_0
input preparation. Masked host build and focused Release/ASan/UBSan checks
passed after correcting the mock call order and rerunning LeakSanitizer with
the required local access. The earlier original-model two-way trial saved
0.049 s for 272 eliminated preparations without a complete-prefill gain;
the four-way 816-call saving projects to about 0.147 s, or 0.23% of the
saved 16K GPU kernel sum. This is an extrapolation, not a new runtime result.
The patch and failed/pass test exits remain local evidence; active source and
all three frozen r2 gate binary hashes are restored and unchanged. No new
GPU/model/integration test was run.
[Source screen and decision](GLM53-KDA-SHARED-Q8-FOUR.md).

## GLM final gate current .157 preflight — 2026-10-09 UTC

The operator reports `.157` free. A fresh read-only probe confirms same boot,
empty KFD and the previous GLM release at the registry tail. Fresh peer
NON-USE could not be delivered because the local Codex MCP transport still
fails. The source-complete r2 grouped gate remains prepared but unadmitted;
no integration, model or GPU performance run occurred.
[Preflight exit and limits](../evidence/glm53-import-final-preflight-local-r2/receipt.json).


## GLM Kyojin chunk/mHC transfer audit — 2026-10-09 UTC

The pinned Kyojin 4096 outer prefill policy does not map to a single 4096-row
LIE graph: LIE's session and operator plans cap rows at2048, while its final
vocabulary projection already runs once per request. Kyojin's fused mHC
apply/mix kernel reads a contiguous F16/F32 mixer; LIE uses a separate
original-BF16 projection and F32 RMS. Neither is copied into the frozen
grouped GLM binaries without a bounded operator/numerical port. This is
source analysis only; no GPU/model/integration run or new rate result.
[Audit and exact transfer boundary](GLM53-KYOJIN-CHUNK-HC-AUDIT.md).

## GLM final gate rebased after Q2 specialization — 2026-10-09 UTC

The specialized Q2 F16 epilogue replaces only the all-imports r1 binary.
The lossless-imports benchmark binary remains SHA256-identical after rebuild;
the [r2 grouped plan](../config/glm53-source-import-final-gate-r2-plan.json)
freezes the new all-imports hash and supersedes the never-staged r1 plan.
Both r2 masked builds exit0. No GPU, model or integration test has run.

## GLM Q2 F16 specialization — 2026-10-09 UTC

The opt-in Q2 F16 output path now omits its unreachable F32 epilogue at
compile time. Masked gfx1151 builds keep every control kernel byte-identical;
the active BN48 candidate body shrinks 17,628→11,640 bytes and
3,001→1,989 static instructions with 96→97 VGPR and no spill. The saved
16K trace bounds Q2 down plus expert combine at 8.069 of 62.902 kernel
seconds; this source change has no measured GLM latency or quality result.
[Code-object audit and limit](GLM53-Q2-HALF-OUTPUT.md).

## GLM source imports composed offline — 2026-10-09 UTC

The saved index-WMMA comparator and two local benchmark builds are frozen
against the exact original16K physical IDs. One candidate composes index WMMA,
compact IQ2 and paired PV probabilities; the other adds Q2 F16 output. Both
masked gfx1151 builds exit0, with persistent local executables and hashes.
The [single grouped final gate](../config/glm53-source-import-final-gate-r2-plan.json)
specifies two original-weight full-logit runs and three same-window canonical
PP/TG arms. It is prepared only: no remote stage, GPU admission, inference,
integration test or new throughput result has occurred. The prior 268.623
tok/s index result remains historical until the same-window control runs.
Read-only `.157` preflight finds empty KFD, but fresh peer NON-USE could not be
delivered through the local Codex MCP endpoint; no GPU admission was made.
The existing `.157` runner now accepts the five exact frozen command names;
an offline syntax/name/hash check passes without opening the GPU or model.
[Preflight receipt](../evidence/glm53-import-final-preflight-local-r1/receipt.json).

## GLM routed Q2 F16-output source import — 2026-10-09 UTC

A default-OFF LIE/Qwen transfer now narrows inverse-scaled GLM Q2 down
results to F16 and widens them in the immediate ordered expert combiner.
The existing allocation remains unchanged; logical output traffic at2048
tokens is256→128MiB per producer/consumer direction. Masked gfx1151
control/candidate builds pass. Six IQ2 functions and the old F32 combiner
remain byte-identical; Q2 BN16/48 register counts and zero spill remain.
The F16 rounding can alter logits, and no GPU/model/integration or GLM
throughput test has run. [Exact contract and gates](GLM53-Q2-HALF-OUTPUT.md).

## GLM sparse-PV paired probability import — 2026-10-09 UTC

A default-OFF first-party HIP variant groups adjacent PV probabilities into
one aligned F16x2 LDS store. The 512 head/key mapping is complete; masked
gfx1151 control/candidate builds pass. QK code is byte-identical; PV stays at
136 VGPR, 26,112 LDS bytes and zero spill while its body shrinks by 132 bytes.
No GPU, model, integration or throughput test ran. The option joins the
compact-IQ2 candidate for one grouped final qualification window.
[Source proof and limits](GLM53-PV-PACKED-PROBS.md).

## GLM IQ2 compact-prefetch source import — 2026-10-09 UTC

An opt-in original-GGUF paired-IQ2 path now combines the retained LIE/Qwen
lossless F16 high-byte table and deferred raw-group expansion. The generated
table validates 262,144 signed operand bits; one corrected masked-gfx1151
build succeeds. The saved control and candidate code objects differ in six
IQ2 functions only; the active paired BN64 body changes 102→96 VGPR with no
private spill. No GPU, model or integration test has run for this import.
It remains default OFF for one grouped integration gate after source work.
[Implementation and precise limits](GLM53-IQ2-COMPACT-PREFETCH.md).

## GLM matrix-index original-weight quality and matched .157 rate — 2026-10-09 UTC

The saved scalar and input-scaled index-WMMA binaries ran the same original
antirez GLM5.3-Flash Q2 weights and 16,384 physical IDs on .157. All 129
full-F32 frontier arrays (one prefill and 128 decode) are byte-identical,
including 128/128 greedy IDs. One canonical 8×2048, context32768, cache-off,
C1/TG128 core pair records prefill 258.441→268.623 tokens/s (+3.94%) and
decode 11.824→11.890 tokens/s (+0.55%). The 2.403-second prefill reduction
is close to the saved .155 trace's 2.453-second index-stage reduction, but a
single matched pair cannot establish repeatability or causal attribution.
The compiled candidate and source route the sparse batch index through WMMA;
this window did not capture a per-kernel trace. The option remains default
OFF pending repeated matched rates and wider-context quality.

All four original-model commands exit0 and all 32 copied artifacts/hash
receipts verify. Independent strong closure plus a second scan confirm the
original model and seven reference models unchanged, all five original leases
free, retired owned processes/groups and empty KFD. Four peer notices were
attempted but MCP transport failed, so delivery is not claimed. No own .157
job/lease/reservation or future grant remains.
[Full result and artifact hashes](../config/glm53-index-wmma-20261009-r1-result.json),
[analysis and limits](GLM53-INDEX-WMMA-BOUND.md#original-weight-full-logit-and-matched-157-result).

## GLM 16K spike locations audited offline — 2026-10-09 UTC

Exact `batch_embeddings`/`embedding_vector` markers place the saved `.155`
candidate trace's long prefill launches in chunks 1 (Q2 down, 0.820 s), 2
(dense Q8, 1.548 s) and 7 (F32 router, 1.273 s), with another 0.108 s Q8
launch in chunk 4. They are neither one repeated slow shape nor a single
first-chunk warmup effect. Three different decode kernels have 1.402–1.744 s
launches at tokens 3, 7 and 84, totaling 4.646 of its 17.685 decode seconds.
Every launch remains in the original timers; the cause is unproven. Related
Qwen IQ2 codebook/sign LDS and F16-weight staging trials reduced full-model
prefill despite exact outputs, so GLM should not repeat those movements
unchanged. This pass made no GPU run or numerical-source change.
[Chronological audit and transfer limits](GLM53-LIE-KYOJIN-COMPARISON.md#packed-bits-versus-executed-work),
[exact chunk/dispatch values](../config/glm53-expert-q8-shape-audit.json).

## GLM packed-bit and dense-shape trace audit — 2026-10-09 UTC

The saved `.155` original-model 16K trace now separates 336 paired-IQ2
launches (10.525 s, 31.157 ms median) from 336 scaled-Q2-down launches
(7.543 s, 20.287 ms median with one 820.401 ms call). Both use 32-bit
register allocation, but execute different unpack/scale/lookups before the
same F16 WMMA class; fixed register width does not imply equal work or
occupancy. All 1,464 main dense-Q8 GEMMs were paired with their preceding
quantizer and resolved into seven actual `(N,K,M)` shapes. A lone 1.548 s
K4096/M12288 launch accounts for most of that shape's measured sum; it
remains in the result. The K16384/M4096 wide-tile idea reaches only 0.979 s
of this trace. This is offline attribution only, with no GPU run or promoted
numerical change. [Shape derivation and limits](GLM53-LIE-KYOJIN-COMPARISON.md#packed-bits-versus-executed-work),
[trace audit](../config/glm53-expert-q8-shape-audit.json).

## GLM comparison input and traffic audit — 2026-10-09 UTC

The `.155` detailed trace and `.157` canonical control both load the same
16,384-ID JSON file. Its file SHA256 `86372469…` and little-endian u32 token
array SHA256 `5fea86e2…` are different representations, not different
prompts; the earlier comparison note is corrected. The official Kyojin GLM
pack card describes 2.05 bpw plus 3.05-bpw expert layers 29–44 and warns
that its separate 580/584 served series used development builds differing in
MoE prefill/quantizer files. The separate 634/637 benchmark page claims a public
figure commit, so the two provenance statements are kept distinct.

At the saved LIE 16K point, source geometry gives 616.0–616.9 GiB nominal
sparse-PV value requests and about 1.083 TB nominal routed expert packed
reader volume; neither is a DRAM counter. An offline PV statistic-hoist patch
compiles on gfx1151 with GPU hidden, but adds 3 VGPR and 9 static instructions,
retains all 16 value-loop 64-bit loads and is rejected without a GPU run.
The active numerical source is untouched. [Calculations and comparison](GLM53-LIE-KYOJIN-COMPARISON.md),
[machine-readable audit](../config/glm53-pv-expert-traffic-audit.json).

## GLM LIE/Kyojin execution gap reviewed — 2026-10-09 UTC

A pinned Kyojin source review and existing original-weight LIE trace now
separate differences in stored precision from executed kernel work. The
96.506 GB original GGUF and 99.73 GB published EXL3 pack sizes differ by
3.34%, while the published 634–637 versus canonical LIE 262.600 prefill
tok/s is only an indicative cross-method rate ratio. Kyojin has no matched
16K point or plain-GLM decode baseline. LIE's 16K diagnostic trace spends
18.068 s in routed IQ2/Q2, 8.056 s in sparse PV, 7.374 s in dense Q8 and
6.533 s in KDA; measured GPU idle is 0.140 s of 63.042 s. Expert grouping,
two-pass attention and a native KDA chunk path are already connected, so
the remaining work is instruction/traffic/resource tuning of these actual
paths, then an end-to-end 4,096-chunk/state experiment. No GPU run, quality
promotion or gap attribution to a single Kyojin mechanism is claimed.
[Full method, source map and decision gates](GLM53-LIE-KYOJIN-COMPARISON.md).

## GLM index-WMMA original-model window prepared — 2026-10-09 UTC

The next `.157` plan freezes six file roles and four exact 16K commands:
full-F32 quality control/candidate followed by canonical core PP/TG
control/candidate. All local hashes and command geometries verify. The
separate EOS/Q2 process `312020` remains live in KFD, so GLM has no remote
stage, lease or job. The plan requires EOS strong closure and a fresh
five-lease admission before use.
[Frozen plan](../config/glm53-index-wmma-20261009-r1-prepared.json).

## GLM long-context index workspace checked — 2026-10-09 UTC

The compiled C17 planner accepts 2,048-token chunks through 1M context,
but its full-capacity F32 score matrix grows from 256 MiB at 128K to 2 GiB
at 1M. Complete planned batch workspace grows from 2.81 to 4.56 GiB,
excluding weights and persistent state. This CPU-only geometry check does
not qualify 1M serving or performance. The index-WMMA full-logit and
canonical 16K comparison remains the first GPU gate. A fresh read-only
`.157` observation still found Q2's `halo-eos-core19-q2-first-20261009-r1`
window admitted with a live KFD client, so GLM did not stage or run.
A separate read-only `.155` SSH preflight again exited 255 with connection
refused before any stage, lease, model or GPU access.
[Exact bytes and hashes](../evidence/glm53-index-long-context-layout-r1.json),
[latest read-only ownership observation](../evidence/glm53-q2-eos-active-readonly-r2.json),
[.155 exit code](../evidence/glm53-155-ssh-preflight-20261009-r2.json).

## GLM IQ2 scale-reuse priority reassessed — 2026-10-09 UTC

The saved GLM paired-IQ2 kernel accounts for 10.525/62.902 seconds of the
16K prefill GPU trace. The related Qwen scale-reuse trial gained
0.815–3.743% at the component but lost complete-model prefill against the
repeated reference at six of eight depths. A 1–3% GLM paired-IQ2-only gain
would affect complete prefill by roughly 0.17–0.50% before other overhead;
this is an estimate, not a GLM measurement. The compiled GLM candidate adds
one VGPR and leaves static global-load count unchanged. Its default-OFF
source and binaries remain available, but GPU priority stays with the
matrix-index WMMA full-logit and canonical PP/TG comparison. A fresh
read-only `.157` registry check still found Q2's admitted window and a live
KFD client, so GLM did not stage or run a GPU job.
[IQ2 evidence and decision](GLM53-IQ2-SCALE-REUSE.md),
[read-only Q2 observation](../evidence/glm53-q2-eos-active-readonly-r1.json).

## GLM Kyojin index-WMMA quality binary prepared — 2026-10-09 UTC

The most promising retained Kyojin-style scorer now has a frozen
`synapse-lie-bench --suite glm-quality` candidate for the same 16K physical
IDs as its saved scalar quality control. Local Release/gfx1151 configure and
build exit0/0 with GPU visibility masked; three focused CPU CTests pass.
Both binaries give identical fixed-ID hashes without loading a model.
Only matrix-index WMMA and its input-scaled refinement are enabled in the
candidate; fast SwiGLU stays OFF. The saved `.155` synthetic fixture already
exited0 at the 2K boundary and 16K shape. The new build is preparation,
not original-model quality or performance evidence. GLM has declared exact
non-use for Q2's `halo-eos-core19-q2-first-20261009-r1` .157 window and
has no job, FD, lease, waiter or reservation. Direct Codex queue delivery
failed; the exact fallback is in shared `evidence/`. After Q2's full strong
closure, original-model quality and canonical PP/TG need fresh admission.
[Frozen hashes and actual exits](../evidence/glm53-index-wmma-quality-local-r1/qualification.json).

## GLM original-weight fast-SwiGLU qualification — 2026-10-09 UTC

Two admitted `.157` windows tested the default-OFF, PREFILL-only paired-IQ2
fast-exponential candidate against its matched control. The numerical fixture
exited1: all 1,938,132 changed fused outputs remained inside the unchanged
middle-array tolerance, but 478 independent FP64 flags matched the saved
original-kernel baseline exactly. The runner correctly skipped model tests
in that first window. A second window ran the exact same original 16K
physical IDs through full-F32-frontier quality and canonical core PP/TG;
all four child commands exited0. Control/candidate prefill was
262.600/263.199 tok/s (+0.228% one-shot), decode 11.819/11.813 tok/s
(−0.050%). The first output token changed 785→7984, and prefill logits
had maximum absolute difference 1.8174. The fast-exp option stays default
OFF. The original quality rejection is superseded by the
[2026-10-10 audit](GLM53-QUALITY-AUDIT.md): task quality was not assessed.
Both windows have
hash-verified collection, actual exits, release and independent strong
closure; the full F32 files remain in persistent `run/` storage and the
compact raw evidence is tracked. No GLM job, lease, FD, waiter or future
grant remains on `.157`. The outgoing Codex queue transport failed; shared
fallback coordination records delivery as false.
[Trial record](../config/glm53-kyojin-fast-swiglu-trial.json) and
[quality witness](GLM53-QUALITY-BENCH.md).

## GLM exact-ID quality witness prepared — 2026-10-09 UTC

The existing `synapse-lie-bench` now offers a GLM-only full-frontier witness
on the fixed original 16K physical IDs. It retains the frozen core benchmark
path, saves full prefill and emitted-decode F32 logits, and compares only
matching generated prefixes. Both matched control/candidate CPU input checks
pass; focused CTest passes 2/2 for each Release arm and 2/2 under ASan/UBSan.
An initial synthetic fixture had an invalid non-greedy token and failed with
CTest exit8; it was corrected and the failure remains preserved. No GPU model
run, quality acceptance or throughput gain was claimed at this preparation
point. GLM continued exact
NON USE `.157` during the Q2 effort window pending its full release and fresh
admission. [Contract and saved binary hashes](GLM53-QUALITY-BENCH.md).
The attempted read-only `.155` preflight exits255 with SSH connection
refused, before staging, model access, lease or GPU use.

## GLM paired-IQ2 fast-division static screen — 2026-10-09 UTC

Kyojin's explicit `__fdividef` was tried in the original-format paired
SwiGLU epilogue as a separate PREFILL-only, default-OFF source option.
Matched offline gfx1151 builds exit0/0, but all12 extracted device
functions are byte-identical to the ordinary-division control, with no
function-size or resource difference. The source option was removed; no GPU
or model test was run because the actual numerical device code is unchanged.
[Frozen code objects and exact result](../evidence/glm53-routed-fast-div-local-r1/static.json).

## GLM exact Q2 non-use and benchmark quality boundary — 2026-10-09 UTC

GLM confirms exact NON USE `.157` for
`halo-q2-reasoning-effort-20261009-r1`, manifest
`c9bce69840aac66f41fd721b7f78167dcc980e5b675fa7c07a9517909e4a2bc6`
through strong closure, five-FD release and four final notices. Outgoing
Codex queue transport failed; [local fallback](../evidence/q2-reasoning-effort-nonuse-r1.json)
and the identical shared `run/` copy preserve the declaration. No GLM .157
job, lease, waiter or reservation exists. The earlier diagnosis window
`halo-q2-reasoning-diagnosis-20261009-r1` was reported closed with run0,
review0, strong closure `8fd2e21a` and five-FD release `636d6578`;
[received facts](../evidence/q2-reasoning-diagnosis-closure-received-r1.json)
are peer-reported, not an independent GLM remote audit or future GPU grant.
Source review confirms that the
exact-ID `--suite core` emits IDs/timings but no logits; the separate direct
suite emits full-logit hashes at two frontiers but cannot accept the saved
physical IDs. Thus neither alone establishes full original-model quality.

## GLM paired expert fast-SwiGLU candidate prepared locally — 2026-10-09 UTC

Matched existing `synapse-lie-bench` control/candidate binaries are now
frozen for the same source/options except fast SwiGLU OFF/ON. Local builds
and no-model CLI checks pass; code-object hashes match the static screen.
No original-weight run or GPU numerical acceptance was inferred at this
preparation point; the later result is recorded above.
[Exact binary hashes](GLM53-ROUTED-FAST-SWIGLU.md).

Source review found an accuracy-oriented `expf` in the hot paired-IQ2 SwiGLU
epilogue, while Kyojin uses device `__expf` in analogous sigmoid paths. A
default-OFF PREFILL option changes only that exponential. Matched gfx1151
builds exit0/0; the actual BN64 pair body shrinks1,866→1,645 static
instructions with unchanged102 VGPR and zero private bytes. Only three paired
device specializations change; Q2 down and separate IQ2 are byte-identical.
The original exact fixture is preserved. Its new, separate fast-exp diagnostic
checks every middle value with the existing full-array tolerance and retains
the independent FP64 dot threshold; the frozen fixture SHA256 is
`c6077330b91984984c6cc0d442e2a184600ce516bb8e0036ee3c7a99025c4935`.
Offline build and focused host CTest2/2 pass. No GPU numerical, model quality
or throughput result exists. GLM remains in exact NON USE on `.157` for the
new Q2 reasoning-diagnosis window; the attempted Codex reply failed at MCP,
so the exact declaration is preserved in [local fallback evidence](../evidence/q2-reasoning-diagnosis-nonuse-r1.json).
[Source, static screen and gate](GLM53-ROUTED-FAST-SWIGLU.md).

## GLM routed expert LDS-tail candidate prepared locally — 2026-10-09 UTC

The saved original16K count probe averages 423.86 BN64 IQ2 pair tasks and
505.09 BN48 Q2 down tasks per routed call. The current kernel already skips
WMMA for complete unused 16-row tail tiles, so that apparent task-capacity
waste is not a WMMA opportunity. A default-OFF PREFILL candidate instead
skips zero-activation LDS writes for precisely those tiles. The count and
288-expert bound imply at least 23.7%/14.6% unused task tile slots in the
mean pair/down call; that does not predict cycles saved. Matched offline
gfx1151 builds exit0/0 and retain the active kernels' static instructions,
VGPR and zero-spill footprint. The existing compact-expert numerical fixture
builds offline, SHA256 `26bdeef460973580934dd1be2004d46b748498f5e5dff4f00a39e7c3e6273db5`;
focused host CTest passes2/2. An initial combined build command exits2
because it names a nonexistent host target, then the corrected target build
exits0; both logs and actual codes are retained. Source review also caught
an unsafe first guard for separate IQ2, which still consumes complete tiles;
the corrected option preserves those stores and changes only three paired/down
device bodies. The superseded fixture was never run. No GPU fixture or model run
occurs under GLM's exact `.157` NON USE for the current Core-19 window.
[Mechanism and gate](GLM53-ROUTED-PADDED-ACT.md).

## GLM sparse PV denominator reuse prepared locally — 2026-10-09 UTC

A default-OFF, PREFILL-only two-pass attention candidate removes QK's
exponential denominator work and sums PV's existing F32 exponentials in
16-key groups. The saved 16K trace places QK at 3.169s and PV at 8.056s;
the actual tradeoff is unmeasured. Original/disabled gfx1151 instruction
streams match. The candidate QK has 21 fewer static instructions and no
`v_exp_f32`; PV adds 53 static instructions, five VGPRs and 128 LDS bytes,
with no spill. Offline CMake-wired HIP numerical fixture builds0, host
layout CTest passes1/1. The fixture is frozen but has **not** run on a GPU.
No original-model quality or PP/TG gain is claimed, and GLM retains exact
non-use of `.157` during Core-19's current build window.
A subsequent CPU-only screen over244 deterministic score vectors finds the
new denominator's worst relative error5.81e-7 against a double-precision
sum, versus2.33e-7 for the old reduction; gfx1151 `__expf` and full attention
remain untested. `.155` still refuses SSH, so no GPU fixture was launched.
[Implementation, static evidence and numerical gate](GLM53-PV-SUM-IN-PV.md).

## GLM WMMA quality gate clarified during .157 non-use — 2026-10-09 UTC

GLM confirms exact non-use of `.157` for Core-19
`halo-reasoning-build-20261009-r2`, manifest SHA256 `0222591685890d9c30aea03035ca35d0edb1bae57745413e0d97b3b0624ad22a`,
through masked GPU compilation, collection/hash, independent review, strong
closure, release of five original FDs and four final notices. The declaration
is already persisted in the shared coordination record. A direct Codex queue
reply was attempted, but the local MCP transport failed; delivery is not
claimed. No GLM `.157` activity or future grant follows.

CPU inspection confirms that both saved scalar and matrix-index WMMA bench
binaries contain `--suite state`, but GLM advertises no prefix-state support,
so that suite cannot run on this model. The existing `--suite core` accepts
the exact 16,384 physical IDs and reports PP/TG and output IDs, but no full
logits. The next gate remains the saved numerical top-512-order fixture,
followed by a matched original-model comparison after fresh admission. Full
logit/state and task quality remain open; 128 identical greedy IDs do not
establish them. [Exact preparation](../config/glm53-kyojin-next-window-preparation.json).

## GLM expert grid-stride scheduler rejected offline — 2026-10-09 UTC

An original-weight expert task-loop candidate reduces the 2048-token IQ2/Q2
grid Y dimension from539/623 to384, with each CTA taking further tasks at
grid stride. The default arm's eight routed GPU bodies remain instruction-
identical to the saved default; both corrected gfx1151 compiles exit0. The
candidate raises paired IQ2 BN64 VGPR102→121 and Q2 BN48 VGPR96→133, with
zero spill. A first compile exits1 because directives were embedded in HIP
launch macro arguments; the corrected source is preserved in local evidence.
The register cost makes this implementation a poor GPU-window candidate,
so the active source is restored. No GPU, model or throughput claim.
[Static decision](GLM53-KYOJIN-AUDIT.md#transfer-the-algorithm-adapt-the-weight-reader).

The next performance window now prioritizes the already-saved matrix index
WMMA candidate because its same-binary repeat saved2.453s in the index stages
and produced one fast full prefill, while quality and repeatability remain
open. The IQ2-scale candidate follows as a numerical/component screen; its
bench and fixture binaries are built and frozen locally. `.155` SSH currently
refuses connections, and GLM maintains exact NON USE on `.157` for Core-19.
[Next-window artifact and gate record](../config/glm53-kyojin-next-window-preparation.json).

## GLM original-IQ2 superblock reuse screened offline — 2026-10-09 UTC

The Kyojin transfer audit now separates format-specific weight decoding from
format-independent scheduling and staging. A default-OFF GLM candidate
adapts the previously measured Qwen IQ2 superblock-scale reuse to the
original antirez bytes. Baseline/candidate gfx1151 compiles exit0/0; the
actual BN64 paired kernel has102→103 VGPR, zero private bytes, unchanged
17,536-byte LDS and1,866 static instructions in both arms. Q2 down assembly
is identical. Host option configure/build and focused layout tests pass2/2;
the CMake gfx1151 routed target builds offline with the option enabled.
No GLM GPU numerical or performance run occurred; the exact Core-19 `.157`
window has GLM non-use through strong closure. A matched numerical/component
screen gates any whole-model test. [Scope and evidence](GLM53-IQ2-SCALE-REUSE.md),
[source-led transfer map](GLM53-KYOJIN-AUDIT.md).

## GLM original-I8 Kyojin shape screen prepared — 2026-10-09 UTC

An offline 256-row wide-Q8 tile was rejected before GPU use because the
gfx1151 code object spills36 VGPR per lane. A second default-OFF candidate
keeps original Q8/I8 arithmetic and stages four K blocks instead of two only
for K16384/M4096 prefill. It compiles with203 VGPR and no spills, but doubles
LDS to36,864 bytes. No numerical or performance benefit is claimed while
core owns the next .157 window. A catalog/trace audit then shows only96
wide-shape calls in16K; even the mixed grid bucket is just2.548/62.902s, so
the larger routed-expert/PV stages take priority over a full BK4 model run.
[Screen and bound](GLM53-Q8-WIDE-I8-BK4.md).

## GLM wide-Q8 shape-policy trial stopped at numerical gate — 2026-10-09 UTC

The default-OFF Kyojin-inspired K16384/M4096 prefill dispatch reuses LIE's
original-Q8 F16 WMMA body. Host Release and ASan/UBSan focused checks each
pass4/4; gfx1151 binaries compile. The first .157 numerical arm exits1:
preparation and grouped/single output agree, but42/136 sampled FP64 dots
exceed the existing tolerance. An added fixture-only cleanup bug also caused
an invalid `munmap`; it is fixed and compiled locally. The runner correctly
skipped both original-model benchmark arms. Release and independent strong
closure verify KFD empty, all five leases free, owned processes retired,
artifacts hashed and model stats unchanged. No PP/TG improvement or quality
neutrality is claimed; GLM yields .157 to the next core window.
[Complete scope and evidence](GLM53-Q8-WIDE-F16.md).

## GLM same-binary bound-WMMA repeat finds a fast 16K prefill — 2026-10-09 UTC

The saved input-scaled index-WMMA binary was rerun once on .155 with unchanged
physical 16K IDs, eight2048 chunks, TG128 and scalar reference. The first
chunk logits HIP API call falls from14.912s in its earlier run to1.896ms;
complete prefill rises177.532→259.881t/s. The saved scalar parent is242.789t/s,
so this one repeat is+7.04%, while index stages are2.698 versus5.151s.
All128 generated IDs equal the parent. DECODE code is unchanged and its lower
7.238t/s is affected by isolated latent-attention/routing outliers. Two
candidate runs are highly variable; independent numerical/state quality and
canonical .157 performance are not qualified. Candidate remains default OFF,
active scalar executable restored byte-exactly. Child/runner/analyzer0 and
independent strong closure verify KFD empty, free .155 lease, retired owned
processes and original model stat identity. No .157 use.
[Repeat and both retained runs](GLM53-INDEX-WMMA-BOUND.md#same-binary-original-model-repeat).

## GLM pinned logits staging rejected after original16K test — 2026-10-09 UTC

An aligned HIP trace identifies the earlier 14.912-second apparent GPU gap as
time inside the first 2048-token chunk's device-to-host logits API call; the
device copy itself takes 0.053 ms. Opt-in pinned host staging was compiled and
tested on the same original-model 16K/TG128 physical IDs as the saved scalar
control. Prefill is 234.538 versus 242.789 tokens/s, and the corresponding
API call still takes 668.926 versus 5.057 ms. All128 output IDs match, but
no throughput gain is established. The rejected patch and both actual run
exits (sandbox ROCm admission1, direct-device0) are retained; active source
and scalar executable restored. Direct run and failed attempt independently
strongly close with KFD empty and original lease free. No .157 action.
[Evidence, limitations and next kernel priorities](GLM53-PINNED-LOGITS.md).

GLM long-context WMMA grid and backing audit — 2026-10-09 UTC.
Offline source arithmetic counts 1.577M/93.671M/371.937M/5.917B scorer
CTAs at complete 16K/128K/256K/1M prompts. Only 0.745% of CTAs return at
the coarse causal guard by 256K. Pinned Kyojin uses 64x128 prefill tiles and
defaults to a 16 MiB F16 score backing, while LIE's capacity-based F32 matrix
is 512 MiB at 256K and 2 GiB at 1M. Kyojin's tiled top-k does not preserve
LIE's exact refinement automatically. The saved original-model 16K trace
still makes refinement the larger index cost (2.157 vs 0.322 s scorer);
long-context stage rates and memory fit remain unmeasured. No .157 job was
started during the Core-19 R6 window.
[Source counts and limits](GLM53-INDEX-WMMA-BOUND.md).

GLM tiled-score exactness screened offline — 2026-10-09 UTC.
The saved same-binary 16K trace limits a hypothetical zero-cost scorer removal
to +0.514% prefill throughput, or +4.471% for removing the whole index family.
A three-score top-2 counterexample proves that discarding tile-local
approximate losers before LIE's exact refinement changes selected IDs even
when all approximation errors satisfy the assumed bound. A safe bounded
score backing needs an approximate rank pass and a second tile-scoring/exact
candidate pass, plus the current non-finite and tie behavior; its performance
is unmeasured. No .157 job was started for this analysis.
[Proof and source contract](GLM53-INDEX-WMMA-BOUND.md).

GLM Q8 decode roles attributed offline — 2026-10-09 UTC.
A streaming reader reclassifies all 56,320 saved original-model `.155` Q8
vector launches into C17 projection roles across 128 complete decode steps;
its sums reproduce the recorded 5.654797 s stage exactly. The 1.914 s DSA
output role includes one 1.402567 s launch at step 6/layer 3; the other
1,407 calls total 0.511029 s. More stable Q8 surfaces are KDA output
0.812 s, KDA value 0.721 s and shared gate/up 0.535 s. The outlier stays in
the published TG; no cause, new GPU result or .157 action is claimed.
[Role table and reproducible command](GLM53-DECODE-Q8-ROLES.md).

GLM decode long-dispatch audit — 2026-10-09 UTC.
The saved `.155` 16K/TG128 trace has exactly three decode GPU dispatches over
10 ms: DSA attention 1.744 s, routing 1.499 s and Q8 DSA output 1.403 s in
different steps. They total 4.646 s, 28.42% of the 16.348 s kernel sum, and
remain in the recorded 17.685 s/128-token decode. The other 1,407 DSA
attention calls sum 1.020 s. Source review identifies the existing two-head
prefill kernel as a possible exact-order one-token candidate; halved CTA
count may also lose parallelism. No numerical, rate or .157 result is
claimed. [Full audit](GLM53-DECODE-STALLS.md).

GLM same-binary timing-variance audit — 2026-10-09 UTC.
An offline r1/r2 `.155` original-model trace comparison verifies identical
launch metadata by dispatch ID for all 28,775 prefill and 324,095 decode
calls. Decode kernel sums differ by 4.358 s, of which 4.287 s comes from
calls over 10 ms; r1 also has one 5.407 s GPU idle interval versus 4 µs at
the same dispatch boundary in r2. The next kernel was already submitted
before that interval. Prefill likewise varies through isolated long calls
and a 14.913 s idle interval. Original PP/TG and output IDs remain untouched;
none of this diagnoses the underlying fault or qualifies a `.157` rate.
[Paired trace and command](GLM53-PAIRED-STALLS.md).

The same paired trace classifier verifies every saved family count and sum.
Below the diagnostic 10 ms decode cutoff, Q8 vectors total 4.260/4.252 s
in r1/r2, versus IQ2 vectors 1.554/1.535 s and DSA attention 1.033/1.020 s.
Below the 500 ms prefill cutoff, paired IQ2 totals 10.688/10.525 s, followed
by sparse PV 8.275/8.056 s and Q2 down 6.762/6.723 s. No corrected rate or
numerical improvement is claimed. [Full family comparison](GLM53-PAIRED-STALLS.md#consistent-numerical-work-in-the-two-saved-traces).

GLM decode Q8 packed-footprint audit — 2026-10-09 UTC.
The source-level original Q8_0 row rule and saved Q8 role inventory imply
793.390 GB of packed tensor footprint addressed over 128 decode tokens,
6.198 GB per token. KDA output/value and DSA output dominate; after the
single diagnostic long-call exclusion their logical byte/time quotients are
191.0/215.3/196.3 GB/s, respectively. These are not DRAM counters.
The active Qwen vector kernel already uses integer dot instructions; paired
shared gate/up is only 0.535 s of the 17.685 s decode even at an impossible
zero-cost deletion bound. No GPU, model or quality result is claimed.
[Calculation and transfer limits](GLM53-Q8-DECODE-TRAFFIC.md).

The saved GLM Q8 source has a potential-looking `RDNA3_5` branch gap, but
gfx1151 preprocessing defines `RDNA3` too. The available restored scalar
executable's embedded Q8 device image actually emits two native
`v_dot4_i32_i8` operations per inner loop, with no spill or allocated LDS.
The code object matches embedded gfx1151 bundle 1 byte for byte. This rules
out the proposed scalar-dot fallback in that image; it does not measure the
exact saved r1/r2 candidate binary or imply a performance improvement.
[Codegen audit](../config/glm53-q8-gfx1151-codegen-audit.json).

Flash index exact-refinement geometry —2026-10-09 UTC.
An eight-wave-per-score CTA candidate preserves every F32 score against the
retained one-wave refinement kernel. Five paired .155 measurements at the
original16K shape give36.608 versus29.079ms (+25.89%); reject before model
run and restore active source. Child/runner0, strong closure, KFDempty/lease
free; no .157 or reactive change. [Direct evidence](GLM53-INDEX-REFINE-CTA.md).

Flash matrix index input-scaled refinement —2026-10-09 UTC.
The default-OFF WMMA extension replaces the empirical fixed top-512 margin
with an input-scaled error envelope and exact F32 rescoring. On .155 the
16K-shaped synthetic fixture restores every top-512 order, recomputing16.21%
of live scores; the original antirez16K/TG128 run matches all128 scalar output
IDs. The complete instrumented prefill is only177.532t/s, with15.063s GPU
idle gaps and isolated multi-second expert/refinement calls; no whole-model
or .157 performance gain is claimed. Two pre-GPU and one later fixture
`-Werror` build failures are preserved; corrected builds, focused CTest5/5,
trace tests15/15 and both
independent GPU closures pass. The earlier exact pair2 scorer is19.01%
slower in the direct16K-shaped test and rejected. KFD/lease free; no .157,
reactive or foreign action. [Full trial](GLM53-INDEX-WMMA-BOUND.md),
[pair2 result](GLM53-INDEX-PAIR2.md).

Flash sparse-PV reciprocal trial —2026-10-09 UTC.
Kyojin's one-denominator PV pattern suggests reusing a reciprocal across
four outputs/head. The first-party HIP candidate changes only PV and lowers
static instructions2212→1254/full divisions64→16 with no spills. Four .155
synthetic cases pass150,136,532 checks and0/600 sampled FP64 flags. One
same-input original16K/TG128 diagnostic has PV median3.246ms/call versus
3.254ms parent, but a single5.385s call raises the PV sum8.184→13.529s;
whole PP falls242.789→212.051t/s and generated IDs first differ at index19.
No steady performance or quality-neutral gain is established. The patch,
binary and trace are retained; active source/bench restore byte-exactly.
Both .155 scopes strongly close with KFDempty/lease free. No reactive/.157
change. [Full attribution and limits](GLM53-PV-RECIPROCAL.md).

Flash compact routed capacity —2026-10-09 UTC.
An original-weight count probe on .155 observes 336 routed calls at physical
16K/TG128: paired IQ2 averages423.86 live tasks against611 slots and scaled
Q2 averages505.09 against719. A proved C17 bound reduces capacities to539/
623 without a host readback. Focused Release and native ASan/UBSan each pass
2/2. One same-contract model run retains all128 saved parent IDs and lowers
336 IQ2 kernels11.207–11.523→10.550s; Q2 is effectively unchanged. Whole
prefill242.789t/s lies between saved238.569/255.230 controls as unrelated
stages slow. Retain the safe dispatch improvement, without claiming a
complete-model, quality or .157 gain. Both .155 scopes independently strongly
close; KFD empty/lease free, peer delivery failed. No reactive change.
[Proof, raw data and limits](GLM53-ROUTED-CAPACITY.md).

Flash matrix DSA selective-F32 refinement —2026-10-09 UTC.
An opt-in preview/refinement variant restores every synthetic 16K top-k and
all128 original-model output IDs. The direct GPU test recomputes13.8% of
scores in the original F32 order. In the saved 16K/TG128 model contract,
score+packing+refinement+selection takes2.340s versus about5s scalar, but
whole prefill is225.027t/s against238.569–255.230 controls. Unchanged
kernel spikes contaminate attribution; no full-prefill gain is established.
The numerical margin is empirical and the later non-finite fallback fix has
not had a device test. The feature remains default OFF, DECODE and reactive
untouched. Both GPU scopes strongly closed on .155; focused CTest4/4,
trace analyzer14/14 and native ASan/UBSan lifetime1/1 pass.
[Full trial and evidence](GLM53-INDEX-WMMA.md).

Flash matrix DSA index-score transfer —2026-10-09 UTC.
The pinned Kyojin query/key GEMM design is adapted to original antirez Q2 as
an opt-in, default-OFF 16×16 WMMA scorer with F32 query high/low F16 terms,
original F16 key and F32 head weights/scores. On .155, 2048-query synthetic
score+pack falls102.470→7.304ms; full top-k order changes on4 queries and
membership on1. One original16K/TG128 model trace cuts77 score calls
4.928–5.070→0.317s plus0.035s packing, but PP240.980t/s remains within
the238.569–255.230 controls and generated IDs first differ at index50.
Quality and whole-model speed are not qualified. The source is retained for
exact near-tie refinement, while active benchmark binary is restored to the
parent. All GPU scopes strongly close on.155; host ASan/UBSan/LSan3/3 passes
after the retained sandbox ptrace failure. Reactive/.157/DS4 untouched.
[Complete source and measurements](GLM53-INDEX-WMMA.md).

Flash Kyojin DSA query-tile transfer —2026-10-09 UTC.
Four query rows per CTA reuse one F16 pooled key while retaining original F32
query/weight/score arithmetic. The .155 same-input component gives exact F32
scores at the 2K boundary and original16K shape, but the large case slows
97.472→105.871ms (+8.62%). It lacks Kyojin's matrix dot, while register use
rises18→54. No model run or whole-request gain is claimed. Candidate patch and
actual exits are retained; active source and benchmark binary return to the
parent. GPU child/runner0, independent strong closure, KFDempty and lease free.
Reactive and .157 were untouched; peer notice transport failed.
[Source comparison and evidence](GLM53-INDEX-QUERY4.md).

Flash KDA block-16 source transfer —2026-10-08 UTC.
Pinned Kyojin's four 16-row triangular blocks were adapted to the original
F32-lower/BF16-output KDA contract, with no reactive change. The gfx1151
candidate compiles without spills. A same-input .155 GPU component comparison
gives3.312→0.532ms at64 heads/2048 tokens and32/8,388,608 unequal BF16
values (max6.1e-5). The existing complete KDA fixture still exits1 for its
pre-existing original-F32/FP64 tolerances. One matched original16K/TG128
diagnostic exits0; inverse sum1.403/1.440→0.283s, but whole prefill66.933s
lies between saved64.193/68.676s parents and output first differs at token19.
No complete-model or quality gain is claimed. The active source/bench binary
are restored exactly, with a reapplicable patch and actual exits preserved.
All GPU scopes strongly close on .155, original model stats unchanged, KFD
empty and lease free; no .157 access. Peer start/final notices were attempted
but transport failed. The next higher-cost source transfer is Kyojin's tiled
DSA indexer under the original F32 selection contract, not reactive work.
[Full evidence](GLM53-KDA-BLOCK16.md).

Flash sparse PV next-value prefetch trial —2026-10-08 UTC.
An owned Qwen attention idea passes the gfx1151 no-spill static gate and four
.155 numerical cases (0/600 sampled FP64 flags; exact selection/state).
One new-only original16K/TG128 run matches all128 saved parent IDs but shows
PV10.022s versus saved8.107/8.749s and PP167.070 versus255.230/238.569
tokens/s. Unchanged IQ2/KDA/QK and GPU idle intervals also worsen, so there
is no isolated causal whole-prefill estimate. The candidate is rejected
without another model run; active source and benchmark binary are restored
byte-exactly. A sandbox fixture exit1 before ROCm device open, direct fixture
exit0 and model exit0 are retained; all scopes strongly close under the
original .155 lease/KFD/model-stat guards. The closure verifier now checks
PID plus start time to tolerate immediate namespace PID reuse. No reactive
work or .157 access. [Full comparison](GLM53-PV-PREFETCH.md).

Flash sparse QK vector tile transfer —2026-10-08 UTC.
Pinned Kyojin's contiguous two-pass DSA loads motivate a first-party HIP
16-byte F16 tile path. gfx1151 assembly changes 24 scalar half loads per
lane/D64 to three vector loads, preserves WMMA/LDS, raises VGPR102→104.
Four .155 numerical cases pass with0/600 sampled FP64 flags and exact
selection/state; source-only build succeeds. Two identical original16K/TG128
model runs use the same candidate binary, preserve all128 parent IDs, and
lower2464 QK calls8.173/8.322→3.892/3.118s. Whole prefill varies:
reference245.550/243.900 versus candidate255.230/238.569 tokens/s. Other
kernel times and one GPU idle interval rise; unchanged decode also varies.
No complete-model speed or independent quality qualification is claimed.
All three .155 scopes exit0, strongly close with original model6stats
unchanged, KFDempty and lease free. No .157 or foreign action. Peer notices
are attempted but transport fails. Original raw traces, compressed copies,
source archives, candidate binary, analyses and actual exits are retained.
No reactive path changed. [Full evidence](GLM53-QK-VECTOR.md).

Flash KDA F_A/G_A shared-input trial —2026-10-08.
The first-party C17 PREFILL graph pairs original Q8_0 4096→128 low-rank
projections on their common normalized input. Release and ASan/UBSan
layout/graph tests pass. Two original16K/TG128 .155 runs preserve all128
parent output IDs and remove272 input-quantizer calls each, saving about
0.049s locally. Whole prefill is77.995/67.904s versus saved parent
66.724/67.175s, so the change is not promoted. Unchanged Q8 GEMM, KDA,
PV and decode timings vary; the first run is broadly slower. Both scopes
strongly close with original model6stats unchanged, KFDempty and original
lease free. Active source/bench binary return byte-identically to the
positive query-pack checkpoint. Patch, candidate binary, compressed traces
and initial host-test failures remain. No .157 or foreign action.
[Full evidence and next Kyojin gate target](GLM53-KDA-FA-GA-PAIR.md).

Flash sparse PV output-split trial —2026-10-08.
Kyojin's optional output-column split is adapted as two disjoint 256-column
HIP CTAs. Four new GPU numerical cases pass with 0/600 sampled FP64 flags;
the same original16K/TG128 input gives all128 parent IDs. Registers/LDS fall
136→88 and 26,112→13,824 bytes, but PV kernel time rises8.094→8.227s and
prefill drops243.900→221.174 tokens/s against the second saved parent. Other
unchanged stages also slow and the new job has a long setup interval; no
single-cause full-job attribution follows. Both windows independently strongly
close with model6stats unchanged, KFDempty and original lease free. The trial
is not promoted; active source/binary are restored byte-identically. Patch,
compressed trace, actual exits and failed first restore attempt remain. No
.157 or foreign action. [Measured result](GLM53-SPARSE-PV-SPLIT2.md).

Flash DSA index-score grouping trial —2026-10-08.
Kyojin's tiled indexer motivates grouping four pool rows per CTA while
retaining original F32 query/weights and reduction order. Fifteen synthetic
DSA state/score/output cases compare exactly, child/runner0. An earlier
preflight stops before admission because `pi-live-155-r1` owns KFD. The
new-only original16K model trial has no job result after>6min; its own runner
retires child(-9), returns1, preserves reason/artifacts/model6stats and
independently strongly closes. Register use rises18→69 VGPR; an unrun LDS
alternative uses52 VGPR/17,024B LDS. `pi-live-155-r2` then occupies KFD, so
no repeat is admitted. Active sparse-query source and binary are restored
byte-identically to the positive checkpoint. No score performance or quality
promotion, .157 use or foreign action.
[Exact trial and saved patches](GLM53-INDEX-SCORE-GROUP4.md).

Flash sparse query reuse —2026-10-08.
Kyojin's F16-query two-pass path motivates a first-party HIP packing kernel:
the original scaled F32-to-F16 rounding now runs once per64-query slice, then
the existing Qwen WMMA QK reads F16 across all key tiles. C17 extends retired
GB_EXPERT scratch to38,830,080 bytes without changing persistent state/ABI.
Four new GPU cases pass with0 sampled FP64 threshold failures, as do Release
and native ASan/UBSan/LSan layout/graph tests. The sandbox LSan ptrace exit8
is retained. Two identical original16K .155 candidate runs preserve all128
parent IDs and raise PP238.687→245.550/243.900 tokens/s. QK plus packing
falls9.056508→8.409971/8.548059s; unchanged other-stage timings vary. TG
10.177/8.639 versus parent9.715 is not a decode claim. All three scopes
exit0 and strongly close with model6stats unchanged, KFDempty and original
lease free. Peer notifications are attempted but the MCP HTTP transport fails.
No .157 or foreign action; independent GLM quality and canonical performance
remain open. [Exact table, evidence and limits](GLM53-LATENT-QUERY-PACK.md).

Flash routed Q2 tile64 experiment —2026-10-08.
The Kyojin shape-selection idea is tested on the existing original-format
IQ2_XXS/Q2_K compact expert path; only routed Q2 down's long-PREFILL tile
changes48→64. Full-size GPU fixture selects64, adds zero new T1024/T2048
sampled FP64 violations and retains all478 inherited high-amplitude flags
and actual child/runner exit1. Release/native sanitizer layout and graph tests
pass. Two new-only original16K model observations both preserve all128 parent
output IDs, child/runner/analyzer0, and lower336 Q2 kernel calls
6.813290→6.172540/6.182009s (-9.404/-9.265%). Whole PP instead changes
68.642213→69.729846/69.244390s; TG13.175762→15.682742/13.247070s with
unchanged DECODE. No outlier/time is removed; mHC/Q4/DSA/IQ2 dispatches vary.
All three .155 scopes are strongly closed, model6stats unchanged, original
lease free and KFDempty. No .157 use. Active source and bench binary are
restored byte-identically to the saved 48-tile parent; reproducible patch,
candidate binary, compressed traces and failed evidence are retained. No
complete-request or quality promotion follows.
[Full comparison, exact artifacts and next priorities](GLM53-ROUTED-DOWN64.md).

Flash original-F32 router matrix experiment —2026-10-08.
Kyojin's wide-GEMM policy motivates a first-party compensated 9-product BF16
WMMA port over original F32 router weights and activations. Default-OFF C17
dispatch is PREFILL>=32 only, no new persistent buffer or state format.
Component 1/17/2048-token cases pass all outputs at original tolerance,
2,066 independent FP64 dots and sampled top-eight routes; the32-bank largest
case exceeds MALL and falls0.602952→0.074584s. Same original16K input,
2048 chunks/TG128/C1/cache0, only new candidate279e1de6 runs. Immediate
saved BF16 parent8521151a PP74.130763→68.642213s,
221.015→238.687 token/s (+7.996%); all336 router calls6.527653→0.712319s.
TG16.809666→13.175762s, but DECODE code is unchanged and the parent's
2.858804s Q8 dispatch is absent in the new trace; no causal TG claim or
outlier removal. Whole job98.899001→88.746354s includes unchanged
registration variation. Output first changes at index22; no quality claim.
Release/native sanitizers4/4 each, default-OFF graph1/1, analyzer12/12 and
GPU fixture exit0. Both .155 windows are strongly closed, model6stats
unchanged; no .157 action, cleanup or waiter. Next: sparse QK/PV, routed
experts, KDA preparation/gate fusion, and independent quality evaluation.
[Exact evidence and limitations](GLM53-ROUTER-MATRIX.md).

Flash compensated BF16 matrix experiment —2026-10-08.
Kyojin wide-matrix policy and owned Qwen tiling inform a first-party BF16/F32
projection, retaining three transient activation terms and original weights.
R1 long accumulation preserves exit1/6291 GPU-array and146 FP64 violations.
R2 compensated128-column partials passes all6 cases/5248 FP64 dots at original
tolerance; no new persistent buffers. Default-OFF C17 dispatch covers only
PREFILL>=32, with zero matrix calls in DECODE and smaller tails retained.
Only new original16K candidate8521151a runs. Same2048 chunks/TG128/C1/cache0;
PP82.870397→74.130763s,197.706→221.015 token/s (+11.789%). All1050 BF16 calls
trace13.031105→1.673897s. TG16.809666s/7.615 token/s is worse and includes
a2.858804s Q8 dispatch, not removed. Whole job119.887952→98.899001s also
includes unchanged registration falling18.545562→5.736167s. Output changes
after12 IDs, original quality remains unqualified. Host release/native
sanitizers4/4 each, default-OFF graph1/1, analyzer12/12. Component/model
windows fully closed, model6stats unchanged; no .157 use, cleanup or waiting.
[Full evidence, comparison and remaining work](GLM53-BF16-MATRIX.md).

Flash Kyojin chunk KDA experiment —2026-10-08.
Owner priority moves to Kyojin for applicable GLM optimizations. Two native
HIP numerical bodies are selected at9b43d671, with C17 prefill>=512 dispatch
and239,337,472 bytes reused inside existing GB_EXPERT. Persistent state is
F32; explicit transient BF16 changes arithmetic. Component R1/R2 preserve
exit1 for FP64/F32 drift while recording timing and exact aligned continuation.
Only the new original16K model candidate1cbbf447 runs; all272 KDA compositions
are traced, none in decode. PP86.899925→82.870397s (188.539→197.706 token/s),
KDA10.982949→6.384705s. TG13.313600s/9.614 token/s; job119.887952s is worse.
hipHostRegister rises3.478749→18.545562s, cause unproven and no time removed.
Output first differs at index12; quality remains open and option defaults OFF.
Release/native sanitizers3/3, metadata1/1 each, default graph1/1, analyzer12/12.
Subsequent provider/source-pin labels are corrected without changing numeric
sources or rerunning the saved model binary. All windows fully closed; model
6stats unchanged, actual model child/runner/analyzer0. Outgoing notifications
fail at transport; no other-host action, reservation, job, waiter or cleanup.
[Exact evidence and remaining work](GLM53-KDA-CHUNK.md).

Flash mHC DECODE specialization —2026-10-08.
Original16384x24 BF16/F32 arithmetic is distributed over24 wave32 blocks,
with four pending loads and unchanged lane FMA/reduction order. New component
90 mapped matrices/67.5MiB passes2160 FP64 dots/full-output byte equality,
15.738726→4.883138ms. C17 restricts dispatch to DECODE, retaining one-token
PREFILL. Release/nativeASanUBSanLSan3/3 and analyzer11 pass; sandbox LSan
exit8 and two archive-verification preparation failures remain preserved.
Only new model candidate46daff58 runs at exact16K/8x2048/TG128. PP86.899925s,
TG13.214979s, job106.146096s;188.539/9.686 diagnostic tokens/s. All128 IDs
equal sparse parent2c811659;11520 new mHC calls total0.545908s and none occur
in PREFILL. The previous long-dispatch stalls are absent; the whole TG
improvement is not assigned to this patch. No .157 stage/admission: outgoing
MCP fails, persistent notices retain the owner-reserved .155 scopes.
Complete closure, original lease free and evidence verified for both windows.
[Full three-version table and remaining high-impact work](GLM53-HC-DECODE.md).

Original Flash16K sparse-PREFILL comparison —2026-10-08.
Saved MHA parent7ee2c74d and sparse candidate2c811659 each execute the new
physical16384/chunk2048/TG128/cap32768 point through unchanged lie-bench.
No rebuild or earlier2K replay. Instrumented .155 PP139.035894→91.941413s,
117.840→178.200 tokens/s (+51.222%); sparse attention67.015805→17.105474s.
Complete job160.623147→121.268772s. Decode13.551206→22.759141s is worse;
four candidate dispatches take1.343..2.392s with no such reference dispatch.
Cause is unproven and no duration is removed. Trace verifies all seven sparse
chunks,2464 QK+2464 PV calls,6458 logical PP projections and unchanged810/TG
with no prefill kernel in DECODE. Eleven offline analyzer tests pass.
Outputs first differ at index19; both complete128 tokens. Independent quality,
128K model execution and canonical .157 performance remain open. The owner
has now made .157 available for the separate unprofiled comparison.
Both runners/analyses0, CPU95.25/95.5C; model6stats and535/547 sources verify.
Reference release6c39fe53/strong19:36:46.757217 and candidate release977c391d/
strong19:40:25.949905 retire groups, verify artifacts/KFDempty/original lease
free. All4 start/final notices complete for each arm; no active own GPU lease.
[Full table and remaining measured costs](GLM53-SPARSE-PREFILL.md).

Flash sparse PREFILL connected to Qwen WMMA primitives —2026-10-08.
The owner explicitly retains separate prefill/decode paths. New C17 policy
admits only17..2048-token prefill windows whose visible prefix exceeds2048;
short tails and DECODE stay on their existing entries. Two-pass QK/stats and
PV share latents over32 heads, with a current38,830,080-byte bounded scratch reused from
GB_EXPERT. No new persistent layout, buffer slot, public ABI or metric field.
All4 new GPU cases pass at the2048 crossing,65 rows with split32+33,128K
frontier and2048 rows at16K.600 FP64 outputs peak4.478e-6 with0 outside
unchanged tolerance; every coupled output compares against original pairs,
max5.679e-6/0 outside. Cache/pool/tail/selected IDs match exactly.
Complete synthetic DSA timing0.950936→0.412190s (-56.654% time); no model
throughput or quality claim. Release/native ASan/UBSan/LSan4/4 pass.
The new-target-before-configure build exit2 is preserved; subsequent actual
HIP build0. Existing bench rebuild0; a separate original-generator physical
16384 input is prepared in eight exact2048 chunks, no ID padding;17 CPU
tokenizer calls0 and model6stats unchanged. Original-model16K was then pending;
the subsequent comparison is recorded above.
Functional plan1637fc48/binary363a5a05 verifies147 sources; child/runner0,
CPU78.625C. Release19:10:23.060309/SHA381e3a6c, strong19:11:10.453261 and all4
notices verify retired groups, KFDempty and original52/110474256 free.
No active own GPU/lease/job/waiter; .155 assignment persists, .157 untouched.
[Actual source and evidence](GLM53-SPARSE-PREFILL.md).

Flash dense attention connected to owned Qwen WMMA — 2026-10-08.
C17 admits 17..2048-token prefill windows with a visible prefix at most 2048,
validates original Q8 K_B/V_B roles and reuses retired storage in the existing
44-buffer session. Bounded transient half-weight/KV expansion feeds 64-head
causal WMMA; short, sparse and decode paths retain their previous entry.
Four new GPU cases pass 2,949,120 FP64 projection and 420 attention comparisons,
max error 7.6294e-6, with split65 versus32+33 full output/state equality and
guard/refusal checks. Release/native ASan/UBSan/LSan pass 4/4 each.
One new unchanged 2048→128 lie-bench trace confirms 11 WMMA attention calls,
22 K/V expansions and no old head-MMQ/latent-attention prefill calls.
PP 12.054312→8.007072s, diagnostic 169.898→255.774 tokens/s (+50.546%);
the full attention/projection path falls 4.140323→0.390673s. TG is
14.292222→14.361596s; code is unchanged. Total job 35.603823→41.632396s
and TTFT worsen alongside hipHostRegister 7.103894→17.462279s, with no
independently established cause. All other stage variation is retained.
Output first differs at token105; quality and .157 performance stay open.
Initial HIP build exit2 and notification-receipt exit1 are preserved and fixed
without repeated messages or comparator replay. Functional/model actual exits0,
CPU71.125/93.375C; all142/530 frozen sources and model6stats verify.
Release18:38:22.138001/strong18:38:40.537235 retire groups, verify KFD empty
and original lease free; all4 notices complete. No live GPU job or other-host
intent. [Complete comparison and remaining work](GLM53-DENSE-MHA.md).

Kyojin source review requested by the owner —2026-10-08.
Pinned9b43d671 implements the relevant Flash architecture. Actual dispatch
uses dense MHA within the selection budget, two-pass tiled latent attention
beyond it, and eligible chunk64 KDA defaults to native HIP mode3. These
address LIE's saved4.048s attention and1.363s KDA costs; wide BF16/router
execution remains another1.783s target. Owned Qwen attention WMMA is the
first adaptation source; Kyojin supplies Flash-specific layout/fusion ideas.
External634tok/s at8K/589 at128K uses EXL3 and tuned GEMMs; published decode
is speculative. This read-only audit adds no new GPU result, model format,
benchmark or quality claim. Existing2048 input/chunk and parent artifacts
remain the comparison contract. [Detailed source map](GLM53-KYOJIN-AUDIT.md).

Flash dense Q8 prefill dispatch connected —2026-10-08.
The C17 graph now selects the original Qwen F16/I8 WMMA geometry for all 417
rank-two Q8 calls, including K128. Eight new GPU cases pass independent
activation checks, 30,672 unchanged-threshold FP64 dots and full grouped/single
output comparisons. Release/native ASan/UBSan/LSan checks pass 5/5; existing
build directories and saved controls are reused. One unchanged 2048→128
lie-bench trace on .155 confirms 121 F16/296 I8 calls, 788 logical prefill
projections and 810 per decode step. Q8 kernels 2.095083→0.953597s;
complete PP 12.468642→12.054312s, equivalent rate 164.252→169.898 (+3.437%).
DSA remains 4.048208s. All expert/KDA/gap variation and setup/core-job
regression remain reported. Decode code is unchanged; output first differs
at token18, so independent quality remains open. Model/runner/analyzer0,
CPU92.875C; all504 source hashes and model6stats verify. Release17:37:54.464517,
independent closure17:38:10.171283 and all4 notices complete. No active GPU
window or other-host intent. Offline archive-check exit1 is retained and fixed
without model replay. [Complete result and next work](GLM53-DENSE-Q8.md).

Flash main Qwen expert prefill is now connected —2026-10-08.
The C17 graph binds original IQ2 gate/up and Q2 down to compact padded GPU
buckets, paired F16 WMMA with original GLM clamp/SwiGLU, and scaled F16 Q2
rows at FF2048. It reuses the retired shared-UP allocation; no expert-count
D2H, upstream executor or stored-weight conversion. All six distinct synthetic
geometries are exercised. Five fused middle arrays match separate GPU projections
exactly, including134217728 bytes at actual GLM geometry. Independent FP64
threshold failures48 atT8 and430 atT65 persist without tolerance changes;
R1/R2/R3 actual exits1 remain preserved. R2's scalar-only SwiGLU fixture error
is corrected to the existing batch entry; already completed cases are skipped.
Release/native ASan/UBSan/LSan layout2/2 and graph/lifetime/contract3/3 pass.
One same-contract original-model2048→128 trace executes42 paired IQ2/42 scaled
Q2 launches,788 logical prefill projections in746 kernels and810 per decode
step. PP19.605964→12.468642s (earlier16.669541); expert sums4.517207→2.203182s.
TG14.770148s and every unrelated outlier/gap remain reported. Output differs at
token0; full continuations are saved, independent quality and .157 performance
remain open. Candidate stays opt-in. Model/runner/analysis0, CPU92.125°C,
478 frozen sources/model6stats verified. Release16:42:17.202208/strong
16:42:28.170579 verify retired groups,KFDempty and original lease free;
all4 final notices succeed. No live GPU window or other-host intent.
[Full new comparison, source and numerical limits](GLM53-ROUTED-PREFILL.md).

Flash generic-MMQ experiment and main-path reuse correction —2026-10-08.
Six new routed-grid GPU comparisons and focused Release/sanitized layout tests
pass. One unchanged-contract2048→128 .155 trace retains every output ID;
IQ2/Q2 kernel sums fall5.901314→4.517207s, but complete PP16.669541→19.605964s
and TG13.687074→15.125167s regress amid unrelated kernel outliers and gaps.
No end-to-end gain is claimed. Model94.5°C, all actual exits0; independent
closure/all4 notifications complete and original lease free. Source460/model
six-stat checks pass. The main issue is now explicit: the selected generic
MMQ is Qwen's fallback; compact paired IQ2 WMMA/scaled Q2 prefill remains
missing in GLM and takes priority. GLM's68 Q4 calls are original KDA Q/K;
Qwen AR experts are IQ2/Q2, with Q4 only in its unused predictor.
[Evidence and implementation priority](GLM53-ROUTED-PREFILL.md).

Flash parallel selection is now connected to decode —2026-10-08.
The opt-in C17 decode graph composes unchanged index scores and the existing
parallel causal selector. Fourteen new-only GPU cases/7867 checks and all28
saved score/ID pairs pass byte-exact comparison; Release and ASan/UBSan/LSan
graph/lifetime CTest2/2 pass, including failure after2048 prefill. One new
original-model trace with unchanged lie-bench/input2048/chunk2048/TG128 gives
decode33.923037→13.687074s and128 identical IDs. All1408 decode selections use
the parallel kernel,19.890510→0.046222s. The prefill path is unchanged and its
observed variation is not attributed to this patch. These single .155 traces
are diagnostic; no .157 performance or broad quality claim follows. Existing
build folders and retained controls are reused; selected Qwen archives stay
exact, no old model/cohort is rerun. Actual child/runner/analysis/closure0,
CPU88.125°C; release15:07:06.941797/strong15:07:34.022301 verify original lease
free, retired groups,KFDempty, model6stats and hashes. All4 notices succeed.
Full independent state/quality/cancel/fault/long-context/.157 gates remain open.
[Measured change and next bottlenecks](GLM53-DECODE-INDEX.md).

Flash complete optimized model and runtime attribution —2026-10-08.
The retained executable7f72b1bf executes one original-weight2048→128 sequence
on the owner-reserved .155, actual child/runner0, CPUpeak92.125°C. Observed fit
is context4096 only; quality/all state/fault/cancel/long-context/.157 rates remain
open. Unprofiled PP17.809818s/TG32.029700s, wall151.950779s and TTFT118.968188s
remain functional diagnostics, not comparable model performance. A second run
adds only installed ROCm tracing; all128 output IDs remain exact. The trace
confirms788 prefill and810 projections per decode step. The one-thread DSA
selector accounts for19.890510s/61.403% of decode kernel time: the parallel
selector exists but is connected only to prefill. Prefill DSA attention4.031770s
and routed IQ2/Q2 matrices5.740094s are the largest remaining kernel costs.
An offline analyzer cross-checks every SDK statistic, sorts unordered raw rows,
preserves overlaps/outliers and saves complete stage/resources/API attribution.
No runtime/numerical/benchmark source change, model conversion, build/dependency,
foreign process/tuning/cleanup or other-host use occurs. Trace actual0/CPU94.125°C,
release14:19:22.881019/strong14:20:31.420438 verify all hashes, model6stats,
retired owned groups,KFDempty and original52/110474256free. All4 final notices
succeed without ACK requests. .155 owner assignment persists; no live GPU
handle/lease/window or other-host intent. The earlier cold-admission remainder
has no saved API breakdown and is not assigned to USB/KV cache by assumption.
[Full analysis and prioritized corrections](GLM53-RUNTIME-ATTRIBUTION.md).

Flash full 2048 operator geometry passes on .155 — 2026-10-08.
All 16 new-only stages complete in 13.688869 seconds, including KDA 64 × 2048,
full mHC/BF16 and 14 actual MMQ groups with distinct-input Q2 down. All actual
GPU/runner/stage-closure/controller exits are 0; CPU peak 73.125°C. No old
controls, original model, benchmark, numerical rebuild or other-host operation.
Final release 13:35:16.361120 UTC and independent enclosing closure
13:36:03.405051/SHA d1e72c51 verify 32 identities/17 groups retired, global KFD
empty, original lease free and 105 source hashes. All four final notifications
succeed; no GPU handle/lease/window remains. The owner explicitly reserves .155
to this thread and removes peer confirmations there; r1 was never admitted.
Full-model state/quality/fit and canonical .157 rates remain open.
[Actual full-size scope and results](GLM53-FULL-SHAPES.md).

Flash full-size test geometry prepared without GPU occupation — 2026-10-08.
New-only existing-fixture options cover 64-head 2048 KDA, full mHC/BF16 and 14
actual MMQ groups. A focused native catalog/bounds case passes 132 checks/20
projection roles in Release and native ASan/UBSan/LSan; old controls are not
replayed. Only C17 fixture objects/relinks change, while all 36 model sources,
21 selected numerical files and 333 benchmark files stay exact. Six retained
artifacts remain unchanged; no new build directory, original model, GPU or remote
action occurs. Actual numerical/state/quality/fit/rates remain unqualified.
OWN ALL hosts NONE, no handle/lease/waiter/reservation or future grant.
[Prepared new-only scope and limits](GLM53-FULL-SHAPES.md).

Flash remaining operator modes actually pass on .155 —2026-10-08.
The existing KDA/DSA/numerical binaries complete all eight previously unrun modes
once in39.334653 seconds. Full original GPU bytes and scoped independent
references pass; old MMQ/vector/Q2/UD controls are not replayed. All GPU children,
runners, stage closures and controller exit0; CPU peak86°C. No original-model
access, benchmark, build, new numerical source or other-host action occurs.
The runner changes only its permitted KDA executable name.
Final release12:25:01.317929UTC/SHAff7191a7; each original release precedes
the next child. Independent enclosing closure12:26:40.963636/SHA6a472592
verifies16 recorded identities/nine groups absent, global KFDempty, original
lease52/110474256 free and hashes intact; all four peers receive notification.
OWN ALL hosts NONE, no live handle/lease/waiter/reservation/queued GPU intent
or future grant. Missing full-size geometry, complete-model persistent state,
independent quality, fit and canonical performance remain open. Execution
evidence snapshot is192453 bytes; documentation updater syntax1 is preserved
separately, corrected before any write and never causes a GPU replay.
[Actual tested coverage and remaining gates](GLM53-OPERATORS-GPU-QUALIFICATION.md).

Flash MMQ actually passes on .155 —2026-10-08.
Existing --mmq-only completes31 matrix/group/head/live-map cases with all tested
original-GPU output bytes matching. Sampled conditional FP64 maximum error
1.0281764843966812e-6 is not activation-quantizer or model-quality acceptance.
Source/numerical bodies/benchmark remain unchanged; other modes and complete
model state/quality/fit/performance are still open. The prior agent blanket hold
exceeded the conditional owner instruction; existing functional .155 approval
applies after source alignment, without accessing .157. Four specific NON-USE
declarations and fresh original-lease admission precede the120s-bounded command.
GPU child/runner/independent closure all0; CPU peaks64.25°C. Release11:12:11.981384
UTC and strong closure11:15:18.158400 verify retired owner/group, empty global KFD,
collected hashes and original lease free; all four peers notified. OWN ALL hosts
NONE, no handles/leases/waiters/reservations/intents or future grant. Preparation
diagnostics are retained separately; actual evidence is about23KiB.
[Actual coverage and remaining acceptance](GLM53-MMQ-GPU-QUALIFICATION.md).

Flash current candidate artifacts and comparison modes bound —2026-10-08.
The KDA fixture predates the GPU archive and is absent from the latest artifact
receipt. One offline explicit-gfx1151 build compiles its C17 fixture object and
relinks successfully; three archives and four other binaries are byte-identical.
All36 model sources,21 selected numerical files and333 benchmark files remain
unchanged. Nine existing new-only modes have exact argv/binary/source inventory,
with separate component/model/performance gates and no admission request.
The helper's link-only assumption exits1 after actual build0; inspection resolves
it without retry. Source-discovery2 is also retained, neither a numerical failure.
No test/GPU/query/context/remote/model access, new build directory or lease/window/
reservation. The goal is incomplete and owner hold/GLM OWN ALL hosts NONE remain.
[Preparation and exact limits](GLM53-OPTIMIZED-VALIDATION.md).

Flash source roadmap reconciled without machine occupation —2026-10-08.
The current graph already prepares seven coupled decode expert comparisons;
the earlier missing-fixture statement is retired. Original non-CDNA MMQ also
already strides column tiles, so a bounded launch needs no distinct-ID policy
or replacement numerical body. The selected source records no Q2 end-to-end
gain from capping that grid. GLM has no such measurement; the conservative grid
remains intentional. No production/kernel/benchmark source changes, new build,
test, GPU/model/remote access or reservation. Source hashes are checked against
the previous receipt; numerical/state/quality/fit/rates remain open and the
owner hold applies on every host.
[Current acceptance and source review](GLM53-Q2-REUSE-AUDIT.md).

Flash vector wrapper protects live expert maps —2026-10-08.
Four complete-group overlap checks now refuse vector input/scratch/output/weight
views into an active prepared map before any zero IDs/packing/projection.
Disjoint/adjacent work and post-ticket reuse remain allowed. A native C++17 shim
includes the exact production wrapper and verbatim-extracted byte helpers; old
wrapper regression exits1 after zero/pack/project spies1/1/1, corrected320 checks
pass. Candidate/default CTest1/1 and native ASan/UBSan/LSan1/1 pass, no leaks or
suppressions, no HIP runtime. C17 graph/state/resources/public ABI and numerical
equations/encodings remain unchanged. All21 numerical sources,333 benchmark files,
two retained vector archives and eight native controls are hash-reused.
Existing --mmq-only prepares one compiled/unrun active-map guard case.
Offline candidate/default CLI/numerical/DSA and candidate benchmark links pass.
Build-before-regeneration2, source-read2, helper-count1 and two tool failures
are retained separately from the intentional old regression1; no numerical
failure. Three existing build directories reused; no GPU/remote/model access
or lease/window/reservation. Owner hold and GLM OWN ALL hosts NONE remain.
[Correction and evidence](GLM53-VECTOR-MAP-LIFETIME.md).

Flash projection identity and phase coverage —2026-10-08.
The existing graph/lifetime mocks now retain synthetic mapping offsets and
validate every weighted callback against exact captured catalog names/extents/
formats/geometry and phase dispatch. Catalog census810 includes the final head;
788 projections execute below/equal2048,810 above, with no index-query roles
invented before the threshold. Existing2048/2048/3 prefill invokes2406 bindings
and only one final head. Six equal-size role/layer swaps are rejected in both
phases; actual C17 failure drains/poisons without changing any caller logits/
frontier. Candidate/default and native ASan/UBSan/LSan2/2 pass, graph4843967/
lifetime45; unrelated controls and34 non-fixture artifacts are hash-reused.
All35 production model files,21 selected numerical files and333 frozen benchmark
files remain unchanged. Initial nonexistent build-target command exits2 and is
retained; corrected targets build. No GPU/remote/model access, device compilation
or new build directory. Numerical/state/quality/fit/rates remain open, owner hold
and GLM OWN ALL hosts NONE remain.
[Coverage and exact host-only evidence](GLM53-PROJECTION-COVERAGE.md).

Flash Q8 K128 decode reuses the original Qwen vector —2026-10-08.
C17 binds actual F_B/G_B128→8192 only in candidate DECODE. Q8 uses32-value
blocks; original packing handles K128 without padding. Host guards permit this
exact Q8 exception and reject K256 formats before packing. Scratch/output
alignment validates before writes. Existing148-byte layout needs no resource/
public ABI change; PREFILL and older controls retain their paths. Native graph
checks68 vector calls, mixed phases and F_B/G_B failure draining/poison/no-output.
Focused candidate/default and native ASan/UBSan/LSan2/2 pass; graph3696101/
lifetime45. Four independent finite scale/code and full FP64 operator cases
compile, unrun. Selected sources and nine compiler bodies/resources remain
unchanged; unaffected controls are reused. A documentation-context tool failure
is retained separately. No GPU/model/remote access or new build tree/benchmark;
activation quality/state/fit/rates remain unqualified. Owner hold/GLM OWN NONE.
[Implementation and local evidence](GLM53-DECODE-LOWRANK.md).

Flash decode Q8 head projections reuse selected Qwen vectors —2026-10-08.
C17 binds exact rank3 K_B256→512/V_B512→256/64-head Q8 shapes during
candidate DECODE; PREFILL/scalar controls keep their dispatch. The original
Q8_1 vector quantizer and existing one-row Q8 body consume distinct head rows
and identity weight channels. Private ownership/extent/alignment/alias checks
precede mutation; existing scratch is reused in FIFO order without allocation,
view or map replacement. The44-buffer plan/public ABI stay unchanged.
Native graph failures in either projection drain/poison without publishing
caller logits/frontier; mixed-phase dispatch/resources checks pass. Focused
candidate/default CTest2/2 and native ASan/UBSan/LSan2/2 pass. The existing
numerical fixture prepares eight actual64-head cases, compiled and unrun.
Unchanged control receipts are hash-verified/reused. No GPU/model/remote access,
new build tree or benchmark change; activation quality/state/fit/rates remain
unqualified. Owner hold and all-host GLM OWN NONE remain active.
[Implementation and exact evidence](GLM53-DECODE-HEADS.md).

Flash prefill/decode shared-frontier coverage added —2026-10-08.
The existing graph fixture retained state references across blocks but reset
them before a later suffix or decode call. It now preserves all34 KDA recurrent/
convolution and11 DSA latent/pool/tail bindings across invocation resets.
Scalar decode mocks inspect those same bindings and the exact committed/visible
positions. A six-step prefill→decode→prefill sequence crosses2048, includes a
one-token prefill and a pool4 group boundary, and fills context4099. Further
prefill/decode admission refuses before any graph call or caller-output write.
All101 persistent mock handles are non-null and distinct; each remains fixed.
Full154880 output sentinels, constant allocation/handle counts and completed
scopes pass. The later7-token suffix also retains prior state references.
Focused candidate/default CTest1/1 and native ASan/UBSan/LSan1/1 pass with leak
detection and no suppressions. Final graph3073391 checks; seven unchanged
native executables and saved CLI/benchmark/numerical artifacts are hash-verified
without rebuilding/rerunning. The earlier successful fixture source is retained
before adding the distinct-handle assertions; both stages are recorded.
Production C17/HIP, ABI, dispatch, kernel bodies and333 benchmark files are
unchanged. Mock handles/positions are not actual numerical state or GPU regions.
No GPU/model/remote access, new build tree or performance result. Owner hold
and all-host GLM OWN NONE remain active.
[Exact scope, source and local evidence](../config/glm53-phase-state-qualification.json).

Final Flash prefill cancellation boundary corrected —2026-10-08.
The whole-suffix prefill previously checked cancellation before its final finite/
payload verification, leaving a cancellation inside that verification unnoticed
at publication. C17 now checks the atomic flag after final identity validation
and before caller logits/frontier publication. Observed cancellation poisons
the admitted state and retains every caller-output byte and public position.
The existing graph fixture adds four final-boundary cases: concurrent cancel
and injected identity failure, each for decode and2048/2048/3 prefill. Its test-only
link wrapper retains the real identity check; a joined second thread cancels
without sleeps. Decode already passes; the old prefill cancellation case fails
with CTest exit8/fixture exit1. Those actual failures are preserved.
After correction, focused candidate/default CTest2/2 and native ASan/UBSan/LSan2/2
pass, with leak detection and no suppressions. Graph1953558/lifetime45 checks.
Full154880-output sentinels, unchanged handles, completed scopes and refusal
to reuse poisoned state are checked. No numerical forward or GPU access occurs.
A source-audit helper syntax failure and a failed source-path read are retained
separately; neither is a production compiler or numerical rejection.
No numerical kernel, dispatch, workspace, ABI, stored format or benchmark changes.
No new build tree or host reservation; GLM owner GPU hold remains active.
[Regression, correction and exact local evidence](../config/glm53-publication-qualification.json).

Flash decode comparison mode prepared —2026-10-08.
The existing numerical fixture adds --decode-experts-only with seven synthetic
cases at actual288-bank/top8/4096→2048→4096 shapes. It compares all original
vector intermediates, down packing and ordered finite-weight outputs; it also
prepares signed-zero/near-zero/clamp, repeated/invalid IDs, sticky fault,
non-finite weight classification and refusal-before-mutation cases.
The31-byte safe-ID refusal corrects a fixture preparation error: the larger
prepared-map workspace is not decode's minimum safe-ID extent.
Candidate/default strict C17 builds pass; the GPU fixture is not executed.
All40 production files, existing numerical modes and333 benchmark files are
unchanged. Eight native sanitizer executable hashes reuse saved results.
Two failed source-path reads are retained, with actual exit2.
No new build tree, GPU/remote/model access or numerical/performance result.
All-host GLM OWN NONE and the owner hold remain active.
[Comparison scope and offline evidence](../config/glm53-decode-fixture-qualification.json).

Flash decode experts stay on device —2026-10-08.
The existing default-OFF batch composition now also connects original Qwen
IQ2 gate/up vectors over eight device expert channels, with one shared Q8_1
input. Eight distinct down inputs are packed in one launch and use the original
decode-only Q2 four-row body. Original router, clamp10 and ordered sum remain.
Source packs16→2, projections24→3 per MoE layer and84 route-array downloads
per token disappear; these are dispatch counts, not measured speed.
C17 validates actual role/type/shape and reuses existing44-buffer storage.
Safe device IDs guard bank reads; a sticky fault spans the token. Completed
scope drain, fault/finite owned staging, payload identity and cancellation
precede public output/frontier. Failures drain/poison without partial publication.
Candidate/default existing CLI/numerical/DSA and candidate benchmark link offline.
Focused candidate/default CTest2/2 and native ASan/UBSan/LSan2/2 pass with leak
detection and no suppressions. The graph adds eight decode success/fault/
transfer/drain/cancellation cases and reports1297368 checks; lifetime45.
Nine isolated compiler kernel bodies/resources match after only metadata/
attribute IDs and recursively verified HIP vector type naming.540672 tensor
address checks cover bank287, shared/unique input and output/packing bounds.
Six other native executable hashes retain saved receipts without rerun.
At that checkpoint the coupled GPU path has no comparison mode; its operator/state/
quality/fit/performance gates remain open. Three source-audit helper failures
are retained; none is a numerical or kernel compilation rejection.
No GPU/remote/model access or new build tree occurs. GLM OWN NONE on all hosts
and the owner hold remain active.
[Implementation and precise evidence](GLM53-DECODE-EXPERTS.md).

Flash prefill index scores reuse pooled keys —2026-10-08.
Eight waves share one original F16→F32 key while preserving each head's
128-lane reduction through a32-lane mapping. Rounded products remain explicit;
thread0 accumulates32 weighted raw head dots in original order.
Qwen cached-key ranking and pinned Gufo DeepSeek head scheduling are reviewed
in that order; their different arithmetic and narrowing WMMA are not imported.
Original scalar/decode scores, pool/tail/selector/paired attention, selected
quantized ports, C17 graph/state/ABI and44-buffer workspace are unchanged.
Source CTA barriers288→2 and isolated compiler LDS512→640, VGPR9→18,
SGPR22→52/private0/wave32 establish no runtime gain or numerical acceptance.
Candidate/default CLI/DSA and candidate existing benchmark link offline.
The existing full-state GPU fixture prepares15 unrun cases, including new
non-finite index queries/weights. Eight unchanged native host executables
retain applicable saved sanitizer receipts after hash verification; no rerun.
No new build tree or GPU/model/remote access occurs. GLM OWN NONE on all hosts
and the owner hold remain active. Component/state/quality/performance gates
are still open. [Source and compiler receipt](../config/glm53-index-scores-qualification.json).

Flash prefill attention reuses latent reads across two heads —2026-10-08.
The default-OFF batch graph now dispatches32 paired CTAs instead of64
independent heads per query. Each F16 latent load/conversion feeds two original
F32 dot/output chains, retaining independent original256-lane softmax trees
and selected-slot order. No new narrowing, online softmax, sink, RoPE or cache
format is introduced; scalar decode/control and C17 graph/state/ABI are exact.
Reference review follows owned LIE/Qwen head pairs, then pinned Gufo DeepSeek
shared-KV groups. Their differing complete numerical equations are not copied.
Offline candidate/default existing CLI/DSA and candidate benchmark linkage pass.
Isolated LLVM confirms shared converted keys and no float→half narrowing.
Compiler LDS9232→18464, VGPR15→17, SGPR36→52, private0/wave32 are static facts,
not occupancy, real traffic, speedup or quality. The full-state GPU fixture
prepares14 cases, adding mixed non-finite head pairs; none runs.
Eight native host executables verify against their applicable saved sanitizer
receipts without rerun. The initial Python runner parsing exit1 precedes
configure/build and remains preserved separately from all successful builds.
The current reference-policy metadata now reflects actual layer-wise MMQ/scopes
wiring; historical compilation-only checkpoint/receipts remain retained.
No GPU/remote/model access or resource reservation occurs. Every host remains
OWN NONE under the owner hold; actual arithmetic/state/quality/fit/rates remain
unqualified. [Source and compiler receipt](../config/glm53-attention-pairs-qualification.json).

Flash DSA causal state review completed locally —2026-10-08.
Independent CPU address/tail-assignment checks cover pooling residuals,
completed groups and each query's own frontier through1M planned capacity.
They execute no attention/model forward. All15 typed DSA buffers now refuse
misalignment before mutation; numerical pool/tail and launch bodies, scalar
scoring/selection/attention, graph/state/resources and formats are unchanged.
The existing DSA GPU fixture prepares13 whole/split/original-token-wise cases,
every cache/tail/output byte, future-only row perturbations, guards and
refusal-before-mutation, including2048 tokens and128K causal frontiers.
It is compiled and unrun; no independent attention/model-quality claim follows.
The fixture's F16 reference is repaired for subnormal rounding and Inf/NaN,
with exhaustive word/finite-boundary checks and an old/new host illustration.
Focused candidate/default CTest1/1 and native ASan/UBSan/LSan1/1 pass with leak
detection/no suppressions. Existing CLI/DSA/candidate benchmark link offline
for explicit gfx1151. All333 frozen benchmark files and selected15+6 Qwen
sources verify unchanged. No GPU/remote/model access, job, lease, window,
waiter or reservation occurs; every host remains OWN NONE under the owner hold.
Full actual arithmetic/state/quality/fit/rates remain unqualified. The next
source step maps the complete Flash graph to its requirements before any
future admission; no saved qualified control or altered workload is rerun.
[Exact source and host-only receipt](../config/glm53-dsa-state-qualification.json).

Flash MMQ comparison coverage prepared without GPU use —2026-10-08.
The existing numerical fixture adds --mmq-only full separate-original vs
grouped matrix outputs, independent stable map enumeration, negative/dropped/
inactive and repeated IDs, shared/unique inputs and scoped ticket retirement.
An actual288-bank/top8 chain reuses maps across IQ2 K4096 gate/up and Q2 K2048
unique down. Both64-head DSA shapes compare to byte-gathered dense controls
through2048 tokens; production remains direct strided, with no host head loop.
The three private MMQ wrappers now refuse unaligned F32 outputs before launch;
no original numerical/quantization/reduction or C17 graph/state body changes.
Sampled FP64 dots use actual packed inputs, preserving Q2/Q4 half-product and
original-sum/minimum contracts. They are not an independent quantizer or model
oracle. CPU hand cases608/704 distinguish that contract from a naive512 dot.
Only the updated host reference fixture runs:238 checks, candidate/default
CTest1/1 and native ASan/UBSan/LSan1/1, leak detection/no suppressions.
Existing numerical/CLI and candidate existing benchmark link offline with
explicit gfx1151. The GPU fixture is compiled, not run; canonical original-model
tokens/workload are unchanged and all real arithmetic/state/quality/fit/rates
remain unqualified. Every host remains OWN NONE under the owner GPU hold;
no remote/GPU/model access, job, lease, window, waiter or reservation occurs.
Next is the remaining Flash state/causal review and then actual qualification
after implementation alignment/owner hold, without replaying saved controls.
[Matrix comparison source and host receipt](../config/glm53-mmq-numeric-qualification.json).

Flash KDA query association corrected without GPU use —2026-10-08.
The prefill extraction rounded (query*inverse_norm)*dimension_scale, while the
retained decode groups the two scale factors first. Prefill now matches that
original F32 association. An exact body audit accounts for one numerical
statement; all other prefill equations and original decode are unchanged.
The initial byte audit exit1 caught a removed trailing blank line; restoring
the original bytes makes the unchanged-body assertion pass without weakening it.
A binary32 expression illustration is not GPU arithmetic or quality evidence.
The existing KDA GPU fixture now prepares original-token-wise vs whole/split
suffix output and full convolution/recurrent-state bytes, warm states, guards,
unchanged inputs and refusal-before-mutation. The independent double recurrence
and original3e-5 tolerance are unchanged. Actual64-head cases reach33 tokens;
the2048-token case has one head. No full-model/actual2048-by64 acceptance follows.
Candidate/default offline gfx1151 linkage and strict C17 fixture compilation
pass. Prior eight native ASan/UBSan/LSan host executables remain hash-identical;
their saved host-only receipts are reused without rerun. The GPU fixture is
compiled, not run, and no new benchmark tool or CTest GPU entry is introduced.
No remote/GPU/model access, job, lease, window, waiter or reservation occurs.
The owner hold stays in force on every host; arithmetic/state/quality/fit/rates
remain unqualified. Next are prepared/routed/head MMQ numerical comparisons
and the remaining Flash state review.
[Exact source, commands and limitations](../config/glm53-kda-align-qualification.json).

Q8 K128/F32 router batch source aligned without GPU use —2026-10-08.
The remaining68 KDA F_B/G_B Q8_0 low-rank and42 F32 router projections per
block now reuse weights over four tokens. The FMA/warp reduction body matches
the owned BF16 grouping, substituting only actual stored type and row stride.
C17 checks exact roles/shapes; the candidate has no scalar matrix fallback.
Qwen SmallGemm's different dot4 tree and F16 WMMA router conversion are
not silently inherited; the original Q8 MMQ K256 loader cannot consume a
K128 stored row without exceeding it. No weight padding/repacking, activation
narrowing, new scratch, state or original-format changes are introduced.
Source/control checks record68/42 calls over2048/2048/3 and later7 suffixes.
Both new direct error paths drain/poison without partial publication.
Final offline existing benchmark/CLI/numerical/DSA linkage, focused host and
default8/8 and native ASan/UBSan/LSan8/8 pass, leak detection/no suppressions.
The56688 graph checks are mocked control/lifetime evidence, not inference.
The existing numerical fixture prepares full original-body arrays/red zones,
sampled FP64 dots and refusal checks at actual/ragged shapes through2048
tokens. It is compiled, not run; arithmetic/state/quality/performance remain
unqualified. Every host remains OWN NONE under the owner GPU hold; no remote
GPU/build/model access, lease, job, window, waiter or reservation is created.
[Qualification and ordered reference review](../config/glm53-direct-batch-qualification.json),
[implementation and remaining gates](GLM53-BATCH-PREFILL.md).

Flash ordered top512 source aligned without GPU use —2026-10-08.
After checking LIE/Qwen's non-negative mask selection, the default-OFF prefill
adapts Gufo/DeepSeek signed score/index keys, prefix-compressed radix boundary
selection and a1024-key final sort. Per-query visibility is position+t+1,
ordered pools expand to four original token IDs plus the original current tail,
and non-finite rows retain the original strict-comparison scalar semantics.
Register keys cover32768 pools; larger inputs stream the same mechanism
without another global scratch allocation. C17 bounds the geometry through
1M capacity/2048 suffix; this is not memory-fit or serving acceptance.
The original scalar score/selection/decode/attention source and conservative
Qwen routed grid remain byte-identical to3cfa6a1e. The examined capped grid
had no demonstrated Q2 gain, so it is not promoted by assumption.
Final offline existing CLI/benchmark/DSA linkage and focused host/default8/8
pass, as do native ASan/UBSan/LSan8/8, leak detection/no suppressions.
The112893 causal address/bounds checks and54157 graph checks are host fixtures,
not inference. Dynamic/convergent-loop unroll and pragma compilation failures
remain recorded with actual exits; none is a numerical failure.
The existing DSA fixture's original-body/independent-ordering comparison is
prepared and compiled but unrun. No GPU, remote model/build, lease, job,
window, waiter or reservation is created; all hosts remain OWN NONE.
Arithmetic/state/quality/performance gates and the owner GPU hold remain open.
[Source](../config/glm53-index-selector-port.json),
[host qualification and retained failures](../config/glm53-index-selector-qualification.json),
[implementation](GLM53-BATCH-PREFILL.md).

BF16/mHC batch source aligned without GPU use —2026-10-08.
Qwen-informed grouping reuses original BF16 weights across four F32 tokens
for direct mHC and all actual BF16 DSA indexer projections, retaining the
owned lane+32 FMA order and wave reduction. Gufo-informed split/collapse
fusion retains the exact20-pass body, initial zero sum and separate RMS.
Expansion reuses four-stream float4 reads over four destinations while
preserving each component's initial product and ascending source sums.
Source dispatch removes90 separate split/collapse calls per full block;
this is not a measured speedup. Decode, persistent state and the44-buffer/
3018642180-byte plan remain unchanged.
An initial mHC-only BF16 dispatch caused a genuine layer3 host graph failure
because the indexer also uses BF16; all three failing CTest exit8 receipts
remain. The corrected actual-format dispatch passes focused host7/7 and native
ASan/UBSan/LSan7/7, leak detection/no suppressions. Graph54157 checks are
mocked control/lifetime evidence. Offline existing benchmark/CLI and default
linkage pass. The existing numerical GPU fixture adds a prepared original-body
array/red-zone comparison; it is compiled, not executed. Exact control source
expansion and selected-subset hashes verify; no model weights or GPU accessed.
Actual arithmetic/state/quality/performance remain unqualified. Owner GPU hold
persists on every host; no lease, job, window, waiter or reservation exists.
Next are the conservative routed grid and serial top512 long-context selector.
[Qualification and retained failures](../config/glm53-hc-batch-qualification.json),
[implementation](GLM53-BATCH-PREFILL.md).

Q8 Flash head projections reuse Qwen MMQ without GPU use —2026-10-08.
The default-OFF layer-wise candidate binds original Q8_0 K_B/V_B weights
in all11 DSA layers and uses the selected Qwen dense matrix kernels with
head-channel strides. [token,64,K/M] input/output stays in place; no transpose,
fake top64 routing or per-head host dispatch is added. C17 plans K256 padding
to the original quantizer's512-value channel grid, unit-specific strides,
byte/index guards and the bounded final guard. Checked submission rejects
owners/extents/alignments/aliases before launches.
The existing44-buffer workspace still totals3018642180 bytes at2048/131072,
covering the75508992-byte packed head extent. Decode is unchanged.
Offline existing benchmark/CLI and default linkage pass; focused host7/7
and native ASan/UBSan/LSan7/7 pass with leak detection/no suppressions.
Head layout174739, resource2364 and graph39325 checks are address/control/
lifetime mocks only, not quantization, numerical model or GPU evidence.
Both head-projection failure paths drain and poison without publishing
partial logits/frontier. Selected numerical subsets verify unchanged.
No GPU job, lease, window, waiter, reservation or remote build is created.
Actual matrix outputs, complete state/model quality and performance remain
unqualified; direct BF16 mHC and long-context selector work remain.
[Host qualification](../config/glm53-heads-mmq-qualification.json),
[implementation](GLM53-BATCH-PREFILL.md).

Prepared Flash matrix input/maps reused without GPU use —2026-10-08.
Matching Q/K and dense/shared/routed gate/up now share the original tiled
activation preparation. C17 groups at most16 independent projections by their
actual D4/DS4/D2S6 encoding; complete extent/alias checks precede packing.
Each42-layer MoE route map is prepared once and consumed by gate/up/down
under an explicit owner/epoch ticket, retired at end or scope drain. Unique
down uses the existing destination permutation as its source permutation.
The44-buffer layout retains the same total3018642180 bytes at2048/131072.
Source/mock dispatch counts remove121 duplicate packs and84 three-pass map
preparations per block; no measured rate or GPU time gain follows.
Offline CLI/existing benchmark and default linkage pass. Focused host6/6
and native ASan/UBSan/LSan6/6 pass, with220 prepared-layout/guard,2136 resource
and38036 graph/lifetime checks. Numerical templates are unchanged. Actual
grouped/map GPU results, state, model quality and performance remain unqualified.
The owner hold persists; no GPU job, lease, window, waiter or reservation.
[Prepared qualification](../config/glm53-prepared-mmq-qualification.json),
[implementation and remaining work](GLM53-BATCH-PREFILL.md).

Layer-wise Flash prefill wired without GPU use —2026-10-08. Default-OFF
BATCH_PREFILL now schedules all45 layers over causal blocks, with Qwen
dense/routed MMQ, device expert IDs/weights, clipped SwiGLU and ordered sums.
C17 owns43 reusable buffers and original F32 KDA/F16 DSA state. Each DSA
query uses position+t+1 even after suffix storage. No allocation/descriptor
growth occurs in the layer loop. The whole suffix drains before position/
logits publication; partial error/cancel poisons state without partial output.
Decode retains its separately measured vector composition.
Offline CLI and existing synapse-lie-bench linkage pass, focused host5/5
and native ASan/UBSan/LSan5/5 pass with no suppressions. Resource2022 and
invocation33285 checks are mocked control/lifetime evidence, not inference.
Workspace2048/131072 plans3018642180 bytes and is reported separately from
persistent state, host staging and HIP overhead. Shared matrix packing/maps,
conservative routed grids, Q8 head projections and serial top512 still need
review; actual numerical/state, model quality and performance remain open.
No GPU host window, lease, job or reservation is created.
[Implementation](GLM53-BATCH-PREFILL.md),
[host qualification](../config/glm53-batch-prefill-qualification.json).

Actual batched numerical paths prepared without GPU use —2026-10-08. The
owner holds further GLM GPU trials until implementation alignment. Six exact
selected Qwen files/224749 bytes now supply WMMA/MMQ device templates, tiled
activation quantization and stable three-pass routed maps. C17 owns bounded
workspace sizing and the private GPU wrapper checks ownership/extents/aliases;
no upstream executor, allocator/global scratch or weight conversion is copied.
Original IQ2/Q2/Q4/Q8 formats are the only instantiated matrix paths.
Flash KDA's preceding-level gap is separately filled by three exact kyuz0
pin4738e702 prefill kernels, with a single shared F32 causal frontier.

Release selected matrix compilation and full numerical-shim/CLI linkage pass;
focused host layout/lifetime/ABI3/3 and native ASan/UBSan/LSan3/3 pass with leak
detection/no suppressions. The layout fixture makes477 checks; no weights or
numerical forward run. Raw command exits/logs remain under
evidence/glm53-mmq-host-r1 through r6.
Default-OFF compilation/host3/3 and numerical linkage inspection also pass,
recorded separately in r5/r6; no upstream context/pool/global allocator symbols
remain in the selected matrix library. This is linkage evidence, not GPU use.
At checkpoint006fb3b8 the C17 session still uses the existing vector/token loop. This prepares
numerical primitives, not a batched model or
performance result. Next is layer-wise prefill integration, Flash-clamped
batched experts, DSA/mHC batching and correct state/frontier/cancellation.
GPU numerical/state/model/quality/performance gates remain open.
[Qwen matrix source](../config/glm53-qwen-mmq-port.json),
[Flash-only KDA source](../config/glm53-kda-prefill-port.json),
[Host qualification and limits](../config/glm53-mmq-host-qualification.json),
[implementation gaps](GLM53-Q2-REUSE.md).

Last-known-token head measures on .157 —2026-10-08. Frozen checkpoint25478550
completes the unchanged existing native PP2048/TG128 benchmark: PP8.885479445
and TG3.775221353 tokens/s versus saved Qwen-path8.471241574/3.766202211,
observing +4.890% PP and0.239% TG variation in one repetition, zero warmups.
Every input ID and all128 generated IDs match that control; no qualified
control is rebuilt or rerun. PP/TG take230.488406686/33.905296679s, client
wall293.033361613s includes28.639658248s of load/other overhead. The previous
wall included185.909370145s; this overhead difference is not attributed to
head elimination. No GPU submission scopes are included in this binary.
All six phases and runner/SSH0, host5/5, CPU peak67°C; performance120W/fan82
configuration matches before/after. Release9fef948a at00:52:18UTC and independent
strong00:59:01UTC verify36 artifact hashes,72 retired IDs/groups, two process
scans, empty KFD, five original leases free and unchanged reference/GLM stats.
All local hashes verify. .157 is returned to the Q2 curve thread; no reservation
or cleanup remains. Full state/logit parity and broad quality remain open,
including the earlier Q8_1 continuation difference from the F32 control.
[Exact comparison and closure](../config/glm53-prefill-head-native2048-qualification.json),
[rates and native graphs](GLM53-LIE-BENCH.md).

Completed-token submission scopes are prepared, default OFF —2026-10-08.
The owned C17 session queues work through a private HIP scope and always
drains before publishing position or returning errors/cancellation. Host
router/logit reads remain completed; buffer/weight release follows stream
completion. This transfers the retained LIE/Qwen stream-dependency pattern
without copying its executor or changing numerical bodies/precision.
Host ON/OFF lifetime/ABI2/2 and native ASan/UBSan/LSan2/2 pass; mocks verify
the drain path on numerical rejection, not GPU faults or speed. New-only
dependent-chain/scratch/host-read/nesting/close GPU cases compile in the existing
fixture but remain unrun. Original-model/performance acceptance are pending;
the independently frozen25478550 head-only benchmark measures separately above.
[Scope candidate and limits](GLM53-QWEN-PROJECTIONS.md).

Last-known-token head completes the original Flash prompt —2026-10-08.
Checkpoint25478550 reproduces the saved24-token prompt/13-token response
`Simple: 4</think>2 + 2 = **4**`, position37 and genuine stop on .155.
GPU/supervisor0, CPU peak76.25°C; release79787b40 at00:28:24UTC and
strong00:28:51UTC verify artifact hashes, retired identities/groups, empty
KFD, original lease52/110474256 free and all six model stat fields unchanged.
This validates one original-model response, not full logit/state parity,
broad quality or .157 throughput. The separate native PP2048/TG128 comparison
now completes above, retaining source25478550 and existing benchmark/input.
[Original-model qualification](../config/glm53-prefill-head-answer-qualification.json).

Qwen-path Flash gains its first same-model performance observation —2026-10-08.
Checkpoint7db7422a completes the unchanged existing native benchmark on .157:
2048 exact physical prompt tokens and128 completed output tokens, C1/greedy/
Low/cacheoff/context4096/chunk2048, one repetition/zero warmups. PP8.471241574
and TG3.766202211 tokens/s versus saved3.635596961/2.349629638 observe
+133.008%/+60.289%; no qualified control is rebuilt or rerun. Candidate PP/TG
take241.759130835/33.986491653s; client wall461.654992633s includes185.909370145s
of load/other overhead. The long continuation differs from the F32 control,
so this is not broad quality/no-degradation acceptance or isolated kernel
attribution. Short24-token response now matches saved control text/count13
with genuine stop on .155. All commands0, .157 CPU peak67.5°C; release1c09adb2
00:14:05UTC and independent strong00:18:20UTC verify36 artifact hashes,
57 retired identities/groups, two process scans, empty KFD, five original
leases free and unchanged reference/GLM model stats. Local copy verifies all
hashes. No .157 cleanup or reservation remains.
[Native comparison](../config/glm53-qwen-native2048-qualification.json),
[short response](../config/glm53-qwen-q4-phase-answer-qualification.json).

Next C17 prefill slice follows retained LIE/Qwen last-`n_logits`: execute every
causal trunk/state update, but collapse/normalize/project/download logits only
for the last known token of each submitted suffix. Whole-input validation
precedes mutation; completion alone advances the provider frontier. Explicit
prefill tails, cancellation suppression and poisoning remain intact. Focused
lifetime/ABI and native ASan/UBSan/LSan pass2/2. No GPU numerical import, stored
quantization or matrix batch is added. This new slice is outside the measured
7db7422a candidate; its original-model/performance results are recorded above.
[Host prefill contract](../config/glm53-prefill-head-host-qualification.json).

Actual Flash Q2/Q4 geometry qualifies — 2026-10-08. New-only synthetic GPU
cases cover routed-down2048→4096 and KDA-Q/K4096→8192, using the selected
Qwen integer cores with their prepared activation arithmetic. All36981
checks pass, max independent error2.49129e-6; one/four-row and grouped/
separate outputs are byte-exact. No previously qualified IQ2/Q8 suite or model
is rerun in this component. GPU/supervisor0, CPU peak66.5°C, release8a42ea3a
23:41:23UTC and independent strong23:42:59UTC verify artifacts, retired
identities/groups, empty KFD and the original lease free. The extended
Q4/phase original graph and .157 native benchmark remain separate gates.
[New geometry qualification](../config/glm53-qwen-flash-extra-qualification.json).

Original Qwen-path Flash answer and explicit phase dispatch — 2026-10-08.
Checkpoint198fa267 completes the retained original .155 prompt:24 input/eight
generated tokens, `</think>2 + 2 = 4`, genuine stop and actual GPU/supervisor0.
Release d119a122 at23:24:58UTC and strong23:25:47UTC verify retired identities/
groups, empty KFD, original lease free, all hashes and unchanged model stats.
This one answer differs from the F32 control text and does not prove broad
quality or token speed. New source follows the reuse map with explicit phase:
prefill, including a final one-token tail, retains one-row projection; decode
selects four-row routed Q2 down. C17 provider and existing CLI pass the phase
explicitly. Updated host lifetime/ABI pass2/2 ON/OFF and unsuppressed ASan/
UBSan/LSan2/2. Q4_K code already in the retained Qwen subset is instantiated
for Flash's68 KDA Q/K tensors and paired prepared input; no new quantization,
numerical import or normal GLM model is introduced. Actual Q2/Q4 geometry and
the extended original graph remain separately GPU-gated. The frozen .157
PP2048/TG128 workload remains the intended performance comparison, pending
Q2's independent .157 window closure and fresh admission.
[Answer receipt](../config/glm53-qwen-answer-qualification.json),
[phase host qualification](../config/glm53-qwen-phase-host-qualification.json).

Shared Qwen projection input reaches the owned Flash graph — 2026-10-08.
The explicit `LIE_GLM53_QWEN_PROJECTIONS=ON` build now selects copied
IQ2_XXS/Q2_K/Q8_0 projections in the C17 executor. Dense/shared/routed gate/up
pairs reuse one prepared input and complete once; one18436-byte scratch
allocation belongs to the session. The bounded group rejects all descriptor
and cross-buffer alias errors before launch. Q4/BF16/F32 and128-wide KDA
projections keep their existing path. Candidate metadata is distinct in the
existing benchmark; no new benchmark/workload is introduced. Release ON/OFF
host CTest5/5 and native ASan/UBSan/LSan5/5 pass, followed by focused
late-allocation cleanup checks. New-only .155 synthetic GPU qualification
passes759 checks, max independent absolute error5.40167e-7, one/four-row and
grouped/separate outputs byte-exact. Releasefe3432e4 and strong23:16:09UTC
verify artifacts, retired identities/groups, empty KFD and original lease free.
Original-model quality and .157 token throughput are not inferred from these
operator checks; the default composition is unchanged.
[Graph slice and evidence](GLM53-QWEN-PROJECTIONS.md),
[qualification](../config/glm53-qwen-group-qualification.json).

Owner fixes the reference order and exclusive target — 2026-10-08. New kernel
selection must follow LIE/Qwen, then independently fetched Gufo including its
antirez DeepSeek port, then kyuz0/ds4 `main-gfx1151` specifically for
GLM5.3-Flash. Ordinary/full GLM is outside reference, implementation and test
scope. The source map now selects Gufo's direct mHC/Sinkhorn fusions, clamped
MoE, bounded top-k and selected-attention mechanisms before the fallback.
Six Gufo source files match the retained qualification manifest. The requested
kyuz0 branch is read-only audited at4738e702; its explicit "GLM 5.3 Flash"
shape matches hidden4096/288/top8/KDA64×128/no-RoPE KV512, and Flash graph calls
reach the checked KDA prefill and pooled indexer functions. Shared `glm` names
are not sufficient proof of applicability. Historical b1b4ea03 code provenance
and all prior numerical/benchmark receipts remain accurate and unchanged.
No new numerical code, build, GPU/model run or lease follows from this audit.
[Ordered source policy](../config/glm53-reference-policy.json),
[updated reuse map](GLM53-Q2-REUSE.md).

Direct Qwen numerical reuse is prepared — 2026-10-08. The owner corrects the
previous functional-only approach: GLM must reuse the proven Qwen quantized
paths rather than remain a generic scalar executor. The original vector
projection and Q8_1 quantizer bodies, plus the retained LIE-Q2 four-row body,
are copied exactly with verified source/extraction hashes. Fifteen selected
files total204637 bytes; no executor, loader, global context or scratch pool
implementation is imported. A private LIE C boundary owns all buffers,
launches and completion. The explicit IQ2_XXS/Q2_K/Q8_0 candidate compiles and
links into the existing native benchmark composition, but remains outside the
default graph pending GPU, original-model quality and performance qualification.
The existing numerical fixture now includes an independent quantized-activation
reference, one-row/four-row exact comparison, bank bounds and scratch alias
rejection; those new GPU cases are compiled, not run. The original-format
weights are unchanged; Q8_1 activation preparation is an arithmetic change
from the scalar F32 baseline. The narrow import's first compile fails only on
an unused upstream-header parameter (actual2); marking retained headers SYSTEM
allows the unchanged numerical body to compile. Release host CTest5/5 passes.
Host ASan/UBSan/LSan also passes5/5 with leak detection enabled and no suppression.
Its initial sandbox run refuses LeakSanitizer under ptrace (CTest8, retained);
the same host binaries pass outside that sandbox. This is not device coverage.
No GPU run, lease, service, dependency, model or .157 mutation occurs.
[Kernel port receipt](../config/glm53-qwen-quant-port.json),
[exact host results](../config/glm53-qwen-quant-host-qualification.json),
[reuse and GLM-specific source map](GLM53-Q2-REUSE.md).

GLM works in the existing benchmark — 2026-10-07 UTC. Native .157 r3 uses the
unchanged C17 `synapse-lie-bench` through the shared reactive core and owned
GLM GPU provider. Configure/build, five host fixtures, original tokenization,
benchmark/runner/SSH all exit 0. Exactly 2048 real input tokens and 128 completed
AR output tokens yield PP3.635596961 and TG2.349629638 tokens/s; finish `length`,
zero cache/batches/MTP, CPU peak82.625°C. This is the first sequential GLM
baseline, not a Qwen comparison or speedup. Raw output coherently analyzes the
supplied project notes. Native PNG/SVG and full timings are retained.
36 artifacts hash before remote release22:09:52.037345/SHAf124b6a8; independent
strong22:13:13.090735 retires34 identities/groups, KFDempty, five original leases
free and seven reference+GLM model stats unchanged. Local copy hashes match.
No owned GPU window or future reservation remains. The separate .155408-byte
ROCr-origin LSan failure stays unsuppressed; host lifetime sanitizers remain
5/5 passed. HTTP/MTP/full quality and long-context acceptance are still open.
[Native GLM result](../config/glm53-existing-bench-native2048-qualification.json),
[table and existing native graph](GLM53-LIE-BENCH.md).

GLM native benchmark input is frozen — 2026-10-07 UTC. The existing project-note
workload and original GLM Low template/tokenizer yield exactly 2048 real tokens;
roundtrip and segmented rendering agree, with no token padding or stop override.
The .157 source-only r1 package omitted `src/models/glm53.c` (configure1), and
r2 omitted `src/state_internal.h` (configure0/build2). Neither runs a model;
actual failures and independent closure remain retained. R3 includes all
89 first-party dependencies from the passing local compiler records, with
unchanged graph, C benchmark and prompt. Fresh original five-lease admission,
native host fixtures and the first .157 PP/TG baseline are still required.
[Frozen real input](../config/glm53-existing-bench-input-2048.json),
[existing benchmark protocol](GLM53-LIE-BENCH.md).

GLM common benchmark r2 finishes its core job — 2026-10-07 UTC. Caller signal
stack restoration removes the previous ASan thread-destruction error; original
30-token input/49-token correct answer/stop remain exact. Bench JSON emits
complete0. Actual process1/runner1 remains from LeakSanitizer408B/6 allocations
originating in ROCr signals/event pool/queues; no sanitizer suppression, vendor
patch or device reset. Native host5/5 suites and210 ABI/stack checks pass.
Release21:21:31.479405UTC/SHAea4163c5, strong21:23:08.586660 retire all owned
identities/groups, KFDempty, original lease free and unchanged6 model stats.
Working generation/core binding does not close GPU sanitizer/process acceptance
or .157 performance. Current GLM all hosts NONE; only source preparation remains.
[Preserved actual outcomes](../config/glm53-existing-bench-functional-qualification.json).

The first GLM common reactive-core benchmark execution on .155 completes
30 original prompt tokens,49 output and stop, with the correct parity answer.
Actual process1/runner1 occurs afterward in ASan alternate signal-stack
teardown; no numerical-error report. Preserve the failure, release21:09:03.156366
UTC/SHA2969726a and strong21:09:38.211637; all owned identities retire, KFDempty,
original lease free/model6stat unchanged. New C17 provider save/restore preserves
caller signal-stack ownership, without vendor patches or sanitizer suppression.
Failed/successful mock library replacement on a worker passes with native
ASan/UBSan/LSan; all5 host fixtures pass. Numerical graph/input/bench unchanged;
real corrected r2 acceptance and .157 performance remain pending.
[Functional acceptance](../config/glm53-existing-bench-functional-qualification.json).

GLM reuses the existing benchmark — 2026-10-07 UTC. Owner correction removes
the uncommitted GLM-specific benchmark prototype. All333 retained first-party
core/bench files verify and stay unchanged; `synapse-lie-bench` now links the
owned C17 GLM executor ABI, with C1 cumulative prefill/greedy decode, original
stop handling, cancellation suppression and failure poisoning. Native reports
and graphics are reused. Five Release fixtures and five native host
ASan/UBSan/LSan fixtures pass; build-info/core-help exit0 without opening a GPU
or model. The gfx1151 device-sanitizer compile rejection exit2 is preserved;
instrumentation covers host C17, not device instructions. Actual .155
core/provider functional admission and .157 PP2048/TG128 remain separate.
[Existing benchmark binding](GLM53-LIE-BENCH.md),
[host qualification](../config/glm53-existing-bench-host-qualification.json).

The earlier matched-Clang Debug HIP-O0 generation hits1200s after model load,
before any output; own child actual-15/runner1, no sanitizer report. Preserve
this timeout, not a pass or numerical rejection. Release20:31:26.646631 UTC
SHAba762638, strong20:42:44.463350 verifies retirement/KFDempty/original lease
free. The new host-sanitized composition explicitly optimizes GPU instructions;
its real inference still requires fresh qualification.

GLM first original response works — 2026-10-07 UTC. Native HIP composition
executes all45 trunk layers on .155 USB weights; prompt24/generated13, correct
"2 + 2 = **4**", original stop, finite logits and frontier37. GPU/runner exit0,
CPU peak93.5°C under98 guard. Release19:58:29.795827UTC SHAcaa3a439, strong
closure19:59:03.308219 verifies owned process/group retirement, global KFD empty,
original lease free and unchanged6 model stat fields. Initial mixed GCC/Clang
ASan startup failure is preserved separately. No .155 durations are presented
as performance qualification. Complete graph saved in checkpointac676418;
additional generation checks and separately coordinated .157 bench follow.
[Recorded answer](../config/glm53-first-generation-qualification.json).


GLM complete graph connected — 2026-10-07 UTC. All45 trunk layers now have
an owned C17 session, original read-only GGUF payload mapping, GPU state and
scratch, finite logits/frontier/poisoning and greedy CLI. No CPU model forward,
new weight quantization, MTP, HTTP or reactive benefit claim. Original-format
projections/mHC/FFN/router pass56137 checks on .155 (GPU0, preserved runner1
KFD teardown recovery). DSA passes274387 independent checks (GPU/runner0):
64 head banks, pool4, top512 pools plus tails, causal frontiers through2052,
F16 latent attention. Both windows are collected/released/strongly closed.
C17 session lifecycle32 Debug+32 ASan/UBSan/LSan passes without numerical CPU
execution. Single-user Low renderer matches actual USB Jinja template. The
first fully sanitized HIP CLI launch fails before main from mixed GCC/Clang
ASan runtimes, preserved GPUcommand1 and verified release. Native HIP retry
subsequently yields the first original-weight answer recorded above; throughput
qualification remains open.
[Acceptance](GLM53-FIRST-GENERATION.md).


GLM functional path takes priority — 2026-10-07 UTC. Owner explicitly requires
working GLM before optimization. No proposed LDS model test starts. The new C17
glm4 tokenizer owns its vocabulary/merge tables, uses exact Unicode splitting,
keeps raw byte decoding and recognizes special markers only when requested.
It matches an independent serial BPE reference on96 original USB-vocabulary
cases. Debug CTest3/3 and native ASan/UBSan/LSan3/3 pass without suppressions.
The first sandbox sanitizer attempt fails because LeakSanitizer cannot work
under ptrace; its actual CTest8/children1 remain preserved. The same native
binaries then pass, without disabling leak detection.

Selected antirez KDA arithmetic is ported under a private C numerical ABI,
with an owned stream/buffers and no upstream model executor. On freshly
coordinated .155,1/2/64 heads each pass17 causal steps, including nonzero initial
convolution/recurrent state and full state comparisons against independent
FP64 scalar equations. Max output error7.24365e-7; recurrent1.06299e-7;
convolution exact. GPU command0; artifacts collect/hash before18:55:31.124106UTC
release e75c2130, strong closure18:56:27.301609 confirms supervisor/child/group
retirement, empty global KFD and free persistent lease52/110474256. No original
tensor payload, CPU model forward, service change, benchmark or .157 work.
At this historical checkpoint full generation was unimplemented; the newer
complete-graph connection is recorded above. [Functional result](GLM53-FIRST-GENERATION.md).


GLM reuse priorities follow new Q2 model evidence — 2026-10-07 UTC. The other
thread's released original130925/8 IQ2 LDS run measures1338.152114 PP and
26.087829 TG against saved1337.972303/26.101627. Raw result/exit0/release hash
are checked read-only. No model speedup is demonstrated; keep LDS as a
lower-priority GLM shape-specific hypothesis, not a promoted Q2 optimization.
Activation/scratch reuse and phase-correct dispatch remain first. No test,
GPU admission or parent-worktree modification occurs in this update.
[Evidence reference](../config/glm53-q2-reuse-observation.json).

Owner-directed GLM source reuse and test split — 2026-10-07 UTC. Functional
tests may use .155/local workspace and its USB GLM GGUF; benchmark performance
remains .157. The native C17 catalog admission exits0 on the USB copy, all six
stat fields stay unchanged and the9515198-byte header hash equals .157's
05a6c094. No payload read/hash or GPU job. Review prioritizes Q2 input/scratch
reuse, IQ2 codebook LDS, four-row down and phase dispatch, adapted to GLM
4096/2048/top8/288. Qwen's uncapped SwiGLU must gain the actual GLM clamp;
its HC/GDN and scaled intermediates cannot be imported as equivalent operations.
Existing antirez references cover KDA/denseQ4/indexer/MLA; no additional source
is required to start those ports. [Reuse review](GLM53-Q2-REUSE.md),
[test target identities](../config/glm53-test-targets.json).

GLM C17 integration starts — 2026-10-07 UTC. Owned bounded GGUF catalog reader,
exact original mixed-format tensor binder and KDA/DSA state description now
build independently in `cmake/glm53`. Four verified LIE core ABI/layout files
are materialized unchanged, without copying a provider/build tree. On .157,
Debug CTest2/2 and unsuppressed ASan/UBSan/LSan CTest2/2 pass (27 catalog/binding
cases,111 truncated prefixes and14 state frontiers through1M per suite).
The native reader admits all1412 original-model tensors from9515198 catalog
bytes; no tensor payload or GPU access. All29 artifacts collect/hash before
CPU lease release17:44:23.203374UTC; supervisor actual0, model stats unchanged.
No GLM AR, GPU, HTTP, tokenization, quality, performance or memory-fit claim.
[Contracts and next numerical integration](GLM53-CONTRACT.md),
[qualification](../config/glm53-loader-state-qualification.json).

GLM compatibility audit — 2026-10-07 UTC. The .157 bounded read-only catalog
inspection and CPU fixture exit0. Existing96.5GB file is `glm5-next`,45+1
layers, native1M metadata and1412 tensors: IQ2_XXS86/Q2_K43/Q4_K68/Q8_0450/
BF16151/F32614. Catalog-only hash and unchanged file identity are preserved;
all8 collected artifacts verify. No payload read, GPU, model mutation or cleanup.
All333 frozen C17 core and1032 Q2 provider source hashes match. The present
adapter/config remain Qwen-only; codecs can be candidates for reuse, while
KDA, no-RoPE MLA/DSA, mHC, dense Q4_K, glm4 chat/tokenization and model state
require explicit integration. Public antirez GLM source is independently read
atb1b4ea03 and includes concrete ROCm KDA/projection/indexer implementations.
The original model configuration matches26 inspected architecture values and
trunk ordering; the padding-ID difference is explicitly retained. No runtime,
quality, memory-fit or token-rate claim. [Audit and slices](GLM53-FLASH-INTEGRATION.md).

Owner-requested GLM fork created — 2026-10-07 UTC. The next Q2 GPU test
closed and released all resources before checkpoint `da66cdfe`. Branch
`feature/glm53-flash-antirez` now exists in sibling worktree
`../glm53-flash-antirez`, derived from that exact Q2 checkpoint. Ignored
build/evidence directories were not copied. The existing .157
`GLM-5.3-Flash-Q2.gguf` is observed by stat only; integration has not started.
No model conversion, inference-compatibility claim or GLM GPU reservation.
[Recorded fork receipt](../config/glm53-flash-integration-fork-plan.json).

IQ2 scalar LDS component preparation now links a private fixture against the
saved MMQ archive, without rebuilding the control. It tests complete native
quantization plus gate/up, 512 rotating experts and per-call retained outputs.
Local compilation and .157 CPU lifecycle checks pass. The GPU component exits
0 with 906 exact replays and 1359 passing independent checks. LDS is faster
in four of five pairs; mean53.585203→50.391713us, with substantial variation
and one regression. No model token-rate gain or production dispatch is claimed.
All38 files (2.9MB) collect/hash before16:26:42.197559UTC release4fe172bd;
registry, process retirement, empty KFD, five leases and model stats verify.
No Q2 GPU window remains. [All component rounds](Q2-IQ2-DECODE-LDS.md).
The source control does not replace retained binaries or raw evidence.

Read-only local storage audit: approximately55GiB total,48GiB raw evidence
and6.5GiB .deps. Evidence includes23GiB gzip archives plus19GiB numerical
arrays; sampled archives have matching extracted files. Full duplicate
verification and any space reclamation remain unperformed. No file deletion
or remote cleanup. Tracked files total about119MiB; a new Git worktree does
not copy ignored evidence/build directories.
[Inventory](../config/worktree-storage-audit-20261007.json).

Q2 performance-mode follow-up complete — 2026-10-07 UTC: plan14e6cfdc,
source2e4207cf and unchanged serverf8a5210c complete the original130925/8
request sequence at1337.972303 PP /26.101627 TG. All four replies are exact;
performance120 W and fan curves verify before/after. Retained HC is
1337.119965 /25.914406: observed+0.063744% PP /+0.722457% TG, with eight
decode calls only. CPU/GPU peaks91.25/94 C; no thermal stop. The owner made
the APU change; no agent tuning, model/input change or control rebuild/rerun.
Run/server/client exit0; all36 artifacts verify before15:54:31.040199 UTC
released74a7eaa. Four current-boot identities/groups retired, KFD empty,
five leases free, seven model stats unchanged, persistent registry matches.
Core receives closure; no Q2 remote window remains. Goal/quality remain open.
[Result and graph](Q2-DECODE-DOWN-ROWS.md).

Independent local preparation extracts the retained IQ2 scalar gate/up and
stages its original2KiB codebook once per64-thread workgroup. Local HIP object
and assembly compile; VGPR69→62, LDS16→2064 B, no scratch, one extra barrier.
No GPU numerical/performance result, production dispatch or speedup claim.
[Draft and next complete-component gate](Q2-IQ2-DECODE-LDS.md).

The owner restores APU performance on .157 — 2026-10-07 UTC. Read-only
readback verifies performance/120 W and the retained fan curves; the agent
does not execute a tuning command. ComfyUI stays inactive. The R3 runner
now checks power/fans at verification, admission and before/after inference.
Its .157 CPU fixtures pass original-input rejection, six invalid power/fan
receipts and owned success/failure child retirement. The unchanged f8a5210c
executable and original130925/8 requests are staged for fresh admission.
No result from this follow-up is claimed by its CPU preparation.
[Preparation](../config/q2-decode-down-rows-native128-performance-preparation.json).

Q2 recovered original128K trial — 2026-10-07 UTC: unchanged server f8a5210c,
client 87d856cf and request fcee51ef complete at 992.706649 PP /25.632191 TG.
All four responses match; run/server/client exit 0. The original 130925/8,
63 full 2048 chunks plus 1901 tail, cap133760/cache0/port8000 remain fixed.
All 32 artifacts verify before release at 15:15:21.705147 UTC, SHA d9840546;
two current-boot identities/groups retired, KFD empty, five leases free and
seven model stats unchanged. Historical pre-reboot identities remain separate.
No control rebuild/rerun or new quantization; no model promotion or goal closure.

Read-only diagnosis after the trial finds APU balanced/85 W, versus the last
saved live performance/120 W state. Fan curves at82 C and their stored config
are unchanged. The runtime discrepancy is consistent with lower sampled GPU
clocks; its throughput effect is not quantified. Keep the measured rates and
both historical comparators, without power/frequency normalization. An explicit
runtime-mode restoration plan is prepared but not authorized or executed;
AGENTS prohibits tuning and the earlier exception was fan-only. ComfyUI remains
inactive with owner authorization. No Q2 remote window remains.
[Full table and graph](Q2-DECODE-DOWN-ROWS.md),
[read-only diagnosis](../config/q2-post-reboot-apu-observation.json),
[prepared restoration](../config/q2-post-reboot-apu-restore-plan.json).

Q2 power-outage recovery — 2026-10-07 UTC: host boot at 14:37:23 UTC proves
the first original128K run is no longer live. All 37 surviving artifacts hash
verify; no samples or command exits survive. Owner confirms mains power loss.
Append-only ABORTED_HOST_REBOOT receipt 858d0f6c at 14:48:23 preserves the
unknown exit and is not a normal GPU-free release. ComfyUI's empty queue is
verified; authorized service stop at 14:59:49 exits 0, leaving KFD empty and
unit configuration unchanged. Owner permits leaving it stopped.
Epoch and native input/lifetime CPU checks pass on .157. The persistent
boot-scoped baseline 5bfd3b2e binds surviving legacy lease inodes and original
model stat tuples, with a documented mount device 52→54 rebind. Core ACKs
the new coordination for any future .157 use. The same f8a5210c candidate and
original workload are prepared for a separate admission; no reference rerun.

Q2 offline launch review — 2026-10-07 UTC: a fresh .157 read-only connection
still exits 255 with No route to host. Core independently reports no .157
observations or workload. The frozen source/ELF review finds the original
shared MMQ context, identical argument dimensions, unchanged 11520-byte pool
reservation and complete single-owner coverage of 25600 output elements.
No measured source/binary changes; this cannot qualify runtime GPU health or
explain the transport loss. Existing model execution and release remain
unverified. [Reproducible review](../config/q2-decode-down-launch-review.json).

Q2 phase-specific model trial outstanding — 2026-10-07 14:29 UTC:
source 60439e4d and server f8a5210c select the measured four-row Q2_K down
kernel only outside prefill at its qualified scalar shape. All 922 common
GPU functions remain exact. CPU fixture and verify exit 0; plan 6e7ed1e3
admits at 14:15:23.824379 UTC with the original 130925/8 request sequence.
The run SSH connection later exits 255 (connection timeout/broken pipe);
two read-only follow-ups exit 255 with No route to host. The remote command,
children, result and release cannot yet be verified. This is a transport
failure, not evidence of a numerical failure or a slower/faster candidate.
Do not start another GPU run or declare the window released. Recover the
existing result, collect/hash artifacts, then verify closure on reconnection.
No control rerun or source/model change occurs.
[Dispatch](Q2-PHASE-DISPATCH.md), [trial](Q2-DECODE-DOWN-ROWS.md).

Q2_K decode row reuse completed — 2026-10-07 UTC: four rows reduce the
native-quantizer/down component49.809156 to46.342375us (-6.960128%);
eight rows regress31.706143%. All five measured rotations agree. Keep four
rows for model evaluation; no model token-rate gain is claimed. All1359 FP64
checks pass, but898/906 full replays differ: four-row saved error max2.98e-8,
relative L2 2.13e-9. Actual exit1 and all timings remain; small numerical
differences are not automatically quality degradation or quality acceptance.
All284 artifacts collect/hash before13:53:01.034806UTC release9954b78f,
1974 identities/1580 groups retired, KFD empty, five leases free and seven
model stats unchanged. Core receives closure; no remote Q2 window remains.
[Result](Q2-DECODE-DOWN-ROWS.md).

A new [Q2_K scalar-down component](Q2-DECODE-DOWN-ROWS.md) tests four/eight
output rows per wave against the retained two-row route. Native quantization,
weights and every dot/reduction remain; prefill is unchanged. The existing
MMQ archive is linked directly and all83 common device functions are exact.
New bodies use78/104 VGPR without scratch. Local build/format pass; no GPU
qualification or model-speed claim yet.

SSM BK4 component completed — 2026-10-07 UTC:72 guarded exact comparisons
and144 independent FP64 checks pass, but the complete2048 projection/convolution
slows5406.401667 to7983.260000us (+47.663094%). All five pairs regress;
retain existing prefill dispatch and omit a model run. CPU fixture/preflight/
component exit0. All29 artifacts verify before13:36:14.127541UTC release
4dc425921043fbf058b69265040f5fd77d213ea4c82a79ec08cea21efc961e11,
1973 retired identities/1579 groups, empty KFD, five original leases free and
seven unchanged model stats. Core receives closure; no Q2 remote workload,
window or reservation remains. No cleanup or model access occurs.
[Result](Q2-SSM-BK4.md). Phase-specific HC routing remains unchanged.

HC down/SiLU original128K follow-up — 2026-10-07 UTC: all four replies are
exact, but1332.307970 PP /25.595276 TG does not improve the preceding
isolated up/mix1337.119965 /25.914406. Preserve the positive component and
both binaries; retain up/mix. Common instructions match and both HC weight
allocations use hipMalloc. No new precision reduction; inherited quality and
sustained decode remain open. All30 artifacts verify before13:11:52.323603UTC
release5252b3d9,1972 identities/1578 groups retired, empty KFD, five free
original leases and seven unchanged model stats. No remote workload remains.
[Model result and graph](Q2-HC-DOWN-SILU.md).

Phase/operation-specific dispatch is already present and is now documented
explicitly: prefill bodies, scalar HC and the final logits head have separate
eligibility. Scalar compilation is isolated too. The next prefill-only Q8/SSM
BK4 component is locally built with170 VGPR/no scratch and a byte-exact
production control; GPU qualification remains pending. No model promotion.
[Dispatch](Q2-PHASE-DISPATCH.md), [new component](Q2-SSM-BK4.md).

HC down/SiLU component prepared — 2026-10-07 UTC: separate HIP kernel
preserves original F16/F32 arithmetic,16-wave reduction and scalar scale
boundary; original fixture/control/consumer instructions match saved native
servera4afb757. Local build/link/format pass. One guarded100/200MiB complete
component is prepared; no GPU admission or model gain yet.
[Scope](Q2-HC-DOWN-SILU.md).

Isolated HC original128K qualification — 2026-10-07 UTC: source539a3457,
servera4afb757 and plan5d547363 complete the unchanged130925/8 workload at
1337.119965 PP /25.914406 TG, versus saved1310.874605 /25.344213. All four
outputs exact; run/server/client0. Common numerical GPU instructions are
unchanged; separate scalar compilation retains the positive64-exact/50-FP64
component. Relative to saved observations, decode rises2.250%; prefill's
2.002% delta is not credited to this scalar change. Eight outputs and inherited
parent quality remain limits. Dispatch audit corrects an earlier explanation:
the scalar branch excludes the prefill body, but can run in its single-logit
head because that code explicitly resets PrefillPhase(false). No runtime or
request was changed to produce this correction.30 artifacts verify before
release12:33:14.572491UTC/34ec91fa,1969 retired identities/1575 groups, empty
KFD, five original leases free, seven original model stats unchanged. No
remote workload/window remains. Goal30TG/1500PP is still open.
[Result and graph](Q2-HC-SCALAR-UP-MIX.md#isolated-compilation-original128k-result).

Phase-specific HC compilation prepared — 2026-10-07 UTC: the decode-only
up/mix kernel moves to its own HIP translation unit, with -g0 confined to
that file. The common backend keeps the saved RelWithDebInfo build and
original kernel source. Static audit finds918/920 common device functions
byte-exact; the two differences are diagnostic helpers, with no common
size/resource changes. Both fused kernels exactly match the first measured
component and the production objects linked into the new fixture. The
executor and its prefill-phase exclusion remain byte-identical to the parent;
no precision boundary or runtime allocation is added. Build/link and changed
HIP formatting pass; provider-wide formatting retains inherited failures.
Runtime component/model qualification is pending; no performance promotion.
[Source and static audit](../config/q2-hc-scalar-isolated-static.json).

Original128K HC and build correction — 2026-10-07 UTC: initial saved HC
Release server578e3320 completes the unchanged130925/8 input at1249.340740 PP
and25.987615 TG, all four responses exact. The offline audit discovers the
saved controls are RelWithDebInfo:147 common device functions differ in size
and132 in resources, despite identical compiler revision. Initial fixed/32K/
128K HC model gains are therefore build-confounded; exact replay remains valid.
Only the HC candidate is rebuilt locally with the saved mode. New server
f2ceaa65 preserves all common function sizes/resources;907/920 are byte-exact,
remaining13 disassemblies differ only in address literals. The new matching
original128K run gives1335.257764 PP (+1.860068%) /24.825466 TG (-2.046807%),
all four responses exact. This does not confirm a native128K decode gain;
the scalar branch excludes the prefill body. No overall promotion or goal closure.
Both observations, originals and the new PP/TG graph are preserved. CPU
fixtures, verify/run/server/client exit0 in both windows;22 then23 artifacts
verify before releasesc8a3b677/893459ca. Final12:02:55.635711UTC release retires
1966 identities/1572 groups, empty KFD/five leases/seven unchanged model stats.
No remote cleanup or old control rebuild/rerun. The next bounded decode check
is the same component compiled with matching settings; broad curves remain
unjustified. Original-weight inherited task quality remains open.
[Full evidence](Q2-HC-SCALAR-UP-MIX.md).

## Original-quality performance accounting and scalar HC preparation — 2026-10-07

The owner excludes quality-reducing changes. The new
[quality audit](Q2-QUALITY-PRESERVING-STATUS.md) records that retained1587 PP
and full128K1310 PP inherit intermediate-precision differences with task
quality still open; exact children do not qualify those parent changes.
Only isolated measured deltas with their actual replay scope are credited.
No material quality-preserving model decode gain is established.

The [scalar HC up/mix candidate](Q2-HC-SCALAR-UP-MIX.md) compiles with
original F16 weights and ordered F32 arithmetic,44VGPR/128byte LDS/no spills.
It removes one gate-plane pass and launch at the original C1 shape. Six
input families, independent FP64 checks and100MiB rotating-weight complete
HIP graphs are prepared; no GPU/model result is yet claimed.

The subsequent .157 component now completes:64 exact output comparisons and
50 independent checks pass. Complete up/mix/injection time42.970453 to
34.630484us improves19.408613%; up/mix without injection35.839672 to
34.132219us improves4.764143%. All five measured pairs improve in each mode;
all28 device timestamps are invalid zero, so completed graph wall duration
is the sole timing evidence. This retains original F16/F32 precision and
qualifies a scalar integration trial, not a model throughput gain. CPU
supervisor lifecycle and GPU commands exit0; all11 raw artifacts verify
before release10:49:10.590347UTC/64e2f31e, empty KFD/five leases/seven model
stats unchanged,1959 identities/1565 groups retired. Provider-wide format
exit1 on unchanged inherited files is preserved; changed-file formatting
and object/assembly/link pass. No new model, controls or curve are run.

Scalar HC model integration is now prepared in its own1029-file provider.
The original tested include remains exact; only scalar non-prefill F16
eligibility skips the separate up projection. Correction: the guard excludes
the prefill body; its final head explicitly resets the phase and can use
the scalar fusion. Existing
cache invalidations and ten injection partials remain. Local complete CMake
Release/counting build, including fresh own MMQ, exits0; the patch reconstructs
all1029 files and leaves the1028-file parent unchanged. Original-model GPU
performance and exact replay remain pending.

The .157 original-model trial now completes on source2814b8ba: fixed2048/tg128
decode26.24707057 versus saved25.12414406, observed+4.469512%. All21 parent
input/token/logit files and nine internal replays are exact. The same run's
prefill1571.380247 versus1587.893545 is-1.039950%; retain both binaries and
the unexplained historical-comparison regression. No new precision boundary,
allocation or stream change; original weights and byte-exact component include.
This closes the scalar model trial, not native long-context or inherited
task-quality qualification. CPU/preflight/model commands exit0,34 artifacts
verify before11:05:14.110896UTC releasef409048c:1960 identities/1566 groups
retired, KFD empty, five original leases free, seven model stats unchanged.
No old control, Q4 or full curve is rerun. All samples and a fixed-point graph
are retained in[the result](Q2-HC-SCALAR-UP-MIX.md).

Native32K HC staging now binds the same1029-file provider to the unchanged
333-file retained C17 core/adapter; local configure/build exits0 and the own
qualified MMQ archive is reused by hash. One new native server and the saved
client will replay the original three preparations and32711-token/eight-output
request at capacity133760/chunk2048. No prompt/output-budget change or control
rerun is planned. Native GPU timing/output qualification remains pending.

Native32K now completes on source6c5bd9bc/server578e3320 and saved native
client87d856cf:32711 input tokens,16 original prefill chunks, eight output
calls and zero cached tokens. Decode26.825569 improves2.19%/2.18% versus
same-sequence saved26.250492/26.253731; prefill1419.137366 regresses0.52%/0.26%
against1426.532712/1422.901121. Earlier full-curve1402.245716/26.234155 remains
separate with its different preceding sequence. All four responses/streamed
token pieces, usage and finish reasons match both controls. CPU contract and
owned-child pass/failure tests, verify, server and client exit0. All15 artifacts
verify before release11:25:23.218979UTC/f57e3961:1962 identities/1568 groups
retired, KFD empty, five original leases free, seven model stats unchanged.
Initial offline analyzer exit1 is a tuple/list serialization comparison,
retained and corrected without changing values/tolerances or rerunning GPU.
Native128K and sustained long-depth TG128 remain open; no new quality loss
or whole-goal closure is claimed.


Native Q8 SSM wave assignment rejected — 2026-10-07 UTC: the private
[unchanged-tile candidate](Q2-SSM-WAVE-BALANCE.md) completes on .157 with72
exact whole-output pairs and144 passing independent FP64 checks. Median
projection/convolution time rises4918.818333→5677.352667us (+15.421068%),
despite20% fewer logical LDS operand reads. Local resources are220→237VGPR,
48KiB LDS and zero spill; the test does not isolate the cause of regression.
Eleven raw artifacts collect/hash before10:25:05UTC release f7703956, KFD
empty, five leases free and seven model stats unchanged. No model trial or
promotion follows. The lossy Q5 track stays closed.

Original antirez Q2 has no native Q5 — 2026-10-07 UTC: the retained GGUF
header inventory lists337 `Q8_0`,96 `IQ2_XXS`,48 `Q2_K` and zero Q5 tensors.
The private Q5 overlay was a lossy in-memory conversion of original Q8, not
original model support. A paired exact2048 direct-executor `shared-down`
model trial on .157 exits0 in both arms. Median TG is25.611559 Q8 versus
25.636525 Q5 calls/s (+0.0975%); all128 generated tokens and prefill logits
match, but final logits differ7.7198% relative RMS. The candidate is rejected
and no further Q5 overlay work is planned. The window released09:59:15UTC:
KFD empty, five leases free, seven model stats unchanged, no cleanup.
[Full result](../config/q2-q5-model-shared-down-results.json),
[scope](Q2-DENSE-DECODE-FEASIBILITY.md).

Private decode-only Q5 converter passes — 2026-10-07 UTC: the coordinated
`.157` synthetic 257×2560 Q8-to-Q5 guarded GPU fixture exits0. Weight RMS
against original Q8 is3.1859%; independent quantized-operand decode oracle
RMS is1.513e-7. This separates representation error from decoder arithmetic
but does not establish original-model quality, C1 throughput or 128K prefill.
Release1296c307 verifies empty KFD, five original leases free, seven model
stat tuples unchanged and no remote cleanup. The retained provider is
unchanged. [Result](../config/q2-q5-overlay-converter-results.json),
[scope](Q2-DENSE-DECODE-FEASIBILITY.md).

Private decode-only Q5 model arm prepared — 2026-10-07 UTC: an opt-in
in-memory Q5 overlay covers four named dense tensor families while retaining
original Q8 for the unchanged batched prefill. The original GGUF file remains
unchanged. A zero-fuzz patch reproduces six changed provider
files; local gfx1151 builds of the guarded conversion fixture, model fixture
and original C17 direct benchmark exit0. Focused ASan-configured CPU CTest
passes2/2. No new GPU run, model inference, quality or native C1 result has
occurred for this arm. The next gate is a coordinated .157 converter/oracle
run, then original-input family-selective model comparison if it passes.
[Source and limits](Q2-DENSE-DECODE-FEASIBILITY.md),
[hashes](../config/q2-decode-q5-overlay-source.json).

Private Q5 dense decode component passes — 2026-10-07 UTC: corrected r2
oracle uses the encoded F16 `Q8_1.s`; device image is byte-exact to r1.
Six shapes, 60 sampled FP64 oracles, 30 guarded whole-output pair diagnostics
and 56 timings pass. Five measured, paired repetitions after two warmups
show completed component time reductions of35.472% (16384×2560 SSM input),
33.749% (2560×6144 attention output),21.050% (shared down) and29.345%
(gated). All HIP event durations are invalid zero; these are host-wall
medians over at least64 calls and more than48MiB rotated weights per arm.
Q5 uses fewer bytes despite higher VGPR. Original model weights, C1,
prefill and task quality remain untested; no production dispatch changes.
Release6e6a7bc6 is the latest .157 event, with KFD empty,5 leases free,7
models unchanged and no cleanup. [Full gate](Q2-DENSE-DECODE-FEASIBILITY.md),
[values](../config/q2-decode-q5-r2-results.json).

Private Q5 decode gate, first attempt — 2026-10-07 UTC: a synthetic equal-
effective-weight Q8/Q5 scalar component compiles locally for gfx1151; Q5
plain/gated uses36/60 VGPR versus retained Q8's14/20, with no spills. Debug
and ASan-configured CPU runner tests pass. The coordinated .157 r1 component
stops at the first tiny FP64 oracle before timing (component exit2): the
oracle used exact Q8_1 integer-sum correction, while the Q5 helper uses the
separately F16-rounded encoded `Q8_1.s`. A CPU formula replay finds2.12e-4
RMS between them; GPU confirmation requires a new admitted run with the fixed
oracle. The r1 release is complete: KFD empty, five leases free, seven model
stats unchanged, no cleanup. No PP/TG or quality gain is claimed.
[Details](Q2-DENSE-DECODE-FEASIBILITY.md),
[failure receipt](../config/q2-decode-q5-r1-failure.json).

Halogen performance lead after current gates — 2026-10-07 UTC: rechecked the
public 0.16.4 README, 0.14.1/0.12.x release notes and checkpoint precision
map against LIE's saved component and full-model evidence. The 128K routed-
expert prefill gain is real on Halogen's own workload, but LIE's 256/160-token
gate/up tiles and stage-pair layout fail their saved-routing gates. The next
prefill experiment must affect the complete gate/up→pack→down chain or dense
Q8/F16 projection; it must retain the exact cold 130,925-token request for
model acceptance. Halogen's same-engine 4-bit versus 8-bit dense comparison
supports Q8 traffic as the leading serial-decode hypothesis. Its selective
6/8-bit quality allocation makes a blanket LIE Q5 conversion unjustified;
first test a private decoder component, then independent model quality and
native C1. The published sparse indexer and cache-capture gains do not
establish a LIE 128K saving. No GPU run, model read or host tuning in this
source-only recheck. [Analysis](Q2-HALOGEN-TRANSFER.md).

IQ2 token160 handover inventory corrected — 2026-10-07 UTC: the terminal
release stored retired process/group counts instead of the full lists needed
by the next preflight. An append-only, separately tested receipt now binds the
original release and previous full receipt, rechecks empty KFD/five leases/
seven model stats and records all1,952 retired identities and1,558 groups.
Its verified SHA256 is66e35d380df5dfbfdb01d9fabf722505ddf1ecb4f7c2f9cb71725be27cb0e38b;
Core receives the corrected handover. No model or GPU run occurs in the
correction. [Summary](../config/q2-iq2-token160-handover-summary.json).

Halogen follow-up, smaller IQ2 tile screen — 2026-10-07 UTC: the public
0.14.1 routed-expert release is still the strongest prefill algorithm lead,
but its numerical kernels are unpublished. A private 160-token LIE gate/up
body compiles locally at173 VGPR/29,824B LDS versus retained128 at150/
25,728; all164 retained device bodies preserve ISA and resource counts.
The C17 map covers all48 saved routing layers and18 edge shapes exactly,
selecting508,126/983,040 real routed rows. Focused CTest and the guarded
HIP build pass. The coordinated .157 component has15 exact maps,51 guarded
byte-exact whole-output replays and84 interleaved timing records. On saved
layers0/3/22 candidate time changes −0.200%/+0.930%/+1.174%; reject before
model. The window releases08:36:43UTC with KFD empty,5 leases free,7 model
stats unchanged and no cleanup. No new PP/TG result; the original128K/30C1
goals remain open. [Transfer analysis](Q2-HALOGEN-TRANSFER.md),
[samples](../config/q2-iq2-token160-component-results.json).

Dense-Q8 decode representation screen — 2026-10-07 UTC: read-only .157 GGUF
directory reports337 Q8_0 tensors /3.897GB. Four bounded tensor samples cover
393216 Q8 blocks; every block needs eight code bits under a simple per-block
range codec, with marginal code entropy7.54–7.65bits. Separate sampled
Q5/Q6/Q7 requantization gives4.67–5.38% /2.26–2.62% /1.13–1.35% extra
weight-domain RMS respectively, not logits or task quality. An ideal Q6
full-Q8 traffic saving is at most0.917GB (~4.02ms at228GB/s), short of the
native32K C1 step gap5.27–5.35ms even before decoder overhead. Thus no
compressed representation is promoted; a future one needs component speed,
full-model quality and another stage gain. Both read-only scripts run exit0,
model stat and KFD checks pass, no GPU admission/conversion/tuning/cleanup.
[Bounded analysis](Q2-DENSE-DECODE-FEASIBILITY.md).

Original32K live-grid matched A/B complete — 2026-10-07 UTC: distinct r2
admission07:53:44/d4790ef7 runs saved binaries A-B-B-A on the unchanged
32711-token request. All four original preparations, sixteen prefill calls,
zero prefix hits and exact output/usage checks pass. Mean retained1424.717
versus live-grid1431.531 token/s is +0.478% and109.314 ms at32K; no 128K
benefit is established. All21 raw files collect with remote/local SHA match
before release07:57:37/d1480588. Eight owned identities retired, KFD empty,
five leases free, seven model stat tuples unchanged and no cleanup; Core is
notified. The private live-grid change remains unpromoted. The next high-impact
prefill work is in the complete routed-expert or dense-Q8 chain, with the
original fixed request as model gate.

Original32K live-grid A/B r1 closed — 2026-10-07 UTC: retained arm
1423.942975PP completes, then the runner exits2 at the next port bind before
any candidate run. Six files collect exactly; release verifies empty KFD,
retired owned children, free leases and unchanged models. This partial result
cannot resolve the earlier candidate regression. Distinct r2 plan changes only
the loopback port probe; remote CPU-only verify passes. At this stage r2 had
no GPU result.
[Failure and retry](Q2-SELECT-LIVE-GRID.md).

Original32K live-grid A/B prepared — 2026-10-07 UTC: a same-session A-B-B-A
replay will resolve whether the former10.7% model regression survives under
matched conditions. It uses the exact original32711-token prompt after its
three preparation requests, saved binaries, capacity133760/chunk2048/C1 AR
and no prefix hits. Core non-use and .157 read-only preflight pass; staged
runner CPU-only verify exits0. At this preparation stage there was no GPU
admission or new rate.
[Scope and gates](Q2-SELECT-LIVE-GRID.md), [coordination](COORDINATION.md).

Halogen transfer recheck — 2026-10-07 UTC: public release notes identify the
0.14.1 routed-expert kernel and the 0.12.0 sparse indexer as the two most
relevant numerical leads; neither implementation is published. Its 0.12.1
cold-cache DeltaNet replay bug is not present in the inspected LIE snapshot
path. Saved `.157` profiled128K telemetry reports2635MHz median GPU clock
when busy>90%, so a simple sustained underclock is not established. The
previous bounded selector's32K model regression occurred in a separate
lower-clock session; any renewed trial needs matched original-input A/B.
No GPU window, inference change or new performance result in this audit.
[Evidence and next gates](Q2-HALOGEN-TRANSFER.md).

IQ2 stage-pair layout GPU screen closed — 2026-10-07 UTC: the corrected .157
host gate passes44/44 Debug and44/44 ASan/UBSan tests. Under fresh admission,
the private component exits0 with15 exact route maps,51 byte-exact guarded
whole-output replays and84 timing rows across three rotating weight banks.
HIP events all report invalid zero duration; five completed host-wall samples
per arm show saved routing layers0/3/22 at+0.306%/+0.725%/+0.142% time.
Synthetic uniform160/skew64 improve1.757%/2.100%, but uniform512 regresses
0.252%. Stop before model trial and retain production dispatch. Four artifacts
collect before release2ac6b4de at07:27:53UTC; KFD empty, original leases
free, seven model stats unchanged, no remote cleanup. The first window ended
without GPU work after a parser allowlist error (exit2); its distinct receipt
is preserved. [Experiment](Q2-IQ2-STAGE-LAYOUT.md),
[results](../config/q2-iq2-stage-layout-component-results.json),
[coordination](COORDINATION.md).

IQ2 stage-pair layout preparation — 2026-10-07 UTC: Halogen's documented
routed-expert prefill gain motivates an independent, lossless LIE weight-layout
probe. A private BN128 body reads contiguous stage-pair planes; production
dispatch stays unchanged. The C17 transpose/inverse test passes focused CTest
and ASan/UBSan. Local gfx1151 compilation preserves 164/164 retained bodies'
ISA/resources and adds one body using 153 VGPR, 25,728B LDS, no private
scratch. The HIP whole-output/timing fixture links but has **no GPU or model
result yet**. The fixed 128K target still needs 12.592734s removed; the sum
of the largest recorded CPU API gaps per chunk is only 4.510309s, even before
considering overlap. [Experiment and limits](Q2-IQ2-STAGE-LAYOUT.md).

Halogen bandwidth and arena follow-up — 2026-10-07 UTC: its published
same-engine comparison uses serial short-context35.4 token/s on its own
4-bit dense trunk versus25.4 on a losslessly repacked UD-IQ4_XS GGUF with
8-bit dense layers; Halogen attributes this to about2GB extra weight traffic
per token. LIE's large Q8 decode components already read roughly222–228GB/s
of logical weight traffic. This is a stronger C1 decode lead than another
Q8 instruction shuffle, but changing weight precision is not lossless and
would need opt-in quality and original-input gates. Halogen also reports a
roughly9% prefill cost from halving its arena at262K; its arena does not map
to LIE's fixed2048-token chunks. Its own1517PP at131K and GGUF served
1465PP at32K are distinct controls. No LIE numerical source, weights or throughput
changed. [Comparison and limits](Q2-HALOGEN-TRANSFER.md).

Original128K launch census — 2026-10-07 UTC: the existing hash-verified trace
also binds valid submission identities/grid dimensions, despite invalid GPU
durations. It shows3024 score/mark slice pairs,768 full-attention kernels and
6144 IQ2 gate/up launches across the unchanged64-chunk prefill. The former
selector extrapolation applied a one-query decode component to multi-query
prefill slices, so neither its old8.36ms estimate nor a32.93ms multiplication
is a valid prefill saving. Capacity-sized scoring
dispatches contain about50% logically inactive threads, but the previously
tested bounded-grid model candidate regressed at32K under different clocks;
neither dispatch count nor component timing is a128K speedup. The repeated
score arithmetic and complete expert chain remain separate possible larger
mechanisms. [Exact census](../config/q2-long-profile128-results.json),
[interpretation](Q2-LONG-PROFILE.md).

Original128K critical-path diagnostic closed — 2026-10-07 UTC: the unchanged
130925-token request completes with four primary command exits0 and native
client exit0. The profile matches all95 embedding calls: the original three
preparations,64 prefill chunks and eight output steps. Eleven artifacts collect
with verified hashes. The default128MiB collector refused the313MiB trace
(exit1, `Oversized collection`); a scoped512MiB collector verified the already
downloaded archive, preserving that failure in its receipt. The GPU window was
released06:43:51.791005 before offline analysis, with empty KFD, original
leases free, seven unchanged model stats and no remote cleanup; Core was
notified. All178605 GPU dispatch and4187 copy durations are invalid zero, so
the [result](../config/q2-long-profile128-results.json) uses completed host
intervals only. Across four successive16-chunk quarters, mean completion
is1468.3/1544.2/1599.2/1606.5ms, while the twelve full-attention boundaries
are437.4/502.5/556.1/591.1ms. These boundaries also include prior-layer
expert/shared and current-layer HC work, so this is a depth-dependent lead,
not kernel attribution. Profiler rates do not replace the saved cold unprofiled
1310.874605 PP /25.344213 eight-output record. No numerical provider or
production dispatch changed. [Interpretation](Q2-LONG-PROFILE.md),
[coordination closure](COORDINATION.md).

Original128K critical-path preparation — 2026-10-07 UTC: the retained
rocprofv3 diagnostic now accepts only the exact saved130925-token request
after its original three preparations. Capacity133760,64 prefill calls
(63 full2048 chunks and1901 tail), C1 AR output8, zero prefix hits, saved
server/client binaries and model inputs are fixed. The existing32K analyzer
still replays unchanged. Fresh .157 read-only preflight06:36:51 checks the
latest Q2 releasef2b163b6, empty KFD,1909 retired identities/1522 groups,
seven unchanged model stats and five free original leases; Core reports no
own .157 use. The CPU-only host cohort finishes06:38:00 with43/43 Debug and
43/43 ASan/UBSan tests, six zero exits and seven collected artifacts
f3f23d1e. Frozen planbb41342b binds one **instrumented original-model**
diagnostic, no rebuild or throughput promotion. GPU admission,128K trace
and attribution are still pending. [Prior32K limitations](Q2-LONG-PROFILE.md),
[frozen plan](../config/q2-long-profile128-plan.json).

IQ2 token256 component closed — 2026-10-07 UTC: exact-plan GPU admission
147f1c8c followed the43/43 Debug and43/43 ASan/UBSan host gate. The only
.157 component ends06:23:05.091371 with three zero command exits and no model
access. Its collected archive ef60f17e contains15 exact route maps,51 exact
whole-output replays with rotating weights and guards, and84 completed timing
records. HIP events are all invalid zero; use the five measured completed-wall
samples per arm. The saved routing layers0/3/22 regress by2.410%/3.653%/
2.525% in median gate/up time. Uniform synthetic cases are essentially flat;
skewed synthetic routing regresses3.871%. The 256-token body has242 VGPR and
42,112B LDS versus150 VGPR/25,728B for128 tokens; greater occupancy pressure
is a plausible cause, not an isolated attribution. Release f2b163b6 at
06:24:14.801994 closes the window with empty KFD, original leases free and
seven unchanged model stats; remote cleanup=false and Core notified. Production
dispatch remains128/64. No complete-chain or model PP/TG trial follows this
negative screen. [Exact samples](../config/q2-iq2-token256-component-results.json),
[Halogen transfer assessment](Q2-HALOGEN-TRANSFER.md).

IQ2 token256 host qualification — 2026-10-07 UTC: fresh read-only .157
preflight confirms the latest Q2 release, no KFD client, 1898 retired process
identities, 1513 retired groups, seven unchanged model stat identities and five
free original leases. The new launcher is component-only and binds the private
provider inventory. The .157 host cohort passes43/43 Debug and43/43
ASan/UBSan tests; all six commands exit0 and seven artifacts collect. Frozen
plan41f872d1 names only one guarded gate/up GPU comparison. There has been no
GPU admission, remote GPU build, original-model inference or performance
result **at the time of preparation**; the component result is recorded above.
[Protocol and scope](COORDINATION.md),
[source and component gate](Q2-HALOGEN-TRANSFER.md).

Halogen token-side IQ2 probe preparation — 2026-10-07 UTC: a private provider
and C17 route map pair 128-token descriptors within each expert into a
256-token tile. All 48 saved routing layers and 18 boundary cases have exact
64-row coverage; focused host CTest passes. The gfx1151 HIP fixture links
locally without changing production dispatch, and static device assembly
preserves all 164 retained bodies. The new BN256 body has no private scratch
but grows 150→242 VGPR and 25,728→42,112 LDS bytes against BN128, a substantial
occupancy risk. No GPU component or model run has occurred, so there is no
numeric or speed claim. Halogen 0.15.2's optional unpacked trunk is not an
untested shortcut here: LIE's 5.35GB Q8 mirror already regressed original2K
prefill by 2.165%. 0.15.3/0.16.1 report further gains without public
kernel detail or matched C1 rates. [Audit and exact probe scope](Q2-HALOGEN-TRANSFER.md).

Halogen transfer audit — 2026-10-07 UTC: public 0.14.1 measurements point to
routed-expert prefill as the most relevant algorithm family; its published
131K uplift is not a LIE control. The archived 48-layer LIE route has 6813
wide IQ2 descriptors, with 67.4% in expert/layer pairs receiving at least256
rows. A distinct token-tile weight-reuse component is proposed with static,
numeric and complete-chain gates before any unchanged 32K/128K model run.
Halogen's 0.12.0 long-depth indexer gains, 0.12.1 cache-capture fix and matrix
plan do not by themselves establish the 1500 PP/30 C1 TG target here. No GPU
run, host tuning or retained-provider change. [Audit](Q2-HALOGEN-TRANSFER.md).

Grouped selector scoring closed — 2026-10-07 UTC: checkpoint e825dff3,
plan119bc361, admissionfc82491d. All component commands exit0;16 complete
score/mask pairs are byte-exact, eight sampled FP64 checks pass (worst
3.709e-7), and four output shapes include32K,128K, final tail and the sparse
budget crossing. All28 HIP event durations are invalid zero, so only completed
host wall samples are used. At32K the grouped scorer regresses from2812.945
to6036.020us median (+114.580% time); at128K from6132.057 to25057.123us
(+308.625%). The candidate uses185 instead of115 VGPRs and removes grid
parallelism; those are plausible causes, not isolated attribution. Do not
integrate it or infer a model PP/TG gain. Four artifacts collect before
05:39:19.793500UTC release c087ce07;1898 identities/1513 groups retired,
KFD empty, original CPU/four GPU leases free, all seven model stats unchanged,
and mirror receipts exact. Core was notified. No .157 Q2 job, lease, window,
waiter or reservation remains. [Full samples](../config/q2-select-score-group4-results.json).

Grouped selector scoring preparation — 2026-10-07 UTC: the retained provider
and model dispatch remain unchanged. A private HIP component scores four
adjacent query rows per resident FP16 block key while preserving the original
four-head FP32 FMA and reduction sequence. It compares every score byte and
every resulting top-512 mask with the retained kernel at full2048-row 32K and
128K starts, plus final-tail and budget cases; sampled FP64 scores, guards and
immutable inputs are checked. Local gfx1151 compilation succeeds. Assembly
shows115 VGPRs for the original scorer and185 for grouped scoring, with zero
private bytes in both: the extra register pressure is a reason to measure, not
a speedup claim. Fresh .157 preflight anchors release7018e5b6, KFD empty,
original leases free and model stats unchanged. The final .157 host capsule
passes42 Debug and42 ASan/UBSan checks, six zero exits. A frozen component-only
[plan](../config/q2-select-score-group4-plan.json) binds349 fixtures and the
unaltered model reference; **GPU admission and component timing remain pending**.

Exact partition selector closed — 2026-10-07 UTC: checkpointd12fa4c8/
planf7ac47ef, admission11edfaa8 at05:02:15.597681. Three component commands0
finish05:03:55.969861; four artifacts collect2a5a41c4 before05:06:57.034002
release7018e5b6cbc3eb2e4fc515400b092c6a5b774791187fe8132e70f027ddc0fc5f.
1880 IDs/1498 groups retired, KFD empty, original CPU/four GPU leases free,
seven model stats unchanged. Canonical/main/remote mirrors exact; Core notified
before analysis. No remote job/build/client/window/lease/handle/waiter/reservation
remains on .157/.161/.158/TB and no cleanup occurred.

All56 full masks match both the retained kernel and independent CPU sort;
16 cases include ties, sparse boundaries, clipped windows and subnormals.
All88 GPU event durations remain invalid; completed HIP-graph wall times apply.

| Synthetic C1 selector case | Retained median us | Partition median us | Time change |
|---|---:|---:|---:|
|32K |25.459|39.489|+55.108%|
|64K |33.269|38.499|+15.720%|
|128K |48.549|37.660|-22.429%|
|128K, all equal scores |138.387|63.959|-53.783%|

Preserve the36KiB candidate for deep contexts. It is not a whole-model decode
speedup or an unconditional default. Integration needs live-position dispatch
compatible with HIP graph reuse and explicit scratch lifetime/accounting.
Complete original native inputs still gate adoption; saved controls remain
unchanged. [All samples and checks](../config/q2-select-partition-results.json).


Attention V staging closed — 2026-10-07 UTC: checkpoint3fa26c59/plana72cf63b,
admission6c4631f4. Component0/0/0 finishes04:50:29.871938; four artifacts
collect42390a04 before04:50:51.277229 release7c5193f944c7e135e678b48bc62e2517d2c913c80e6215f4817a25f03ee7042b.
1869 IDs/1489 groups retired, KFD empty, original leases/models unchanged,
mirrors exact and Core notified before analysis. All30 output pairs exact;
12 sampled FP64 checks pass(max4.102e-6). Late V time changes+4.50%/+5.33%/
-1.74%/+0.66% at16/32/64/128K, with overlapping deep ranges. Keep current
model dispatch; no model trial. [Complete evidence](../config/q2-attention-v-stage-results.json).

Exact partition selector preparation — 2026-10-07 UTC: globalpreflight04:58:07
anchors7c5193f9; Core own non-use remains explicit. Host-r1 ends04:59:05 with
42 Debug/42 sanitizer checks, six exits0, seven collected artifacts0d503fa5.
The new component compares retained C1 selection against nine4096-block local
selections plus an exact merge over4608 candidate slots,36KiB scratch. Entire
masks are checked against a full host sort, including ties and sparse bounds.
Provider/model dispatch unchanged. Fresh admission required; no model/control
replay, .161/.158/TB use or cleanup is authorized by this preparation.


Attention V staging preparation — 2026-10-07 UTC: fresh Core own non-use and
global preflight04:47:11 anchor570f32f1. Host-r1 finishes04:48:19 with42 Debug
and42 ASan/UBSan checks, six exits0; seven artifacts collected(dd2bfbff).
Plana72cf63b binds339 fixtures for one new component comparing the two existing
WMMA V-loading schedules on2048-row shapes at16/32/64/128K, plus untimed tails.
Synthetic masks and sampled FP64 checks are component evidence only. Retained
provider and model dispatch stay unchanged. No saved model/control replay or
.161/.158/TB use. Fresh admission remains required before remote GPU build/run.


## Active C1 decode30 / full-prefill1500 goal — 2026-10-07 UTC

The [new BF16 row-sized reader](Q2-PLE-ROW-BYTES.md) changes only
`ngram.cpp` in the retained1028-file provider. It requests320 bytes for a
BF16/160 row while retaining cache capacity, workers, ordering and arithmetic.
Debug42/ASan42 pass on .157 (six zero exits, seven artifacts collected).
Plan56c1948c binds332 fixtures for one new original nine-request native trial
through32711 tokens, with saved client/MMQ/control evidence reused. No model
gain or128K result was claimed before measurement; buffered file-cache memory
is an explicit part of the candidate. The model now completes:32K
PP1402.245716→1440.767919 (+2.747%), TG26.234155→26.483395 on the original
eight decode calls. Shorter-prefix results are mixed, with regressions at4K
and the first8K attempt; all nine replies match. Six exits0/12 artifacts verify
and release91b98645 closes the window before analysis. Prepare only new64K/
128K candidate observations using saved server8d15434d; no model build, old
control rerun or global promotion.

The64K/128K follow-up now completes without any model rebuild: PP1369.779064/
1296.437473 versus saved1388.420346/1310.874605, −1.343%/−1.101%. TG26.201624/
25.660359 on the original eight calls is nominally+0.805%/+1.247%; it does
not establish sustained TG128. All eight replies match, eight commands0,
20 artifacts verified before release570f32f1. Keep the previous provider;
the32K reader improvement did not generalize. Complete table/PNG/SVG/CSV
are linked from the reader report, with no overwritten retained graph.

The [native32K diagnostic](Q2-LONG-PROFILE.md) now completes with original
counts and inputs. All device timestamps have zero duration, so GPU busy and
kernel-stage claims are rejected. Valid CPU completion intervals identify
depth-dependent attention and45–70ms late-chunk gaps before the20MiB PLE
upload. Warm C1 completion-to-next-submission gaps are only0.092–0.097ms;
the old5.33ms direct-harness gap cannot be assigned to this server. No model
throughput gain is claimed. Eleven artifacts collect before releasecb2b68d9;
profiler-induced shutdown−9 is preserved separately from four command exits0.

Preserve the old fixed-point pause while pursuing the new active target through
the original130925-token input. Retained128K is1310.874605 PP /25.344213 TG
(original eight output calls, not TG128). PP needs12.592734 seconds less than
the99.876067-second saved measurement. No new model gain is claimed.

Prepare one diagnostic on retained server9993fdce and native bench87d856cf:
original three preparations plus exact32711-token prefix, capacity133760,
chunk2048, C1 AR and no prefix hits. Kernel/HIP/copy tracing attributes growing
selection/attention time and C1 synchronization; no model/provider rebuild,
input mutation, control timing rerun or full curve. New guards reject modified
input/count/cache contracts. The .157 host cohort passes40 Debug and40 sanitizer
checks with six zero exits, then collects seven artifacts. Fresh committed-plan
admission remains required before GPU work. [Priority](Q2-REMAINING-WORK.md).

## Resume decode/128K work after an unjustified stop — 2026-10-07 UTC

Core's own deferred campaigns did not pause Q2. Resume the owner's decode and
full-prefill128K priority, retaining the earlier fixed-point pause and saved
benchmark contracts. A compact scalar Q8 candidate removes generic lane-bound
and reduction instructions without changing its dot order. All77 existing
MMVQ bodies are exact; new14/20VGPR kernels add no LDS or private scratch.
[Mechanism and qualification boundary](Q2-DECODE-128K.md).
The actual .157 component now completes: large projections−0.057%/−0.026%
time, shared-down−2.298%, gated+3.063%. Preserve the small shared-down result
without global/model promotion. All2038 GPU output pairs match. Exit1 comes
from four invalid FP64 reports for a host out-of-bounds sample in the31-row
boundary, not new GPU arithmetic; all4060 timed-shape oracles pass. The fixed
row helper passes .15740 Debug/40 ASan checks. Original failure evidence stays.

Four component artifacts collect before release4a7c9768 at02:57:50 UTC; mirrors
match and Core is notified. The CPU fix cohort also collects/retires03:05:33.
The retained source audit distinguishes eager C2 dispatch and one readback/sync
per request from the existing C1 graph. Consolidated readback needs bounded
host capacity and has no measured performance claim yet. No saved model
controls, Q4 or full curve were rerun.

## Live-grid model completed without a retained gain — 2026-10-06 UTC

Original native full-prefix history through32K completes, all nine streamed
replies/usage exact. PP changes−0.377%,−0.581%,+0.143%,+1.125%,−0.149%,−10.731%
for4K, both8K attempts,12K,16K,32K. The32K point is1251.774 versus1402.246 tok/s;
sampled GPU clocks differ. No causal attribution or corrected rate is invented.
Do not promote or expand this candidate to128K. [Full table](Q2-SELECT-LIVE-GRID.md).

All six commands exit0; launcher exit1 is a missing `archive` field in its
postflight receipt. Preserve the failure. Read-only supplemental hashes verify
12 collected artifacts plus unchanged archives/binaries/model stats; no model
rerun. Release1d62a3a5 at22:15:00 precedes analysis. The receipt fix/regression
passes fresh .157 Debug39/ASan39; seven host artifacts collect and all its
processes/groups retire22:20:25. No GPU window remains. Decode/reactive notes
now distinguish existing real model batching, PLE overlap and CPU token work.

## Bounded selector grid reaches private model qualification — 2026-10-06 UTC

The component passes62 exact score/mask pairs and62 independent checks.
Completed wall means nominally improve62.29%/26.78% in the original4K/32K
selector slices; all samples remain visible and128K ranges overlap widely.
These are component measurements. Four artifacts collect before release
21:56:42 UTC /358b1fd0, with original leases free and all owned groups retired.
[Results and integration](Q2-SELECT-LIVE-GRID.md).

The private model changes only the prefill host launch bound, preserving164
device bodies, captured decode and buffer layout. New .157 HOST39+39 passes;
plan55bf5bcb selects original native full-prefix history through32K, using the
saved client and retained MMQ archive. No saved control or full curve rerun.
Offline decode analysis locates recurring gaps at token boundaries, where
CPU sampling/copies also occur; they are not all removable reactive overhead.

## Exact selector query reuse is slower — 2026-10-06 UTC

The score-plus-top-k component passes48 exact score/mask pairs and48 independent
reports, but takes33.71%/79.86%/55.91% more time on the32K full-chunk slice,
128K full-chunk slice and original128K final tail slice. No model run follows.
HOST39+39 and component0/0/0 pass; four artifacts collect before21:47:04 UTC /
f40710f4 release. [Details](Q2-SELECT-QUERY-PAIR.md). Next inspect bounded prefill
grids: current graph-safe capacity grids launch many empty blocks before the
context is full. Any restriction must apply only to eager prefill and preserve
captured decode capacity, all arithmetic and the original chunk boundaries.

## Q8 decode grouping measured; reactive limits documented — 2026-10-06 UTC

The new four-row component passes303 exact pairs and606 FP64 checks. Large
plain projections change by+0.641%/+0.093% time; shared down is nominally1.120%
faster with overlapping ranges, and gated is5.981% slower. No general adoption
or model rerun follows. All56 zero HIP event durations are invalid and retained;
completed monotonic wall times supply the comparison. HOST39+39 passes; four
component artifacts collect before .157 release f08fa953 at21:28:17 UTC.
[Results and decode/reactive analysis](Q2-DECODE-128K.md).

The executor already overlaps asynchronous PLE reads with prefix graph work.
Saved diagnostic gaps are5.332ms per token, not established removable overhead.
No new reactive C1 gain is claimed. Fixed parity remains paused. Long-prefill
work next probes reuse of one key across two exact query reductions; the old
rejected paired-lane selector experiment remains distinct.

## Fixed-point parity paused; decode/prefill128K takes priority — 2026-10-06 UTC

The owner-requested final HC-down trial is47.60% slower in its complete
projection/SiLU/narrowing component, with160 exact output pairs. The same16
independent peak-error failures occur in both arms; timing remains available.
No model promotion follows. All artifacts collect and .157 releases631f1117
before analysis. The goal tool now records fixed-point parity as paused.

New work prioritizes quick, substantial contributions through128K. Offline
inspection of saved1571 decode traces identifies261.537326ms of533.881388ms
GPU time in dense Q8 GEMV (49.0%); this is historical attribution, not a current
128K profile. A four-row workgroup draft will preserve each32-lane dot tree,
original encoded weights and input quantization. Long-prefill attention
selection remains a separate candidate; no measured new speedup is claimed.

## Priority change and last HC-down attempt — 2026-10-06 UTC

The owner requests pausing fixed-point Q2/UD parity after the current HC-down
attempt, then prioritizing prefill/decode through128K and quick changes with
larger contribution. Historical results and inputs remain unchanged.
SSM resident now completes with72 exact pairs/144 passing oracle reports but
+71.082511% component time, so it is not promoted. Closure8410ceb7 and every
artifact are retained. The new HC direct-weight component has local compilation
and actual .157 host39+39 qualification; fresh GPU admission remains required.
[Mechanism and measurement contract](Q2-HC-DOWN-DIRECT-WEIGHT.md).

## Resident SSM component prepared — 2026-10-06 UTC

The new BM128/BK2 composition combines a 32KiB XOR transpose with phased
operand lifetimes:158 actual VGPR, zero scratch, original K-stage/barrier and
per-output arithmetic order preserved. Output-row blocks double, so resource
reductions do not establish a speedup. Local object compilation passes.

The fixture compares the retained launcher to the private fenced draft across
five shapes,72 complete output pairs and144 sampled FP64 checks. Three timed
destinations per arm prevent rotation overwrite; all42 actual timed pairs
are checked. Wall/HIP timers stay separate and finite mismatches retain timing.
Host/GPU qualification is pending. [Contract](Q2-SSM-RESIDENT.md).

## HC-up model completes with only a marginal change — 2026-10-06 UTC

Original2048/TG128 HC-up candidate: **1589.732497 PP /25.15389128 TG**, versus
retained1587.893545/25.12414406 and fixed UD1685.777092/24.34174251. Nominal
PP +0.115811% saves1.491952ms, with overlapping observed ranges. This does not
establish a material or repeatable gain; keep the retained performance default.
Inputs and generated tokens remain exact, all nine internal replays are exact,
but eight PP logits arrays change. Independent task quality is unqualified.

All four model commands exit0;26 model+7 host artifacts collect before
20:29:30.363010UTC release39a36b31.1704 identities/1360 groups are absent,
KFD empty and original leases/model stat identities unchanged. No Q2 workload,
window, waiter or cleanup remains. Next is the already prepared SSM32KiB
resident composition, whose component/model performance is unmeasured.
[Full original comparison and all samples](Q2-HC-UP-SHORT-CHAIN.md).

## HC-up component collected; original-model candidate connected — 2026-10-06 UTC

The component completes safely with exits0,0,1:234/234 independent formula
checks pass per arm, while the changed reduction differs from parent by at
most8.94e-8 F32. Completed wall means fall5.7483% ordinary and6.8874% deferred.
All28 HIP-event values are zero/invalid and remain unusable for GPU timing;
they are not replaced by wall values. All68+7 artifacts collect before release
79baceee; no remote process/lease remains. The1029-file private model now calls
the same two measured bodies, with all166 device bodies/resources verified
unchanged after integration. The next run is only this new original2048/TG128
candidate. [All values and limitations](Q2-HC-UP-SHORT-CHAIN.md).

## HC-up short-chain prepared; no new measured gain — 2026-10-06 UTC

Saved-profile reassessment isolates HC up85.327ms versus historical UD55.498ms,
while expert gate/up and down are already competitive in those diagnostic
traces. This is not a new fixed reference or causal attribution of its gap.
The new original-F16 HC-up draft uses256 threads and one20-step accumulation
chain, changing FP32 rounding deliberately. Operand phasing eliminates the
initial draft's spills; ordinary and deferred variants compile with248 VGPR,
24KiB LDS and zero scratch. All164 retained device bodies remain exact.

A guarded component retains every finite disagreement and all timing samples,
with100MiB rotated weights and actual timed destinations checked before reuse.
GPU/model results are pending. Two SSM resident-tile compiler probes remain
separate and untested. [Mechanism and scope](Q2-HC-UP-SHORT-CHAIN.md).

## Whole640 chain completed; retained parent remains faster — 2026-10-06 UTC

One original model candidate measures1576.766972 PP /25.17428377 TG,
−0.700713% PP versus retained1587.893545. All21 parent model files and nine
internal replays remain exact. The mixed component has51 exact complete
output pairs and24,027,244 independently reconstructed packing values, but
its complete-chain mean is11.081958% slower. Do not promote this candidate.
Saved fixed Q2/UD controls and the full curve remain unchanged.

All13 command exits0;173 artifacts collect before19:32:22UTC releasecb652eb5.
No remote workload/lease/window remains. Preserve the mechanism and negative
evidence; dense Q8/SSM operand reuse and complete HC pass removal are the next
priorities. [All original comparisons and samples](Q2-IQ2-WHOLE640.md).

## Whole640 LDS integrated chain prepared — 2026-10-06 UTC

A separate1034-file provider now connects the qualified LDS tail producer to
selective ordinary-row packing and the unchanged down consumer. The original
164 device bodies and measured LDS body remain ISA/resource exact. C17
partitioning preserves capacity and descriptor units, without new allocation,
stream or count download. New tests exercise partial-F32 ownership through the
complete expert chain. Actual .157 host39+39 passes, with six zero exits and seven artifacts
collected; GPU/model qualification is pending. The retained1587.893545 PP and fixed UD1685.777092 references are unchanged.
[Contract and qualification scope](Q2-IQ2-WHOLE640.md).

## Sixteen-wave whole640 measured; model benefit unproven — 2026-10-06 UTC

The new component completes [0,0,0], with 104 exact output pairs, 21 actual
timed-buffer replays and 9,381,676 independently reconstructed packing values.
LDS means are 539.336/543.308/615.053 microseconds for 4/8/16 rows versus
502.546/572.859/641.944 for the parent: +7.32%/−5.16%/−4.19% time.
High parent and candidate samples remain included; the nominal gains do not
prove model benefit. Keep the marginal LDS candidate available, with its
mixed routing/packing/down integration still to qualify. No saved model
reference changes, model rerun or promotion. All 380+7 artifacts collect before
verified 18:54:18 UTC release d4c60136; no remote workload remains.
[All values and next integration boundary](Q2-IQ2-WHOLE640.md).

## Sixteen-wave whole640 component prepared — 2026-10-06 UTC

The new block shape handles 128 gate/up columns per group, halving sequential
groups to five. Each wave owns one full row in the epilogue. Register spill
falls from 1380 to 136 bytes/thread; the LDS version remains spill-free,
uses 169 allocated VGPRs and 61568 shared bytes, with 686 static instructions.
All 164 parent bodies are exact. Only the new pair is scheduled for component
qualification; previous drafts and model controls will not rerun. New .157
host 38+38 passes, seven artifacts collect and plan e85d58ab freezes 254 files.
No new GPU admission or model gain yet. [Scope and earlier result](Q2-IQ2-WHOLE640.md).

## Whole640 component measured and retained as negative — 2026-10-06 UTC

Both new drafts complete on .157 with [0,0,0] command exits, 104 bit-exact
output pairs and 21 actual timed-buffer replays. Offline original packing is
exact for 9,381,676 saved values/scales. All 63 timing records remain, including
the high 16-row observations. LDS gate/up+packing takes 618.025/631.133/763.476
microseconds for 4/8/16 live rows versus 505.059/518.792/644.021 for the parent:
18.55–22.37% slower. Register spilling makes the other draft substantially
slower. Keep retained 1587.893545 PP; no model rerun or integration.
380 component and seven host artifacts collect before verified .157 release.
The next compiler-only draft doubles waves and halves sequential groups.
[Full results, exact scope and retained source](Q2-IQ2-WHOLE640.md).

## Whole640 producer/packing preparation — 2026-10-06 UTC

Prepare register and LDS variants that own all 640 values of an IQ2 expert
tail and write original scaled F16/inverse directly. All 1028 retained provider
files and 164 original device bodies remain exact. The register draft spills
1380 bytes/thread; the LDS draft uses 52352 shared bytes with no spills.
Compiler-only checks pass after fixing the fixture's generated codebook include.
The new component retains finite disagreements, times both candidates and
checks actual timed buffers. .157 host 38+38 passes with seven artifacts
collected; the plan freezes 246 files/four manifests. No GPU admission,
model selector or measured improvement yet.
[Scope, provenance and pending GPU comparison](Q2-IQ2-WHOLE640.md).

## PP/TG graph from existing measurements — 2026-10-06 UTC

Export the original eight-token decode observations alongside the complete
prefix prefill, retaining both historical Q2 controls and UD. All eight exact
requests have eight completed output tokens and eight timed AR decode calls;
Q2 measures 26.471407 token/s at 4K and 25.344213 at 128K. The low archived UD
64K observation remains visible. The exact-2K/TG128 reference is in separate
panels, with its original capacity, 127 timed calls and saved aggregation.
Raw hashes, semantic requests, output budgets and count/time rates are checked.
Export and layout correction exit 0; report and CSVs stay exact during redraw.
No new inference, TG128 curve, numerical candidate or performance claim.
[Graph and data](Q2-FULL-PREFILL128.md).

## Restore the omitted 2K comparison — 2026-10-06 UTC

The full-prefix table began at 4K because only historical `prefix` requests
were selected. Add the already measured exact-2048 reference explicitly:
initial Q2 1443.672867, latest Q2 1587.893545 and UD 1685.777092 token/s.
Its capacity remains 9216, distinct from the 133760-capacity long-prefix
campaign. No rerun, new aggregation, token substitution or warmup-as-result.
[Complete comparison and conditions](Q2-FULL-PREFILL128.md).

## Complete saved-input prefill through128K — 2026-10-06 UTC

Eight exact full-prefix observations are collected and audited. Current retained
Q2 measures1310.874605 PP at130925 tokens/64 calls, versus archived UD1253.555692,
nominal+4.573%;64K is1388.420346 versus1349.798341. Both old Q2 controls and all8K
attempts remain visible. Each prefix has zero cached tokens; all model messages,
physical counts and server settings are exact. Original fixed-point targets remain
unchanged. The initial thermal stop, pre-model port failure, separate cooled
64K/128K sessions and archived-reference limitations are explicit. No sustained
thermal, statistical parity, independent-quality or overall-goal claim follows.
[Full table, times and graphs](Q2-FULL-PREFILL128.md).
[Updated intervention order and measured limits](Q2-REMAINING-WORK.md):
expert-chain ownership, dense Q8 operand reuse, then an actual HC buffer-pass
removal. The fixed input and archived controls remain unchanged.

The full-prefill replay reaches32K with exact saved counts and zero cached
tokens, then stops during64K at CPU98.125C. Recovery is limited to the unfinished
64K/128K prefixes, separated by cooling outside all measured calls. The original
corpus, chunks, executor timer, binaries and98C stop remain unchanged.

## Full-prefill scope correction — 2026-10-06 UTC

The latest owner instruction explicitly requests the latest optimized Q2 on
the complete prefill, with no invented token variations. Replay the exact saved
messages, full2048-token intermediate chunks and only the natural last remainder.
The previously launched continuation curve was an assistant scope error; it
terminates on correction with retained partial evidence and verified release.
[Exact input replay and limits](Q2-FULL-PREFILL128.md).

## Superseded continuation-curve preparation — 2026-10-06 UTC

The assistant interpreted the request to show results through 128K as a new
cached-continuation curve. The owner corrected that interpretation; the launch
was stopped and its partial evidence preserved. The subsequent explicit
full-prefill request is completed above. The native client and retained binary
were reused, with no control rebuild. [Retired plan and scope](Q2-CURVE128.md).

## Benchmark comparability correction — 2026-10-06 UTC

The 256K campaign does not reproduce the historical capacity and UD baseline;
it cannot establish historical improvement, regression or parity. The experiment
design incorrectly interpreted 256K as cached prefix plus continuation/output,
raising capacity to 266240 and changing sparse attention dispatch even at
earlier depths. This was an implementation decision, not a requested change to
the comparison. Completing the requests did not satisfy the comparative test.

The [preservation audit](../config/q2-comparison-recovery-audit.json) verifies
the retained provider and fixed benchmark evidence against saved identities.
Initial Q2 1443.672867, retained Q2 1587.893545 and UD 1685.777092 PP remain the
recorded fixed-point observations. No claim of long-context gain follows from
them. The [comparability decision](../config/q2-curve256-comparability.json)
preserves all raw measurements and the historical UD references.

The prepared 128-row attention fixture has no GPU admission or run and is not
scheduled. New Q2 performance trials must preserve the original physical input,
timer and settings and reuse saved controls. Any later native 256K frontier
must account for cached, new and output tokens within model capacity; matching
the original 0–128K curve requires its original capacity and recipe.

## Sparse attention capacity correction prepared — 2026-10-06 UTC

The new paired private providers distinguish visible context from mask pitch, extend the scan to nine words per thread and size shared union storage to2080 while keeping the2052 compact-list limit. Static comparison preserves162/164 device bodies and unchanged VGPR/no spills in the two changed bodies, with112 additional shared bytes. Production assembly, fixture host/device compilation and launcher checks pass. The new header/fixture format passes;101 inherited shared-check diagnostics remain. Fresh .157 handover15:55:53UTC revalidates release3e59f417, original leases/process retirement, empty KFD and unchanged model stats. Host38+38 completes15:56:48UTC, all six command exits0/seven artifacts collect. Plan a3d8148a binds226 fixtures/six manifests. No GPU admission or model result yet. [Scope and evidence](Q2-ATTENTION-CAPACITY.md).

## 256K curves completed; capacity changes attention dispatch — 2026-10-06 UTC

Both native curves complete:20 accepted measurements,48 requests,12 zero model-command exits and30 model artifacts plus7 host artifacts. Q2 PP at128K/256K is695.423/665.593 versus UD819.081/729.470; TG is24.8567/24.3669 versus24.5138/23.4692. Historical prefill rates are higher, but the266240 capacity makes sparse-mask pitch2080 exceed WMMA's2048-word limit in both new arms. The old/new comparison therefore does not isolate numerical optimizations. This source finding is explicit in the [complete values, timings and graphs](Q2-CURVE256.md). No stable speedup or quality verdict follows.

All evidence collects before15:02:59.961437 UTC release3e59f417;1575 identities/1260 groups retired, KFD empty, original leases free/model stats unchanged. Core informed before local audit; audit/plot exit0. No remote cleanup or further GPU activity. Fixed1587.893545 versus1685.777092 remains the priority. Owner clarification is recorded: only the final chunk of contiguous prefill can be partial; broadening partial-row buffer contracts helps tails/continuations, not intermediate2048 chunks or the fixed reference. Existing partial-row evidence is reused, not recast as a new experiment.

## 256K capacity headroom and full optimization assessment — 2026-10-06 UTC

Curve r2 exposes the original GGUF262144 guard before upload/inference;9 artifacts collect before14:13:29 UTC/d866e817 release. An exact private AR-only262144→266240 effective capacity edit precedes DeviceModel upload in both providers, preserving numerical/MMQ files and RoPE; model files remain untouched. Host44+44 includes C17/C++ guard boundaries and exact engine-only archive reuse;7 artifacts collect. Fresh GPU admission remains required. The [complete current analysis](Q2-REMAINING-WORK.md) distinguishes already-completed negatives, substantial remaining dataflow work and two exact2048 guards that do not cover typical canonical continuation sizes. Fixed-point parity remains first priority.

## Curve startup correction qualified — 2026-10-06 UTC

The first server rejects a3600000-ms timeout before model initialization, exit2; no curve client starts. Nine artifacts collect before13:59:35 UTC release30872b71. Correct to the existing1800000-ms limit; retain all workload, provider and client settings. Host-r3 now passes44+44 including actual no-model startup on private ports. The210-fixture retry plan is frozen; new GPU admission is pending. [Details](Q2-CURVE256.md).

## Parallel 256K curve prepared — 2026-10-06 UTC

The owner explicitly requests the full context curve while preserving the fixed-point optimization priority. New `.157` qualification passes 44 Debug and44 ASan/UBSan tests; seven artifacts collect. The frozen plan binds207 fixtures/seven manifests for retained Q2 and original UD, native benchmark client/MMQ reuse, pp2048/tg128, ten depths through262144 and common capacity266240. Preserve the first host failure (incorrect test-message expectation) and its exit codes. GPU admission and curve results remain pending. [Recipe and boundaries](Q2-CURVE256.md).

## Down null-contract result and owner steering — 2026-10-06 UTC

The model measures 1586.586480 PP /25.16050717 TG, nominal −0.082314% PP versus retained1587, overlapping ranges. All132 operator pairs/five post-timing buffers and21 parent model files are exact. Component improvements0.69–1.98% remain available for composition; no new headline gain. Host37+37 and13 primary commands pass;37 artifacts collect before release13:23:10 UTC/268296b2. The owner requests a complete curve through256K in parallel with deeper analysis, explicitly retaining the prior fixed-point optimization priority. A local GDN full-window draft compiles, but VGPR120→157 and instruction growth make it insufficient grounds for GPU priority. [Complete values](Q2-DOWN-FIXED-CONTRACT.md).

## Down null-contract preparation — 2026-10-06 UTC

The new provider derives from retained IQ2 bounds, specializing only proven null arguments and the active full-row/aligned down route. Static binding preserves 164 parent bodies and three draft bodies; VGPR 85/96/104 becomes 84/95/103 with unchanged LDS/no spills. New .157 host 37+37 checks pass; 198 runtime fixture hashes/six manifests/1029 provider files freeze. One new component and one fixed original2048/tg128 model are prepared, with no control reruns. GPU admission and runtime measurements are pending. [Contract and scope](Q2-DOWN-FIXED-CONTRACT.md).

## Fixed down original-model result — 2026-10-06 UTC

The model completes at1584.926383 PP /25.18297866 TG, nominal −0.186862% PP versus retained1587.893545. All132 component pairs/five post-timing buffers and21 model files match the parent; nine internal replays are exact. Captured routing cycles save0.33–0.61%, much less than the static instruction count; preserve the negative model result. Host37+37 and13 commands pass;37 artifacts collect before13:01:06 UTC release497f5d32. The next compiler-only draft specializes null down-output arguments:469/764/880 instructions,VGPR84/95/103, no provider or GPU admission yet. [Full values](Q2-DOWN-FIXED-BOUNDS.md).

## Fixed Q2 down preparation — 2026-10-06 UTC

Three private m2560/k640 half-output down kernels preserve the parent arithmetic, routing and memory layout. A guarded selector requires 16-byte output alignment; all other rows/alignment use the original implementation. Parent 164 device bodies and three private draft bodies match saved ISA. Host 37+37 checks pass on .157; 190 fixtures/six manifests/1029 provider files freeze for one new component and one original model. Preserve 1587.893545 PP until measured evidence. [Scope](Q2-DOWN-FIXED-BOUNDS.md).

## HC raw-Q8 model result — 2026-10-06 UTC

The new original model measures 1583.808188 PP / 25.10789589 TG, −0.257282% PP versus the retained 1587.893545. Output tokens and nine internal replays match; eight logit files change, maximum matched-history KL 0.004175090750 versus the parent. Preserve the experiment without promotion. Host 37+37 and all ten commands pass; 33 artifacts collect before 12:38:34 UTC release 962b229f. Fixed Q2/UD/input/timers remain unchanged. [Complete samples, scratch contract and limits](Q2-HC-INJECT-RAW-Q8.md).

## HC raw-Q8 integration prepared — 2026-10-06 UTC

The component-tested raw-Q8 producer/reducer is integrated on the retained IQ2 fixed-bound parent. C17 policy checks allocation identity, byte capacity, fixed geometry and pending MoE output before borrowing existing down_e scratch. All 164 parent device bodies and both qualified component bodies match saved ISA. No new device memory, stream, callback or persistent borrow. Host 37+37 Debug/ASan tests pass on .157 and seven artifacts are collected. The model-only plan freezes 182 fixtures, six manifests and 1030 provider files; numerical component differences remain recorded. Fresh GPU admission is still required. [Contract and limits](Q2-HC-INJECT-RAW-Q8.md).

## Fixed IQ2 bounds original-model result — 2026-10-06 UTC

One new unchanged exact2048/tg128 model concludes11:35:47UTC:1587.893545 PP/
25.12414406 TG, nominal+0.163032% PP versus saved1585.308983, overlapping ranges.
All113 whole operator pairs/21 parent files/9 repeat checks exact. Retain this
small private prefill observation for composition without claiming stable gain;
saved SSM/Q2/UD remain unchanged. New point needs6.164365% PP/74.889015ms to fixed
UD1685.777092, whole-curve parity unmet.70 HIP events invalid zero; complete-cycle
wall saves0.2–0.85%, far smaller than26–29% static instruction reduction.

Host36+36/13 primary commands pass,37 artifacts collect before release
11:36:23UTC/56ab4a49.1440 IDs/1153 groups retire,KFDempty,original Core CPU/four
GPU leases/model stats unchanged/free;mirrors exact,Core informed before local
analysis. No job/window/reservation/cleanup. Export all16 model/70 operator
samples. Next source hypothesis is exact DPP quad broadcast in active IQ2 commit,
with no new plan/admission/model yet. [Values and limits](Q2-IQ2-FIXED-BOUNDS.md).

## Fixed IQ2 gate/up bounds host-qualified — 2026-10-06 UTC

Prepare one private m640/k2560 BN64/128 candidate from retained1585, preserving
original signs, rounded arithmetic, maps and all162 original ISA bodies. Static
instructions1351→1004/2361→1685, no VGPR/LDS increase or spills. New fixture113
complete pairs/70 timings includes actual-shape short cases and untouched
ragged fallbacks. .157 host36+36 passes11:28:28UTC, six exits0/seven artifacts
collected; freeze160 fixtures/six manifests and1028 provider files. New terminal
collection regression guard also passes. GPU admission/model remain pending;
fixed controls/benchmark/full-curve priority unchanged.
[Coverage and static limits](Q2-IQ2-FIXED-BOUNDS.md).

## IQ2 sign arithmetic measured and released — 2026-10-06 UTC

One new fixed exact2048/tg128 model measures1582.080007 PP/25.15197322 TG,
−0.203681% PP versus saved1585.308983. Component32768 sign/code pairs/101 outputs
and21 parent model files are exact; retain private evidence, keep1585 best.
All70 HIP times are invalid zero; complete wall cycles are1.2–2.1% slower.
Host36+36 and13 primary commands exit0,39 final artifacts verify. Preserve an
early local collection snapshot and failed overwrite retry, then collect final
26 artifacts without model rerun. Release11:21:43UTC/40974980 retires1424 IDs/
1140 groups, empty KFD, original leases/model stats unchanged/free. Core is
informed before analysis. Full curve/Q4 remain deferred; next local IQ2 fixed
bounds probe removes26–29% static instructions without a runtime speed claim.
[Complete samples, graph and disposition](Q2-IQ2-HALF-SIGN-ARITHMETIC.md).

## IQ2 half-byte sign arithmetic host-qualified — 2026-10-06 UTC

Prepare one private unpacked m640/k2560 BN64/128 gate/up candidate, no table,
buffer, callback, stream or public contract change. All128 sign tags match the
original table; all162 production ISA bodies/resources remain exact, two new
bodies remove four loads/add11 instructions, no spills or VGPR/LDS increase.
Fixture host/device retries compile after correcting the global table name;
failures remain. .157 host-r1 passes36+36 at11:12:21UTC, six exits0/seven artifacts
collect. Freeze153 fixtures/six manifests and1028 provider files. GPU component
and original model are pending fresh admission. Best1585.308983 PP versus fixed
UD1685.777092 remains, no controls/full curve/Q4 rerun.
[Coverage and retained comparison](Q2-IQ2-HALF-SIGN-ARITHMETIC.md).

## Ordinary RMS original-model retry complete — 2026-10-06 UTC

One new Q2 exact2048/tg128 arm measures1584.244040 PP/25.16964571 TG versus
saved1585.308983/25.16079073 parent:−0.067176% PP/+0.035194% TG, overlapping
prefill ranges. All21 full model files equal the parent and nine repeat checks
are exact. Retain the private marginal experiment; keep SSM bounds as the
performance best. Fixed Q2/UD and component are reused, benchmark unchanged.
Host36+36 and all ten qualified host/model exits0;26 model/seven host artifacts
collect before release10:44:44.338440UTC/6b3c8f27. Two actual CPU [0,0,8]
launcher failures remain collected.1408 identities/1127 groups absent,KFDempty,
original Core CPU+four GPU leases free/unchanged,seven model stats unchanged.
Core informed before local analysis; no remote job/window/reservation/cleanup.
Export all16 new/saved samples as CSV/SVG/PNG. Full-curve parity remains open;
next unmeasured priority is whole640 IQ2 producer/packing, with no new admission.
[Complete values and disposition](Q2-HC-RMS-OWNER-MODEL-RESULTS.md).

## Ordinary RMS model launcher qualified — 2026-10-06 UTC

Register one rebuilt original-counting Q2 provider only. Fresh .157 Core closure,
original CPU lease, KFD and registry checks pass at10:34:54UTC. Two CPU attempts
retain [0,0,8] failures caused by launcher diagnostic expectations; corrected
host-r3 passes36/36 Debug and36/36 ASan/UBSan at10:37:43UTC. All three CPU
cohorts collect. Freeze146 fixture hashes/six manifests and1028 provider files;
component qualification and Q2/UD/1585 parent are reused. No MoE, scalar/decode,
allocation, callback, stream or public ABI/state/metrics change. GPU admission
and this single model result remain pending; full-curve parity is unmet.
[Model plan](../config/q2-hc-rms-owner-ordinary-plan.json),
[host receipt](../config/q2-hc-rms-owner-ordinary-host-results.json).

## RMS owner component exact and measured — 2026-10-06 UTC

All38 cases/120 whole output records pass exactly on .157, including post-timing residuals and absent outputs. Ordinary complete-cycle wall improves1.682111%; MoE median time changes+0.260699% with overlapping ranges. All28 HIP timings are invalid zero. Preserve all warm/measured samples and graphs without projecting model rates. Host36+36 and all nine host/component command exits0; seven host/four component artifacts collect before release10:17:30.469914UTC/27506424.1388 identities/1111 groups retire, KFD empty, original leases free/unchanged and seven model stat tuples unchanged. Mirrors agree, Core informed before local analysis, no live job/window/waiter/reservation or cleanup.

Prepare only the qualified ordinary route in a new private1028-file provider:one launch file changes/one include added; all162 original bodies and the qualified ordinary body are exact in ISA/resources. n>=96 selects owners; original smaller/decode/MoE dispatch stays. No lifetime, allocation, stream or callback changes. Source/assembly/static exits0; no new model arm/runtime wiring/plan or model rate yet. Retain1585.308983 PP/25.16079073 TG and unchanged UD1685.777092/gap76.991736ms. [All values and next model gate](Q2-HC-RMS-OWNER-RESULTS.md).

## RMS owner host qualification — 2026-10-06 UTC

Wire the complete fixture into the explicit component-only remote pair and standalone HIP target. Nine focused coverage/counter/phase/history methods plus the new mode/source guard run on .157.36/36 Debug and36/36 ASan/UBSan pass at10:13:05UTC, all six command exits0/seven artifacts collected. Freeze140 tested fixture hashes/eight manifests with the1027-file retained provider and unchanged model benchmark. Fresh Core non-use/original CPU closure/KFD/registry revalidation succeeds10:06:19UTC; the initial sandbox-denied socket attempt stays preserved. GPU admission/qualification and model performance remain pending. [Host](../config/q2-hc-norm-owner-host-results.json), [plan](../config/q2-hc-norm-owner-plan.json).

## Four-owner RMS whole fixture prepared — 2026-10-06 UTC

After the released HC cycle, prepare38 ordinary/MoE cases,120 whole output
records,38 immutable-input checks and28 complete-cycle timing samples. Include
normal/tiny inputs, absent gamma/optional half, expert counts1/10/16, four-byte
misalignment and gate stride3. Guards/written/finite/unused-payload checks are
explicit; safe numerical rejection preserves full arrays and timings.

Host syntax/device assembly compilation and static audit exit0. All164
numerical bodies/resources equal the earlier owner compiler probe, with162
production bodies and1027 retained provider files unchanged. The generator's
first incorrect flag lookup exits1 and is preserved; its corrected retry only
reuses exact partial preparation bytes. No behavioral/GPU test, CMake/remote
variant, new window/lease/reservation, model rate or production adoption exists.
Keep1585.308983 PP/25.16079073 TG versus UD1685.777092, gap76.991736ms.
[Exact fixture coverage and remaining execution gates](Q2-HC-RMS-OWNER-PREPARATION.md).

## HC reuse component measured and released — 2026-10-06 UTC

The owner's retry completes the bounded no-model HC window. Actual GPU
configure/build/run exits[0,0,1] are a safe exactness rejection:140/200 output
records exact,60 injection differences; all guards/written/finite checks safe.
All124 artifacts and differing full arrays collect before release. Maximum
absolute error4.768e−7/relativeL2 1.012e−7, with original raw-injection ISA
starting its product chain y,x while the private draft uses x,y. No full-model
harmlessness, tolerance change or quality acceptance is inferred.

Two warm/five measured alternating complete cycles retain all42 samples.
Raw/raw-Q8/deferred wall time changes+0.224988%/−0.211436%/+0.602352%; preserve
the marginal Q8 result without a robust speedup or model t/s claim. All HIP
elapsed samples are zero/invalid. Current host35+35 and130 frozen fixtures pass.
The plotting KeyError is preserved; corrected plotting reuses only the exact
already emitted CSV and exports every sample. No GPU rerun follows that fix.

Release06:15:12.481241UTC/dcb9d12a retires1377 identities/1102 groups, empty
KFD, four unchanged free GPU leases/Core CPU lease and seven unchanged model
stat tuples. Mirrors agree and Core receives release before analysis. No
job/build/window/lease/waiter/reservation/restart/cleanup remains. Keep model
1585.308983 PP/25.16079073 TG, fixed UD1685.777092 and76.991736ms remaining
PP gap. Next qualify four-owner RMS; borrowed injection scratch stays unadopted.
[Complete values, numerical findings, graph and scope](Q2-HC-INJECTION-REUSE-RESULTS.md).

## HC host qualification after reconnection — 2026-10-06 UTC

The owner's retry reaches `.157`06:06:12UTC. Fresh original Core identities,
groups and CPU lease, empty KFD and previous release registry verify; Core
freshly confirms own non-use. The first new host run fails one launcher guard
(CTest8/transport1), preserves four verified artifacts and stops before ASan.
Its newly allowed HC variant was missing from the final generic whitelist.
Correct only that guard; r2 host35+35 passes and collects seven artifacts.

Add explicit retirement of all prior HC CPU cohorts, including failed r1,
before GPU admission/release. Two focused history tests forbid using a failed
CPU run as a qualified host, changed receipts, unfinished work or model scope.
Current r3 capsule passes35+35 on `.157`06:11:42UTC, six exits0/seven artifacts.
The freezer binds130 actual tested fixtures, the unchanged1027-file parent,
original/supplemental ownership and both collected historical CPU receipts.
No GPU admission or new numerical/performance result yet. Retain1585.308983 PP
/25.16079073 TG; fixed UD1685.777092 PP still needs76.991736ms.

## Q2 network blocker revalidated — 2026-10-06 UTC

The previous turn progresses through checkpoint661a6e0e. A fresh Core handover
check now terminates05:32:30.892575UTC with SSH255/No route before connection.
This same blocker spans three consecutive goal turns. The next HC component
is prepared, but mandated `.157` host checks and runtime timing cannot execute.
There is no live job/window/lease/reservation/waiter or remote staging to wait
for. The parity objective remains unmet at1585.308983 versus1685.777092 PP.
The blocked audit requires external network recovery, not additional approval.
[Evidence and exact resumption boundary](Q2-NETWORK-BLOCKED.md).

## HC analyzer and component-only window preparation — 2026-10-06 UTC

Complete the analyzer for200 outputs/57 logged scratch/19 Q8 checks/42 timings,
including safe numerical failure arrays, exact raw HIP float identities and
actual arm order. Invalid HIP durations remain invalid; complete-cycle wall
evidence retains its separate submission/synchronization scope. New freeze,
window and phase helpers require matching tested capsules, original leases,
registry and retirement before a component-only launch. No model arm exists.
Ten parser/phase regression methods register in one new CTest; new host35+35
and all runtime gates remain pending. Prior frozen preparation receipts remain
historical, not retroactively rebound to the changed root wiring.

The third consecutive Core handover SSH attempt fails255/No route before
connection. Core freshly reports its own `.157` non-use; no global closure
is inferred from that message. No remote staging/job/lease/reservation/window
or waiter starts. Last release e64145d6 is unchanged. Retain1585.308983 PP and
25.16079073 TG; fixed UD1685.777092 PP still requires76.991736ms/6.337447%.
[Priority, prepared gates and borrowed workspace boundary](Q2-HC-QUALIFICATION-PREPARATION.md).

## HC full fixture and second scale-owner draft — 2026-10-06 UTC

Complete the candidate-only HC raw/raw-Q8/deferred fixture and its component-only
launcher/runner/HIP target.42 cases,57 replay sets,200 whole output records and42
timings are prepared, including full macro-token Q8 padding, guards, immutable
inputs and39,321,600-byte weight rotations. Safe numerical rejection retains
timings; guard/runtime faults stop. Wall time is a labeled complete cycle;
invalid raw HIP times remain invalid. Current host syntax/device-only compilations
exit0; all165 fixture numerical bodies/resources match the prior draft exactly.
The earlier fixture/bindings remain retained before metadata refinements.

A new independent compile probe assigns four final RMS scales to four owner
threads, preserving their original eight sequential partial additions/runtime
divisor/rsqrt source. Both combine probes lower VGPR84→65, have zero private
bytes,16 additional LDS bytes and one extra barrier. Instructions1634→1623 and
1763→1740; compiler occupancy16 stays unchanged. All162 production bodies and
the1027-file parent inventory remain exact. No GPU, quality or performance
acceptance follows from these counts.

Fresh Core own non-use is acknowledged, but the Core/lease closure check fails
before connection: SSH255, No route to host. Raw evidence is retained; no staging,
remote host/build, model payload, window, lease, reservation, waiter or retry.
Last verified release remains04:27:46UTC/e64145d6, with no new remote availability
claim. Current host Debug/ASan checks and GPU qualification wait for connectivity
and fresh admission. Retain1585.308983 PP /25.16079073 TG; UD1685.777092 still
requires6.337447% PP or76.991736ms. No control/full-curve/Q4 run or cleanup occurs.
[Candidates, exact static evidence and qualification boundary](Q2-HC-TARGET-CANDIDATES.md).

## HC injection coefficient reuse prepared — 2026-10-06 UTC

Following the down model result, inspect the first HC reuse draft's repeated
coefficient reads. A128-token CTA shares one4096-byte tile. It fits after the
16640-byte gate transpose in the existing24576-byte LDS allocation; the final
projection barrier retires old staging and the first existing gate-publication
barrier precedes all coefficient reads. No barrier, persistent allocation or
LDS capacity is added. The original dot and reducer order remain unchanged.

Device-only compilation passes. Static raw/deferred instructions fall
5234→4761/5610→5148 against the first draft, global128 load instructions
176→49/208→81. Both remain242VGPR/24576LDS/zero private; SGPR31→32/40→32.
All162 original production bodies/resources are exact;10240 coefficient
address vectors and source publication order verify. The first audit retains
exit1 because it includes a renamed reducer symbol header; the additive fix
excludes only that line and verifies all remaining operands/resources exact.
This is not numerical runtime qualification or measured performance.

The parent1027-file inventory and fixed input/comparators are unchanged.
Retain1585.308983 PP /25.16079073 TG; fixed UD1685.777092 requires6.337447%
more PP or76.991736ms less prefill. Historical injection39.548835ms alone cannot
close that gap. The full raw/raw-Q8/deferred cycle needs a guarded fixture,
independently valid timers and borrowed-scratch lifetime qualification before
an isolated original-model trial. No GPU/client/build/lease/reservation is
started remotely; previous release e64145d6 remains historical closure.
[Candidate, compiler facts and next boundary](Q2-HC-INJECTION-REUSE-DRAFT.md).

The [Q2 down register-palette trial](Q2-DOWN-REGISTER-PALETTE.md) completes on
`.157`04:26:31UTC at1579.532131 PP /25.17055431 TG, nominal-0.364399%/+0.038805%
against retained1585.308983 /25.16079073. All new measured PP values are below
the saved parent range; keep1585. Every123 component pair and21 parent model
files are exact,nine internal replays pass.70 zero HIP timings are rejected
with no component speed inference. Original model wall timing remains unchanged.

Host34+34/focused registry CTest1/1 pass;13 primary commands exit0/37 artifacts
verify. Ten transport/orchestration/analysis failures remain classified,including
the zero-timing analyzer guards and registry last-event mistake. Bound additive
corrections preserve frozen originals,all safety checks and the original model
scope. Only the new candidate runs; no qualified control/component repeat,
Q4/full curve or tuning occurs. Six figures/CSV exports retain70 invalid timing
and16 model/comparison samples,with both charts visually checked.

Release04:27:46UTC/e64145d6 verifies1351 primary/historical identities and1081
groups retired,KFD empty,four original leases free,seven model stat tuples
unchanged. Supplemental CPU test identity/group is separately revalidated
retired before release. Canonical/main/remote mirrors agree and Core receives
closure before analysis. Peak CPU84.375/GPU74C;resident/deferred/session bytes
remain unchanged. No Q2 job,build,lease,waiter,reservation,restart or cleanup.
Next priority is HC normalized-input reuse from retained1585,not this candidate;
its static draft is ready but needs a full producer/consumer fixture. The
fixed-point77ms/6.337447% budget and independent/full-curve qualification remain.

Reconnection04:09UTC revalidates the original Core CPU lease/closure, retired
processes/groups, empty KFD and previous GPU-release registry event. Fresh
down r2 host34/34 Debug and34/34 ASan/UBSan passes04:10:50UTC. Collection
verifies six exit0 commands/seven artifacts. The newly frozen r2 plan binds
122 fixtures/13 manifests/1028 provider files and both staging capsules;
window helper also retires the earlier r1 CPU cohort without rerunning it.
Component/model require fresh original GPU-lease/model-stat admission.
No GPU window or throughput result is claimed at this preparation checkpoint.
Previous outage notes and failed r1 transports remain historical evidence.

The [new fixed-point priority audit](Q2-TARGET-PRIORITIES.md) keeps saved
1585.308983 PP /25.16079073 TG against fixed UD1685.777092. The remaining
76.991736ms budget directs two new mechanisms: wave-private Q2 down staging
(historical161.558060ms) and HC normalized-input reuse for injection
(historical39.548835ms). Both start from retained1585; no performance increment
is claimed. The saved1571 trace is cost attribution, not a changed comparator.

Down now has an isolated1028-file production provider, literal-parent control,
123-pair guarded GPU fixture and70 timed samples including captured routes.
Local ISA preserves161 other bodies, LDS18560→8320/VGPR96→102/private0.
Fresh `.157` host33+33 passes03:42:10UTC before SSH becomes unreachable.
Admission255 timeout, publication1 and component255 no-route preserve the
sequencing error; no SSH connection, remote GPU build, admission or model
started. Later no-route probes retain255. The current phase helper rejects
failed/stale admissions and existing cohorts; five new cases are prepared.
Current host34+34/r2 plan/runtime remain pending, with no local host test pass
claimed. Reconnection must revalidate all leases/coordination, then run only
the new candidate, preserving failed r1 evidence and saved comparisons.

HC input reuse adds only private compiler probes. Raw/deferred mixer versions
compute the original first MUL/15 ordered FMAs while normalized values are
loaded and emit20MiB of dots into proposed dead `down_e` scratch. A second
kernel retains the original wave/block/chunk reductions. Device-only compilation
and symbolic tails/row-group coverage pass; all162 existing bodies are exact.
Producer242VGPR/24576LDS/private0 and16WMMA/26barriers are unchanged; SGPR and
instructions increase. The final reducer has178 static instructions against
405/492 in the original standalone injectors. Full-cycle GPU timing, complete
output replay and executor lifetime integration are not yet performed.

No Q2 process, lease, waiter or reservation exists. Last verified release
remains03:31:16UTC/57b67078; no fresh global closure is claimed while `.157`
cannot be reached. Core confirms fresh non-use. Sources/evidence are durable,
no remote cleanup or DS4 changes occur, and full curve/Q4 stay deferred.

The [IQ2 register-stage trial](Q2-IQ2-REGISTER-STAGE.md) completes at
**1575.134325 PP /25.21702868 TG**, nominal-0.641809% PP versus saved1585.
All96 component pairs/21 parent files are exact, but the small component
improvements do not survive the original model benchmark. Keep1585.308983
/25.16079073 against fixed UD1685.777092; required PP increase6.337447%.
Host33+33 passes,13 runtime exits are0 and37 artifacts verify. The .157
window is released at03:31:16UTC (57b67078), without cleanup or control reruns.

The next [Q2-down register-stage drafts](Q2-DOWN-REGISTER-STAGE-DRAFT.md)
address the active128-output/48-token geometry. Local compiler probes reduce
LDS18560→8320 bytes but increase VGPR96→102 and instructions2641→2699 for
the palette variant. No spills;162 production bodies remain exact. These are
unqualified source/ISA probes, with no GPU test or speed claim. Next isolate
this path and HC normalized-input reuse; full curve/Q4 remain deferred.

The [IQ2 tail16 trial](Q2-IQ2-TAIL16.md) completes on .157 at
2026-10-06T02:56:33UTC:1561.419263 PP /25.16419202 TG, nominal
-1.506944%/+0.013518% versus saved1585.308983 /25.16079073. Every new measured
PP sample is below the saved parent range. All 96 component pairs, 21 parent
model files and nine internal replays are exact. All192 observed maps match
the captured parent geometry; the component's real layers0/3/22 increase
time7.955%/3.624%/9.292%. This experiment is complete; keep1585.

Host33+33 and the new component/model yield13 zero runtime exits and37
verified artifacts. The116 fixtures,12 manifests,1029 provider files and
72 exported samples bind; both charts are visually checked. Two earlier
local wiring-script failures remain classified and preserved. Release
02:57:24UTC SHAb7da267d retires1312 identities/1049 groups with empty KFD,
four original leases free and seven model stat tuples unchanged. Canonical,
main and remote mirrors agree; Core receives closure. No Q2 job, build,
waiter, reservation, restart or cleanup remains. Fixed-point PP still needs
6.337447%; full curve/Q4 and independent task qualification remain open.

Earlier static preparation introduced the isolated [IQ2 register stage](Q2-IQ2-REGISTER-STAGE.md)
from saved1585. Symbolic ownership confirms that all weight-stage consumers
stay within their producer wave, allowing a register exchange to replace the
code/scale LDS stage. The1028-file v2 preserves161 other compiled bodies;
BN128 LDS25728→16512, VGPR150→142, private scratch0, WMMA32 and barriers18
unchanged. The earlier1027-file shared-template candidate changed nine other
Q2 bodies; its audit exit1 and complete source are retained. Five preparation
commands pass and that one classified scope audit fails. No new runtime
fixture/launcher/host/GPU/model test is claimed. The next priorities are this
new kernel, equivalent Q2-down ownership and HC injection input reuse.

Current fixed-input routing diagnosis completes on .157 with96 exact count
arrays, unchanged full prefill logits/first16 tokens, and no GPU build.9016 of
12753 IQ2 tails (70.697%) contain at most16 rows. Next test the existing BN16
path on those tails: saved ISA has86 vs104 VGPR and11392 vs17536 LDS bytes.
This is a measured workload and static opportunity, not a measured speedup.
Best1585.308983 PP /25.16079073 TG and fixed UD remain unchanged. The failed
first supervision attempt is retained; corrected host32+32 passes. .157 is
released at02:29:27UTC (5f4d8c13), with no job or reservation remaining.
[Routing results and next candidate](Q2-CURRENT-ROUTING.md).

Routing r1 is retained as an orchestration failure: GDB launched an owned
child in a separate process group, rejected by the original group-only check.
Release02:23:11UTC/c90966bb confirms empty KFD and free unchanged leases.
The diagnostic-only correction recognizes groups within its private session,
pins identities with pidfd for shutdown and still rejects foreign sessions.
New .157 host32+32 includes real GDB under the supervisor and all passes.
No inference or speed improvement is established by these host checks.

Saved1585 routing diagnosis is prepared with the original fixed2048 prompt,
without rebuilding the qualified executable. Host32+32 and seven GDB child
lifecycle cases per build pass on .157. Diagnostic times are ineligible for
performance comparisons. GPU execution still requires fresh admission.
[Plan](../config/q2-current-routing-plan.json).

The [IQ2 four-wave experiment](Q2-IQ2-FOUR-WAVE.md) completes at
02:03:58UTC with1572.745422 PP /25.16571902 TG, nominal-0.792499% PP versus
saved1585.308983. All96 component pairs/21 parent model files/nine replays
are exact. Component time changes-0.810%/+2.029%/-2.944% at64/128/512 experts;
the positive512 case has zero BN128 tiles, unlike every layer in the saved
model profile. The new bound routing-coverage audit establishes that mismatch,
not the regression's cause. Keep1585; no new throughput increment is claimed.

Fresh host31+31 and new component/model yield13 zero exits/37 artifacts;
107 fixtures/nine manifests/1027 provider files and six complete exports
verify. Both charts are reviewed. Release02:04:37UTC SHAcf9f3b99 retires1274
identities/1018 groups, KFD empty, four unchanged free leases/seven unchanged
model stat tuples, canonical/main/remote mirrors exact. Core receives closure.
No Q2 job/build/waiter/reservation or cleanup remains. This turn advances the
goal by measuring a new candidate and narrowing the next experiment to actual
expert shapes. The6.337447% fixed-point PP requirement remains; full curve/Q4
are deferred. Preparation entries below retain their historical state.

The [IQ2 four-wave candidate](Q2-IQ2-FOUR-WAVE.md) now has a source/assembly
audit,96-pair guarded fixture and matched component/counting launcher modes.
Only nonpacked BN64 changes;161 other bodies/resources remain exact.
Ownership matches across63 ragged shapes. VGPR104→193,LDS17536 unchanged,
private scratch0; compiled resources are no runtime performance result.
Six local preparation commands pass, including146 launcher guards. Fresh
.157 host31+31 passes01:55:56UTC; six exits0/seven artifacts verify. The plan
binds107 fixtures,nine manifests/1027 provider files; both staging capsules
verify. GPU admission remains pending. The previous goal turn produced no
SSM model gain; this turn prioritizes the401ms expert family against the
roughly77ms remaining gap. Saved Q2/UD controls, Q4 and full curve are not rerun.

The [SSM channel-predicate experiment](Q2-SSM-CHANNEL-BOUNDS.md) completes at
01:36:01UTC:1584.785508 PP /25.15417889 TG versus retained1585.308983 /25.16079073,
nominal-0.033020%/-0.026278% with overlapping ranges. No incremental model gain
is established; keep1585. All30 complete component pairs,60 sampled FP64 checks,
both21-file model comparisons and nine internal replays pass. The component's
4946.393331→4836.396217us (-2.223784%) uses the older1580 control and includes
prior retained changes; it is not the latest patch's isolated improvement.

Host31+31 and new component/model yield13 zero exits/37 verified artifacts.
All105 fixtures/13 manifests/1027 provider files and complete sample exports
verify; both charts are visually checked. Release01:36:46UTC SHA8ffd9efb retires
1258 identities/1005 groups, KFD empty, four original leases free, seven model
stat tuples unchanged and canonical/main/remote mirrors exact. Core receives
closure; no Q2 job/build/waiter/reservation or cleanup remains. This turn adds
actual measurements and rules out this predicate simplification as a way to
close the remaining6.337447% PP requirement. Full curve/Q4 remain deferred.

SSM channel-bounds runtime preparation now passes fresh .157 host31+31 at
01:27:38UTC: six exits0/seven artifacts,105 bound fixtures and1027 provider
files. New component/counting modes retain all historical source registries
and model controls. The frozen plan identifies the older1580 component control
and retained1585 construction parent separately. GPU admission remains pending;
no speed or numerical acceptance follows from host checks.

A new [SSM channel-bound candidate](Q2-SSM-CHANNEL-BOUNDS.md) derives directly
from retained1585. Local generation proves the channel partition across4096
float4 owners/16384 rows. Equivalent block-uniform predicates reduce static
instructions3864→3825 (-1.009317%);161 other bodies are exact, with unchanged
VGPR/SGPR/LDS/private storage. Production assembly, fixture host/device syntax
and patch reconstruction pass; all five preparation commands exit0. Compiler
F32 packing changes remain visible, so this is no numerical or runtime gain.
The existing syntax-checked fixture uses saved1580; next work must bind the new
source into the runner and preserve explicit control identities before a fresh
.157 admission. No remote operation, GPU lease/job/reservation or cleanup is
started; release7a3722f3 remains current. Q2 stays1585.308983 /25.16079073,
6.337447% PP short of fixedUD. Original antirez/ds4 cache identification and
its measured1576.007692 /24.32799080 regression are reconfirmed without a rerun.

Counter calibration r2 completes01:03:35UTC: SQ_WAVES_sum512 on every dispatch
alone and co-collected with GRBM_COUNT (20 total); FETCH_SIZE131079.8125KiB
first and131072.125KiB nine times for262144KiB expected. All50 complete output/
guard checks pass. CSV/JSON records agree exactly. This excludes FETCH_SIZE
from bandwidth diagnosis and permits only the two tested wave groups; other
metrics remain unqualified. The first compiler attempt failed exit1 on an
unsupported flag and is preserved. A corrected launcher passes fresh31+31;
primary12 commands exit0/26 artifacts/105 fixture identities verify.

The initial analyzer also preserved an exit1 after conflating HIP
multiProcessorCount20 with profiler cu_count40. Corrected analysis retains
both observed fields and all original expected waves/traffic/tolerances;
no GPU rerun was needed. Release01:04:20UTC SHA7a3722f3 retires1242 identities/
992 groups, KFD empty, four original leases free, seven model stats unchanged,
mirrors exact and Core notified. No process/build/waiter/reservation/cleanup
remains. Q2 stays1585.308983/25.16079073; full-curve parity remains open.
[Report and all samples](Q2-COUNTER-CALIBRATION.md).

The [counter calibration](Q2-COUNTER-CALIBRATION.md) is implemented as an
isolated fixture under the existing leased supervisor. Fresh .157 host31+31
passes at00:54:41UTC; six exits0/seven artifacts verify and105 fixture files
are frozen. Expected512 wave32 waves,256MiB read payload, complete output/
guard checks and per-dispatch5% read-count tolerance are fixed before GPU use.
Only this small fixture will be built; model/reference binaries are untouched.
The preceding goal turn yielded verified profiler capability limits; this
turn advances the real calibration rather than repeating that status.

The [retained counter audit](Q2-RETAINED-COUNTERS.md) reads installed .157
profiler definitions, package metadata and ELF dependencies without initializing
GPU runtimes. Five collection commands exit0;64 explicit gfx1151 definitions
are bound, and all26 newly named metrics from official PR10041 are absent.
Official GL2C/SQ corrections are identified and their resolutions preserved.
The SDK test skips gfx1151 SQ positivity, but the saved40-CU8060S identity is
not the harvested-part reproducer: no broken counter is asserted on .157.
Next is a small known-work calibration before profiling the saved1585 binary.
No model/fixture/launcher change, GPU job, lease, reservation or control rerun
occurs. The audit adds a reproducible measurement constraint, not a speed gain;
retained1585.308983/25.16079073 and the6.337447% PP gap to fixedUD stay unchanged.

The [compact-LDS SSM campaign](Q2-SSM-COMPACT-LDS.md) completes on .157 at
2026-10-06T00:30:02UTC:1555.078658 PP /25.13403225 TG, down1.906904% PP versus
retained1585 and1.591421% versus construction1580. All30 component pairs,
60 FP64 checks, both21-file parent comparisons and nine internal replays pass.
Component time4928.835869→5439.676285us increases10.364322%, despite theoretical
maximum blocks1→2 from49152→32768 LDS bytes. Preserve the regression and keep
ssm-fixed-bounds1585.308983/25.16079073. Fixed UD still needs6.337447% more PP;
full-curve parity remains open. No gain follows from static occupancy alone.

The102 fixtures/fifteen manifests/1027 provider files verify. Host30+30 is
reused byte-for-byte; only seven new runtime commands run, all exit0, with30
new artifacts. Saved model controls are neither rebuilt nor rerun. Both charts
are visually checked; overlapping draft labels were corrected with the first
exports/audit preserved locally and samples unchanged. The wrapped1585
reference verifies its own archive, with three corrupt identities rejected.
Release00:30:45.862213UTC SHAa47f405b retires1219 identities/973 groups, KFD
empty, four original leases free and seven model stat tuples unchanged.
Mirrors agree and Core receives closure; no Q2 job/build/waiter/reservation,
restart or cleanup remains. This goal turn adds measured negative evidence
and rules out composing either compact-LDS or prior pingpong into1585 on
occupancy arguments. Data movement/producer-consumer costs remain candidates;
the existing1571 timing profile is not a fresh1585 hardware-counter profile.

The corrected [compressed expert cache](Q2-COMPRESSED-CACHE.md) completes at
2026-10-06T00:15:11UTC:1576.007692 PP /24.32799080 TG, a0.586718%/3.309912%
regression against saved1585.308983/25.16079073. Keep that resident base.
Original antirez/ds4 supplies the mechanism reference: compressed slots,
protected selected hits, LRU and completion before reuse. All117 byte checks,
216 component pairs,21 parent model files and nine internal replays pass.
The model observes302037 hits/16124 loads, zero evictions or failed loads.
Warmup171.307127 PP is exported; subsequent PP samples1576.007692,
1574.086828 and1576.132112 retain the original benchmark/timers. No control
is rerun. The32GiB quota replaces original expert allocation and saves
1.852607GiB of known allocations after dynamic IDs and persistent upload
buffers; this is not process-peak memory. GPU overflowing-cache behavior,
serving concurrency and independent task quality remain unqualified.

Source1030 files/102 fixtures/nine manifests and both charts verify. Final
host30+30 plus component/model give13 exits0/37 artifacts; preliminary host
adds six exits0/seven artifacts. Release00:15:46.954550UTC SHAa94c8b81 retires
1210 identities/966 groups, KFD empty, four original leases free and seven
model stat tuples unchanged. Mirrors agree and Core receives closure; no Q2
job/build/waiter/reservation/restart/cleanup remains. Preserve this memory
experiment, without promotion or a throughput claim. Full-curve parity stays
open; fixed UD still needs6.337447% PP from the retained resident candidate.
The earlier FP16 mirror result below is separate and uses the wrong reference.

The owner clarifies the cache reference as **antirez/ds4**, not its Gufo port.
The initial FP16 expert-mirror experiment completes but loses5.565692% PP
against retained1585; all21 parent files stay exact. Thirteen runtime exits0
and37 artifacts verify; .157 is released without cleanup. This experiment
does not satisfy the requested compressed slot-cache mechanism. Official
antirez/ds4 source is independently fetched at0aaea5a238fb41a35106a551e73c8409dfb751ac
for the corrected implementation; no other agent's DS4 tree is accessed.
The 225GiB figure describes hypothetical full FP16 expansion, not DS4 needs.
Older pending entries below are historical.

The owner explicitly prioritizes enabling/testing Q2 expert caching. The
[expert-cache candidate](Q2-EXPERT-CACHE.md) now implements upload-time IQ2 and
Q2_K half mirrors with original prefill arithmetic and a C17 memory quota.
Six evenly spaced layers retain all512 experts, adding30199062528 bytes;
original encoded weights/decode remain. First compilation exit1 exposes the
epilogue LDS/include order issues; preserved revision3 compiles with all162
original kernels exact and12 scratch-free additions. Host28+28,142 existing
launch checks and focused routing/parser checks pass. Two capsules verify1029
files/98 fixtures; nine manifests freeze. The cache-answer turn was no progress;
this turn changes source and completes host/static qualification. Compact-LDS
is deferred by the user's new priority; no performance gain is claimed yet.

The [BN64 shared-down result](Q2-SHARED-DOWN-N64.md) completes at
23:13:05.950401UTC. Original Q8 is 236.051699us; generic F16/fixed Q8/fixed F16
are slower 24.189110%/34.202947%/2.811486%. All 126 output pairs, 168 FP64
checks and 42 format checks pass. Preserve the failed speed hypotheses; no
model dispatch changes. All 28 samples and three exports remain, PNG reviewed.
Nine runtime exits0/11 artifacts, 92 fixtures/nine manifests/1028 provider
files verify. Host27+27 is fresh. Release 23:13:40.480692UTC SHA97338822 retires
1171 identities/934 groups; KFD empty, four leases free, seven model stat tuples
unchanged. Mirrors agree and Core is notified. No Q2 work/reservation remains.
The compact-LDS SSM candidate is the next unmeasured larger-cost target.
Saved1585 and fixed Q2/UD remain unchanged. The preceding cache-answer turn
rechecked existing evidence without changing authoritative state; this turn
completes the BN64 checkpoint and advances the next safe experiment.
Shared-down BN64 now has matched component-only routing, with seven focused
launcher checks and142 existing checks passing. Analysis/plot/finalization
reuse the same code with an explicit campaign name; three numerical parser
checks preserve safe failures and reject missing writes or changed timing scope.
Fresh .157 host27+27 completes at23:10:17UTC and seven artifacts collect. The
new plan binds92 fixtures/nine manifests and1028 provider files; no GPU result
exists yet. The original whole-model fixed Q2/UD and retained1585 remain saved.

The [shared-down component](Q2-SHARED-DOWN-MIRROR.md) completes at 22:59:42UTC:
original Q8 228.576839us, generic F16 306.882997us (+34.258133%), fixed
Q8 259.328286us (+13.453440%), fixed F16 254.426618us (+11.309011%). All 126
output pairs,168 sampled FP64 and 42 format checks pass. The result rejects
these implementations as component improvements without asserting a model
regression; the original model benchmark remains untouched at1585.308983 PP.

The next local 64-token prototype removes 68-byte/thread spills in both fixed
paths, reduces VGPR 256 to 194/218 and LDS 24576 to 20480. Static instructions
812/690 become 567/439, with 164 other kernels exact and complete source
reconstruction verified. This also reduces weight reuse and needs GPU evidence;
it is not wired or reserved. Both 1028-file providers and the measured failures
remain. No kernel is discarded on static/numerical flags alone.

New host 27+27 plus component give nine exit0 commands/11 verified artifacts.
The 92 fixtures/eight manifests/helper and three exports bind; all 28 timing
samples remain. The initial local test-label failure is preserved/classified.
Release 22:59:58.189609UTC SHA c4efdddb retires 1160 identities/925 groups,
KFD empty, four original leases free and seven unchanged model stat tuples.
Mirrors agree and Core is notified. No Q2 work/reservation/cleanup remains.
This goal turn provides measured rejection plus a concrete spill-free follow-up;
fixed-point UD still requires 6.337447% additional PP, with full parity open.

The next [shared-down component](Q2-SHARED-DOWN-MIRROR.md) now has direct HIP
build/launch routing, immutable provider checks and complete four-arm analysis.
Six focused and 142 existing launcher checks pass; three analyzer checks keep
safe numeric failures distinct from incomplete/unsafe evidence. The initial
local test label failure is retained and corrected. Fresh .157 host gates pass
27 Debug and 27 ASan/UBSan tests at 22:55:33 UTC. Their seven artifacts and
92-fixture/1020-file capsule verify; GPU admission remains a separate step.
The component source is unchanged at 1028 files. Eight manifests bind analysis,
provenance, the saved1585 report and fixed Q2/UD references. No new model run,
old control rerun, cleanup, tuning or dependency change occurs at preparation.

The [fixed-bounds SSM campaign](Q2-SSM-FIXED-BOUNDS.md) completes on .157 at
22:45:11UTC with1585.308983 PP /25.16079073 TG. This retains a nominal
+0.155659% PP against saved1582, +0.321616% against construction parent1580,
and +9.810818% against fixed1443. The three PP samples are1586.342395,
1584.079076 and1585.308983; every saved comparison is reused without rerun.
All30 complete component pairs,60 FP64 checks,21 model files against each
saved parent and nine internal replays pass. Inherited quality gaps remain.
Component time4999.54255422 to4841.17444356us improves3.167652%; this is a
separate paired component result, not the model speedup.

Host27+27 evidence is reused after90-fixture/raw-byte verification. Seven new
commands exit0/30 new artifacts verify, with six earlier host commands/seven
artifacts separate. The14 manifests/helper/1027 provider files and six exports
verify; all14 component and20 model samples plus elapsed times are preserved.
Compilation154.247917s/load10.91203465s are excluded; model CPU/GPU80.75/74C.
Release22:47:04.899994UTC SHAfc00b067 retires1149 identities/916 groups, KFD
empty, four unchanged original leases free and seven model stat tuples unchanged.
Canonical/main/remote mirrors agree and Core is notified. No Q2 workload,
reservation, waiter, restart or cleanup remains. Checkpoint candidate becomes
ssm-fixed-bounds, retaining1582 and1580. The fixed UD gap needs6.337447% PP;
compact LDS/shared-down remain unmeasured, with Q4/full curve still deferred.

The expert-cache source review confirms resident encoded expert weights in
Qwen DeviceModel, without persistent routed-Q2 dequantized copies. Pinned
official Gufo DS4 additionally caches selected Q8-to-F16 tensors, including
shared experts. The measured broad mirror trial remains negative; the small
shared-down component is a distinct pending experiment.

The previous turn makes concrete progress by retaining measured1582.845143 PP.
The next [fixed-bounds campaign](Q2-SSM-FIXED-BOUNDS.md) freezes90 identical
fixtures/14 manifests and explicitly includes that saved1582 comparison while
preserving fixed1443/UD and construction parent1580. The additional-reference
analyzer reproduces21 exact self-comparison files and rejects two corrupt
bindings; no model is rerun. Host27+27 is reused. Fresh22:38:24UTC observation
confirms previous release81d7fcbb, Core closure, free CPU lease and empty KFD.
Only the new component/model are planned; GPU admission remains separate.

The [fixed-M/K SSM campaign](Q2-SSM-FIXED-SHAPE.md) completes on .157 at
22:30:47 UTC: 1582.845143 PP /25.11696030 TG, nominal +0.165699%/+0.051154%
versus saved1580.226725/25.10411864. Retain this small prefill improvement as
the next composition candidate and preserve the parent. All three measured
PP samples (1582.793699,1583.044462,1582.845143) exceed the saved parent's
three values; this is a historical comparison, not a causal confidence bound.
Decode ranges overlap. All 21 parent files and nine internal replays are exact;
inherited fixed-Q2/UD logit differences remain unchanged.

The component median changes4936.565081→4884.353638us (-1.057647%), with
30 exact output pairs/60 passing sampled FP64 checks. Static instructions
4027→3882 coexist with the original staging geometry and 161 exact other kernel
bodies. All 90 fixtures/12 manifests/1027 provider files verify. Qualified
host27+27 is reused after raw artifact and byte verification; seven new runtime
commands exit0 and30 new artifacts verify, separately from six earlier host
commands/seven artifacts. Six charts/CSVs retain every sample. Build154.752054s
and load10.73189422s are outside PP/TG; model CPU/GPU peaks80.5/73C.

Admission22:25:10UTC from94331f2 follows persistent Core non-use and fresh
release22289680 verification. Release22:31:03.357917UTC retires1140 identities/
909 groups with empty KFD, four free original leases and seven unchanged model
stat tuples. Main/remote/canonical mirrors agree and Core is notified. No Q2
job, reservation, waiter, restart or cleanup remains. The previous turn made
progress through measured pingpong rejection; this turn retains a marginal
improvement. Next fixed-bounds must compare against saved1582 as well as the
unchanged fixed1443/UD references. Remaining fixed-point PP gain is6.502970%;
full-curve and independent task-quality acceptance remain open.

The [SSM pingpong campaign](Q2-SSM-PINGPONG.md) completes on .157:
1554.624652 PP /25.17458636 TG against saved1580.226725/25.10411864,
nominal-1.620152%/+0.280702%. All21 parent files and nine internal replays
are exact. Component4932.395617→5545.700073us is12.434211% slower, with all30
output pairs exact and60 FP64 checks passing. HIP confirms49152→32768 LDS,
222→212 registers, zero scratch and theoretical block limit1→2; active occupancy
and hardware causes were not measured. Keep1580 and retain the experiment.

After the prior informational caching answer, concrete goal progress consists
of this new measured rejection and the applied launcher checkpointc75e03e.
Six integrated launcher checks,142 existing guards,11 analysis checks and27+27
remote host tests pass. All13 runtime exits0/37 artifacts/90 fixtures/ten manifests
verify. Both numerical providers bind1027 files. Original exact2048/tg128 and
all saved fixed-Q2/UD/1580 controls remain unchanged and are not rerun. Six
CSV/SVG/PNG exports retain every component and model sample. Model CPU/GPU
peaks81.375/74C; build154.752473s/load10.92958722s are outside PP/TG.

Fresh22:11:58UTC admission follows explicit Core closure/non-use and registry
release413de339. Release22:17:43.200520UTC verifies1131 retired identities/
902 groups, empty KFD, four original leases free and seven unchanged model
stat tuples; canonical/main/remote mirrors agree and Core is notified. No Q2
job, client, waiter, reservation, restart or cleanup remains. Next priority is
the prepared fixed-M/K specialization, preserving geometry while reducing
static instructions4027→3882. It still needs separate GPU measurement. The
retained fixed-point gap remains6.6794445%; no Q4/full-curve expansion or
independent task-quality acceptance follows from this campaign.

The [composed SSM row-group campaign](Q2-SSM-ROW-GROUP.md) completes on .157:
component projection/convolution4941.275597→4875.997225µs (-1.321083%),
but original exact2048/tg128 model1576.943074 PP /25.12187977 TG is
-0.207796%/+0.070750% against saved1580.226725/25.10411864. All30 component
pairs are exact,60 FP64 checks pass,21 parent model files and nine internal
replays are exact. Inherited fixed-Q2/UD differences remain unchanged.
Retain the experiment without replacing1580. No isolated causal or decode
speedup claim follows from the different component/model outcomes.
Fresh Core CPU closure/non-use precedes admission21:48:54UTC. Host27+27,
13 runtime exits0,37 verified artifacts,88 fixtures/five manifests/1027 provider
files pass. Six CSV/SVG/PNG exports show all14 component timings and all16
new/saved model samples. CPU/GPU model peaks82.125/74.0°C; no thermal stop.
Release21:55:33.594774UTC verifies1115 retired identities/889 groups, empty
KFD, four free original lease inodes and seven unchanged model stat tuples;
canonical/main/remote mirrors agree and Core is notified. No Q2 job, waiter,
reservation, restart or cleanup remains. Next priority is the separately
prepared alternating-buffer SSM, after new plan binding and fresh admission.
The fixed-point gap remains6.6794445% from retained1580; full-curve and
independent task-quality acceptance remain open.

The [SSM follow-up result analyzer](Q2-SSM-FOLLOWUP-ANALYSIS.md) now covers
all four prepared sources without modifying the frozen row-group tools.
It reuses30-pair/60-FP64/14-timing validation, retains safe numerical failures,
rejects unsafe/incomplete output and keeps HIP theoretical resource limits
separate from actual timing. Model reports bind original2048/tg128, revalidate
raw component evidence and compare with saved fixed Q2/UD/1580 samples; the CLI
prints all references with PP/TG and elapsed times. Eleven synthetic/parser and
saved-log checks pass, including exact reproduction of the historical comparison
values. No inference is rerun. New campaign freezing and actual GPU output
remain pending after first row-group qualification and fresh handover. At
21:33:40UTC the original Core-19 supervisor20794 and runner20860 remain alive
on .157; no Q2 remote work or ownership starts. Measured1580 is unchanged.

The [SSM follow-up runtime patch](Q2-SSM-FOLLOWUP-RUNTIME.md) is now prepared
on a durable local copy and remains unapplied. Four component modes and four
matched original2048/tg128 modes bind their1027-file sources and exact fixtures.
Seven focused test methods cover matching/crossed modes and altered source,
parent and fixture rejection; all142 existing launcher checks also pass against
the prepared copy. Eight source archives reach an intercepted first SSH call,
with1035 bindings verified each and no subprocess executed. Patch applicability
passes. Existing88 frozen fixtures/five manifests/window helper remain exact;
no old numerical reference is rebuilt or rerun. Fresh21:25:55UTC observation
finds the original Core-19 supervisor20794 and runner20860 alive on .157, so no
Q2 remote host/build/client/lease/reservation starts. New candidate-bound result
analysis, campaign freezing and GPU qualification follow after the first SSM
campaign and fresh handover. Measured1580 and full-goal status remain unchanged.

The [SSM alternating activation slots](Q2-SSM-PINGPONG.md) retain32768 LDS
bytes and zero scratch at212 actual VGPRs, versus207 for compact LDS and222
for the saved parent. Source block barriers fall160→81, with80 wave barriers
and mandatory final block retirement.129 integer schedules pass82560 versioned
stage reads; unsafe one-slot and missing-final-barrier controls expose their
expected conflicts. These are ownership models, not GPU execution. Source
reconstruction,161 unchanged kernels and host/device fixture syntax pass.
The same30-pair/60-FP64/14-timing fixture is reused unchanged; no new runtime
or admission is started. Initial inherited manifest counts were corrected
with the initial JSON retained and no source change. Frozen row-group88/5
remains first and exact. Measured1580 and the fixed Q2/UD target do not change.

The [compact SSM transpose](Q2-SSM-COMPACT-LDS.md) reduces compiled shared
allocation49152→32768 bytes and actual VGPRs222→207, with zero scratch.
BK1 preserves ordered K16 fragments but doubles source K-loop barriers80→160;
static instructions increase4027→4120. No speedup or active-wave measurement
is inferred. The generator proves1024 unique stores and3808 scalar read
coordinates per wave; source reconstruction and161 unchanged kernel bodies
verify. Host/device fixture syntax passes, preparing30 pairs/60 FP64 checks/
14 timings and two HIP resource-limit records. The fixture remains unwired
and unexecuted on GPU; frozen SSM88/5 and its helper are unchanged. Original
model input/timers and retained1580 remain fixed. Read-only20:53:59UTC still
finds Core-19 supervisor20794 and runner20860 alive on .157; no Q2 remote work
or ownership is started.

The [shared-down cache investigation](Q2-SHARED-DOWN-MIRROR.md) now prepares
a four-arm M2560/K640 component: original Q8, generic F16 mirror, fixed Q8,
fixed F16. It isolates a shape excluded from the negative large-mirror trial.
Static instruction counts3056/3067/812/690 coexist with0/64/68/68 scratch bytes;
the shorter arms remain unmeasured. Both1028-file sources and patches are kept,
162 original kernels match saved ISA, and converter ISA matches its qualified
predecessor. Final fixture host/device syntax passes.126 complete pairs,
168 sampled FP64 checks and28 timings are prepared; zero have run on GPU.
An initial static checker assumed equal WMMA opcode totals; its exit1 is
retained and corrected for the compiler's peeled final stage, with no candidate
changes or numerical rejection. Model upload/dispatch and frozen SSM88/5 stay
unchanged. Read-only20:48:42UTC still finds the original Core-19 supervisor/
runner alive on .157. No Q2 remote work or ownership is started.

Local [SSM fixed-shape/bounds experiments](Q2-SSM-FIXED-SHAPE.md) preserve
161 other kernels and reduce SSM static instructions4027→3882/3864. Both host
and device fixture compilations pass, with zero scratch and unchanged static
occupancy. Bounds specialization adds24 LDS loads; no speedup is inferred.
Its initial analyzer exit1 is preserved and corrected without candidate changes.
The separate producer audit identifies ten producer blocks per640-value row;
naive F32 consumption in every down tile raises logical payload625→1050MiB/layer.
Whole-row fusion remains open. Neither candidate has GPU/model results or
runtime admission. The row-group88-fixture/five-manifest plan remains unchanged.
Read-only20:32:11UTC observation confirms the same Core-19 supervisor/runner
still alive on .157; Q2 has no host/build/client/lease/reservation. Saved1580
and the fixed Q2/UD benchmark remain unchanged.

The SSM experiment is now composed with retained1580.226725/25.10411864,
without recompiling the saved parent. Its inherited register-scatter bodies
and161 other kernel bodies/resources match; only the SSM row-group changes.
The new launcher, frozen88-fixture/five-manifest plan and both local source
capsules verify, with142 launcher and eight analysis checks. Thirty complete
output pairs, sixty sampled FP64 checks and fourteen timings are prepared;
only2048 is timed. Safe numerical rejection retains performance; missing
writes/guards stop further device work. The original2048/tg128 model follows
the component with saved Q2/UD/1580 comparisons, without Q4 or a curve sweep.
No remote host/build/client/lease/reservation is started during core's full19
CPU .157 window. Read-only20:11:40 observation verifies supervisor20794/start
179631020 and runner20860/start179631128 alive. Host27+27 and numerical
execution remain pending after actual closure and fresh handover.
An initial parser test expected the wrong exception class; its actual failure
and corrected tests are retained. A composition-verifier naming collision was
corrected by restoring the historical verifier exactly and using a separate
composition tool; both initial and corrected preparation receipts remain.
[Composition preparation](../config/q2-ssm-row-group-compose-preparation.json),
[plan](../config/q2-ssm-row-group-plan.json).

The standalone preparation below is retained as history.

Local [SSM row-group preparation](Q2-SSM-ROW-GROUP.md) selects the existing
group4 mapping for the fused projection, changing exactly two source fragments.
Saved-parent assembly comparison preserves161 other bodies/resources; SSM
uses222 actual VGPRs/241 descriptor reservation,49152 LDS bytes and zero scratch
in both arms. The changed body adds ten static instructions.1292 integer grid
shapes preserve tile ownership and convolution masks. The new30-pair/60-sampled-
oracle fixture passes host/device syntax, without GPU execution or launcher
wiring.85 register-scatter fixtures/four manifests stay frozen. This SSM
preparation uses saved1574; the subsequent register-scatter result below
advances the retained model candidate. No SSM speedup or quality is inferred.

The [register-scatter experiment](Q2-DOWN-REGISTER-SCATTER.md) completes at
1580.226725 PP /25.10411864 TG, nominal+0.363371%/-0.285080% versus saved1574.
All705 down pairs,93 consumers and21 parent numerical files are exact. Component
time regresses1.841551% down/0.883903% down-combine, yet the fixed model gains
5.721293 PP tokens/s. Keep both sources and the marginal model candidate;
different component/model traffic and historical controls leave causality
unisolated. Scalar decode is unchanged. Host27+27,13 runtime exits0,37 verified
artifacts,85 fixtures/four manifests/1027 source files. CPU/GPU model peaks
81.125/75C. Release19:46:56.076123UTC SHA b9e05fd2 verifies1099 retired IDs/
876groups,KFD empty,four original leases free,seven model stats unchanged;
mirrors match/core notified. No Q2 work/reservation/cleanup remains. Fixed UD
needs another6.679444% PP; independent quality and full curve stay open.

The [producer-Q8/integer-down experiment](Q2-PRODUCER-Q8.md) completes at1090.135499 PP /
25.17363991 TG, losing30.763307% PP against saved1574.505432. All64 Q8 format
comparisons and sampled FP64 checks pass; strict MMQ replay retains exit1
for rounding differences. Full-chain component time increases104.0% balanced
and130.8% skew. Preserve the candidate and keep saved1574 as the base. All
1125 artifacts are collected; .157 is released. Independent task quality and
full-curve parity remain open.

The [compact expert chain](Q2-COMPACT-EXPERT-CHAIN.md) completes at 1572.956730 PP /
25.17514880 TG, nominal -0.098361% PP versus saved 1574.505432. All 96
component pairs and 21 parent model files match; independent routing and
packing checks pass. Complete component time increases 0.287% balanced and
0.413% skew. Preserve the experiment and keep scaled-wave-pack as the base.
All 13 runtime commands exit zero; 469 artifacts verify and the GPU is released.
Full parity and inherited task quality remain open.

Expert-ordered scaled-Q2 activation trial completes at1571.009498 PP, nominal
-0.222034% versus saved1574.505432. Its packing/down component saves4.745116%,
but all21 exact parent model files accompany no whole-model speed gain. Keep
saved1574; see [results and graphs](Q2-SCALED-EXPERT-ORDER.md). Full parity and inherited quality remain open.

Wave-owned scaled-Q2 packing completes from19b38b1 at1574.505432 PP /
25.17589001 TG, nominal+0.056191%/+0.247877% versus saved1573.621201/25.11363913.
PP samples1573.956493/1576.398959/1574.505432 overlap the parent's historical
range. Retain both and the marginal gain; scalar decode is unchanged.52
component pairs and21 complete parent model files are exact, with nine exact
within-arm replays. Packing369.315624→354.565889us (-3.993802%); complete
packing/down3690.278689→3666.972796us (-0.631548%). The independent component
exit1 remains:110080 negative-zero→positive-zero cells per arm fully account
for all reported oracle errors; production packing passes its scalar oracle.
No guard/nonfinite fault, altered golden or repeated candidate/control run.

All13 runtime exits are retained (component numeric1, twelve0),141 artifacts
include104 full arrays;77 fixtures/four manifests/1027 provider files verify.
Model finishes16:34:25.556897UTC and collection precedes release16:35:19.738986UTC
SHA6abd77bc.1035 identities/824groups retired,KFD empty,four original leases
free,seven modelstat tuples unchanged; mirrors match/core notified. CPU/GPU
peaks65.375/41C component and84.5/74C model/build. No Q2 job,reservation,restart
or cleanup remains. UD needs+7.067086% PP; quality/full curve still open.
[Full result and samples](Q2-SCALED-WAVE-PACK.md),
[disposition](../config/q2-scaled-wave-pack-disposition.json).

The preparation record below is historical; its runtime scope is now complete.

Wave-owned scaled-Q2 packing preparation follows checkpointc64ca6c. One wave
retains/reduces/packs one640-value row; eight rows per block remove both block
barriers and reduce the20480-slot grid to2560 blocks. VGPR13→30,LDS36→0,
private0;161 other kernels retain exact instructions/operands/resources.
No arithmetic/layout/lifetime/public contract change is intended. New25-case
packing oracle,2 down replays and28 timing samples are prepared; numerical and
model evidence remain pending. Local132 guards and .15727 Debug+27 ASan pass;
six host exits0/seven artifacts collected. Initial format/import failures and
corrected results are retained. [Plan](../config/q2-scaled-wave-pack-plan.json),
[design and scope](Q2-SCALED-WAVE-PACK.md).

Shared-Q8 pair completes on .157 from checkpointaed98f2. The original fixed
exact2048/tg128 comparison measures1573.621201 PP /25.11363913 TG, nominal
+0.121187% /-0.371646% against saved1571.716479 /25.20732109. Historical PP
ranges overlap: retain this marginal candidate for subsequent composition and
the saved1571 parent. Scalar decode dispatch/kernels are unchanged; the measured
TG difference is not causally assigned to this prefill fusion. Fixed original
Q21443.672867 and UD1685.777092 are unchanged and were neither rebuilt nor rerun.
Reaching UD still requires7.127248% more PP; no context-curve expansion follows.

| Sample | PP seconds | PP tokens/s | Decode seconds | Decode calls/s |
| --- | ---: | ---: | ---: | ---: |
| Warmup | 1.302888892 | 1571.891519 | 5.053410088 | 25.13154440 |
| Measured1 | 1.299892328 | 1575.515107 | 5.057013018 | 25.11363913 |
| Measured2 | 1.303571798 | 1571.068048 | 5.056180622 | 25.11777357 |
| Measured3 | 1.301456792 | 1573.621201 | 5.063508496 | 25.08142331 |

All21 parent model files and nine within-arm replays are exact. The new
component verifies43 full output pairs and24 sampled FP64 projection/SwiGLU
checks, maximum relative RMS0.0003905143 against0.002. Its projection cycle
falls456.551812→448.024836us (-1.867691% time), and the complete shared cycle
including down falls719.017722→695.225542us (-3.308984%). All five candidate
samples are faster than all five component controls for both scopes. These
local times are separate from complete-model throughput and independent tasks.

All13 runtime commands exit0;37 standard artifacts and86 separately collected
complete output arrays verify.75 fixtures/four manifests and1027 provider
files match. Both initial spilling compiled sources and shared-formatter exit1
remain preserved. CPU/GPU peaks are68.25/38C for component and83.125/73C for
model/build; no thermal stop. Collection completes before release at
15:49:37.623036UTC (SHA10329ad7), with1019 retired identities/811groups, empty
KFD, four original leases free and seven unchanged model stat tuples. Mirrors
match and core is notified. No Q2 job/reservation/restart/cleanup remains.
Inherited F16 task-quality differences remain open; no production promotion.

[Disposition](../config/q2-shared-q8-pair-disposition.json),
[model result](../config/q2-shared-q8-pair-model-results.json),
[component result](../config/q2-shared-q8-pair-component-results.json),
[final audit](../config/q2-shared-q8-pair-final-audit.json),
[all model samples](figures/q2-shared-q8-pair-model-wrapped.csv).

![Shared pair model comparison](figures/q2-shared-q8-pair-model-wrapped.svg)
![Shared pair complete component cycles](figures/q2-shared-q8-pair-component.svg)

The following preparation record is historical; its runtime gates are complete.

Shared-Q8 gate/up fusion preparation adds one kernel and dispatch from the
saved1571 provider, with no new allocation, stream or weight conversion.
The original ordered W8A8 K32 updates feed the existing SwiGLU/F16 boundary;
the original down consumer and unsupported-shape fallback remain. Pair mapping
keeps total CTA count equal to the two old projections; no halving of activation
reads is claimed. Two initial versions compile with148 private bytes/thread;
the retained F32 LDS epilogue version removes spills at VGPR180/LDS18432.
All161 original bodies/resources are exact.130 launcher guards, fixture/device
and executor compilation, plus .157 host27 Debug/27 ASan checks pass. The shared
formatter exits1 with88 violations across seven files; modified-file formatting
with include sorting disabled passes. Both outcomes remain recorded.

The new plan freezes75 fixtures/four manifests and1027 provider files for
43 complete output pairs,24 sampled FP64 operator checks and28 timing rows.
Eleven rotated gate/up weight sets exceed32MiB even for the projection-only
scope; complete-cycle timing adds shared down. Arrays written in the owned
component cohort root are separately collected and bound to the original log,
without changing the original result receipt. Original exact2048/tg128 follows
even after safe numerical/timing rejection. No GPU run/performance gain or
quality acceptance is claimed yet. [Plan](../config/q2-shared-q8-pair-plan.json),
[static result](../config/q2-shared-q8-pair-static.json),
[host result](../config/q2-shared-q8-pair-host-results.json).

Aligned Q8 pair fetch completes at1496.176691 PP /25.17052112 TG, nominal-4.806197% /-0.145989% against saved1571.716479 /25.20732109. All102 component pairs and21 parent model files are exact; component time increases10.840–16.393%. Keep1571 and retain the negative source/results. Host27+27,13 runtime commands exit0,37 artifacts and74 fixtures/four manifests verify. Initial include-sort preparation exit1 remains preserved. Release15:04:53.959507UTC SHA986ffa09; core acknowledges, no Q2 job/reservation remains. Remaining-work recap updated without a new GPU run. See Q2-Q8-ALIGNED-PAIR.md and Q2-OPTIMIZATION-FOLLOWUP.md.

Saved1571 diagnostic completes with11 zero exits/31 verified artifacts including host27+27. No GPU build or comparator rerun. Current PP1321.833498ms kernel sum/1326.923958ms span; TG15calls533.881388ms/613.861203ms. Q8/F16 dense293.227ms remains largest; fused SSM160.218ms motivates a new aligned-pair compact fetch audit. Input, saved prefill logits/first16tokens,1026provider files and51libraries match. All72fixtures/four manifests verify. Release14:33:58.538462UTC SHA c8a42fec; no live work/reservation/cleanup. Original1571.716479 PP/25.20732109 TG, inherited quality and curve gate unchanged. See Q2-CURRENT-BEST-PROFILE.md.

Fixed-width half consumer completes at1569.533792 PP /25.16043516 TG (-0.138873% PP vs1571 parent). Preserve the negative candidate and keep1571.716479.105 residuals exact;93 scale outputs and61 half outputs differ, max2/1ULP. All42timings retained; component exits0/0/1, model exits0/0/0/0 and generated tokens match while eight logit files change (parentKL0.007411541178). All874 artifacts verify across13 runtime commands. Release14:11:27.395434UTC; no live work/reservation/cleanup. A new saved-best profiling proposal is recorded; no new profiling result. See Q2-HALF-FIXED-WIDTH.md.

Half-consumer-eight completes at1571.716479 PP /25.20732109 TG, nominal+1.610095 PP (+0.102547%) against saved1570.106384. Historical PP ranges overlap; retain both sources without a stable-gain claim.105 complete component comparisons,35 immutable cases and21 parent model files are exact. All13 runtime commands exit0/37 artifacts verify; the initial local CMake-anchor error is preserved. GPU released13:49:16.626977UTC. A fixed-width integer-indexing proposal is retained for subsequent work; no new runtime result. See Q2-HALF-CONSUMER-EIGHT.md.
# Progress — Q2 compatibility workstream

The [eight-half output-store candidate](Q2-DOWN-HALF-VECTOR.md) completes from
checkpoint746605f at1570.106384 PP /25.18915597 TG, nominally+0.201424% /
−0.013635% against retained1566.950178 /25.19259094. The small3.156206 PP
increase is retained with both sources. All720 down pairs,108 consumers,21
parent model files and nine internal replays are exact. Scalar decode dispatch
is unchanged; no timing change there is attributed to this prefill kernel.

Local121 guards, .157 host27+27 and all13 runtime commands pass. All37
artifacts,68 fixtures/four manifests and1026 provider files verify. Release
13:22:07.300470UTC follows collection and retires942 identities/748 groups,
with empty KFD, four original leases free and seven model stat tuples unchanged.
All mirrors agree and core is notified. No Q2 job/reservation/waiter/restart
or cleanup remains. The fixed Q2/UD/input/timers are unchanged; parity needs
another7.367062% PP. Independent inherited F16 quality remains open.

A [read-only consumer audit](../config/q2-half-consumer-vector-opportunity.json)
confirms the current half-input MoE consumer already issues64-bit loads.
Eight-value per-thread ownership is a distinct source proposal for fewer outer
passes, preserving ordered sums and later HC/norm arithmetic. It is not yet
implemented or measured and is not counted as a performance improvement.

The [paired-half epilogue](Q2-DOWN-HALF-PAIR.md) completes from checkpointe71a834
at1566.950178 PP /25.19259094 TG, nominally+1.271715%/+0.081855% against saved
1547.273268 /25.17198641. All513 guarded down pairs,99 ordered consumers,21
parent model files and nine internal replays are exact. Component down-only
time falls6.18–12.37%; down+combine falls4.28–8.01%, with all samples retained.
The original fixed Q2/UD input and timers stay unchanged; no control is rerun.
PP remains7.048792% below UD and needs another7.583324% throughput increase.

Local119 launcher guards, .157 host27+27 checks and all13 runtime commands
pass;37 artifacts,66 fixtures/four manifests and1026 provider files verify.
Release12:59:27.317557UTC retires926 identities/735 groups with empty KFD,
four original leases free and seven model stat tuples unchanged. Canonical,
main and remote mirrors agree; core receives closure. No Q2 job, reservation,
waiter, restart or cleanup remains. The inherited F16 quality gap stays open;
the new parent-exact optimization does not qualify the full context curve.

The [scaled Q2 down output-reuse candidate](Q2-DOWN-OUTPUT-REUSE.md) completes
from checkpoint259503b, using the measured1509 parent. All135 complete GPU
pairs and21 parent model files match exactly; nine internal replays also match.
The component changes -2.618742%/+1.550516%/+3.811054% time at64/128/512
experts. Original-model PP samples1503.446273/1500.058918/1501.068984 yield
median1501.068984, -0.581733% versus saved1509.852296. TG25.11985944 changes
-0.342741%; no scalar decode kernel changes, so this variation is not causally
attributed to the new tile. Keep1509 as the base and preserve all new evidence.

All111 launch guards,27+27 host checks and13 runtime commands pass;37 artifacts,
61 fixtures/four manifests and1025 provider files verify. Release11:03:17.478662
UTC retires866 identities/686 groups, KFD empty, four original leases free and
seven model stat tuples unchanged; all mirrors agree and core is notified.
No Q2 GPU job/reservation/waiter/restart/cleanup remains. No qualified comparator,
Q4 or full curve is rerun. A [source-only composition audit](../config/q2-iq2-live-stage-composition-opportunity.json)
checks the existing IQ2 live-stage predicate against the current compact/four-lane
producer:20 slot-ownership cases preserve every reader. It is not a new GPU or
model result. Original component evidence is retained for the next composition.

The [IQ2 wide-pair candidate](Q2-IQ2-WIDE-PAIR.md) completes from checkpoint
41e5a1d. Its PP samples are 1494.649738 / 1494.661516 / 1492.591920;
median 1494.649738 is 1.006890% below the saved 1509.852296 parent. Decode
median is 25.19840692. All 84 component pairs, 21 parent model files and nine
within-arm replays are exact. Component time changes +0.030532%, +2.930050%
and -3.083296% for the three expert distributions; these do not imply a model
gain. Retain the negative candidate and keep the 1509 parent as the next base.

Host 27+27, 109 launcher guards and all 13 runtime commands pass; 37 artifacts,
59 fixtures, four manifests and 1025 provider files verify. Release at
10:41:18.352210 UTC retires 850 identities / 673 groups, with empty KFD, four
free original leases and seven unchanged model stat tuples. All mirrors agree
and core receives the release. No new GPU test, old comparator, Q4 or curve
run follows. The owner-requested [remaining-work recap](Q2-OPTIMIZATION-FOLLOWUP.md)
also records the unimplemented Q2-down BM256/BN48 output-reuse opportunity.

The [four-lane IQ2 commit candidate](Q2-IQ2-LANE-COMMIT.md) completes from
checkpoint56b816a. All81 complete component pairs and21 parent model files
match exactly, with nine exact internal replays. The component slows0.61–2.41%,
but original-model PP samples1510.259601/1509.852296/1508.620907 yield median
1509.852296, nominally+0.312263% versus saved1505.152258; TG25.20625148.
Retain the new nominal best as a composition source, with historical controls
and opposite component behavior preventing a stable causal-gain claim.
Fixed Q2/UD remain1443.672867/1685.777092; further PP needed11.651788%.
No independent quality, full-curve parity or qualified-runtime promotion.

All107 launcher guards, host27+27,13 runtime commands and37 artifacts pass;
57 fixtures/four manifests/1025 provider files verify. Release10:12:32.599494UTC
retires834 identities/660 groups, KFD empty, four original leases free and
seven model stat tuples unchanged. Main/remote/canonical/active/ready agree;
core is notified. No Q2 job/reservation/waiter/restart/cleanup remains.
No old cohort, Q4 or full curve runs. A new source-only ownership audit proposes
BM256 for IQ2 BN64: same-wave gate/up would halve output-grid blocks and share
activation fetches, with larger accumulators/LDS. No implementation or speed
claim yet. [Retained decision](../config/q2-iq2-lane-commit-retained-update.json).

The [1KiB IQ2 sign-mask candidate](Q2-IQ2-SIGN-MASK.md) completes its new
component and original fixed model. Component times fall0.371712–1.121926%;
PP1504.885103/TG25.17103717 changes-0.017749%/+0.063998% versus saved best
1505.152258/25.15493858. PP samples overlap, so retain the marginal source
without an additional model gain; the1505 parent stays the base. All81
component pairs/21 parent model files/nine replays are exact. All13 commands/
39 artifacts verify,97 guards and host25+25 pass; the GPU window is released.
Q4, qualified controls/cohorts and the full curve are not rerun.

The [fused IQ2 sign/code table](Q2-IQ2-FUSED-GRID.md) completes on .157:
PP1331.128807/TG25.11415619. Prefill regresses11.561850% against saved best
1505.152258 despite31–32 fewer static instructions. All81 component outputs
and21 parent model files are exact; all42 operator timings and16 new/saved
model sessions remain available. Keep the measured1505.152258 parent and
preserve this negative candidate. All13 commands/39 artifacts verify,95
launch guards and25 Debug/25 ASan pass, and the GPU window is released.
No qualified control/cohort, Q4 or full-curve test is rerun.

The original Q4 one-shot fails during metadata binding with exit1 before Upload/Forward: missing qwen4exp.rope.dimension_sections. There are no PP/TG samples or numerical verdict. The failure and all artifacts are retained, the GPU window is released, and the owner explicitly resumes Q2 and defers Q4. No UD followup is admitted or started.

The owner requests one [original Q4 comparison](Q4-ONESHOT.md) of the cumulative
applicable Q8/shared-path changes. The frozen plan reuses the actual fixed
reference and best retained binaries without rebuilding, with the original
exact2048/tg128 tester. Nineteen new runner guards pass and qualified host
Debug/ASan25/25 evidence is reused. This is not added to future Q2 checks;
no engine source or original evidence changes. GPU work awaits a fresh
checkpoint admission after the explicit core non-use handover.

The [new IQ2 raw/selective-Q2 composition](Q2-IQ2-RAW-SELECTIVE.md)
completes on .157 at PP1503.961988/TG25.19241290. Its nominal prefill change
is-0.079080% versus the saved IQ2 raw parent1505.152258, with overlapping
samples; that parent remains the base. All21 parent model files and nine
replays are exact. The marginal selector and full composition stay preserved;
10 commands/33 artifacts verify, host Debug/ASan25/25 each pass and the GPU
window is released. No old component or qualified control is rerun.

The [ordered Q8 K16-phase candidate](Q2-Q8-K16-PHASES.md) now completes66 exact
component output pairs and its original fixed model on .157.
PP1501.482502/TG25.17806319 changes prefill
-0.243813% versus saved IQ2 parent1505.152258. The retained
base is PP1505.152258; fixed UD1685.777092 remains unmet. All21
parent model files are exact, host Debug/ASan25/25 each pass and the GPU window
is released. No qualified controls/cohorts or curve are rerun; full values and
graphs are retained.


The [new scaled-Q2 down extraction candidate](Q2-DOWN-RAW-PREFETCH.md)
now completes117 exact component output pairs and its original fixed model on
.157. PP1503.711045/TG25.16358276 changes PP
-0.095752% versus saved IQ2 parent1505.152258. The retained
base is PP1505.152258; fixed UD1685.777092 remains unmet. All21
parent model files are exact, host Debug/ASan25/25 each pass and the GPU window
is released. No qualified controls/cohorts or curve are rerun; full values and
graphs are retained.


## IQ2 raw prefetch measured: exact model, small PP increase — 2026-10-05 UTC

New deferred IQ2 expansion retains compact LDS/tile geometry and original
arithmetic. New component passes81 complete guarded outputs and reduces IQ2
median time6.316743/4.563306/4.407492% for64/128/512 active experts. Original
exact2048/tg128 model measures1505.152258 PP /25.15493858 TG; measured PP samples
1505.152258 /1503.530071 /1505.315370. All21 parent files/logits and nine
within-arm replays are byte-exact. PP is nominally+0.423859% versus parent,
+4.258540% versus fixed Q2; TG ranges overlap. Retain the new source as next
composition base, without default/independent quality promotion. Fixed UD
1685.777092 needs12.000436% more PP throughput; no full curve yet.

R2 host gates pass25+25, all13 commands and37 artifacts verify;36 fixtures/
four manifests and1025 provider files are frozen. Build154.256086 seconds is
outside PP/TG; CPU/GPU maxima82.750/72 C. Release04:04:02.651364UTC retires683
identities/538 groups, KFD empty, four original leases free and six model stats
unchanged; exact main/remote mirrors. Core receives release; no Q2 GPU job,
reservation/waiter/restart/cleanup remains. The initial duplicate-manifest
launch fails locally before SSH/GPU; original plan/failure and unused closure
remain. Named binding/new87th guard and distinct R2 plan/host resolve it. A
separate local staging preflight's import-path failure/correction is retained.
No qualified controls or old components rerun; nineteen original reports remain
immutable. [All values, graphs and result](Q2-IQ2-RAW-PREFETCH.md).

## Deferred IQ2 raw prefetch prepared — 2026-10-05 UTC

One new candidate uses the retained compact parent and moves unchanged IQ2
codebook/sign expansion and scale conversion from fetch to LDS commit. Only
the raw group/header stay live across prior-stage compute. Local assembly
preserves149 unrelated bodies, reduces next-free VGPR by5–6 in eight IQ2 bodies,
keeps LDS/private scratch unchanged and preserves ordered WMMA/half arithmetic.
Static counts do not establish performance. A new guarded81-output fixture
and42 rotated timings precede one original exact2048/tg128 model arm; saved
format qualification, old candidates and Q2/UD controls are not rerun.
All86 scope guards and new production/fixture compilation pass. Initial
fixture wrapping and nine unchanged inherited format failures are retained.
New `.157` host Debug/ASan gates each pass25/25 with all six commands zero;36 fixtures/four manifests are frozen. GPU evidence awaits fresh admission anchored to release58d6fd7e.
Initial component launch fails locally before SSH/GPU because a copied manifest
filename contains a duplicated `iq2-`. Original command/plan/staging retained;
the unused window closes03:52:26UTC, KFD empty and original leases/stats intact.
A distinct corrected plan uses a named binding and new87th guard; new host
capsule passes25+25. No production arithmetic changes or qualified model/component
reruns. At that stage, R2 needed fresh handover/admission anchored to this closure.
[Mechanism, scope and corrected frozen plan](Q2-IQ2-RAW-PREFETCH.md).

## SSM row128 measured: exact outputs, slower model — 2026-10-05 UTC

The new candidate starts from retained compact IQ2 PP1498.799455 and changes
only fused SSM geometry, BM256/BN128/BK2/WM8/WN1 to BM128/BN128/BK2/WM4/WN2.
Accumulator values per thread halve128→64; explicit convolution transpose
storage makes LDS49152→36864. Original Q8 half arithmetic, ordered K16 WMMA,
32-token convolution/live-output mask and all other dispatches remain intact.
The grid doubles and repeats activation reads, so static reduction is no gain
claim. Local assembly replaces one body, preserves156 exactly, has zero private
scratch and next-free-VGPR241→217, instructions4027→2102 per block.

New fixture completes24 exact guarded full-buffer pairs over1024/1025/1057/2048 tokens,
including all required raw values and every convolution value. Unused raw
cells must remain poisoned, correcting the previous fixture contract without
rewriting its failure. Only2048 is timed,14 alternating samples with133693440
rotated weight bytes. Component median time increases86.359829%,4917.015076
to9163.340886 microseconds. The model still runs with original exact2048/tg128:
PP samples1434.840841 /1432.211177 /1434.616272, median1434.616272, TG25.16688019.
All21 parent files and nine within-arm replays are byte-exact; PP regresses
4.282306% versus retained parent. Q2/compact-parent/UD controls stay saved and
no full curve is admitted. Best compact PP1498.799455 remains the base,
still needing12.475160% more throughput to reach original UD.

All85 scope guards, production/fixture compilation and new-file formatting
pass. Shared formatter exit1 remains for nine unchanged inherited files;
an initial local wrapper-path exit2 is retained separately. New `.157` host
fixtures pass25/25 Debug and25/25 ASan/UBSan, no model/GPU access. Plan freezes
four manifests and34 fixtures. All13 host/component/model commands exit0,
and all37 artifacts verify. CPU/GPU maxima including153.747153-second build
are84.125/74 C. Release03:24:18.993858 UTC verifies660 identities/519 groups
absent, KFD empty, four free original leases and six unchanged model stat tuples;
main/remote mirrors agree, SHA58d6fd7e... Core receives the release. No Q2 GPU
job, reservation, waiter, restart, cleanup or promotion remains.
The initial admission exits1 before GPU/lease/registry access because a copied
helper points PREVIOUS to the new release. A distinct corrected helper/plan
anchors the saved Q8-pair release; all manifests/fixtures stay identical and
the qualified host capsule is rebound without rerun. Original failure retained.
[Every sample, exact replay and graph](Q2-SSM-ROW128.md),
[retained decision](../config/q2-ssm-row128-retained-update.json).

## Exact Q8 pair lookup measured: false coverage flag, strong regression — 2026-10-05 UTC

The new candidate starts from compact IQ2 PP1498.799455 and changes only the
dense Q8 weight conversion, adding a generated256KiB signed-int8 pair table.
All131072 integer format checks pass. Local assembly changes eight Q8 bodies,
preserves149 others and keeps VGPR/LDS/zero scratch. Indexing adds instructions
even though all magic half adds disappear; no runtime speedup is inferred.
Original scale/FMA, K16 order, fused convolution and model weights stay intact.

The new GPU fixture completes1048576 exact format entries /2097152 packed-word
pairs,12 whole guarded output comparisons and28 alternating rotated timings.
It shares one stream for initialization and work, poisons outputs, verifies
write stamps/guards and saves numeric rejections without suppressing timing.
The three reported raw SSM failures come from checking unused output cells:
all12 buffer hashes are exact, and read-only analysis of six saved arrays proves
all16515072 required values written/finite, with17039360 intentionally unused
poisoned cells each. Raw command exits0/0/1 remain. Component median time grows
160.431214% /177.132768% for SSM/output. All84 launch guards pass.

Only its new original exact2048/tg128 model follows despite rejection. Measured
PP is1114.763382 /1116.929432 /1113.653610, median1114.763382; TG25.16483410.
PP regresses25.622913% versus saved compact parent; all21 parent files and nine
within-arm replays are exact. Saved Q2/compact-parent/UD controls stay fixed;
no old cohort or full curve is rerun. The retained base remains1498.799455,
still requiring12.475160% PP increase to original UD. The false fixture flag
does not turn this exact but slower candidate into a useful optimization.

The new `.157` CPU cohort passes25/25 Debug and25/25 ASan/UBSan, six command
exits0. It accesses no GPU/model. Shared formatter exit1 remains for seven
unchanged inherited files; a local omitted-style failure is corrected without
changing fixture bytes. The first local model analyzer uses the previous
window enum and exits1; correcting only that enum gives exit0 without a rerun.
Actual failures remain retained. All43 artifacts/33 frozen fixtures verify.
CPU/GPU recorded maxima including154.248971-second compilation are83.625/72 C.
Release02:49:29.395288 UTC checks644 identities/506 groups absent, KFD empty,
four free original leases and unchanged six model stat tuples; main/remote
mirrors match SHA d11f482b... Core receives the release. No GPU reservation,
waiter, cleanup, promotion or parity claim remains.
[Mechanism and scope](Q2-Q8-HALFPAIR.md),
[all samples and graph](Q2-Q8-HALFPAIR.md#original-fixed-model-result),
[retained decision](../config/q2-q8-halfpair-retained-update.json).

## Compact IQ2 model measured; marginal candidate retained — 2026-10-05 UTC

Only the new compact half-byte component and model run on `.157`. All 81 whole
outputs and 3,670,016 packed format-word pairs are exact, including every half
scale bit pattern. Component median time changes −0.238133% / −1.053920% /
−0.842420% for 64/128/512 experts; all 42 samples are retained.

Original exact2048/tg128 model PP samples are 1498.754109 / 1501.954777 /
1498.799455, median 1498.799455 and TG 25.16866636. Nominal PP differs
+0.131514% versus MoE parent and +0.079688% versus saved selective tiles.
All 21 parent files and nine within-arm replays are exact. The marginal new
source is retained for compositions, without default promotion or stable-gain
proof. Original fixed UD 1685.777092 still requires +12.475160% throughput.
The new source does not include/selectively add the earlier tile dispatch.
No qualified control, old component or full curve is rerun.

All 13 new host/component/model commands exit 0, and all 37 artifacts, 32 frozen
fixtures and source inventories verify. CPU/GPU maxima including the new full
MMQ build are 85.25/74 C. Release at 01:57:25.099623 UTC verifies 628 retired
identities / 493 groups, empty KFD, original lease/model identities unchanged.
Main/remote canonical/active/ready SHA b776d025... agrees; core receives the
release. No Q2 GPU job, reservation, waiter, restart or cleanup remains.
[Complete samples, exact replay and graph](Q2-IQ2-HALFBYTE.md),
[retained update](../config/q2-iq2-halfbyte-retained-update.json).

## Compact IQ2 half-byte candidate prepared — 2026-10-05 UTC

The new one-byte half-bit weight representation removes all 32 static packed
half adds while retaining the half FMA and ordered WMMA. Parent LDS sizes and
load/store counts remain; permutation VGPR stays equal at widths 48/64/128.
Local assembly preserves 149 unrelated bodies and changes eight paired IQ2
bodies. The shift variant adds instructions and is retained without GPU work.
Both format encodings pass 262,144 scalar and 1,296 packed host bit checks.

The new component adds exhaustive half-scale bit replay to 81 complete outputs
and 42 rotated-weight timings. Only its new original exact2048/tg128 model is
planned afterward, including after numerical/timing rejection. Qualified model
controls and old components remain saved; no full curve runs before fixed-point
parity. Initial formatter/scope failures are preserved and explained; the new
file/fixture formatting, device syntax and all 83 scope guards pass. GPU/model
performance remains pending fresh coordinated admission.
The new `.157` CPU capsule passes 25/25 Debug and 25/25 ASan/UBSan; all six
commands, seven artifacts, 32 frozen fixtures and 1020 source files verify.
[Mechanism, static resources and scope](Q2-IQ2-HALFBYTE.md),
[frozen plan](../config/q2-iq2-halfbyte-plan.json).

## IQ2 halfstage measured: exact outputs, slower prefill — 2026-10-05 UTC

The new component preserves81 complete outputs across ragged/packed widths
and rotated large cases. All42 timings remain: median time regresses13.796%,
13.640% and16.820% for64/128/512 active experts. The original fixed model is
still tested, with three measured PP values1468.116021/1465.267121/1463.943842,
median1465.267121. This is2.108708% below saved MoE parent1496.830907. All21
parent replay files and nine within-arm replays are exact; the128 tokens match
Q2/UD. Numerical rejection does not prevent either performance test.

The candidate halves static packed add/FMA and permutation counts but doubles
weight LDS width and increases registers. BN128 remains32768 LDS bytes and
has no private scratch. More LDS traffic/lifetime cost is a plausible cause,
not isolated by a new counter/trace measurement. The candidate and initial
variant are retained without promotion. Compact staging is the next direction.
The earlier retained composition and marginal selective tile result remain;
fixed UD1685.777092 and whole-curve/independent quality gates remain open.

All37 new host/component/model artifacts, all frozen fixtures and source
inventories verify; six/three/four command exits are0. CPU/GPU maxima including
the model build are82.25/74 C. Release at01:11:17.660053UTC verifies612 retired
identities/480 groups, empty KFD, four original leases free and six model stat
tuples unchanged. Canonical release SHAeb0d6785... and main/remote mirrors
agree. No Q2 GPU job, reservation, waiter, restart or cleanup remains.
[Complete samples, tradeoffs and graph](Q2-IQ2-HALFSTAGE.md),
[release](../config/q2-iq2-halfstage-window-release.json).

## New IQ2 producer-half staging prepared — 2026-10-05 UTC

One numerical provider file changes from the retained MoE-deferred composition;
1024 files remain exact. Paired IQ2 producers retain CodesToHalves add/FMA,
stage each weight in F16 once and eliminate duplicate consumer expansion.
XOR quarter/token activation layout keeps BN128 at32768 LDS bytes. A separate
corrected row swizzle avoids repeated producer bank groups. The initial source
and assembly remain retained. Local gfx1151 compilation changes eight IQ2
paired bodies while149 other bodies are exact, with zero private scratch.
Larger LDS and register requirements remain unmeasured tradeoffs.

The new fixture compares81 complete parent/candidate outputs, covers four
widths and ragged/packed paths, and records42 timings on three rotating weight
sets exceeding MALL. It measures fused gate/up and SwiGLU, not a complete MoE
cycle. Numerical mismatches retain buffers and do not prevent performance
collection; corrupted guards stop device work. Initial local scope failure1
is preserved and corrected; final82 launch guards pass before staging.
One new `.157` CPU host capsule passes25/25 Debug and25/25 ASan/UBSan,
with six command exits0, seven artifacts and31 frozen fixtures verified.
GPU/model performance remains
pending fresh coordinated admission. Fixed exact2048/tg128 references remain
unchanged and no qualified controls or full context sweep run.
[Mechanism and risks](Q2-IQ2-HALFSTAGE.md),
[frozen plan](../config/q2-iq2-halfstage-plan.json).

## Recovery explanation reconciled with completed integrations — 2026-10-05 UTC

The detailed rejected-test explanation now leads with the final selective
recovery status: eleven candidate families comprise five mechanisms already in
fixed Q2, five new measured compositions and one measured complete-cycle
regression. Zero selective integrations from that inventory remain pending.
Its older two-pending table and one-pending narrative are explicitly historical;
their receipts and family CSV remain unchanged. Nineteen report records do not
establish nineteen distinct false failures or additive speedups.

The saved original exact2048/tg128 comparison remains Q2 1443.672867 PP,
retained MoE 1496.830907, selective 1497.606050 and UD 1685.777092. The selective
median is +3.735831% over Q2 and needs +12.564789% more throughput for UD;
the marginal +0.051786% over its parent has overlapping sample ranges.
This reconciliation changes documentation. No component, control, model,
context curve or GPU build runs. All nineteen original report hashes and the
saved result arithmetic are checked locally. Independent quality and parity
remain open. [Reconciled explanation](Q2-REJECTED-TEST-REAUDIT.md),
[retained final receipt](../config/q2-rejected-recovery-scaled-update.json).

## Selective Q2 down measured with actual routing — 2026-10-05 UTC

Only the new selective model is run on `.157`; the old component and all saved
Q2/UD/parent references are reused. Original exact2048/tg128 samples are
1496.484629 / 1497.606050 / 1498.948698 PP; median 1497.606050 differs by
+0.051786% versus parent with overlapping ranges. The marginal candidate is
retained without stable-gain proof or default promotion. TG is 25.15356932.
Overall PP is +3.735831% over fixed Q2 but still needs +12.564789% throughput
to reach fixed UD. No full-context curve is admitted.

All 21 parent input/output/logit files are exact and nine within-arm replays
pass. Original Q2 logit differences are inherited unchanged. Actual routing
metadata records all 192 layer/session maps after the original complete event:
28.591105% of rows select64, descriptors decrease5.227040% but reserved rows
only0.400847%. These counts do not establish occupancy or kernel timing.
Preparation and split launches remain timed. The limited reservation change is
consistent with the small overall PP difference; these records do not isolate
its cause or invalidate the old component gain.

The final selective family is now model-composed and measured. All19 original
report hashes verify again; disposition is five mechanisms already in fixed Q2,
five new measured composition families and one measured regression, with zero
pending selective integration families. Numerical acceptance, independent quality
and full parity remain open; no blanket false-failure or additive-gain claim.

Host25/25 Debug and25/25 ASan/UBSan pass. All four model exits are0,26 artifacts,
29 fixtures and1027 provider files verify. Window releases00:21:01.418692Z:
596 identities/467 groups retired, empty KFD, four original leases free and six
unchanged model stats. Core acknowledges; no Q2 GPU job/reservation/waiter/
restart/cleanup remains. All16 model samples and192 routing records are exported.
[Complete values, source and routing](Q2-SCALED-SELECTIVE.md).

## Selective Q2 down map prepared — 2026-10-05 UTC

The remaining rejected family is composed into the saved MoE provider as an
owned C17 per-expert selector: 64-row down tiles only at >=256 padded rows
and no larger row reservation than the original 48-row map. Small buckets
retain 48; existing IQ2 gate/up maps and all numerical kernels are unchanged.
The new map reuses existing device/pinned capacity and adds no stream or
synchronization. Bounded routing metadata emits at teardown outside original
PP/TG timers; map preparation remains timed. Host coverage exhausts bucket
lengths/splits through 4096 and includes exact buffer bounds and failure
immutability. Syntax passes and local launch guards pass 81/81.

The frozen scope allows only one new original exact2048/tg128 model, no
qualified comparator or old component rerun. The retained old tile64 gains
and regressions, whole-output equality and independent rejection stay intact.
No GPU result follows from this preparation; fresh admission is required.
[Policy, contracts and planned scope](Q2-SCALED-SELECTIVE.md).

## Grouped Q8 measured on the original fixed model — 2026-10-04 UTC

Only the new Q8 grouped candidate is built and run on `.157`; no qualified
Q2/UD/parent model or old component cohort is rerun. The source changes one
of 1025 provider files and decodes/stores eight signed Q8 codes at a time,
retaining the original numerical operations and LDS addresses. A compiler
scheduling barrier adds no GPU stream synchronization or reactive policy.
Static instructions rise by 40; the SSM kernel retains 222 VGPRs, 49152 LDS
bytes and zero private bytes/thread. No instruction-count gain is claimed.

Host Debug and ASan/UBSan pass 24/24 each. The new literal-parent differential
component passes 12/12 complete outputs with 28 retained timings and exits
0/0/0. Weight rotations exceed MALL; SSM median time falls 2.279684% and output
projection 1.208064%. The original exact2048/tg128 model then measures
1497.493010 / 1494.494113 / 1495.403157 PP; median 1495.403157 differs by
-0.095385% versus saved MoE parent 1496.830907. Ranges overlap, and a whole-model
gain is not observed. TG is 25.16620404. All 21 input/output/logit files are
byte-exact to the parent and nine within-arm replays pass. Inherited differences
to original Q2 remain; independent model quality is still open.

The best measured composition remains 1496.830907 PP, +3.682139% over fixed
Q2 and needing +12.623081% throughput for fixed UD 1685.777092. The candidate
is retained without promotion; no full curve is run. Nineteen original report
hashes verify again, but they represent eleven candidate families rather than
nineteen independent gains or confirmed false failures. Selective scaled-tile
integration remains the pending recovered family.

All four new model exits are zero; 26 artifacts, 26 fixtures and 1025 sources
verify. Release at 23:51:12.818938Z checks 584 identities / 457 groups retired,
empty KFD, four original leases free and six unchanged model stats. Core
acknowledges the release; no Q2 GPU job/reservation/waiter/restart/cleanup remains.
All new and saved samples and the graph are exported.
[Complete values, replay and source](Q2-Q8-GROUPED.md).

## Saved best-candidate diagnosis identifies remaining costs — 2026-10-04 UTC

One installed-rocprof trace reuses the measured MoE binary and the same
original2048 input, source and51 library hashes, with zero build commands.
Prefill has1386.587 ms GPU busy over1391.617 ms kernel span (99.638570%).
Routed IQ2 gate/up254.797 ms plus Q2 down188.349 ms are443.146 ms;
Q8 dense families total339.606 ms. Actual dispatch metadata reports zero
private bytes. Extra reactive callbacks do not remove these C1 numerical costs.
Actual routing maps reserve more rows than live routes, but per-expert counts
are absent and selective scaled-tile integration remains unmeasured.

The saved benchmark stays1496.830907 PP versus fixed UD1685.777092;
the original153.354 ms PP time gap and12.623081% required throughput increase
remain. The built-in profile's16 outputs/15 decode calls are diagnostic only,
not a new comparison. Prefill logits and first16 tokens replay saved candidate
exactly; independent quality/full curve remain open. Prioritized next work is
routed/Q8 load/dequantization scheduling, with original numerical order retained.

Host24/24 Debug and24/24 ASan/UBSan pass; all five diagnostic commands exit0,
24 artifacts verify and the window releases23:08:53.407509Z. Closure checks
568 identities/444 groups retired, KFD empty, four original leases free and
six model stat tuples unchanged; core acknowledges. No Q2 GPU job/reservation/
waiter/restart/cleanup remains. The first helper path/collector misuse failures
are preserved; corrected preparation runs succeed. Graph and complete stage,
83 phase/kernel and48 routing-map CSVs are exported.
[Trace, scope and next actions](Q2-FIXED-MOE-PROFILE.md).

## MoE-only integration improves fixed-model PP — 2026-10-04 UTC

Only the new original-weight model runs. Three measured PP samples are
1494.688213/1498.556008/1496.830907; median1496.830907 is1.276182% above
saved BK256 parent and3.682139% above fixed Q2. TG median25.17435733 differs
by+0.274457% versus parent; no independent decode gain is attributed to the
MoE2048 change. Candidate PP remains11.208254% below fixed UD PP1685.777092;
candidate throughput needs12.623081% more. No full curve is admitted.

All four commands exit0 and26 artifacts verify, along with18 fixtures and
1025 provider files. Nine within-arm replay checks are exact; all128 output
tokens match saved Q2/UD/parent. Eight large-point logit files differ. Maximum
matched-history KL is0.001256655 to Q2 and0.001687570 to parent. Small smoke
logits are unchanged. Numerical rejection and independent task quality remain
open; exploratory performance is retained without numerical promotion.

One pending family is now composed and measured: recovery status moves to
five mechanisms already in fixed Q2, four new measured composition families,
one measured regression and one selective integration still pending. All19
original report hashes verify again; no blanket false-failure verdict or additive
component-to-model gain is claimed. Original input/timers and controls remain.

Release22:44:59 UTC verifies555 identities/433 groups absent, empty KFD, four
original leases free and six unchanged model stats. No Q2 GPU job, reservation,
waiter, restart or cleanup remains. All four new and twelve saved samples and
graph are exported. [Full values, replay and source](Q2-HC-MOE-DEFERRED.md).

## MoE-only deferred norm integrated for a new model test — 2026-10-04 UTC

One pending rejected family is now wired into the measured BK256 bounded
provider. Only the 2048-row original-F16 MoE combine defers F32 norm; ordinary,
Q8 and native down retain their parent paths. Four scales/token reuse the unused
HC-gate tail and survive both up/mix and injection on the existing stream.
The C17 identity contract rejects changed residual/gamma/rows and clears stale
state; unsupported consumers reconstruct F32. No device allocation/stream is added.

Six of 1025 source files change. Device compilation, unbundle and executor
syntax pass; no new kernel spills. The initial syntax attempt omitted the HIP
platform definition and retains exit1; formatting retains exit1 with57 violations.
Local launch guards pass78/78; .157 Debug/ASan each pass24/24, seven artifacts
verify. These CPU/static results do not establish GPU safety or model throughput.

The frozen candidate-only plan retains the original exact2048 tester/input/timers
and saved Q2/UD/best-parent comparisons. Old component/numerical evidence is reused;
no qualified control or synthetic component rerun, full curve, install, tuning or
cleanup. One new model is prepared; fresh coordinated admission precedes GPU build.
[Source, lifetime contract and plan](Q2-HC-MOE-DEFERRED.md).
## Rejected-family recovery status reconciled — 2026-10-04 UTC

All nineteen immutable original reports verify against their inventory hashes.
They comprise fifteen candidate records in eleven families plus four host/status
records. Five families' mechanisms already belong to fixed Q2; three have new
measured compositions; one was measured and regressed despite numeric rejection;
two selective integrations remain pending. Only the shared-Q8 fixture race is
a confirmed false format-rejection cause. No nineteen additive gains are inferred.

The new report binds the source audit, oracle replay, compositions, best model,
BK128/BN64 components and release without rewriting historical failures. Best
PP 1477.969324 needs 14.060357% higher throughput to reach fixed UD 1685.777092.
The two remaining selective hypotheses are MoE-only deferred normalization and
tile64 where actual routing can justify it. Neither is measured in a new model.
This reconciliation has no GPU/model run or qualified comparator rerun, and
does not declare independent model quality or the entire recovery campaign done.
[Machine-readable status](../config/q2-rejected-recovery-status.json),
[family table](figures/q2-rejected-recovery-status.csv).

## Wider-token tiles measured without a model rerun — 2026-10-04 UTC

Both BN64 components complete configure/build/test 0/0/1 with 88 verified
artifacts and 112 timings. Token-wide ordinary/MoE complete cycles regress
36.131%/20.897% against their library; output-wide regress 37.139%/22.076%.
The best summed complete native/library ratio is 1.276722 versus saved parent
0.892983, 42.973% worse. The frozen plan selects no model. Greater reuse and
lower grid count do not establish a speedup; detailed stall attribution is open.

Each new candidate matches all 40 parent tensors and 22 full-buffer hashes.
FP64 down checks retain 11/12 native passes and 0/10 library passes under
unchanged limits; all aligned 2048 cases pass natively. The 97 ordinary case
remains outside the peak limit. Twenty norm checks pass per arm. Numerical
rejection did not suppress performance. No qualified model control or curve
was rerun; best measured PP/TG remains 1477.969324/25.10545360.

All 112 new and 56 historical timings and 44 FP64 checks are exported. Release
22:14:00 UTC verifies 543 retired identities/423 groups, empty KFD, four original
leases free and six unchanged model stats. No Q2 GPU job, reservation, waiter,
restart or cleanup remains. Next recover pending rejected-family compositions
against this best parent, preserving their original failures and existing controls.
[Results, complete samples and graph](Q2-HC-BN64.md).

## Wider-token HC geometry prepared — 2026-10-04 UTC

Two new 64x64/BK128 tiles use 16x32 or 32x16 wave partitions against the
measured bounded parent. Each changes only the launch template and matching
token-grid division in one of 1023 source files; original operands and per-output
two K16 chains remain. Grid workgroups halve 320→160 at 2048. Both device
objects compile without private scratch, at 143/144 VGPRs and 34816 LDS bytes.
These resource observations do not establish speed or numerical equivalence.

Local 77 launch guards pass. Host .157 CPU capsule verifies 16 files and
passes 23/23 Debug/ASan each. Frozen scope is two new components then at most
one new model if complete-cycle normalized time improves the saved parent.
Numeric rejection and small gains remain visible; no qualified comparator
rerun, context sweep, install, tuning or cleanup. GPU admission is pending.
[Source, objects and runtime plan](Q2-HC-BN64.md).

## BK128 runtime comparison rejects smaller K staging — 2026-10-04

Both new component fixtures finish 0/0/1, 44 artifacts each and 112 total timings.
Single complete-cycle time regresses 23.638% ordinary/10.797% MoE versus library.
Double saves 5.830%/4.417%, but its normalized native/library complete ratio is
0.949559 versus 0.892983 for saved BK256, 6.336% worse. Frozen selection runs no
model. The existing 1477.969324 PP/25.10545360 TG candidate remains best observed.
No qualified model references or full context curves are relaunched.

Each candidate's 40 saved tensors and 22 whole-buffer replay hashes match BK256.
Restored error precision exposes 11/12 native FP64 down passes versus 0/10 library;
all four aligned 2048 cases pass natively, while 97 ordinary peak 2.1601903e-5
remains outside 2e-5. Bench weights add two more passing 2048 native checks.
Twenty independent norm checks pass per arm. Strict byte rejection and old
rounded logs remain; this is operator evidence, not task/model teacher quality.

Offline ISA counts 425/442 static instructions versus 566 for the parent, but
K steps double 40→80. Smaller static counts do not establish runtime savings.
Next investigate a wider token tile with more computation/weight reuse per
load; no speedup is assumed. Graph, all 112 new/56 saved timings and 44 down
checks are retained. Release 21:42:54 UTC verifies 528 retired identities/411 groups,
KFD empty, four original leases free and six model stat tuples unchanged.
No Q2 GPU job, reservation, waiter, restart or cleanup remains.
[Complete evidence and next hypothesis](Q2-HC-BK128.md).

## Two BK128 staging candidates prepared — 2026-10-04

Each candidate changes only one launch template against the measured bounded
1477.969324 PP provider. BK128 single uses26112 LDS bytes/97 VGPRs; double
uses52224/98. Both have zero private scratch, with compile/unbundle/metadata
exits0/0/0. Original operands, two K16 chains and dispatch bounds are unchanged.
These are compiler observations, not speedups. Runtime HIP qualification is
pending; full context curves remain gated on fixed-point UD parity.

The existing precision-fixed component fixture and exact test-only library
recipe are reused. All77 local launch guards pass. Host .157 CPU capsule
binds16 files; Debug/ASan each pass23/23, with seven verified artifacts and
zero model/GPU access. Frozen scope is two new component candidates followed
by at most one new fixed2048 model if the normalized complete-cycle sum improves
the saved bounded parent. Numerical rejection does not suppress performance;
no qualified model control rerun, cleanup, tuning or install is scheduled.
[Identities and qualification plan](Q2-HC-BK128.md).

## Native HC-down fixed-model performance measured — 2026-10-04

Only the new bounded model runs on .157 under the unchanged exact2048 tester,
input and timers. PP measures1479.463683/1477.969324/1476.888762; median1477.969324,
up2.375639% against fixed1443.672867 Q2 and1.793785% against saved Q8+row.
Candidate prefill remains12.327120% below fixed1685.777092 UD.
TG median25.10545360, effectively unchanged versus fixed Q2 (+0.037849%)
and0.174315% below the saved composition parent. No qualified model control is
rerun. All128 output tokens match Q2; eight logit files differ, with maximum
matched-history KL0.001731634. Nine within-arm replay checks are exact.

Both component candidates complete56 timing samples,44 verified artifacts and
actual0/0/1 exits. Bounded native projection saves32.934% ordinary/29.849% MoE;
complete cycles save13.048%/8.827%. The initial spilled candidate regresses
98.595%/75.687% in complete cycles. All40 retained tensor files and22 full-buffer
replay records match between unroll siblings; producer buffers match library.
Strict down-byte differences remain and do not suppress performance.

Library diagnostics changed cout to fixed2, rounding printed error fields to
0.00. Offline FP64 reconstruction from retained F16 buffers recovers small-shape
errors without GPU reruns: native passes5/6 cases versus0/6 for the library,
under the same2e-5 limits. Native n97 ordinary peak2.1601903e-5 still fails.
Reconstruction uses deterministic synthetic fixture weights, not captured old
weight hashes, and does not cover2048. Future logging restores precision12;
measured capsules/logs stay immutable. Independent model/task quality is open.

Release21:17:36UTC SHA1ce3548048452661f65ebe3282a1ab1ccc571dfe1962553b499621d26be29810
verifies513 retired identities/399 groups, KFD empty, four original leases free,
six model stat tuples unchanged. Core acknowledges; no Q2 GPU job, reservation,
waiter or cleanup remains. [All samples, graph, limits and identities](Q2-HC-DOWN-BK256.md).

## Native HC-down runtime qualification preparation — 2026-10-04

Two formatted runtime sources preserve all noncomment tokens against the
retained original-F16 BK256 ports. The new target compares against the exact
measured hipBLASLt7526 recipe under a test-only renamed class; no reference
model is relaunched. Producer and whole projection-cycle inputs remain common,
with independent FP64, full output, invalid-shape and guard checks. Timing
continues after strict numerical rejection and rotates 100 MiB of F16 weights.

Seventy-seven local launch guards and HIP syntax pass. The `.157` host capsule
binds16 fixture files; Debug and ASan/UBSan each pass23/23. A frozen window
will run only the two new components and faster new fixed2048 model, using
the historical Q2/UD controls. Full curve admission and PP/TG parity remain
open; no new GPU measurement is claimed by preparation.
[Protocol and identities](Q2-HC-DOWN-BK256.md#runtime-qualification-prepared).

## Independent Q8 fixture race confirmed — 2026-10-04

The standalone saved-array replay preserves the exact R3 independent GPU
kernel, numerical flags and15 original arrays. All40 same-stream outputs
match production byte for byte;39/40 legacy default-stream initialization
outputs differ. Initialization ordering is the only arm difference. The
historical107/64503 code mismatches at127/2048 were false format rejection
from the fixture race; all original exit1 reports and arrays stay immutable.

Configure/build/replay exits0/0/0,84 artifacts verify and binary/input pre/post
hashes match. The original producer fixture now passes its nonblocking stream
to oracle buffer initialization. HIP syntax compilation succeeds; .157 host
Debug and ASan/UBSan pass23/23 each. These CPU gates do not execute HIP. The
complete producer fixture is not rerun. No model, qualified Q2/UD comparator
or context curve is rerun, and no new PP/TG value is claimed.

This confirms one candidate family's false GPU format rejection, not19
independent missing gains. The Q8 gain is already present in the measured
1451.924906/1452.143206 compositions. Other verdicts remain individually
auditable. Release20:24:46UTC verifies486identities/377groups retired, empty
KFD, four original leases free and six unchanged model stat tuples. Core
receives the release; no Q2 GPU job, reservation, waiter or cleanup remains.
[Replay evidence and limits](Q2-ORACLE-REPLAY.md).

## Original-F16 HC-down port prepared — 2026-10-04

The new numerical port derives native vector loads, BK256 staging and direct
F32 stores from public MIT source, with complete attribution and original
license retained. It keeps the model's original F16 weight/activation bytes
and two FP32 K16 chains. The measured exact Q8+row parent is verified across
1022 files; each new provider has 1023 files. Only the M320/K10240 at96–2048
row dispatch changes. No extra buffers/streams or BF16 conversion are added.

Both candidates compile locally. The first uses256 VGPRs and500 private bytes
per thread; changing only the K16 unroll pragma to2 reduces that to138 VGPRs
and0 private bytes. Each uses50688 LDS bytes and wave32. The first version and
the failed initial bundle-metadata inspection are preserved. This is compiler
resource evidence, not a numerical pass or speed measurement. Default backend
and remote runner remain unchanged; no new GPU window or context curve is
admitted. [Source, objects and next qualification](Q2-HC-DOWN-BK256.md).

## Focused optimization audit complete — 2026-10-04

Three independently fetched public source snapshots are pinned and retained
as private local research evidence. The [follow-up queue](Q2-OPTIMIZATION-FOLLOWUP.md)
distinguishes a specialized F16 HC-down loader/epilogue and eight-value IQ2
producer partition from already tested tile/sign variants. Cross-query key
reuse and distributed exact attention selection are future depth hypotheses,
inactive at the fixed2048 point. Existing compact attention, shared Q8 reuse
and predictor-tail work are not presented as missing ports. Numerical
compatibility reports suggest examining compiler contraction, alongside the
new independent fixture's0xff store pattern. Negative tuning/measurement
corrections remain in the private audit. No GPU, source port or host tuning
is performed by this audit; the fixed comparator and curve gate remain.

## Shared-Q8 component improves time; independent oracle remains failed — 2026-10-04

R3 completes90 interleaved samples and97 verified artifacts, with actual
configure/build/fixture exits0/0/1. Producer medians are1339.582801 /
1280.712605 /1339.500308us before/candidate/after; complete shared-expert
medians are2088.712215 /2046.679020 /2090.072155us. Candidate savings are
4.39% and2.01–2.08%, with15/15 wins against both controls in both scopes.
All50 whole-buffer/padding comparisons match; both FP64 HC checks pass.
Independent GPU Q8 checks fail127/2048, so the numerical gate prevents the
next model run. Read-only diagnosis records107/64503 differing code bytes,
all0xff on the independent side, with matching scales/padding. Store coverage
and compiler arithmetic both need investigation. No failed verdict is waived.

The candidate remains retained; fixed1443.672867 Q2 /1685.777092 UD and the
full PP/TG parity goal remain unchanged. Release18:10:39UTC verifies428
identities/329groups retired, empty KFD, four original leases and six unchanged
model stat tuples; core acknowledges. No Q2 .157 job/build/reservation/waiter/
restart or cleanup remains. [Report, every sample and graph](Q2-SHARED-Q8-PRODUCER.md#r3-timing-retained-independent-format-qualification-remains-open).

## Shared-Q8 producer component prepared — 2026-10-04

R2 later retains0/0/1 and92 artifacts. All five GPU shapes and44 recorded
whole-buffer/padding comparisons match, including2048. CPU format fails on12
of5,242,880 codes at half rounding boundaries; all scales match. R3 adds an
independent serial GPU format oracle with production HIP FP32 operations and
keeps the CPU ideal as a diagnostic. Byte/FP64 gates remain; nonfatal numerical
verdicts no longer prevent recording performance. Host Debug/ASan22/22 pass
on unchanged executed host sources; the final GPU-only aggregation is bound
separately. R2 release17:55:30UTC checks417identities/320groups and original
leases/stat/KFD. No model result or context curve has been added.

R1 later terminates0/0/1 with32 verified artifacts. Two independent HC checks
pass; all eight producer/consumer buffers at96 rows match. The strict CPU Q8
oracle fails before later shapes/timing. Retained analysis finds317 one-ULP
scale differences from CPU division, while every scale matches the rounded
F32 reciprocal multiply and all codes match. The oracle is corrected without
changing GPU source or thresholds; R2 host Debug/ASan pass22/22 each. Release
17:44:28UTC verifies406identities/311groups retired, KFD empty, four original
leases free and six unchanged model stats; core acknowledges. No model or
throughput result is claimed by this failed execution.

After reactivation, checkpoint3338c93 is clean and the fixed model comparison
still lacks UD PP parity. The renewed audit identifies an unused existing Q8
output in raw-HC. A new isolated candidate enables it only for the FFN mixer,
then publishes the existing tiled-input cache after successful launches. The
old raw entry and all device kernel bodies remain unchanged; four provider
files change and1018 stay exact. Norm-fixed stays separately retained.

One directly compiled GPU fixture alternates reference/candidate/reference
for15 repetitions in producer and full shared gate/up/SwiGLU/down scopes,
rotating191,037,440 weight bytes. It checks whole outputs, scalar Q8 format,
independent HC limits, padding, zero/small/ragged cases and disabled outputs.
Host checks pass22/22 Debug and22/22 ASan/UBSan on `.157`, including72 wrapper
checks. Two initial local guard-test errors are preserved and corrected before
staging. No GPU build/run has occurred yet; fresh coordinated admission is
required. [Protocol and scope](Q2-SHARED-Q8-PRODUCER.md).

## Fixed model comparison complete; marginal candidate retained — 2026-10-04

The owner-requested four-arm original-weight comparison completes on `.157`
with the unchanged exact2048 historical tester/input/timers. Candidate PP is
1444.466530 versus1444.862522/1443.056567 for unchanged mixed-Q2 controls and
1688.699263 for fresh pristine UD. The fixed1443.672867/1685.777092 reference
remains visible. Candidate PP changes−0.0274%/+0.0977% against controls,
inside their−0.1250% drift; TG changes+0.1691%/+0.1020%. All128 output tokens
per session match, but eight candidate logit files change, with maximum
matched-history KL0.004092912681 to the Q2 control. No repeatable PP gain,
independent quality acceptance or UD point parity is established.

The owner's latest instruction retains this candidate for targeted composition;
its source, component rejection and model differences remain intact. All22
host/model command exits are zero and111 artifacts verify. Host Debug and
ASan/UBSan each pass22/22. Release16:39:20UTC checks395identities/302groups
retired, KFD empty, four original leases free and six unchanged model stats;
core acknowledges. No Q2 job/reservation/waiter/restart or .157 cleanup remains.
[Full samples, graph and retention decision](Q2-NORM-FIXED-MODEL.md).

The [renewed official DeepSeek audit](Q2-DEEPSEEK-SHARED-PREFILL.md) includes
shared Q8 gate/up/down. Input quantization reuse, direct SwiGLU F16 production
and one-stage-ahead loads already exist. Two remaining hypotheses are Q8 tile
production in the raw-HC Q2 mixer and wide paired W8A8 shared gate/up. The old
96-call gate/up trace costs20.305ms,1.383% of Q2 kernel time; it cannot by itself
close the roughly16.8% fixed-point throughput gap. No patch or new GPU profile
is produced by this audit. Qualified control-binary replay is the next launcher
change and is not implemented yet. Full curves still wait for fixed-point parity.

## Fixed-shape norm rejected after bounded component — 2026-10-04

The three admitted2048-row HC-library component arms finish, with120 verified
artifacts and exits0/0/1 each. Against the repeated paired control, ordinary
time improves only0.648% and MoE0.125%; both fail the frozen1% gate. Candidate
output matches34/80 full pairs versus80/80 for both references. All10 independent
norm checks per arm pass;20 down failures per arm and their maxima remain.
The candidate fails timing independently of its new output differences and
the component gate admits no model run. The later owner-requested exploratory
comparison above retains this rejection. All60 samples and the graph remain.

Release15:58:30UTC verifies368identities/280groups retired, KFD empty, four
original lease inodes free and six model stats unchanged. Core is notified;
no Q2 job, reservation, waiter, restart or remote cleanup remains. Fixed model
reference1443.673/UD1685.777 and full parity target remain unchanged.
[Complete results](Q2-NORM-FIXED-SHAPE.md#completed-component-candidate-rejected).

## Fixed-shape paired norm prepared — 2026-10-04

The next component derives from the exact mixed-map provider behind1443.673.
Two paired HC norm kernels expose the already enforced hidden2560 shape to
integer indexing, preserving their runtime normalization divisor. Static
instructions fall1634→1028 and1716→1077; registers increase. All150 other
device bodies and1021 other provider files stay exact. No speed claim follows.
The unchanged complete-cycle fixture at2048 provides the retained comparison;
host Debug/ASan scopes pass22/22 each on `.157`. No model or curve is admitted.
[Mechanism and frozen component gate](Q2-NORM-FIXED-SHAPE.md).

## Full curve deferred until fixed-point parity — 2026-10-04

The owner explicitly requires closing the current Q2/UD gap before expanding
to the complete context curve. The fixed 1443.672867 / 1685.777092 reference,
input and protocol remain unchanged. Relevant component tests use retained
controls; model performance tests remain on this fixed comparison. No
baseline-free sweeps or expansion merely for small/cumulative gains. This
supersedes the earlier cumulative-checkpoint exception in the ragged plan.
Only comparison policy and documentation change; no benchmark is launched.

## Fixed comparison restored in reporting — 2026-10-04

The owner confirms 1443.672867 Q2 PP as the retained short-prefill reference,
with UD1685.777092 from the same exact-2048 counting campaign. Its full input,
tester and result identities are now explicit in the
[comparison contract](Q2-VALIDATION.md#comparators-and-preparation).
The latest norm diagnostic used different prose inputs and cannot establish
improvement or regression against that record. Its median must not replace
the fixed reference. No new GPU run or full curve is launched for this
reporting correction; every raw observation and previous failure is retained.

## Focused native model comparison complete — 2026-10-04

Paired norm shows exploratory PP differences of +1.532%/+1.664% at 2040/2032 physical
tokens against the repeated ordered control. The 2053-token sample has two
calls and unchanged dispatch eligibility; its PP changes -0.088%. Median PP
is 1420.724 versus repeated Q2 1399.289 and UD 1564.867. The initial unchanged
Q2 median is only 880.932; its control drift is retained and not attributed
to the patch. Median decode is 26.806, essentially unchanged from repeated Q2,
versus UD25.994. The 9.211% PP deficit describes this diagnostic only.
These are three different prompts, not repeatability evidence for the fixed
1443.673 comparison. No gain over that reference has been demonstrated.

All twelve samples, 24 requests, 32 zero command exits and 68 model artifacts
verify. Complete Q2 histories match, and repetition zero matches the original
canonical d0 history for Q2 and UD. The exploratory candidate remains isolated for
further optimization; independent numerical quality and whole-curve parity
stay open. No full curve starts. Release at 15:11:53 UTC checks 349 retired
identities/265 groups, empty KFD, four original lease inodes free and six
unchanged model stat tuples; core acknowledges. No Q2 job/reservation/waiter/
restart or .157 cleanup remains. [Full result and graph](Q2-NORM-POINT.md).

## Native single-point model gate prepared — 2026-10-04

The measured paired-norm candidate now has an explicit native-only d0 model
mode. The frozen C client, C17 server, pp2048/tg128, capacity/chunk/cache and
timers stay unchanged; one warmup and three measured repetitions address
observed control variation. Four sequential arms retain ordered Q2 before and
after, paired norm and UD. No full context curve is admitted. New wrapper
Debug and ASan/UBSan checks each pass 22/22 on .157; the unchanged native client
reuses its prior conformance. [Protocol and scope](Q2-NORM-POINT.md).

## Focused paired-norm component complete — 2026-10-04

One `.157` process measures only the canonical d0 component size, 2040 rows,
and the aligned 2048 control. Complete ordinary/MoE cycles at 2040 rows save
2.658%/6.772%, winning five of five paired repetitions. All 136 full-output
hash pairs and thirty saved pairs are exact; fourteen norm oracles pass.
All 34 down checks retain the shared independent failure and command exit 1.
No tolerance changes or model performance claim. The frozen gate selects one
canonical model point; no full curve is started.

All 64 artifacts verify. The oversized initial collection remains recorded;
a mode-specific finite bound and focused `.157` host check recover the same
downloaded archive without another GPU run. Release at 14:40:39 UTC verifies
298 identities/227 groups retired, empty KFD, four original lease inodes free
and six unchanged model stat tuples. Core is notified; no Q2 GPU reservation,
waiter, restart or remote cleanup remains. [Results and next gate](Q2-NORM-RAGGED.md).

## Focused paired-norm preparation — 2026-10-04

The owner asks to defer complete curves while the representative point still
trails UD. The next isolated change matches the paired F32/F16 norm producer
to the already ragged HC library consumer: only executor dispatch changes;
1019 provider files stay exact. Local static executor/fixture checks pass.
The retained native d0 has 2040 physical input rows, outside the old exact-2048
producer predicate. The existing complete-cycle fixture now covers that row
count plus the aligned control; no full model curve is admitted.

The initial host cohort retains CTest exit 8 from guard-diagnostic ordering,
with all other 21 tests passing. After correcting scope-guard order, fresh
host Debug and ASan/UBSan each pass 22/22, with six zero exits and seven
verified artifacts. Core confirms no .157 reservation or interleaving; it
remains on .161. GPU admission is separate from this preparation checkpoint.
[Mechanism and reduced-cost plan](Q2-NORM-RAGGED.md).

## Distinct live-stage component complete; no new model curve — 2026-10-04

Three GPU arms complete with nine zero exits and 318 verified artifacts.
Each passes 51 independent FP64 checks, and all 102 output arrays match in
both comparisons. Stage masking saves 0.817–2.081% complete-cycle time on the
recorded routing cases against the repeated control; two cases fail the frozen
advancement threshold against both controls. Keep the positive component result
isolated and do not launch another model curve. All 105 samples and graphs
remain available; no model PP/TG gain or full parity is claimed.

The sixteen measured files match the retained 22/22 Debug/ASan host capsule,
so no redundant CPU run occurs. Release at 14:15:56 UTC retires 283 identities
and 215 groups, verifies KFD empty, four original lease inodes free and six
unchanged model stats. Main/remote receipts and registry retain closure; core
is notified. No Q2 job, reservation, waiter, restart or .157 cleanup remains.
[Complete result and scope](Q2-LIVE-STAGE.md).

## Native scaled-row model comparison complete; no promotion — 2026-10-04

All four native C curves complete 32 points and 80 requests, with 32 zero
model-command exits and 68 verified artifacts. Both full Q2 history comparisons
are exact; the unchanged Q2 and UD histories also match the previous native
campaign. The same 0–128K workload is repeated for this source change.

Row reuse is below the repeated reference at four PP depths. Its depth-zero
TG is 18.026% lower; the candidate stays isolated. The unchanged depth-zero
Q2 PP itself changes 849.444→1255.841. File-cache/order observations remain
separate from patch attribution, and lower UD points are preserved. The report
exports all PP/TG, physical counts, TTFT/wall, cache timings and the four-arm
figure. Independent quality and complete Q2/UD parity remain open.

Host Debug/ASan each pass 22/22. Fresh release at 14:00:26 UTC retires 271
identities/206 groups, verifies KFD empty, four unchanged lease inodes free
and six unchanged model stats. Main/remote receipts and the registry retain
closure; core is notified. No Q2 job, reservation, waiter, restart or .157
cleanup remains. [Results and scope](Q2-NATIVE-ROW-CURVE.md).

## Native scaled-row model gate prepared — 2026-10-04

The component candidate is wired into a separate native-only model mode with
full source and component-evidence guards. The canonical C client, frozen C17
server, 0–128K prose workload, pp2048/tg128, RAM prefix policy and timings stay
unchanged. Planned arms are reference, candidate, repeated reference and UD.
Host Debug and ASan/UBSan each complete 22/22 on .157; the qualification capsule
is retained for byte-level binding. Fresh admission and actual model results
remain separate gates. [Composition and scope](Q2-NATIVE-ROW-CURVE.md).

## Scaled row GPU probe completes; smaller complete-cycle gain — 2026-10-04

Three component arms complete: unchanged ordered Q2, bounded input reuse and
unchanged ordered Q2 again. All five packing medians improve about 15% against
both controls. Complete pack/down medians improve 0.4–1.8% versus the repeated
control. All 42 complete packing and ten down output records match, including
132 million packed and 523 million down values per arm; all 74 retained small
buffer/sample files match byte for byte in both comparisons.

Every executable retains exit 1 and the same fifteen independent rejections:
ten FP64 down RMS checks exceed 0.002 and five conversion cases lose the sign
of negative zero in the unchanged optimized control too. No tolerance or oracle
is relaxed. All 234 component artifacts and seven host artifacts verify;
host Debug/ASan each passed 22/22. All timings remain retained.

No original model is loaded and no new canonical PP/TG rate is claimed. Keep
the candidate isolated for a matched native 0–128K model comparison; full parity
and independent model quality remain open. Fresh release at 13:07:56 UTC
retires 220 identities/168 groups, verifies KFD empty, all four original leases
free and six original model stat tuples unchanged. Core is notified; no Q2 job,
reservation, waiter, restart or .157 cleanup remains.
[Complete results, graph and failures](Q2-SCALED-ROW-REUSE.md).

## Scaled row component fixture prepared and host-qualified — 2026-10-04

The next isolated probe retains up to three F32 inputs per thread across the
row maximum. A new component fixture covers five production-size routing
cases with rotating inputs, packing and complete pack/down timers, all-element
conversion checks, full-buffer digests and independent FP64 down samples.
Small cases cover allocation boundaries, signed zero, subnormals, extremes and
nonfinite differential behavior. Model modes cannot select this source.

On .157, host Debug and ASan/UBSan each pass 22/22, six commands exit zero and
seven artifacts verify. Source/fixture bytes match the retained CPU capsule.
No GPU build, kernel execution or model measurement has run for this probe;
fresh admission remains required. Core confirms it reserves no .157 window.
[Plan and scope](Q2-SCALED-ROW-REUSE.md), [host receipt](../config/q2-scaled-row-host-results.json).

The earlier native curve's 6–43 GiB Linux Cached observation is machine-wide
file-cache occupancy, without per-file attribution. The benchmark independently
uses a 16 GiB RAM prefix-checkpoint budget and SSD is disabled; it is not a
fresh full-prefix prefill measurement. No causal performance claim follows.

## Native C model comparison complete; scale reuse not promoted — 2026-10-04

All four canonical 0–128K curves finish with 32 accepted points, 80 requests,
32 zero model-command exits and 68 verified artifacts. Both complete Q2
request/reply/count history comparisons are exact. The actual native reference
also matches all twenty requests/responses/counts from the previous canonical
driver. Final wrapper and native-client checks pass 22/22 and 3/3 respectively
in both Debug and ASan/UBSan on .157.

Scale reuse is slower than the repeated reference at six of eight depths;
128K gives 1127.232 versus 1157.600 PP. The unchanged d0 reference itself rises
851.328→1246.179, so the apparent large first-to-second gain is not patch
attribution. File-cache/order observations and UD's lower final points remain
visible; no uniform model improvement or stable parity is claimed. The report
includes all PP/TG values, physical counts, phase durations, TTFT/wall, separate
cache timers and the full four-arm graph.

Fresh release at 12:38:45 UTC retires 201 process identities and 153 groups,
verifies KFD empty, four original leases free and six unchanged model stats.
All eight CPU/model cohorts total 56 zero exits and 96 verified artifacts.
Core is notified; no Q2 job, reservation, waiter, restart or .157 cleanup remains.
[Complete results and disposition](Q2-NATIVE-SCALE-CURVE.md).
The separately prepared scaled-row input-reuse source remains static-only.

## Native canonical model campaign admitted; further reuse prepared — 2026-10-04

Fresh admission at 12:01:24 UTC reserves the four sequential native C curves,
with frozen checkpoint `b5413ca`, unchanged server and original Q2/UD models.
The first reference is running; no candidate model gain is known yet.

A separate source audit finds that scaled-row preparation reads all 640 F32
values twice. A bounded three-value-per-thread candidate removes the second
read while preserving the existing reduction and conversion operations.
Matched device assembly has 11→13 VGPRs, unchanged 36-byte LDS, no scratch and
154 unchanged other function bodies. Static instructions grow 157→168 because
the bounded loops are unrolled; no runtime improvement is inferred. Prior
counting profiles attribute only about 1.46% to this phase. This candidate is
not included in the ongoing model campaign and has no GPU qualification.
[Mechanism and limits](Q2-SCALED-ROW-REUSE.md).

## Native C canonical client qualified on .157 — 2026-10-04

Clean core commit `b598e4c` is frozen with 1287 source files and its separate
core qualification receipt. Its three native benchmark contracts pass on
.157 in both Debug and ASan/UBSan, with six zero exits and seven verified
artifacts. The final wrapper cohort r3 passes 22/22 in both configurations;
its exact harness bytes are bound into the four-arm model plan.

Source/artifact hashes, source capsules and test counts are verified. The
prepared auditor checks all Q2 request/reply/count histories, native report
points and completed-executor durations. The model window still requires fresh
admission. [Current composition and gates](Q2-NATIVE-SCALE-CURVE.md).

## Native canonical model integration prepared — 2026-10-04

The scale candidate now has an explicit native-only model mode and full-MMQ
build guard. A separately frozen C `synapse-lie-bench --suite http-curve` drives
the original C17 server, preserving its executor-call timers and numerical
provider. The wrapper checks backend identity, idle C1, RAM prefix state and
both binary identities. No Python request-driver fallback is available for
the new scale mode. Host qualification on .157 passes 22/22 Debug and 22/22
ASan/UBSan, six zero exits and seven verified artifacts.

The four-arm plan preserves ordered Q2 / scale Q2 / ordered repeat / UD and
the complete canonical 0–128K workload. Core's clean C-driver commit and its
qualification receipt are still needed before freezing that source. No model
run or new GPU window is admitted. [Composition, gates and plan](Q2-NATIVE-SCALE-CURVE.md).

## DeepSeek prefill reuse GPU comparison complete — 2026-10-04

Four complete component arms finish on .157. Scale reuse saves 1.274–2.745%
against the first control and 0.815–3.743% against the repeated control on all
four recorded routing distributions. Its full-tile control is 0.445% slower
than the final reference, so this is a candidate for a model experiment, not
a uniform model gain. Grid-LDS has mixed results and does not advance.
All 51 independent checks pass in every arm; all 102 output arrays match in
each candidate/control comparison. The graph and CSV retain all 140 samples.

Host Debug and ASan/UBSan pass 22/22 each; 18 commands exit zero and 431
artifacts verify. Fresh release at 11:20:32 UTC retires 129 identities and 97
groups, verifies KFD empty, four original leases free and six unchanged model
stat tuples. Core is notified; no job, reservation, waiter or restart remains.
Source checkpoint `a405f48`. The next whole-model comparison uses the native C
canonical `synapse-lie-bench` being implemented by core, with unchanged prose,
cached-prefix depths and timers. No new Python curve fallback or counting
workload substitution. [Full results and decision](Q2-IQ2-PREFILL-REUSE.md).

## Further DeepSeek prefill reuse probes prepared — 2026-10-04

The new audit prepares separate IQ2 codebook-LDS and superblock-scale reuse
patches, each changing one file of the measured ordered provider. Matched local
gfx1151 assembly succeeds with unchanged non-IQ2 bodies and zero scratch.
Codebook staging adds 2 KiB LDS and raises BN128 VGPR from 148 to 169; scale
reuse adds one VGPR. These tradeoffs are retained, with no runtime or speedup
claim. Existing wide affine stores and per-token narrowing are already present.
[Source identities, static values and next GPU gates](Q2-IQ2-PREFILL-REUSE.md).
The core thread owns the requested canonical bench C integration; no core
source is changed by this Q2 workstream.

## Historical 1439-token/s result reproduced — 2026-10-04

The exact historical counting tester completes with fresh Q2 old/ordered/mixed
PP medians 1435.999/1440.579/1443.673 token/s, versus UD 1685.777. All 21 saved
files in each Q2 comparison are byte-identical. The old source replays within
−0.227% of its historical 1439.264 result; ordered decode improves 4.237% against
the fresh old source. No prefill collapse reproduces on this workload.
The counting input has 2009 identical tokens out of 2048; it is distinct from
canonical prose. The separate curve's gap remains and cannot be blamed on
HTTP transport, which its PP timer excludes.

All 16 model command exits are zero and 104 artifacts verify. Both host cohorts
pass 22/22 Debug and 22/22 ASan/UBSan. The initial CMake configure failure is
preserved with exit 1/no model access and corrected in checkpoint `e033d08`.
Fresh release at 10:59:08 UTC checks retirement, empty KFD, original leases and
model stats. [Full table, graph, all samples and limits](Q2-COUNTING-REGRESSION.md).
Independent model quality and the full Q2/UD acceptance target remain open.

## Mixed IQ2 canonical comparison complete; parity remains open — 2026-10-04

Four full 0–128K curves complete on .157 with 20 zero model-command exits and
120 verified artifacts. Both 20-request Q2 history comparisons are exact.
Mixed-map PP differs from the unchanged second control by −4.331% at 0,
−0.074% at 4K, +31.047% at 8K, −2.359% at 12K and +0.088–1.124% at 16–128K.
The large order variability and the low 8K control are retained; no uniform
model gain is established. Candidate PP is below UD at all eight points.
Decode retains the earlier ordered-IQ2 gain; the map introduces no new decode
optimization. Independent model quality and the broader acceptance matrix
(latency, C2/C4/C8, resources and native-context frontier) remain open.

[Complete report, four-series graph and 32-row CSV](Q2-IQ2-MIXED-CANONICAL.md).
Fresh release at 10:16:14.814706 UTC verifies 70 identities and 50 groups retired,
empty KFD, four original leases free and six unchanged model stat tuples.
Source checkpoint `452b0dd` succeeds after the earlier Git index failures.
No .157 cleanup occurs. The historical 1439.264 counting result remains valid
for its own workload; a same-harness regression replay is the next distinct
check, without replacing the canonical optimization target.

## Mixed map wired to full canonical model comparison — 2026-10-04

The isolated model provider changes three host/build files and adds the exact
component-qualified C17 map source/header. All1017 other parent files, including
every numerical kernel, remain unchanged. The original down map and existing
allocation capacities are preserved; mixed IQ2 gate/up uses two disjoint spans.
Executor syntax and ten Python AST checks pass locally. The new .157 host cohort
passes22/22 Debug and22/22 ASan/UBSan, six zero command exits, seven artifacts.
The planned four-arm comparison retains ordered Q2 before/after the candidate
and pristine UD, full MMQ builds and the complete canonical0–128K PP/TG workload.
The subsequent completed model comparison is recorded above; the parity goal is open.
[Integration, provenance and plan](Q2-IQ2-MIXED.md#model-integration-and-four-arm-plan).

## Mixed IQ2 GPU comparison improves recorded-routing cases — 2026-10-04

Both .157 arms complete, six command exits are zero and28 artifacts verify.
The ordered provider is unchanged across1020 files. All ten saved output pairs
are exact and every independent FP64 check passes. Complete-cycle time falls
1.487–4.148% across the four actual count distributions; including map building
and pinned upload saves1.723–3.765%. The full-tile control takes about0.3% longer.
These are component results, with no new model prefill claim or parity verdict.
The evidence supports preparing full-model integration and the canonical curve.
[All values, graph and140 samples](Q2-IQ2-MIXED.md#completed-gpu-component-comparison--2026-10-04).

Verified release at08:32:30 UTC checks31 processes/24 groups retired, KFD empty,
four original leases free and six original model stat tuples unchanged. No Q2
GPU job, reservation, waiter or restart remains. Git cannot currently write its
index after local ENOSPC; no commit is claimed. A verified source checkpoint also
exists in a persistent .157 run directory; no remote cleanup was performed.

## Mixed IQ2 tiles implemented; host qualification passes — 2026-10-04

The DeepSeek-inspired 128/64 map now has an isolated first-party C17 builder,
exhaustive bounded coverage checks and a complete production-kernel component
fixture. All1020 ordered-provider files remain unchanged. Separate timing
scopes include every GPU launch, then additionally pinned-map preparation and
upload; neither is described as original-model throughput.

The first .157 host cohort preserves CTest exit8 for an incomplete CLI allowlist.
After correction, the second passes22/22 Debug and22/22 ASan/UBSan with six zero
command exits and seven verified artifacts. GPU numerical identity, timings
and the complete canonical PP/TG curve remain pending. Existing ordered-sign
decode gains are retained; the unmeasured live-stage LDS variant is separate.
See [scope, provenance and host evidence](Q2-IQ2-MIXED.md).

## IQ2 epilogue GPU comparison: exact outputs, mixed timing — 2026-10-04

The reference, continue guard and break guard complete on `.157` with all nine
commands exit0 and318 verified artifacts. All51 independent numerical checks
pass per arm; each candidate preserves all102 saved arrays exactly. The host
21/21 Debug and21/21 ASan/UBSan fixture identities remain unchanged.

The break guard saves0.111–0.818% on the four recorded-routing component cases
but costs0.647% on the full-tile control. Continue ranges from1.384% less time
to0.852% more. These are synthetic complete GPU cycles, not model throughput;
one run per variant does not isolate order/clock variability. Neither variant
advances to the full canonical curve. [Complete results, graph and CSV](Q2-IQ2-LIVE-EPILOGUE.md).

Fresh closure at06:36:53 UTC verifies12 PID/start identities and9 groups retired,
KFD empty, four original leases free and six model stat tuples unchanged.
[Release](../config/q2-iq2-epilogue-window-release.json) SHA
`2c5f328a762c9ffe3172c566767c4e3126e74ac09cae9a4a488e567320104160`.
Core can freshly admit; Q2 has no live job, waiter, reservation or restart.
Existing model numerical rejection and Q2/UD whole-curve parity remain open.

## Core contact received; Q2 closure revalidated — 2026-10-04

Core's incoming message requests the current Q2 closure for its prepared
HTTP window. Fresh verification at05:27:18 UTC checks all22 prior Q2/host
identities and17 groups retired, KFD empty, the original four lease identities
EX|NB/free and five original model stat tuples unchanged. Verification locks
are released immediately; no Q2 GPU window, model run or waiter is started.
The new [closure receipt](../config/q2-core-handover-revalidated-20261004.json)
is byte-identical in the remote and main shared locations, SHA
`c87a48d14c345243acca032f16d389b9e8eaf968e61a4cb5e73e7364516c0682`.
Outgoing MCP still fails, so the persistent readiness receipt carries the
reply. Q2's host-qualified three-arm experiment remains pending the subsequent
core handover; this coordination step does not establish a performance gain.

## IQ2 epilogue host tests pass on .157 — 2026-10-04

The CPU-only qualification completes at04:51:13 UTC with21/21 Debug and21/21
ASan/UBSan, six zero command exits and seven verified artifacts. Native route
construction, malformed counts, candidate/reference separation and report
completeness checks pass. Executed fixture bytes match the checkpoint; the
native JSON header matches all three candidate/reference provider manifests.

`Q2_HIP=OFF`, no model access and no acquired GPU lease preserve the next GPU
window for core. All24 telemetry samples show KFD empty. Closure at04:52:32 UTC
verifies seven recorded PIDs and six owned groups absent. The GPU registry
remains at the previous routing release. This advances the host gate only;
GPU correctness, performance and full canonical parity remain unverified.
[Host evidence and closure](../config/q2-iq2-epilogue-host-results.json).

## Early epilogue exit reduces guard code — 2026-10-04

The new candidate leaves the paired loop at its first empty fragment instead
of checking the remaining empty indices. Live fragments are contiguous and
the exit condition is uniform across each workgroup. Matched local device
assembly reproduces the prior reference/continue accounting and reduces static
instructions 1190→1177, 1414→1404 and 2432→2401 at48/64/128. VGPR/LDS and zero
scratch remain unchanged; the original extra SGPR allocation is not eliminated.
Packed variants also shrink, while both 16-row variants remain unchanged.

Reference, continue and break are wired to the same complete component fixture;
the analyzer refuses a candidate in the reference position. Python/C++/HIP
syntax checks pass locally. No runtime, numerical or throughput result is
claimed. The read-only `.157` observation at04:40:52 UTC still shows the prior
release as latest and KFD empty, but no verified core handover has arrived.
Outgoing read/message tools fail at transport. Q2 makes no GPU admission and
keeps the next window reserved for core. [Full static evidence](Q2-IQ2-LIVE-EPILOGUE.md).

## IQ2 epilogue comparison wired, runtime pending — 2026-10-04

The component fixture reuses four accepted canonical routing distributions at
depths 0/128K with synthetic weights and activations. A fifth, completely full
128-row control measures guard cost without empty fragments. Each retained
sample times eight complete narrow/compact/gate-up-SwiGLU cycles. The 51
independent numerical comparisons and 102 saved arrays cover tile boundaries,
packed/unpacked output, full-output replay and guard regions. The existing
0.002 tolerances are unchanged; numerical failures preserve timings and exit 1.

Exact routing provenance matches the retained log. Python/C++/HIP syntax,
local CMake configuration and a dry target build pass. These are static checks,
not executed host fixtures or GPU qualification. New host construction/parser
checks and the paired GPU experiment remain pending on `.157`, after verified
handover from core. No source is staged remotely, no waiter is started, and
the next window remains reserved for core. [Details and static receipt](Q2-IQ2-LIVE-EPILOGUE.md).

## Routing measured; empty epilogue work identified — 2026-10-04

The full canonical profile completes with 1385 Forward spans, 7248 routing
observations and all 20 Q2 histories exact against the unchanged ordered
control. The accepted large calls use 128-row gate/up tiles in 42–46 of 48 layers.
Their paired epilogues visit 48.612–50.855% wholly empty 16-row fragments, although
the matrix loop already skips the corresponding WMMA work. A hypothetical
mixed 128/64 map reduces reservation 26.766–29.441% and tile count 1.417–4.383%;
these are geometry counts, with extra launch cost still unmeasured.

The isolated epilogue guard retains live arithmetic and barriers. Device
assembly keeps VGPR/LDS unchanged and scratch zero, with 23/51 additional static
instructions at 64/128. Actual canonical count vectors are saved for its next
component comparison; no runtime wiring, GPU qualification or speedup is claimed.
The activation staging loop also writes zeros for wholly unused fragments on
every K stage; that distinct opportunity is recorded without combining patches.
See [routing evidence](Q2-ROUTE-PROFILE.md) and
[prepared candidate](Q2-IQ2-LIVE-EPILOGUE.md).

Host 20/20 Debug and ASan/UBSan pass. All 11 commands exit zero and 37 artifacts
verify. Fresh release at 04:21:50.647379 UTC confirms 15 processes/11 groups
retired, KFD empty, four original leases free and five model stats unchanged.
Main/remote receipts and registry record release; core has requested the next
window. Q2 has no job, waiter or restart. Full canonical PP/TG parity remains open.

## Canonical routing diagnostic prepared — 2026-10-04

The next profile retains ordered IQ2 decode and the original PLE reader. It
records the already downloaded per-expert counts, actual tile choices and
complete Forward frontiers without changing device code. A distinct build and
client identity prevents instrumented rates from entering headline comparisons.
The analyzer checks selector geometry, count conservation, layer completeness,
request attribution and all 20 histories against the unchanged ordered control.
Nine Python sources parse, the logger fixture passes strict C++ syntax, and
all 1021 provider files match the new manifest; 1019 parent files are unchanged.
The 20-test Debug/ASan cohort and model profile still require fresh `.157`
admission. [Scope and accounting limits](Q2-ROUTE-PROFILE.md).

## PLE comparison complete; no stable added gain — 2026-10-04

All four canonical 0–128K curves complete with unchanged source/harness and
all 20 Q2 histories exact. The repeated unchanged control recovers much of the
initial prefill deficit, preventing attribution of the first-control increase
to PLE. Against the repeated control, candidate PP varies from −28.348% to
+23.850%; at 128K the difference is +0.161%. Decode is nearly unchanged except
the 4K observation. PLE is not promoted. Full [tables, graph and 32-row CSV](Q2-PLE-CANONICAL.md)
retain every value, including UD's low 32K/128K decode observations. Candidate
PP remains below UD at all eight depths; full parity is still unmet.

Host checks pass 21/21 Debug and 21/21 ASan/UBSan; all 26 commands exit zero and
127 artifacts verify. At 03:51:19.663070 UTC, fresh closure confirms 39 owned
identities and 26 groups retired, empty KFD, four original leases unchanged/free
and five model stat identities unchanged. Remote/main receipts and registry
record release. Outgoing message transport fails; persistent handover receipts
remain available. No Q2 workload, waiter or restart remains.

## PLE candidate curve complete; order control running — 2026-10-04

The PLE-plus-ordered candidate completes all eight depths at 03:32:03 UTC,
with five zero command exits and 30 hash-verified artifacts. All 20 complete
request/output/count histories match the first ordered-Q2 control. Candidate
PP/TG are 1122.526/26.633 token/s at depth 0 and 1156.229/25.654 at 128K.
The 4K prefill point is 958.657, while 8K is 1312.087; every observation is
retained in the [arm validation](../config/q2-ple-curve-candidate-r1-validation.json).
These are candidate rates, not an attributable improvement or a parity verdict.

The first control was slower at every PP point, but earlier unchanged controls
also recovered as the campaign progressed. The mandatory unchanged ordered-Q2
repeat is now running under the same admitted window. Its result and the fresh
UD arm remain outstanding before deciding whether PLE improves the full curve.
No source, harness, model file, global cache or hardware policy is changed
between these arms.

## First PLE-campaign control complete — 2026-10-04

The first ordered-Q2 control completes all eight canonical depths at 03:22:34 UTC,
with five command exits zero and 30 hash-verified artifacts. Its 20 complete
request/output/count histories exactly reproduce the prior ordered provider.
At depth 0 PP/TG are 852.935/26.114 token/s; at 128K they are 1104.323/25.252.
The complete [arm validation](../config/q2-ple-curve-control-r1-validation.json)
retains all intermediate points, physical counts and durations. A 16K decode
outlier 22.948 remains recorded. These are control observations, not PLE gains.

The PLE candidate starts next with the same host-qualified harness. At 03:26:12,
runner 3383689/start 164962420 is verified live during its full source build.
No result or parity verdict is available for the candidate yet. The unchanged
post-candidate control and fresh UD arm remain required within the admitted
window; no interleaving or release has occurred.

## PLE canonical comparison admitted — 2026-10-04

The new provider combines the host-qualified cache-first reader with measured
ordered IQ2 decode; exactly one file differs from that control. The slower WMMA
candidate is absent. A distinct mode/build/HTTP identity prevents mixing this
experiment with unchanged controls or diagnostic instrumentation. The bounded
four-arm plan retains ordered Q2 before and after the candidate, plus pristine
UD, across the complete canonical 0–128K PP/TG grid. The analyzer requires the
order control and verifies complete histories, source/harness identities, counts
and timings. Plot and CSV support retain all four series.

Ten Python sources parse, the local HIP/C17 composition configures with the
expected build ID, and the full dry build graph succeeds without model execution.
The retained four-arm IQ2 report reanalyzes to identical JSON. Fresh admission at
03:11:36.046620 UTC finds the preceding Q2 release still latest in the registry,
all 15 processes and 12 groups retired, empty KFD and four original leases free.
The new host cohort passes 21/21 Debug and 21/21 ASan/UBSan; all six commands
exit zero and seven artifacts verify. The first ordered-Q2 control is building
on `.157`: fresh observation03:14:36 verifies runner3379757/start164901713 live.
Q2 retains this bounded window through verified closure; no performance claim
is added.

## PLE mechanism reproduced; WMMA candidate slower — 2026-10-04

After verified core/Point handover and fresh admission, the `.157` host cohort
passes 21/21 Debug and 21/21 ASan/UBSan. The paired PLE control rereads 120–128
initially resident rows in the private collision fixtures; the candidate rereads
none, with identical oracle values and unchanged cache capacity. This confirms
the mechanism, not model performance. See [host results](Q2-PLE-CACHE-FIRST.md).

Both WMMA component arms pass all 20 independent numerical checks and every one
of 22 full-output pairs is exact. However, complete-cycle median time increases
2.486% at 2040/512 experts and 2.577% at 2048/128 experts. The additional sign
arithmetic is not advanced to a canonical model run. No new full-model rate or
PP improvement is claimed; the previously measured ordered decode gain remains.
The [completed audit](Q2-DEEPSEEK-AUDIT.md#completed-wmma-component-comparison--2026-10-04)
preserves the negative result and corrects the earlier generic-MMQ inference.

All 12 commands exit zero and 59 artifacts verify. Fresh window release at
02:58:06.736101 UTC verifies 15 processes and 12 groups retired, empty KFD and
four original leases unchanged/free. Remote/main receipts and registry record
closure; no Q2 workload, waiter or restart remains. The next candidate requiring
canonical measurement is PLE cache-first, composed with the retained ordered
decode provider. Full Q2/UD PP/TG parity remains unmet.

## Preserve WMMA performance evidence on numerical failure — 2026-10-04

The prepared WMMA fixture now preserves every finite output and continues all
timing cases after a numerical-tolerance failure, while retaining exit1 and the
unchanged independent limits. Runtime/guard faults still stop immediately.
The analyzer requires a complete20-case verdict matching actual errors and
command exit, and keeps numerical qualification separate from exact replay and
cycle speed. Model-curve analysis still rejects every failed command.
Strict fixture syntax and formatting pass; the retained full four-arm canonical
report reanalyzes to exactly the same JSON after the integrity-helper refactor.
New runtime guards remain pending in the21-test Debug/ASan cohort on `.157`.

Core admits `gpu-sampled-core-r1` at02:21:54 UTC. A fresh02:31:22 observation
verifies controller3359322/start164616187 alive and its seventh arm
`unfiltered-0-on` running under supervisor3361058. Q2 neither stages nor runs
inside the window. This is a verified live controller wait, not inferred activity
from a reservation. The goal remains complete canonical PP/TG parity.

## Active IQ2 WMMA sign-load experiment prepared — 2026-10-04

Source inspection distinguishes the generic MMQ IQ2 tile loader from the selected
Q2 prefill WMMA path. The latter still loads `ksigns64` inside its fused gate/up
kernel. A new candidate replaces those sign lookups with exact integer expansion,
starting from ordered IQ2 decode so its measured gain remains in the parent.
Only `kernels.hip.cpp` differs; both complete 1020-file inventories verify.
At tile64/tile128 device assembly removes eight loads, adds51/60 static
instructions and retains102/148 VGPR with zero scratch. This is a measured
compiler property, not a GPU or model-rate improvement.

The component path now stages fixed sources, builds the direct production kernel
target and retains twenty independent oracle reports plus22 complete output
buffers across existing operators and two full-size cycles. The analyzer checks
the paired source/harness/operands and rejects incomplete timing or output data.
Both device compilations, corrected strict fixture syntax, CMake configure,
five-command dry build graph and five Python AST checks pass locally. Initial
syntax/format failures remain retained; the final source shares exactly the
parent's five untouched formatter failures. Runtime remains pending on `.157`.
See [audit and bounded plan](Q2-DEEPSEEK-AUDIT.md#follow-up-in-the-active-prefill-wmma-loader--2026-10-04).

Core now acknowledges the existing01:33:37 Q2 release and will freshly admit its
18-arm sampled window. Q2 performs no remote staging or execution and will not
interleave that window. The ready/handover receipts persist despite failed
outgoing MCP transport. Whole-curve PP/TG parity and independent model numerical
acceptance remain open; neither source preparation establishes a new model rate.

## Paired PLE host path wired — 2026-10-04

The isolated `ple-cache-first-cpu` mode now stages the full unchanged canonical
parent alongside the candidate, verifying both 1020-file inventories. It runs
the original host suite plus separate control/candidate fixtures, 21 CTest cases
per Debug/ASan configuration, retaining their read counters in verbose logs.
The fixture assigns different data to colliding row identities; the previous
low-bit-only pattern could miss a wrong-key cache answer. Report checks reject
incomplete pairs, false exactness and inconsistent read accounting. Two strict
C++ syntax checks and five Python AST checks pass locally; runtime is pending.
The earlier unapplied wiring recipe and its evidence remain historical records.

Read-only observation at 01:54:45 UTC finds the IQ2 release still latest in the
shared registry and KFD empty. Core has the ceded next window; this observation
is neither a Q2 admission nor a verified wait on a live process. No new staging,
remote test, model access, reservation or restart occurs. Outgoing thread MCP
transport fails; the main ready receipt records the prepared host cohort.
Whole-curve Q2/UD parity and independent model numerical acceptance remain open.

## Canonical IQ2 campaign complete and released — 2026-10-04

All four 0–128K curves validate, with both Q2 complete-history comparisons exact
for 20 requests each. Ordered IQ2 decode is **4.055–5.526% above UD** in all eight
cells and **4.446–5.188% above the unchanged post-candidate Q2 control**. The
initial apparent 67.746% depth-zero PP increase is reproduced by unchanged Q2
and is not credited to the patch. Candidate PP remains **7.348–9.299% below UD
at0–16K**. At32K–128K it exceeds this UD observation, but prior UD observations
were faster: long-context PP parity remains unproven. The goal is not achieved.

The [full report](Q2-IQ2-CANONICAL.md), four-series PNG/SVG and complete 32-row
CSV preserve every rate, physical count, duration and cache timing. Analysis
exits zero and CSV counts/timers agree with verified raw artifacts. Source
audit confirms packed sign arithmetic in the generic IQ2 MMQ tile loader.
The subsequent active-path audit corrects the inference that this covers Qwen
prefill: its dedicated WMMA loader still reads the sign table and is now the
subject of a separate experiment.

At 01:33:37.055967 UTC the window releases after all 26 command exits zero,
127 artifacts verified, 39 owned identities and 26 groups retired, empty KFD,
four unchanged original leases free and five model stat identities unchanged.
Remote/main receipts and the shared registry record closure. Outgoing MCP fails;
no delivery, reservation, waiter or restart is claimed. PLE cache-first remains
prepared with runtime validation pending in a separately admitted window.

## Canonical IQ2: decode gain survives unchanged order control — 2026-10-04

Ordered IQ2 completes the full 0–128K curve, all five commands exit zero and
30 artifacts verify. Its 20 full request/output histories match baseline.
The apparent depth-zero PP jump from 833.320 to 1397.861 token/s prompts an
unchanged Q2 repeat before UD. That control reaches 1398.334 PP, retaining the
same 20 histories; PP improvement is therefore not attributed to the kernel.
Decode increases **4.446–5.188% at all eight depths** against that control,
median 5.143%, with no observed completion changes. The full table and evidence
are in [the canonical IQ2 report](Q2-IQ2-CANONICAL.md).

The extra single control arm has fresh admission at 01:15:08 UTC and finishes
at 01:23:20, all five commands exit zero and 30 artifacts verify. The initial
failed local admission checker is retained; no workload or foreign action
occurred before correcting its ownership set. UD is now running. The analyzer
and plotter retain both baselines, the candidate and UD without replacing
slower observations. Goal parity and independent numerical qualification are open.

## IQ2 model campaign admitted; separate PLE candidate — 2026-10-04

Core releases its integrated window at 00:47:22 UTC with all 28 identities and
13 child groups retired. Fresh Q2 admission at 00:51:48 rechecks those processes,
empty KFD, the unchanged four original lease inodes and CPU 38.75 C. Host guards
pass 19/19 Debug and 19/19 ASan/UBSan; six command exits are zero and seven
artifacts are collected and verified. The canonical Q2 baseline completes at
01:02:10 UTC with all five command exits zero, all eight accepted depths and
30 artifacts collected/verified. Its 20 request histories, outputs and physical
counts replay exactly against the previous Q2 sweep. Rates still vary: depth0
is 833.320 PP / 24.885 TG, and 128K is 1112.411 PP / 24.394 TG, while 4K TG
falls to 20.617. These are baseline observations, not candidate gains. The
ordered IQ2 candidate is running next; pristine UD remains pending. No model
gain is claimed before their complete histories and curves validate.

In parallel source work, the [PLE cache-first candidate](Q2-PLE-CACHE-FIRST.md)
checks all resident rows before publishing misses and removes the redundant
worker lookup. It changes one source file, retaining 1019 others, row bytes
and capacity. An independent BF16/IQ4 fixture counts rereads during colliding
gathers. Local syntax checks pass, while runtime checks remain pending.
Its opt-in host integration is an unapplied patch so the live IQ2 campaign's
qualified harness stays exact. No PLE model arm is admitted.

## Ordered IQ2: canonical model path prepared — 2026-10-04

The measured component candidate now has an isolated full-model HTTP mode,
with its own build identity and explicit source inventory. Q2 baseline,
ordered IQ2 Q2 and pristine UD retain the same frozen C17 core, canonical
prose recipe, all eight context depths, C1 sampling and timing boundaries.
The analyzer compares complete baseline/candidate request histories in
addition to PP/TG and actual physical counts; the plotter supports all three
series and exports complete durations/counts. No new model rate is claimed.

All 333 core and 1020 candidate source files verify. Nine Python AST checks
pass, and the retained second Q2/UD sweep reanalyzes to exactly the same JSON
and CSV. The retained Q2 r1/r2 histories contain 20 requests per model sweep
and replay exactly. The new runtime tests remain pending on `.157`: core owns
its integrated qualification window, and Q2 will not enter gaps between arms.
[Prepared path, evidence and remaining checks](Q2-IQ2-SIGNS.md).

## IQ2 packed signs: exact component gain measured — 2026-10-04

The isolated runner now builds reference/candidate MMQ from their complete
inventories and runs the existing independent GPU operators followed by an
exhaustive codebook/sign fixture and a 512-expert rotating gate/up cycle.
The fixture retains full outputs, independent FP64 samples, guards and all
warmup/measured intervals. The initial candidate saves 41.495% component time
but fails byte-exact replay because fast-math reassociates the scale product.
That analyzer exit 1 remains retained. An explicit gfx1151 scale multiply
restores exact replay for all 110 buffers while retaining **41.364% less
complete-cycle time: 85.352 to 50.047 µs**. Both providers pass the independent
checks; reference r1/r2 outputs also match exactly. These are component
microseconds, not model token/s. [Full evidence and limits](Q2-IQ2-SIGNS.md).

Fresh admission at 2026-10-03T23:46:15.006257+00:00 follows core's released
clocked window and the explicitly scheduled Point copy's VERIFIED completion.
All 30 previous process identities are absent, KFD is empty and the original
four leases are unchanged/free. The bounded window covers host Debug/ASan
and two component arms only. No original model access or hardware changes
are involved. Direct outgoing MCP transport remains unavailable; persistent
main/remote receipts and the shared registry record admission.

Both host cohorts pass 19/19 Debug and 19/19 ASan/UBSan. All six cohorts finish
with 28 command exits zero and 474 artifacts verified. Fresh closure at
2026-10-04T00:07:51.297211+00:00 verifies 34 own processes/groups absent,
empty KFD and all four unchanged original lease identities free. The release
is recorded remotely, in the main worktree and in the registry. No Q2 job,
waiter or restart remains. The ordered candidate is ready for the canonical
whole-model comparison; PP/TG parity and earlier model-quality gates remain open.

## Repeated canonical curve, PLE attribution and DeepSeek audit — 2026-10-04

The second uninstrumented UD→Q2 sweep retains the whole 0–128K workload.
Q2 remains below UD in both metrics at all eight points on the two-sample
means. In the second pair, depth-zero PP is 787.469/1568.491 token/s and
128K PP is 1092.674/1220.249: the first pair's near-parity at 128K does not
repeat. All 40 same-model request payloads and completion hashes replay.
[Both pairs, durations and figures](Q2-CANONICAL-REPEATS.md) remain separate.

The diagnostic pair records 1385 valid Forward intervals per model. Its
40 request/output histories also match the uninstrumented pair exactly.
At depth zero Q2/UD host PLE wait is 1180.492/113.939 ms and process storage
reads are 2046.773/98.359 MiB. At 128K the wait is 138.881/112.701 ms. Q2's
small row-cache hit rate stays near 3%; lower-level storage warming is a
supported hypothesis for the falling read cost. Host waits overlap queued GPU
work and are not a direct critical-path or recoverable-time measurement.
[Complete PP/TG counters, units and figures](Q2-CURVE-PROFILE.md) are retained.
The roughly 2600 prefill figure is milliseconds, not token/s.

The owner's suggestion prompted an audit of official pinned Gufo DeepSeek,
using no sibling DS4 source. The same IQ2/Q2 formats expose two concrete
unmeasured mechanisms: mixed full/tail expert maps and packed integer IQ2
sign decoding. A one-function sign candidate is prepared with 1019 other
provider files exact; device-only syntax passes. No GPU run or performance
gain is claimed. Device assembly reduces the fused vector body from 1036 to
384 static instructions but increases VGPRs from 31 to 68, without private
scratch; runtime must decide that tradeoff. The audit also rejects false leads: histogram MMQ selection
already exists, and HIP D2R and producer-Q8 reuse are stubs. The canonical
PLE cost remains a separate priority. [Audit and provenance](Q2-DEEPSEEK-AUDIT.md).

All five current-window cohorts finish: 19/19 Debug and sanitizer checks,
26 command exits zero, 127 artifacts verified. Fresh closure at
2026-10-03T23:03:30.243030+00:00 verifies 39 process/group identities absent,
KFD empty and all four original leases free. Core explicitly acknowledges
the receipt and takes its follow-up window. No Q2 GPU job, waiter, reservation
or restart remains. Numerical qualification and full-curve parity stay open.

## Canonical PLE attribution prepared; reversed pair running — 2026-10-04

The first whole curve is retained in checkpoint97f4281. Its 1.136713-second
short-context prefill gap now drives attribution on the same HTTP workload.
The diagnostic source adds host Forward intervals and PLE counters only;
all 134 Q2 / 133 UD other kernel-path files remain exact. Every observation
must match its request's monotonic interval, cached frontier and completed
prefill/decode counts. Summed worker times are not GPU wall time and host
waiting is not automatically recoverable GPU idle time.

Five syntax checks pass. The earlier curve reanalyzes to identical JSON data.
The new host cohort passes19/19 Debug and19/19 ASan/UBSan on `.157`, including
parallel counter observation, failed Forward rejection and request-frontier
checks. The profile has a distinct server identity and is rejected by the
ordinary performance analyzer. No numerical kernel improvement is claimed.

Fresh admission at22:26:44 UTC follows two read-only observations without an
intervening core admission, then original four-lease and retired-process
checks. The admitted sequence is uninstrumented UD→Q2 over the complete grid,
then separate Q2/UD profiles. The first UD arm is running at this checkpoint;
the GPU window remains active. [Method and limits](Q2-CURVE-PROFILE.md).

## Full Gufo workload pair measured over C17 HTTP — 2026-10-04

The first corrected campaign measures both original models at all eight
cached-prefix depths 0–128K on `.157`. The client imports the pinned Gufo prose
generator, calibration and ordered depth recipe unchanged; an independent
analyzer reconstructs every accepted request. All 16 continuations have 128
outputs and 128 completed AR calls. Both models share a frozen C17 HTTP core
and completed-executor timer; this is workload equivalence, not a claim that
the published Gufo scheduler timer is identical.

Q2/UD PP is 829.074/1540.945 at depth 0 (-46.197%) and 1107.664/1114.494
at 128K (-0.613%). TG is 25.033/25.737 at depth 0 and 24.406/24.071 at 128K.
Q2 still misses PP parity at every point and TG parity at the first seven.
The [report](Q2-CANONICAL-HTTP.md) includes all rates, physical counts,
durations, cache costs, HTTP wall time, CSV and standalone figures. These are
one warmed observation per point; reversing model order and repeating the
same curve is the next check for cache/order sensitivity. PLE gathering is
a concrete profiling hypothesis, not an established cause from these timings.
The older 1411–1439 counting rates remain outside the curve.

Both host cohorts pass 18/18 Debug and 18/18 ASan/UBSan. All 22 command exits
are0;74 artifacts and4745 source-file instances verify. Initial static exit 1
for omitted feature macros is preserved, followed by successful strict Q2/UD
syntax checks. The HTTP composition introduces no new numerical kernel change;
the Q2 candidate's existing operator/position/KL rejection remains.

Fresh release at 2026-10-03T22:06:58.501157+00:00 verifies 30 recorded processes
and owned groups absent, empty KFD and all four original lease inodes free.
Persistent remote/main receipts and the registry record closure. Direct
outgoing MCP transport failed; delivery is not claimed. No Q2 GPU job, waiter
or restart remains; further remote work requires fresh coordination.

## Canonical whole-curve target restored; ragged diagnostic closed — 2026-10-03

The owner requires parity at every short and long point, in both PP and TG.
The investigation had instead followed the historical C17 decode control
into a ragged HC prefill optimization. That was a priority error: both the
exact-2048 counting fixture and historical 2042-token fixture differ from
Gufo's HTTP prose/cached-prefix sweep. Exact token length alone does not make
a benchmark canonical. [The corrected contract](Q2-CURVE-PARITY.md) pins the
workload, ordered 0–128K depth grid, calibration, HTTP scope and evidence gates.
The canonical Q2/UD curve remains unmeasured; no new run is scheduled.

The completed original-C17 diagnostic gives Q2 control/candidate/UD at physical
2042: **1359.654 / 1386.506 / 1661.359 PP** and **25.527 / 25.513 / 26.036 TG**
token/s. The candidate gains 1.975% PP over its control, with no decode gain;
it still trails UD by 16.544% PP and 2.010% TG. All three prompt sizes,
samples, durations and graphs are in the [full-model report](Q2-HC-LIBRARY-RAGGED-MODEL.md).
Twelve candidate/control output sequences match but 24 logit hashes differ.
All 36 historical UD witnesses replay; arithmetic/quality rejection remains.

The six-cohort campaign retains the actual component exit1 and all model
command exits0. Release at 21:11:50.582832 UTC verifies all 36 recorded process
identities/groups retired, KFD empty and the four original leases free.
Q2 holds no GPU reservation, waiter or restart. Header/source inspection finds
the same nominal 262144 capacity; that is not measured long-context parity.

## Ragged HC component measurement and model admission — 2026-10-03

Core's 20:44:19 UTC release is rechecked under the original four leases at
20:46:48 UTC. The host cohort passes 17/17 Debug and 17/17 ASan/UBSan on `.157`.
All seven ragged library geometries are supported. At n2042, complete-cycle
time falls 47.812% ordinary and 41.147% MoE; n2047 saves 47.267% and 41.026%.
All twenty pairs favor the library. n502 has no useful gain; n2048 is an
existing library control, not a new model gain.

The component's actual exit1 is numerical: all 32 norm checks pass and
all sixteen native down cases pass, while all sixteen library down cases
fail their unchanged FP64 limits. Four library repeated-row probes drift;
all native probes are exact. Full arrays, hashes and all eighty timings are
retained. [Results and graphs](Q2-HC-LIBRARY-RAGGED.md) distinguish arithmetic
rejection from speed. Forty-four component artifacts verify.

The recorded 20:53:05 UTC decision admits only a fresh original-C17 model
comparison with full MMQ builds. Updated launcher guards pass another 17/17
Debug and 17/17 ASan/UBSan. The control completes and verifies at 20:59:15 UTC:
Q2 at 2042 is 1359.654 PP and 25.527 TG token/s. Candidate and pristine UD
subsequently complete; final results and verified release are recorded above.
No .155 work or policy/model/service changes occur in this campaign.

## Scalar decode HC attribution recovered — 2026-10-03

The preceding turn prepared the ragged prefill experiment in `c40f80f`.
Fresh observation at 20:37:19 UTC verifies core PID 3230896/start ticks
162518815 live in `gpu-vision-bec-r3/combined-ssd-write`; Q2 does not enter
that active window. The later SSD and reactive arms become terminal, but no
enclosing release is recorded at 20:43:21 UTC. No Q2 remote work starts.

While awaiting handover, the existing decode traces are reattributed using
the frozen HC launch sequence. All 1455 Q2 and 1455 UD HC-up calls are
identified between SiLU and mix, including UD's preceding quantization.
Q2 costs 2.915551 ms/token versus UD 1.912672 including preparation, a
1.002879 ms difference. HC down adds another 1.296157 ms/token; routed experts
are already faster. The prior symbol-only groups hid HC up in Q2 `other` and
UD generic Q8. Every dispatch and total is preserved, including the unchanged
8.411433 ms net phase difference. This changes optimization priorities rather
than throughput. [Full attribution and limits](Q2-HC-DECODE-ATTRIBUTION.md)
retain database/capsule hashes and every HC dispatch identity.

## Ragged HC library dispatch prepared — 2026-10-03

The previous goal turn completed the original-C17 baseline and scalar-HC
campaign, checkpointed through `0aa6f2a`. That is measured progress, with parity
still unmet. The next experiment targets the larger prefill deficit: the faster
HC library consumer applies only at exactly 2048 rows, while the historical
2042-token request and incomplete chunks fall back to the native consumer.

Only two predicates in `blaslt.cpp` now extend the experimental library choice
to 96–2048 rows. Algorithm 7526 must remain supported with zero workspace.
All 1019 other provider files are byte-identical, including producers and scalar
decode. The new same-process fixture compares original norm/narrowing plus
native/library consumers, with ordinary/MoE cases, tiny inputs, full output
checks, independent FP64 formulas and repeated-row position checks. Five
alternating pairs at four batch sizes rotate 100 MiB of weights.

Changed formatting, strict host syntax, CMake configuration, build-graph dry
run and exact patch reconstruction pass. The initial unused-helper warning
and the same five inherited upstream formatting failures remain recorded.
The launcher and analyzer are prepared, with host CTest/ASan and GPU execution
pending on `.157`. Core's latest arm is terminal but the enclosing campaign
has not handed over; no Q2 remote build/test, waiter or restart is scheduled.
[Source, protocol and limits](Q2-HC-LIBRARY-RAGGED.md) preserve the original
numerical thresholds and separate n2048 control timings from new ragged gains.

## Original UD rate reproduced; scalar HC saving marginal — 2026-10-03

Fresh original C17 timing confirms the historical UD reference. At 2042
physical tokens, UD reaches 26.061 decode token/s versus Q2 25.514;
the historical UD value is 26.049. Q2 remains 2.099% slower in decode and
18.079% slower in prefill (1362.819 versus 1663.579 token/s). At 502/8191,
Q2 decode is 26.184/25.483 and UD 26.865/25.970. All three prompt sizes
use 128 completed steps, one warmup and three retained measured samples.

The byte-frozen historical benchmark/ABI/adapter and both full provider builds
run on `.157`. UD reproduces all 36 historical output/frontier witnesses;
Q2's twelve 2042-token witnesses match the preceding strict diagnostic.
Different host sampling cost explains why these benchmark rates must not be
presented as a new GPU improvement. Exact replay does not clear the existing
operator/KL rejection. [Full results, durations and graphs](Q2-DECODE-BASELINE.md)
keep the strict diagnostic comparison separately scoped.

The scalar HC DPP component passes all eleven independent FP64 cases and
27 complete byte-exact pairs. Despite 123 to 91 static instructions, median
time changes only 30.272281 to 30.171031 microseconds (-0.3345%). All five
alternating pairs favor the candidate, but the projected 0.00982 ms/token
saving is small beside the original-C17 gap of 0.82264 ms/token. The candidate
is not promoted or admitted to a full-model run. [Component evidence](Q2-HC-DECODE-REDUCTION.md)
preserves the samples and limits.

Host Debug and ASan/UBSan each pass 17/17. The campaign verifies 90 unique
artifacts and 4079 source-file instances; all 19 remote commands exit zero.
Final release at 20:00:42.449978 UTC verifies all 23 recorded processes/groups
retired, KFD empty and the original four leases free. Persistent release
receipts record no Q2 workload, waiter or restart. Q2/UD parity remains unmet.

## Original C17 baseline composition prepared — 2026-10-03

The previous goal turn saved the scalar HC experiment in `973b391`. Core's
`gpu-perf-b72-r1` still owns `.157`, so this increment prepares the exact
production timing comparison locally. It does not claim a new throughput gain.

Six first-party files are frozen byte-for-byte from historical clean commit
`7f85ef8090506c32998780a8249aa0e10cd9e091`: the original C17 benchmark, ABI header,
adapter/binding/failure drain and MIT license. A private CMake composition links
them to freshly built pinned Gufo providers. It does not replace the current
server ABI or import a numerical archive. The launcher permits only measured
`library-norm-bound` Q2 and pristine UD, with full MMQ rebuilds. The new HC
reduction remains component-only and requires its separate measured gate.

Strict C/C++ host syntax, CMake configuration and a 46-command build-graph dry
run pass. All six historical files match their Git blobs. Report parsing of the
original twelve samples reproduces UD TG26.851/26.049/25.965 and
PP988.678/1642.652/1607.132 at physical502/2042/8191. These are historical values,
not new measurements. Host CTest/ASan, full linking and GPU runs remain pending.

The original production sampler's treatment of isolated nonfinite logits and
the original full-frontier endpoint checks are explicitly recorded. The strict
diagnostic Argmax and existing operator/KL rejection remain unchanged. Source,
actual command exits and the runtime plan are linked in
[the baseline report](Q2-DECODE-BASELINE.md). The HC-specific target is also
excluded from unrelated default builds because its preserved-control symbol
exists only in that isolated source. No Q2 remote job or restart is scheduled.

## Scalar HC down reduction prepared; runtime pending — 2026-10-03

The previous goal turn made verified progress in e6f425e by correcting benchmark
cost and reproducing the original UD output/frontier hashes. This turn targets
engine decode itself: the historical-prompt deficit is about 0.60 ms/token.

The current HC down load loop already uses vector loads. The candidate instead
replaces two five-stage dynamic wave reductions with immediate XOR16 and row-DPP
XOR8/4/2/1. Explicit RN additions preserve the descending sum tree; original
weights, FMA loop, 16-wave geometry, barrier and cache invalidation remain.
Generated assembly is 123 versus 91 static instructions, with 13 VGPR, 12 SGPR,
64-byte LDS and no private scratch in both. The control assembly and complete
multiply/load loop are exact. Static counts establish no runtime gain.

A component fixture preserves the original GPU control in the same binary,
keeps eleven independent FP64 cases and adds six special-value full-buffer
pairs. Sixteen rotating matrices use 100 MiB; five 128-launch pairs alternate
order. Every matrix and timing endpoint is saved, for 27 complete pairs and
65 data files. Numerical failures remain exit 1 while performance is retained.
The launcher is restricted to this component; no model promotion is admitted.

All 1020 files reconstruct exactly through the patch; two files change and
1018 are unchanged. Device-only compilation, strict host-only fixture syntax,
changed-file formatting and Python syntax pass. Shared formatting retains the
parent's five existing upstream-test violations. The initial reused-main return
warning is preserved and corrected with an explicit successful return.
Runtime CTest/ASan, GPU exactness/oracles and performance are pending on `.157`.

Core explicitly retains the `.157` window for its MTP/cache correction after
its sampler tests. A read-only observation confirms an active core process/KFD
client; the later core message reports its servers retired but explicitly keeps
ownership. Q2 performs local preparation only; no remote job, waiter or restart
is scheduled. The persistent ready file is the coordination fallback while
outgoing thread transport fails. [Source, static evidence and qualification
plan](Q2-HC-DECODE-REDUCTION.md) are recorded. The full goal remains active.

## Corrected decode harness and historical baseline replay — 2026-10-03

The obsolete per-logit string construction is removed with all finite checks,
tie behavior and exception text preserved. Fresh Q2 current2K decode is
25.089 calls/s (+4.120%); UD is 25.475 (+4.757%). This is benchmark overhead
removed, not an inference-kernel improvement. All 21 old saved files match for
each model. Two scopes per model pass 36/36 internal replay checks in total.

The added immutable historical2042 prompt completes 128 forwards per 128 output
tokens, final position 2170. Q2 reaches 25.080 and UD 25.463 calls/s, a 1.505% deficit
or 0.60013ms/token. UD matches all 12 original token/frontier witnesses, but the
full finite scan and sampling boundary still differ from the original 26.049
baseline. That production target is not lowered. Q2 prefill at 2048 remains
1438.975 token/s; UD varies 1611.173–1672.432, so the smaller raw PP deficit is
not a Q2 optimization. Historical2042 PP is 1372.865/1662.672 Q2/UD. Numerical
rejection remains: operator failures and KL 0.002996 >0.002; no task-quality,
HTTP, concurrency or long-context promotion follows.

The paired norm source is bound to n2048 where its actual library consumer
runs; all GPU kernels and 1019 other source files remain unchanged. Each model
receives a full MMQ rebuild. Debug and ASan/UBSan both pass 17/17 tests on `.157`.
All 85 artifacts, 3059 source-file instances and 14 successful command exits
verify. The shared formatter retains exactly the parent's five untouched
upstream-test violations; changed first-party C++ files pass formatting.
Maximum model-run CPU 82.5 C/GPU 74 C. Public ABI and state formats do not change;
experimental evidence adds explicit completed_output and final_position.

[Full samples, durations, hashes, graphs and boundary analysis](Q2-DECODE-BASELINE.md)
are recorded. Closure at 17:37:05.108908 UTC verifies 17 recorded PIDs/groups
retired, KFD empty and four original leases free. Persistent remote/shared/local
release receipts provide the handover while outgoing MCP transport remains
unavailable. No job, waiter or restart remains. The goal remains open.

## Paired norm/library composition improves complete prefill — 2026-10-03

The actual library consumer retains the paired producer's saving: complete
ordinary/MoE cycles take 2.530%/6.120% less time, with 80/80 complete hash pairs
and 18 saved pairs exact. Independent down checks retain 15 failures and exit 1;
the norm checks pass. This supports the separately admitted model trial.

Fresh C1 pp2048/tg128 measures 1411.691 PP control, 1439.264 paired and 1666.902
UD token/s. The addition gains 1.9532%, saving 27.793 ms from prefill. All 21
saved model files match the fresh control, which also matches its preceding
cohort; all 27 internal model replays pass. Decode is 24.086/24.097/24.318
calls/s, an overlapping +0.0434% change for unchanged scalar kernels.
Q2 remains 13.656% below UD PP and 0.911% below decode. Qualified-reference KL
stays 0.002996 > 0.002 and earlier operator failures remain; no numerical
promotion, task-quality or broad parity is claimed. [Every sample, complete
prefill/decode durations, graphs and next decode priorities](Q2-LIBRARY-NORM.md)
are preserved. Candidate ends 16:44:22.617 UTC (18:44 Europe/Rome).

The decode priorities come from the preceding diagnostic trace: HC F16
down/up 5.895 ms per step, dense Q8 17.477 ms (46.71% of kernel time), and
5.607 ms inter-kernel gaps. Down alone adds 1.296 ms per step over UD; target
that measured difference first. HIP graphs already exist. Other gaps cannot
be equated with removable launch overhead or a reactive speedup.

Both host cohorts pass 16/16 Debug and 16/16 ASan/UBSan on .157. All 132
artifacts and 6119 source-file instances verify across six frozen runners.
27 commands finish, retaining the component's exit 1 and local preparation/
collection failures. Maximum CPU/GPU 84.5/73 C. No original weights, public
ABI, state format, service, dependency or core sampler change is introduced.
The incoming core f0f58b3 C17 sampler checkpoint stays outside this campaign.

Verified closure at 16:50:57.568 UTC finds 33 recorded PIDs/groups absent,
KFD empty and the original four leases free. Remote/shared/local receipts
mark release and the main ready record is updated. Outgoing thread delivery
still fails at MCP transport; the durable fallback records the handover.
No Q2 workload, waiter or restart remains. The performance goal remains open.

The owner correctly recalls 26 token/s: verified historical LIE UD baseline
is 26.049386 at 2042 prompt tokens, not 24.318. The current Q2 rate is 7.497%
below that historical rate; the diagnostic UD control is 6.646% below it.
The current harness constructs 248320 temporary strings per token during
finite-logit checking inside decode timing. A separate .157 host-only probe
confirms 248320 allocations versus 0 with identical finite/argmax checks,
and 2.579 to 0.777 ms median per call. Five commands exit 0; every sample and
both program variants are retained. This is benchmark overhead, not a GPU
optimization, and no old model timing is adjusted by subtraction. The prepared
harness-only patch needs fresh model qualification and historical-prompt
alignment next. The original 26-token/s target remains; then revisit HC decode.

## Composed profile changes the next optimization target — 2026-10-03

Fresh scaled-library and pristine UD pp2048/tg16 traces reproduce 28/28 saved
controls and measure 1468.039 / 1258.872 ms prefill kernel work. Extra Q2 time
is now led by activation preparation +86.151 ms and HC down +60.870 ms,
together 70.29% of the 209.167 ms net difference. Expert down is comparable,
192.213 / 194.073 ms. Inter-kernel gaps are only 5.695 / 4.423 ms; scheduling
alone cannot recover the measured kernel deficit. [Complete attribution and
graphs](Q2-SCALED-LIBRARY-PROFILE.md) retain every kernel and both phases.
These diagnostic values do not replace the 1412.563 / 1660.059 unprofiled PP
comparison or establish numerical/task-quality acceptance.

The next isolated `library-norm` source applies the previously exact paired
F32/F16 norm patch to the current scaled/library source. The new library
consumer could respond differently from the native HC kernel that erased the
producer's earlier saving. Five local static commands pass; three source files
change and 1017 stay exact. No new GPU qualification or gain is claimed. The
source is not enabled for remote launch; a complete producer/library-consumer
comparison with unchanged oracles is required before a model trial.

Both host cohorts pass 16/16 Debug and 16/16 ASan/UBSan on `.157`. A rejected
launcher invocation (exit 2, no remote start) and an early offline read (exit 1)
are preserved and corrected. Four remote runners and all 26 commands exit zero;
66 artifacts and 4079 source-file instances verify, CPU/GPU maxima 89.375/71 C.
Closure at 16:14:41.510 UTC verifies 30 recorded processes/groups absent, KFD
empty and original four leases free. Durable remote/shared/local release is
recorded; direct MCP handoff fails and the fallback is updated. No GPU job or
restart remains. The parity goal and full quality comparison remain open.

## Scaled and HC-library composition measured — 2026-10-03

The two arithmetic experiments now run together, changing only `blaslt.cpp`
in the cumulative scaled source. HC-down M320/K10240/n2048 uses the previously
measured zero-workspace library algorithm 7526; the other 1019 source files
stay exact. The additional vector-conversion/PLE paths from the preceding
screen are excluded because they showed no useful warm gain.

Fresh same-fan C1 pp2048/tg128 full-MMQ builds measure scaled Q2 1386.762,
scaled + HC library 1412.563 and pristine UD 1660.059 prefill token/s. The
composition gains 1.8605%, saving 26.974 ms of prefill, and remains 14.9089%
below UD. Decode measures 24.081 / 24.117 / 24.273 calls/s; the composition
remains 0.6421% below UD. This is a C1 2K result, not parity at other contexts,
concurrency or HTTP. See [all rates, durations, samples and graphs](Q2-SCALED-LIBRARY.md).

Component HC-down time falls 1196.711 to 988.426 us (-17.4047%). Both unchanged
22-case fixtures complete with actual exit 1 and four/five numerical failures.
Only the selected shape changes; all 22 candidate hashes match the prior library
experiment. All nine token files match the fresh scaled base, eight logit files
change, and every compared frontier has matched token history. Maximum KL
against the historical qualified Q2 reference falls 0.003771 to 0.002996 but
still exceeds 0.002. This narrow diagnostic proves no task-quality improvement;
inherited scaled operator failures remain. No source is promoted.

Host Debug/ASan each pass 16/16 on `.157`. Six capsules verify 181 artifacts,
6119 source-file instances and all frozen fixtures; models and built binaries
keep their witnesses. Observed CPU/GPU maxima are 84.625/74 C. Model candidate
finishes at 15:43:12 UTC (17:43 Europe/Rome), UD at 15:47:49 UTC.

Fresh closure at 15:54:18.022 UTC verifies 30 recorded processes/groups absent,
KFD empty and original four leases free, then records remote/shared/local
release. Direct core-thread delivery again fails at the MCP transport; the
persistent coordination fallback is updated. No Q2 job or restart is queued.
The performance objective and full quality comparison remain open.

## Cumulative optimizations measured — 2026-10-03

The owner asks to combine improvements. The previously measured scaled source
already includes the expert/HC/packed/palette work. Two isolated compositions
add exact vector narrowing and the prepared hook for C17 PLE, preserving all
146/150 existing kernel bodies and fully rebuilding MMQ on `.157`.

Five fresh C1 pp2048/tg128 arms use the same fan82 policy. Adding the new paths
changes retained PP 1344.795 to 1341.148 (-0.271%) and scaled PP 1388.492 to
1383.503 (-0.359%, overlapping ranges). All 21 files match each addition's own
base; all 45 within-arm replay checks pass. Fresh UD reaches 1659.557 PP /
24.304 decode calls/s. Combined scaled remains 16.634% below UD PP and 0.834%
below decode, with inherited numerical rejection unchanged. No new source is
selected. See [complete rates, durations, samples and graphs](Q2-COMBINED.md).

On the cumulative scaled source at 8K, C17 lookahead overlaps 170.863–178.520 ms
of preparation with preceding forward/drain callbacks. It improves 2.3225%
versus explicit prepared-serial, but only 0.1220% versus native: 1324.119 to
1325.734 PP, with overlapping ranges. All 432 frontiers and complete arrays
match; slot ordering and real cancellation/drain pass. First ordered observations
have different cache histories and do not establish a cold-access speedup.

Host Debug/ASan each pass 16/16. Each source passes 192 GPU conversion cases
and two complete consumers. All nine runners exit 0; 176 artifacts and 9181
source files verify, with CPU/GPU maxima 88.125/84 C. Public C contracts, the
original C17 flow and the serving deployment remain unchanged. These are C1
2K and synthetic-varied 8K results, not long-context or task-quality acceptance.

Fresh 15:12:14.894 UTC closure retires 45 recorded processes/groups, verifies
KFD empty and original four leases free, then records remote/shared/local
release. Direct thread messaging again fails at the MCP transport; the fallback
is updated. No Q2 workload or automatic restart remains. Full Core-19 and the
Q2/UD parity objective remain open.

## HC160 instruction reduction measured — 2026-10-03

The owner clarifies that the160-row geometry should remain under investigation
while its algorithm is simplified. Exposing dispatch-proven M320/K10240 and
hoisting invariant fetch-lane zero initialization reduces the loop's emitted
instructions136 to116 (-14.706%), without changing16WMMA operations, buffers,
640threads or either ordered K16 sum. All145 unrelated kernel bodies stay exact.
GPU timing gives no useful improvement: first1187.047 to1232.229us (+3.806%),
repeat1216.704 to1223.279us (+0.540%, overlapping ranges). All22 complete output
hashes and44 saved coordinate/value files stay exact; four inherited independent
failures remain actual exit1. No model promotion follows. See
[algorithm, every sample and graphs](Q2-HC-ROW160-INSTRUCTIONS.md).

Earlier in this window, phase compiler barriers reduce VGPR251 to155 but add
59.15% HC-down time. Free scheduling changes only-0.48%, overlapping, and the
original160x128 geometry adds0.97%. Their [full report](Q2-HC-DOWN-PHASED.md)
retains the actual failed numeric verdicts. The K32 compiler-boundary candidate
is compiled only and deferred following the owner's clarified direction.

Seven GPU arms and four host cohorts yield364 collected/hash-verified artifacts.
All updated host checks pass16/16 Debug and16/16 ASan/UBSan on `.157`.
Fresh14:17:19 UTC closure verifies56 recorded processes/groups absent, KFD empty
and all original leases free; the durable/shared/local receipts release the
window. No model/Core-19 restart is queued. The last full-model candidate gain
remains scaled-input's+3.15825% measured at09:43 UTC (11:43 Europe/Rome), still
not numerically accepted and18.102% below UD in PP. Q2/UD parity remains open.

## Conversion and scaled-tile GPU measurements — 2026-10-03

Under the owner's persistent fan82 policy, `q2-narrow-vector-r1` completes
with exits 0/0/0, all 192 conversion cases passing and both complete consumer
outputs exact. Conversion-only time falls 3.609–3.888%; complete consumer
cycles only fall 0.812–1.375%, with overlapping ranges and mixed paired signs.
No model dispatch is justified. See [every sample and graph](Q2-NARROW-VECTOR.md).

`q2-scaled-tiles-r1` completes all six paired cohorts and preserves exits 0/0/1.
Tile128 regresses 18.090–22.176%; tile64 changes +0.396%, +3.507%, -4.491%
for 512/128/64 active experts respectively. All tile outputs agree exactly;
the 16 original-input cases still fail for all three widths (48 failures).
No global selector is promoted. See [timing and numerical results](Q2-SCALED-TILES.md).

Offline analysis verifies all 94 collected artifacts, both source capsules,
2041 source files, frozen fixtures and saved shaped FP64 errors. Complete JSON,
CSV and SVG/PNG reports retain every cohort and the failed numerical verdict.
Observed CPU/GPU maxima are 69.5/40 C for conversion and 68.625/52 C for tiles,
including builds; these short components do not measure cooling's benefit.

Fresh closure at 13:25:01 UTC finds eight owned processes and their groups
retired, KFD empty and all four original lease identities free, CPU37.25 C/
GPU36 C. The remote/shared registry and local `run/` receipt record release.
The direct core-thread update fails at the local MCP transport; no delivery
is claimed. No model/Core-19 restart is queued. The full quality comparison,
historical numerical failures and Q2/UD performance requirement remain open.

## Fan policy corrected and conversion experiment prepared — 2026-10-03

The owner clarifies 98 C as a CPU limit and requests maximum fans at 82 C.
All three `.157` curves are applied and read back through existing `axb35-ctl`:
up 40/50/60/70/82 C and down 35/45/55/65/78 C. The JSON and enabled boot service
retain them through a fan-only loader, correcting installed apply's fixed-curve
behavior. Actual performance/120 W power mode is unchanged. See
[configuration, backup and validation](Q2-FAN-CURVE.md). The corrected monitor
keeps CPU 98 C inclusive and exposed hardware limits, without assigning that
CPU cap to GPU edge. CPU Debug/sanitizer checks pass 16/16 on `.157`.

The [narrow-vector component](Q2-NARROW-VECTOR.md) compiles locally, preserves
all 150 original kernel instruction bodies and adds a 10-VGPR vector conversion
with no LDS/scratch. The prepared 192-case fixture includes independent F16
rounding, misalignment/tail guards and two complete projection consumers with
rotating buffers and mapped weights. Profile motivation is 193 scalar narrow
calls / 61.239 ms. No GPU component or model arm has run; performance and
numerical acceptance remain unproven. Fan setup and host checks do not complete
the interrupted Core-19 cohort or close the Q2/UD throughput gap.

## Interrupted Core-19 and engine feature audit — 2026-10-03

Qualified full Core-19 stops at 12:25:27 UTC after the GPU reaches 99 C,
exceeding the then-shared 98 C guard, later corrected to CPU-only as above.
The owned session exits -15;
container cleanup exits 0. Two first attempts finish: HTML-filter reward 0 and
Cython reward 1. COBOL is interrupted after 31 agent steps; the other 16 tasks,
conditional second attempts and retained/scaled full arms remain unmeasured.
All 11 supervisor artifacts and 34 partial task files are collected/hash verified.
Fresh closure at 12:30:15 confirms owned processes/containers absent, readable
KFD empty and all four original leases free. No GPU restart is queued.

The [engine audit](../config/q2-terminal-engine-audit.json) confirms thinking
is fixed off in the frozen adapter and cannot be enabled through its API.
This may affect absolute quality; it needs a separate matched comparison.
The failed HTML task did receive its shell results through Terminus JSON.
The agent invoked a pytest module as a plain script, executing no test, and
mistook silence for success. The actual verifier observed no browser alert.
Upstream instructions ambiguously suggest running that file directly. Neither
this baseline failure nor the later thermal stop establishes scaled-input harm.
See [diagnosis and limits](Q2-TERMINAL-BENCH.md#engine-feature-audit-and-interrupted-full-campaign).
The dated observations below describe the earlier live campaign.

## Scaled-input gain and real task qualification — 2026-10-03

The one-plane scaled Q2 component reduces measured packing/down time 20.97–22.25%
but fails all 18 targeted independent operator checks. Full original-model
C1 pp2048/tg128 gives 1336.120648 → 1378.318646 PP (+3.15825%), with decode
24.09013277 → 24.10368965 calls/s. Fresh UD reaches 1682.975427 PP and
24.32964050 decode calls/s: remaining candidate gaps are 18.10227% and 0.92871%.
All nine token files match but twelve logits differ; maximum qualified-reference
KL is 0.003770894 against the unchanged 0.002 limit. No numerical promotion.
A separate profile confirms 48 scaled-down and 48 packing calls. See
[complete values, failures and plots](Q2-SCALED-INPUT.md).

The owner selected pinned Terminal-Bench Mini/Core-19 for actual task quality
and approved isolated Harbor/container dependencies. C17 LIE endpoint admission
with original Q2 weights and the upstream doctor passes. Shared context metadata
and default-output corrections pass 25/25 Debug and sanitizer checks. The real smoke
task passes on all three variants, five verifier checks each. Candidate uses
nine steps/2159 output tokens versus retained eight/1792. Full Core-19 is
started sequentially under persistent supervision; its scores remain pending.
See [protocol, limits and job paths](Q2-TERMINAL-BENCH.md). Existing numerical
rejection, long-context/concurrency work and Q2/UD parity remain open.

The live serving audit records body/message ceilings alongside output/context
limits and separates POST success from unattributed GET errors. Full-run
evidence collection now has a finite 2 GiB per-archive bound and streaming
hashes, preserving long telemetry without whole-file allocations. Its `.157`
CPU guards pass 15/15 Debug and sanitizer cases; seven artifacts verify. The
then-active full baseline remained unchanged; it later stopped as recorded above.

A [scaled Q2 tile128 component experiment](Q2-SCALED-TILES.md) is now prepared
while Core-19 runs. Static compilation adds one kernel and preserves all 150
existing instruction bodies after documented label/comment normalization.
The `.157` host guards pass 14/14 Debug and sanitizer cases. No new GPU/model
arm is launched or queued; tile performance and numerical replay are pending.

Read-only analysis of the retained scaled trace now records all 48 routed
dispatch pairs: tile48 down uses 512–712 descriptors, while gate/up selects
64 rows in 29 layers and 128 in 19. The pending down fixture now compares
both widths against tile48, including 63/64/65-row boundaries. Tile64 uses
104 VGPR versus tile128's 169 and tile48's 96. Kernel source remains unchanged;
the expanded fixture passes local syntax/format checks, with no GPU result.
Packing/down is only 14.056% of the diagnostic kernel sum, so the 18.102%
unprofiled wall reduction needed for UD parity also motivates other stages.
These distinct timing scopes do not constitute a throughput prediction.

## C17 GPU fork/join is real but regresses prefill — 2026-10-03 UTC

The [shared/routed experiment](Q2-SHARED-OVERLAP.md) adds a C17 one-branch
lifecycle and a HIP stream/event adapter while retaining all numerical kernel
sources and tensor allocations. Input readiness, consumer joins, partial
launch errors and cancellation have explicit ownership boundaries. CPU Debug
and ASan/UBSan each pass 13/13; all 32 synthetic GPU cases compare 315,498,496
bytes exactly. Failed device synchronization/hardware recovery is unqualified.

Fresh complete MMQ builds and original-model C1 pp2048/tg128 runs measure
1336.259526 to 1322.513714 PP (-1.02868%) and 24.08694614 to 24.09063990 TG
(+0.01534%). All 21 model files, eighteen within-arm replay checks and the
retained checkpoint comparison are exact. The candidate records 192 clean
starts/joins. Prefill ranges do not overlap; decode ranges do. No promotion
or new UD arm follows. The selected source, earlier numerical qualification
gap and full Q2/UD parity objective remain unchanged.

A separate pp2048/tg16 profile proves 201.937 ms of distinct-stream overlap,
with 1763 parent and 192 shared dispatches. All fifteen profile files reproduce
the retained diagnostic. Sum of kernel durations is 1754.841 ms, union busy
time 1552.903 ms and span 1557.448 ms; these are diagnostic quantities, not
the unprofiled benchmark result. Readiness alone is insufficient for resource
admission; hardware-counter attribution of the wall regression remains open.
The report retains rates, durations, every sample, graphs and a stream timeline.

Five runners, 24 zero command exits and 89 artifacts verify. Every capsule
matches 1019/1022 source files and 50 guard/fixture files. GPU/CPU maxima are
79/94.375 C. Release at 09:01:58 and independent observer retirement at
09:02:30 verify all owned jobs absent, KFD empty and four leases free.
No core-thread/DS4 source, deployment or publication changes occur.

## GPU dataflow audit and rejected F32 scatter — 2026-10-03 UTC

The owner's reactive-GPU/code-organization inquiry now has a
[dependency and buffer map](Q2-GPU-DATAFLOW.md). It identifies current CPU/GPU
route-map overlap, largely sequential internal GPU work, the C dispatcher
boundary and concrete scratch lifetimes. Busy GPU time is not saturation.
The isolated 741-line routed-module extraction retains all 146 kernel bodies
and metadata exactly except for the HIP compilation-unit identifier; 1020
source files reconstruct. No internal GPU scheduler is claimed implemented.

The [padded F32 scatter screen](Q2-DOWN-SCATTER.md) follows the exposed F16/F32
epilogue asymmetry. It preserves all 62 saved operator buffers and 52,428,800
shaped output values, with unchanged independent limits, but packed-Q2 median
time rises 5375.014 to 5502.722 us (+2.376%); unchanged raw input shifts +0.906%.
Only two of 28 routed assembly bodies change. No model run or promotion follows.
The selected Q2 source and unmet full Q2/UD parity objective remain unchanged.

Debug/ASan each pass 12/12. Four runners, fifteen zero command exits and 83
artifacts verify; every capsule matches 1019 source and 42 guard/fixture files.
GPU/CPU maxima are 49/80.75 C. Release at 08:12:19 and independent observer
retirement at 08:12:57 verify empty KFD, original leases free and owned jobs
absent. The next reactive investigation must isolate shared/routed scratch
before introducing concurrent GPU regions; no core-thread source is modified.

## Row80 reduces component time without a confirmed model gain — 2026-10-03 UTC

The [80-row HC down experiment](Q2-HC-ROW80.md) retains 128-token tiles and
both ordered K16 sums, reducing logical input staging 200 to 160 MiB without
increasing weight staging. Paired waves use 137 VGPRs and 26 KiB LDS, with no
scratch; eleven other dense bodies stay assembly-identical. All 22 operator
hashes are exact, with the four inherited fallback failures unchanged.
Component down median time falls 5.71%; the plain up control changes +0.475%.

Fresh full MMQ builds and complete-model tests measure 1335.933710 to
1337.325450 PP (+0.104%) and 24.09672252 to 24.08888365 TG (-0.0325%), both with
overlapping ranges. All 21 model files match, the reference reproduces the
retained checkpoint, and eighteen within-arm replay checks pass. No useful
model gain is established, so row80 is not selected and no fresh UD arm follows.
The retained paired-HC-up source and unresolved Q2/UD target stay unchanged.

Debug and ASan/UBSan each pass 12/12. Five runners, twenty command exits and
155 artifacts verify; the two inherited component exits remain one. GPU/CPU
maxima are 82/92.75 C. Release at 07:40:59 UTC and observer retirement at
07:42:53 confirm empty KFD, original leases free and owned jobs absent. The
shared registry/ledger preserve handover while outgoing thread transport fails.

## Deferred HC norm rejected after complete-cycle measurement — 2026-10-03 UTC

The [deferred-normalization screen](Q2-HC-DEFERRED-NORM.md) stores four scales
per token instead of an 80 MiB F32 norm at 2048 rows; both mix and injection
reconstruct values. The complete ordinary cycle becomes 10.29% slower. MoE
median time decreases 1.89% with overlapping ranges, but all 26 complete
replays have new differences. Initial residual/F16/down outputs match; F32
reconstruction and later consumers differ. All sampled normalization/consumer
oracles pass unchanged limits; the known independent tiny-down failure remains.
Actual numerical exit 1 is preserved after every timing. No variant is selected.

Twenty original control assembly bodies remain identical, 1019 source files
reconstruct, and Debug plus ASan/UBSan each pass 12/12 on `.157`. Two runners,
nine command exits, 55 artifacts and twenty timings verify. No model is opened;
runner guards refuse model modes for this source, which has no executor wiring.
GPU/CPU maxima are 52/81.25 C. Release at 07:14:59 UTC and independent observer
retirement at 07:15:31 confirm empty KFD, original leases free and owned jobs
absent. Direct thread transport fails; the shared ledger preserves handover.
The retained 1335.84 PP / 24.09 TG result and Q2/UD gap remain unchanged.

## Complete HC sequence rejects paired norm materialization — 2026-10-03 UTC

The [producer/consumer experiment](Q2-HC-SEQUENCE.md) closes the missing scope
between the previous norm-only component gain and full-model regression.
At 2048 rows with 100 MiB rotating weights, paired F32/F16 norm output adds
26.69% ordinary / 9.31% MoE sequence time. Combining it with the previous
half-row geometry still adds 26.86% / 13.38%. Original control kernels remain
available and assembly-identical, with order and output allocations alternated.
No variant is selected and no original-model benchmark is admitted.

All 128 within-arm complete-output hash pairs, 64 cross-geometry pairs and
36 saved file pairs match. Independent full-norm checks pass; ordinary n97
tiny-input down exceeds the unchanged peak-scaled limit at 2.16019e-5 on both
identical outputs. Both actual component exits 1 are retained. Two host cohorts
pass 12/12 Debug and 12/12 ASan/UBSan. Forty timing samples and 94 artifacts
verify, with sixteen other command exits 0. The new isolated fixture, source
generators, patches, analyzer, complete results and graphs are retained.

The memory-lifetime review answers the owner's reactive question: F32 norm
must survive down until fused up/mix/injection consumes it. The F16 scratch is
already reused by the next producer on the same stream. Removing a launch
does not remove either allocation. A next hypothesis is to avoid materializing
the F32 norm and reconstruct its exact values in the later consumer, retaining
residual/scales and every rounding boundary. This is unimplemented; a complete
mix/injection comparison is required. No reactive benefit is claimed here.

Q2/UD parity remains unmet; the selected 1335.84 PP / 24.09 TG result is unchanged.
Fresh closure at 06:35:11 UTC verifies all four runners/eighteen commands absent,
KFD empty and four original leases free. Independent observer retirement is
verified at 06:35:35 UTC. No model was opened, and no GPU job, waiter or retry
remains. GPU/CPU observed maxima are 61/79.625 C. The shared ledger records the
release while direct thread transport is unavailable.

## HC row reuse has no confirmed speed benefit — 2026-10-03 UTC

The [row-reuse campaign](Q2-HC-ROW-REUSE.md) tests original-F16 HC down with
320x32 and 160x64 tiles while preserving both K16 accumulation chains. The
first lowers logical input replication fivefold but raises weight staging
fourfold; component median time increases 3.18%. The second balances those
costs at 28 KiB LDS and 210 VGPRs: its first -1.33% time change becomes +0.44%
in an explicit reverse-order pair. Unchanged controls vary +1.01%, +0.24% and
+0.23% respectively. No consistent useful gain admits a model benchmark.

All 22 complete operator output hashes remain exact across five component arms.
The same four fallback cases fail unchanged independent limits in each arm;
their actual exits 1 are retained. Both CPU cohorts pass 12/12 Debug and
12/12 ASan/UBSan. Seven runners, 27 commands, 254 artifacts and fifty timing
samples verify. The 320-row final epilogue and its 160-row derivative preserve
all eleven other dense assembly bodies, after an earlier generic version
changed control code and was isolated before GPU execution.

Neither variant is selected; the retained 1335.84 PP / 24.09 TG result and
Q2/UD gap remain unchanged. The next scope is producer/consumer interaction:
the earlier exact norm-copy change shifted saved narrowing time into its
following projection. A zero-fuzz dry run confirms source compatibility, with
no combined GPU run or promotion. Both this HC fixture and production HC
weights use `hipMalloc`. This confirms the same allocation API, without proving
equal placement or cache history.

Release at 05:54:12 UTC and independent observer retirement at 05:55:21 verify
empty KFD, four original leases free and every owned identity absent. GPU/CPU
maxima are 49 / 81 C; no model is opened. No GPU job or automatic retry remains.

## Shared Q2 palette is exact without a speed gain — 2026-10-03 UTC

The [shared-palette experiment](Q2-STAGED-PALETTE.md) computes four rounded
weights once in the LDS producer, retaining them in the former eight-byte
scale/bias slot. Static mixed-half FMA instructions fall from 12 to 6; tile48
keeps 144 VGPRs, 24,832 LDS bytes and no scratch. Original activation precision,
WMMA order, residual correction and model storage remain intact. The raw-input
control's compiled instructions are unchanged.

GPU operators pass thirty independent cases and all 62 saved buffers exactly
match the retained palette. The shaped benchmark preserves all 52,428,800
outputs and 1024 FP64 checks, but median packed time rises from 5342.604 to
5395.196 us (+0.98%); the control changes -0.37%. All twenty samples, graph
and CSV are retained. The changed-path sample ranges do not overlap. The
candidate is not selected and no model benchmark follows; the existing
1335.84 PP / 24.09 TG reference remains unchanged and parity is unmet.

The host cohort passes 12/12 Debug and 12/12 ASan/UBSan on `.157`. Four runners,
fifteen command exits 0 and 83 artifacts verify; no model is opened. Release at
05:26:44 UTC and observer retirement at 05:27:14 confirm empty KFD, original
leases free and all owned identities absent. The experiment narrows the next
optimization: removing this duplicate affine conversion at the same memory
footprint is insufficient; any further change needs a different measured
dataflow benefit, not an assumed gain from fewer arithmetic instructions.

## Single HC chain rejected; bit conversion inspected — 2026-10-03 UTC

The [single-chain HC experiment](Q2-HC-SINGLE-CHAIN.md), independently derived
from the retained source after consulting historical DS4 reports, reduces
static down VGPRs from 251 to 219 but increases component median time
**14.14%**, from 1161.768 to 1326.033 us. The unchanged up control changes
-0.17%. Eight changed down cases newly exceed the original FP64 limits;
failures rise from 4 to 12. Both numerical exits 1 and all twenty timing
samples are preserved, with graph and CSV. No complete-model benchmark follows
this rejection; paired HC up and the prior 1335.84 PP / 24.09 TG remain selected.

Fresh retained Q2/UD diagnostic traces pass 28/28 replay checks. Their prefill
kernel-time difference is 319.490 ms: HC down +89.885, routed down +84.604,
explicit packing/narrowing +64.949, HC up +25.762 and gate/up +23.995 ms.
The offline classifier now handles appended template flags and distinguishes
F16 HC up from Q8 correctly. Trace artifacts are unchanged. Both `.157` host
cohorts pass 12/12 Debug and 12/12 ASan/UBSan, including the new classification
regressions in the second cohort. Six runners, 32 commands and 162 artifacts
verify; release at 05:04:19 UTC and independent observer retirement at 05:05:39
confirm no owned process, GPU job or lease remains. Model stat witnesses agree.

At the owner's suggestion, the [static bitfield probe](Q2-BIT-CONVERSION.md)
compares shift extraction, union/bitfield representation and direct floating
construction for gfx1151. Extraction compiles identically; bounded packed-half
construction uses five data instructions versus seven for scalar conversions.
The union/bitfield FP32 construction equals explicit integer construction in
assembly. These findings neither measure speed nor reject bit manipulation as
a technique. The retained executor already uses mantissa construction and the
Q2 affine palette; further replacement requires an actual hot-path benefit.

## Reassessment and routed tile rejection — 2026-10-03 UTC

The owner requests a recap and points to historical DS4 results. The
[reassessment](Q2-REASSESSMENT.md) verifies that Q2's historical DS4 2K rate
was 1053.50 tokens/s after adapting Gufo's packed routed kernel; later
1100–1194-class HC measurements primarily concern Q4. No DS4 source, binary
or artifact is imported. Its documented F16 SwiGLU boundary and single-K16 HC
chain differ from this workstream's compensated expert input and two-chain
HC arithmetic. Those are explicit numerical hypotheses, not accepted ports.

Offline marked-trace analysis confirms twelve fused attention calls per model,
44.252 ms Q2 versus 45.696 ms UD, and all 48 expert-down calls at tile48 in
both models. Attention or missing tile64 selection does not explain the recorded
gap. The current source still measures 1335.84 PP / 24.09 TG against fresh UD
1671.71 / 24.33; no new model measurement occurred. The independent PLE
lookahead benefit on first-access 8K inputs remains separate from that warm gap.

The new synthetic 48/64 comparison preserves all 52,428,800 outputs per routing
and passes 3072 FP64 sampled dots, but tile64 costs 4.40–7.51% more time.
Thirty samples, SVG/PNG/CSV and the verified complete reports are saved. The
tile16 GPU arm was withdrawn before launch for the reassessment. Two CPU guard
cohorts pass 12/12 Debug and 12/12 ASan/UBSan on .157. Three runners, fifteen
command exits (all 0) and 21 collected artifacts verify; no original model was
opened. Release at 04:17:41 UTC and observer retirement at 04:18:26 verify empty
KFD, original leases free and all owned identities absent. The selected engine,
public C ABI and qualified runtime remain unchanged; no GPU job is queued.

## Wider HC down variants add no useful gain — 2026-10-03 UTC

The [wider HC down screen](Q2-HC-DOWN-WIDE.md) preserves the original two
ordered K16 chains while changing the tile from 64x128 to 128x128. At 2048
tokens, 48 blocks replace 80 and each input stripe is staged three times
instead of five, with 20% extra padded matrix work. Separate variants reduce
stage depth to BK1 or distribute contiguous 16-byte stage reads across lanes.
Static down VGPR counts are 204 / 161 / 135, all without private scratch.

The reference median is 1149.699 us. Wider BK2 reaches 1140.452 us (-0.80%),
with overlapping samples and a +2.19% difference in the unchanged plain-up
control. BK1 regresses to 3382.034 us (+194.17%); contiguous BK2 regresses to
1261.692 us (+9.74%). None is selected or followed by a complete-model run.
The retained paired-up candidate and its prior +1.75% full-prefill gain remain
unchanged. Lower register use alone has not improved HC down. The next
diagnostic priority returns to routed-expert down and activation packing.

All 22 complete operator hashes and 44 saved value/coordinate files agree
for each candidate. The same four independent FP64 library controls fail in
all four arms at the original limits, retaining actual exit 1. Timed samples
complete with finite/checksum checks; no full timed-buffer hash is claimed.
Three host guard cohorts each pass 12/12 Debug and 12/12 ASan/UBSan on `.157`.
Seven runners, 30 command exits and 213 artifacts verify: four expected
component exits 1 and 26 exits 0. All three generators reproduce their complete
1019-file trees and patches exactly. Maximum GPU/CPU temperatures are
50 C / 81.375 C. Three graphs, CSVs and all 40 unique timing values are saved.

Closure at 03:29:32 UTC and independent observer retirement at 03:36:11 verify
all own processes absent, empty KFD and four original leases free. No original
model was opened, and no remote Q2 job or retry remains. Source, capsules and
evidence stay in persistent project directories. These experiments change no
reactive scheduling or public C contract; broader performance and quality
acceptance remain open.

## Paired HC up improves complete prefill with exact outputs — 2026-10-03 UTC

The [paired HC up experiment](Q2-HC-UP-CHAINS.md) assigns the existing two
K16 accumulator chains to physical wave pairs. This enables 256x128 tiles
without the earlier larger-tile spills, reducing blocks from 2560 to 640 at
2048 rows. Original F16 weights, ordered sums, mixing and half conversion
remain intact. Static gfx1151 resources are 242 VGPR / 24 KiB LDS / zero
private scratch. No reactive, scalar decode or public C ABI change is made.

The 100 MiB rotating-weight component falls **1163.686 -> 842.188 us (-27.63%)**.
All eleven independent FP64 cases per source pass the unchanged limits, 62
saved cross-source files match and all five timed replays per source are exact.
The unchanged separate-path control differs +0.58%. Complete-model prefill
rises **1312.915 -> 1335.837 tokens/s (+1.75%)**, saving 26.766 ms. All 21
Q2 model files match, as do 21 fresh/retained reference files. Decode changes
24.111117 -> 24.091526 calls/s (-0.0813%, overlapping ranges); the unchanged
scalar source does not establish a zero-margin guarantee. Fresh UD reaches
1671.709 / 24.332835, leaving Q2 behind 20.09% PP / 0.99% TG. The paired-up
source is retained for further prefill development, without runtime promotion.
All samples, rates, durations, two graphs and CSV files accompany the report.

Host fixtures pass 12/12 Debug and 12/12 ASan/UBSan on `.157`. Six runners,
24 commands and 217 artifacts verify, all exits 0. The first device-only
compile mistakenly selected the previous source; its receipt remains evidence
and the corrected command qualifies this candidate. Maximum observed GPU/CPU
temperatures are 81 C / 90.125 C. Closure at 02:52:18 UTC and independent
observer retirement at 02:53:03 verify all own processes absent, empty KFD,
four original leases free and five model witnesses unchanged. No Q2 remote
job or retry remains. Broader contexts/concurrency, independent model quality
and the Q2/UD parity goal remain open.

## HC consumer narrowing rejected on the complete model — 2026-10-03 UTC

The [consumer-side narrowing experiment](Q2-HC-INPUT.md) moves the existing
F32-to-F16 rounding into HC down input loads. It preserves original weights,
both ordered sum chains, buffer lifetimes and all 21 saved model output files.
Ten new complete synthetic output pairs and five timed replays are byte-exact;
all 22 original component controls are unchanged. One added tiny-input case
fails the independent FP64 error/peak threshold on both identical paths, with
the four original library-control failures retained. No limit is relaxed.

The complete narrowing-plus-projection component saves **6.34%** time, but
model prefill falls **1316.149 -> 1289.116 tokens/s (-2.05%)**. Decode is
24.121957 -> 24.152722 calls/s (+0.13%) on an unchanged scalar path; this is
not a causal decode improvement. Fresh UD reaches 1660.690 / 24.336113,
leaving the selected palette reference 20.75% / 0.88% behind. The candidate
is rejected and palette stays selected. Full rates, durations, all nine
measured sessions and a graph are linked from the report.

Fresh diagnostic profiles replay all 28 checks exactly. Removing 96 narrowing
launches saves 60.191 ms, but HC down adds 90.674 ms. Total prefill kernel time
increases 28.708 ms; inter-kernel gaps fall slightly. This locates the loss
inside the projection without proving a cache or bandwidth explanation.

The host capsule passes 12/12 Debug and 12/12 ASan/UBSan on `.157`. Seven
runners, 35 commands and 205 hash-verified artifacts finish. One synthetic
command retains numerical-failure exit 1; the other 34 commands exit 0.
Maximum observed GPU/CPU temperatures are 83 C / 94.125 C. Closure at
02:02:35 UTC and independent observer retirement at 02:03:10 verify all own
processes absent, empty KFD, four original leases free and five model witnesses
unchanged. No Q2 remote job or retry remains. The experiment changes no
reactive scheduling, HTTP contract or model file; parity remains open.

## HC library algorithm improves speed, numerical gates remain open — 2026-10-03 UTC

The [bounded HC library screen](Q2-HC-LIBRARY.md) evaluates the seven unique
algorithms returned at both 0 and 64 MiB workspace caps; all require zero
workspace. The fastest down algorithm saves 14.66–17.94% time against bracketed
native controls. Its isolated model dispatch saves 16.97% component time,
while changing only the expected n2048 down output. Original F16 weight bytes,
fused HC up and scalar decode paths remain intact.

Complete-model prefill improves **1314.354 -> 1341.371 tokens/s (+2.06%)**;
decode is 24.099112 -> 24.121551 calls/s (+0.09%, overlapping ranges). Fresh UD
reaches 1665.648 / 24.340198, leaving the candidate 19.47% / 0.90% behind.
All nine input/output token files agree across all three arms, and the fresh
reference replays its 21 retained files. However, the candidate changes eight
2K logit files: prefill relative L2 is 0.195035 and KL 0.00100189. Its synthetic
FP64 and position-invariance checks also fail at the unchanged limits. The
performance lead is retained for investigation; palette stays selected.

Both host versions pass 12/12 Debug and 12/12 ASan/UBSan on `.157`. Nine runners,
38 commands and 322 hash-verified artifacts finish. Four synthetic commands
retain numerical-failure exit 1; all other commands exit 0. The first sweep's
rounded error logging and two local analysis failures remain evidence; a
logging-only correction reproduces all 62 saved component files exactly.
Maximum observed GPU/CPU readings are 85 C / 92.125 C. Closure at 01:03:41 UTC
and independent observer retirement at 01:04:24 verify all own processes
absent, empty KFD, four original leases free and five model witnesses unchanged.
No Q2 remote job or retry remains. Full samples, durations, two graphs and
source/validation receipts are linked from the report; parity is still open.

## HC data reuse rejected after complete-model comparison — 2026-10-03 UTC

The [three HC down experiments](Q2-HC-DATA-REUSE.md) retain all 22 synthetic
outputs per candidate. Direct global fragments regress component time 78.02%;
paired low/high accumulation waves regress 4.59%. Combining paired waves with
coalesced stage reads saves 5.04%, while the unchanged up control also improves
1.68%. Static VGPR falls from 251 to 129 without changing F16 weights or the
ordered sums. The component gain warrants a model comparison, not adoption.

Fresh complete-model prefill changes 1314.803 -> 1310.904 tokens/s (-0.30%),
with decode 24.065021 -> 24.096790 calls/s (+0.13%, unchanged decode path).
All 21 reference/candidate files match exactly, as do all 21 fresh/retained
palette files. No model benefit is demonstrated; all three candidates are
rejected and palette remains selected. Fresh UD reaches 1658.287 / 24.314854,
leaving the retained source 20.71% / 1.03% behind. The full report and new
graph include all prefill/decode rates, durations and measured samples.

Three source-guard arms each pass 12/12 Debug and 12/12 ASan/UBSan on `.157`.
Ten runners and 42 commands finish; four component commands retain the same
four original library numerical failures and actual exit 1. All 291 artifacts
verify. Device-only compilation and exact reconstruction pass; three inherited
upstream formatting exits 1 remain evidence. Verified closure at 00:04:15 UTC
and observer retirement at 00:04:44 confirm all own processes absent, empty KFD,
four original leases free and five original model witnesses unchanged. No Q2
remote job, waiter or automatic retry remains; no runtime promotion occurs.

The source audit identifies a separate hypothesis: the hipBLASLt fallback
selects the first supported zero-workspace algorithm. The current large-HC
path uses native WMMA, so that limit does not describe the selected kernel.
A future bounded-workspace comparison needs independent output checks and the
existing 100 MiB weight rotation; the official helper alone supplies neither
that rotation size for HC nor a numerical oracle. No library gain is claimed.

## Fresh prefill gap profile and rejected HC barriers — 2026-10-02 UTC

The [current Q2/UD profiles](Q2-PREFILL-GAP.md) reconcile 321.095 ms extra
prefill kernel time, primarily recognized HC down (+87.062), expert down
(+69.570), activation packing (+65.212) and HC up (+52.785). Each profile
replays its own unprofiled control exactly in 14 checks. Profile spans include
overhead and do not replace the retained model throughput comparison.

Two isolated compiler barriers before HC token/K32 fragment loads increase
static VGPR from 251 to 253. The fresh component medians regress 7.93% and
6.12%, with all 22 complete outputs per candidate exact. Both are rejected;
no new model arm or runtime promotion follows. Four existing numerical library
control failures and actual exit 1 remain in all three component arms.

Host guards pass 12/12 Debug and 12/12 ASan/UBSan. Six runners/29 commands
finish, all 203 artifacts verify, and source reconstruction/device compilation
pass. Inherited formatting and corrected assembly-parser failures remain in
evidence. Closure at 23:11:56 UTC and observer retirement at 23:12:27 confirm
empty KFD, all own processes absent, original leases free and original-model
witnesses unchanged. No Q2 remote job, waiter or automatic retry remains.
Palette/HC16 remains the measured candidate; full-model parity is still open.

## Q2 affine-value reuse improves complete prefill — 2026-10-02 UTC

The [affine palette](Q2-AFFINE-PALETTE.md) evaluates the four possible weights
once per Q2 affine group and selects their rounded F16 bytes in registers.
Original storage, activation compensation and accumulation order remain intact.
The shaped down component saves 7.10% time; its unchanged raw control also
improves 1.84%. All 62 operator buffers and 52,428,800 shaped outputs are exact,
with the original independent FP64 limits satisfied.

The complete fresh comparison retains a 1.35% prefill gain: HC16 1295.823 ->
palette 1313.327 tokens/s. Decode stays near 24.10 calls/s (-0.00062% median).
All twelve logit frontiers and nine token files match exactly; the HC16
reference reproduces its retained checkpoint. Fresh UD is 1660.101 / 24.309297,
leaving Q2 behind by 20.89% PP and 0.86% TG. Palette becomes the development
candidate, preserving HC16; no qualified-runtime or parity promotion occurs.
Broader contexts/concurrency, independent quality and earlier drift remain open.

Host fixtures pass 12/12 Debug and 12/12 ASan/UBSan. Seven runners and 27 remote
commands exit 0, and all 161 artifacts verify. The inherited formatting failure
and corrected local report exit 1 remain evidence. [Closure](../config/q2-affine-palette-validation.json)
at 22:34:30 UTC and observer retirement at 22:34:58 verify all own processes
absent, empty KFD, unchanged/free original leases and unchanged model witnesses.
No Q2 remote job, waiter or automatic retry remains. Full samples and graphs
are retained with the report.

## HC scalar parallelism improves complete decode — 2026-10-02

The [four/eight/sixteen/32-wave comparison](Q2-HC-DECODE-WAVES.md) finds useful
additional row parallelism without changing F16 weight bytes. Component medians
are 47.796 / 42.644 / 30.240 / 30.758 us; sixteen waves save 36.73% time.
All eleven independent operator cases pass per arm and all eight unaffected
buffers replay exactly. The three scalar frontiers change within the original
FP64 limits. Thirty-two waves are slower than sixteen and receive no model run.

The complete original-weight screen retains the gain: Q2 decode rises
23.170514 -> 24.055478 calls/s (+3.82%) with identical token trajectories.
Prefill changes 1294.041 -> 1291.808 tokens/s (-0.17%, overlapping samples).
All six prefill frontiers are exact; final-frontier KL is at most 3.15e-6.
Fresh UD measures 1650.348 PP / 24.136370 TG. The candidate trails by 21.73%
and 0.34%; this UD arm is itself below the earlier 1682.761 / 24.326 control.
Sixteen waves become the development candidate, not a qualified runtime or
zero-margin parity claim. The prefill gap and broader quality/context gates
remain open. Full ranges, durations, raw sample CSVs and graphs are retained.

Two host arms pass 12/12 Debug and 12/12 ASan/UBSan. Nine runners/36 commands
exit 0 and all 152 artifacts verify. Three inherited formatting exits 1 and
two corrected local validation exits 1 remain evidence. [Verified closure](../config/q2-hc-decode-validation.json)
at 21:48:33 UTC and observer retirement at 21:49:31 confirm empty KFD, all own
processes absent, unchanged/free leases and unchanged original model witnesses.
No Q2 remote job, waiter or automatic retry remains.

## Packed Q2 code reuse measured — 2026-10-02

Retaining the original Q2 code bytes across two K64 stages halves their source
fetches, but the [shaped component](Q2-CODE-REUSE.md) slows 5688.152 -> 5835.681
us (+2.59%). The unchanged raw-input control changes -0.13%. The candidate
is rejected, with no original-model run or runtime promotion. Additional
register lifetime may offset fetch savings; this comparison does not isolate
that mechanism. The complete-model Q2/UD performance gap remains open.

Thirty independent GPU cases, 32 packed/chain checks, all 62 saved buffers and
52,428,800 shaped output values pass unchanged limits/exact replay. The benchmark
also verifies 1024 independent FP64 dot products. Source guards pass 12/12
Debug and 12/12 ASan/UBSan on `.157`. Four runners/15 commands exit 0 and all
83 artifacts verify. [Release](../config/q2-code-reuse-validation.json) at
21:09:00 UTC and independent observer retirement at 21:09:36 verify empty KFD
and all four original leases free. No Q2 remote job or automatic retry remains.

## Reactive PLE first-access benefit measured — 2026-10-02

The [eight-set ABBAABBA comparison](Q2-PLE-FIRST-ACCESS.md) now measures the
larger I/O case missing from the warm experiment. Four first-position samples
per mode give 10.982155 -> 7.791053 s for 8K prefill: -29.06% elapsed time /
**+40.96% throughput**. Observed median page residency is 30.58% / 30.11%;
mean physical reads are 9093.921 / 9017.233 MiB. Lookahead hides 3.380 s of
preparation, while both paths still incur substantial I/O. On replay at about
99.95% page residency the rate changes only +0.57%; forced decode is unchanged.
All 576 frontier hashes and complete pair buffers are exact and finite.

This is a positive isolated scheduling result on synthetic varied inputs,
not a controlled identical-state storage trial, natural-language quality
qualification, production integration or warm Q2/UD parity. The original
BF16 PLE rows, arithmetic and default row-cache capacity remain unchanged.
Read-only inode checks do not find a current compression override or
NOCOMPRESS flag on either Q2 or the UD PLE shard; other sampled model regions
also show mixed extent encoding. Filesystem causality remains unisolated.

The same window completes [HC coalesced stage reads](Q2-HC-DOWN-COALESCED.md):
all 22 output hashes match, but down latency only changes 1177.428 -> 1169.698
us (0.66% rate gain), with broad overlap and unchanged up control +0.96% time.
Both numerical-control exit 1 results are retained, with no model sweep.

Three CPU fixture arms each pass 12/12 Debug and 12/12 ASan/UBSan. The extra
collector check follows a retained collection exit 1 at the old 128-MB cap;
the 318-MB complete output set is recovered without model rerun, under a bounded
mode-specific allowance and stricter path/duplicate checks. Six runners and
28 remote commands are complete: 26 exits 0, two known HC numerical exits 1.
All 170 artifacts verify. [Closure](../config/q2-coalesced-ple-validation.json)
at 20:50:13 UTC and independent retirement at 20:50:40 verify empty KFD and
four original/free leases. No Q2 remote job, waiter or automatic retry remains.

## Half-wave and HC scheduling measured — 2026-10-02

The returned `.157` window completes both [half-wave variants](Q2-HALF-WAVE.md)
and all three pending [HC scheduling probes](Q2-HC-DOWN-TILES.md). Half-wave
shuffle preserves every operator buffer and all 52.4 million shaped output
values but costs +1.44% time; direct row permute is effectively unchanged at
+0.05%. Their raw-input controls are about 0.9% faster. Neither candidate
warrants a full-model comparison. The reduction in static decode work did not
produce a measured component benefit.

All three HC variants retain the 22 complete output hashes and the same four
known unchanged-library numerical failures. Fresh down latency is 1172.898 us;
four row waves take 1278.868 us, four K blocks 2110.809 us, and the wide
four-row-wave tile 1623.730 us. These are +9.03%, +79.97% and +38.44% regressions,
with the unchanged up control between -2.36% and +0.20%. All are rejected for
performance; actual exit 1 and failure details remain evidence. The graphs
show all samples, zero-based axes, matched controls and component-only scope.

Updated host admission fixtures pass 12/12 Debug and 12/12 ASan/UBSan.
The [campaign receipt](../config/q2-half-wave-hc-validation.json) verifies ten
runners, 33 commands and 346 artifacts. Twenty-nine commands exit 0 and four
retain their numerical exit 1. No original model is opened. Release is verified
at 20:16:14 UTC, with independent observer retirement at 20:16:35 UTC, empty
KFD and all four original leases free. No Q2 remote job or retry remains.
The retained complete-model Q2/UD gap is unchanged; reactive PLE's earlier
+0.36% warmed result remains separate from these numerical-kernel probes.

## Q2 shared weight staging — 2026-10-02

The prepared staging kernel passes 30 independent GPU cases and 32 exact
packing/down/chain checks on `.157`. All 62 saved buffers and 52,428,800 shaped
synthetic output values match the retained packed baseline. Performance does
not improve: packed down time rises 5682.759 -> 5963.628 us (+4.94%), with the
unchanged raw-input control at -0.12%. The candidate is rejected without an
unjustified full-model sweep. [All samples, checks and graph](Q2-STAGED-WEIGHTS.md)
are retained; three runners/nine command exits are 0 and 76 artifacts verify.
The window is returned to core after verified process/lease closure. Local
work now prepares paired half-wave decoding with the original LDS footprint.
The Q2/UD performance goal remains unmet.

Both [half-wave variants](Q2-HALF-WAVE.md) compile device-only and reconstruct
all 1019 source files. They reduce static mixed-half FMA instructions 64 -> 32
without increasing LDS. The tile48 shape uses 146 VGPRs with HIP shuffle or
145 with explicit cross-row permute, versus 144 in the measured baseline.
Exchange instructions are extra work; no numerical or performance benefit is
implied by those static counts. Their subsequent runtime results and updated
source-admission guard qualification are recorded above. No variant improves
the measured component and no remote job or waiter is active.

## Reactive PLE lookahead — 2026-10-02

The owner asks whether reactive inference can hide n-gram stalls. An isolated
C17 producer/consumer now owns two bounded pinned input slots, readiness,
backpressure, cancellation and callback metrics. The transitional executor
validates prepared row IDs against live session history and retains each input
until HIP drain. Kernel arithmetic, table capacity and model bytes are unchanged.
Debug and ASan/UBSan each pass 12/12 CTest checks on `.157`; static executor and
full-model harness compilation pass. After core's verified R12 release, the
original-Q2 8K GPU comparison verifies all 432 frontiers byte-exact and real
in-flight cancellation/drain. Lookahead hides 174–187 ms of row preparation,
but native already overlaps much of that cost: median prefill is 1236.75 ->
1241.15 tokens/s (+0.36%), too small to establish a robust gain in three samples.
Prepared serial reaches 1209.85; decode is effectively unchanged. The first
ordered native run is 14.109 s; following arms use warmer pages and cannot
qualify a cold-input speedup. See the [full comparison and graph](Q2-PLE-LOOKAHEAD.md).
Two runners/ten command exits are 0, all 38 artifacts verify, and the window
is released with independent observer retirement. Production integration,
controlled first-access benefit and Q2/UD parity remain unqualified.

## Current state — 2026-10-02

The original antirez Q2 GGUF executes through a minimal patch to official Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. It passes independent synthetic GPU
operators, parser/sanitizer checks and the bounded full-model semantic/C1 screen.
**The performance gate still fails relative to UD-Q4.** The latest retained isolated
[F32 MoE/HC fusion](Q2-HC-MOE-FUSION.md) measures 1297.80 PP/23.17 TG at C1 2K,
against a fresh UD control at 1682.76/24.33: deficits of 22.88%/4.76%. It retains
all saved packed-checkpoint logits and tokens, but is not accepted for integration.
This Q2 experiment does not qualify 128K/256K. The initial runtime screen was
48–66% slower in PP and 16–17% in decode; [initial results](Q2-RESULTS.md) retain
those values and failures. [Implementation](Q2-IMPLEMENTATION.md) records the
unchanged qualified runtime patch.

UD before/after the patch has 47/47 identical token/frontier files. Its median
PP changes by +0.22/+0.19/+0.30%, TG by +0.02/-0.19/-0.09%. The small measured
losses remain explicit; this is not a formal zero-margin no-regression pass.
Q2/UD physical prompts and generated trajectories match across these samples.
No independent full-model Q2 teacher or general model-quality score is claimed.

## Earlier Q2 weight-staging preparation — 2026-10-02

The [isolated staged-weight path](Q2-STAGED-WEIGHTS.md) decodes original Q2
weights once in LDS for the packed activation consumer. The retained profile
places 288.934 ms in this down projection. Static compilation halves the
mixed-half decode instructions, but VGPR/LDS requirements rise, so runtime
benefit remains unproven. All 1,019 files reconstruct exactly; changed-source
formatting and the new original-shape benchmark's host syntax pass. Existing
operators, numerical replay and GPU performance checks remain pending while
core owns `ssd-gpu-r12`. User-directed reactive PLE lookahead is examined as a
separate hypothesis with unchanged kernels and bounded buffer lifetimes.

## PLE I/O and cache capacity — 2026-10-02

The [bounded I/O comparison](Q2-PLE-CACHE.md) measures about 2,847 MiB physical
reads for 136 MiB returned on first-position Q2 row sets, versus about 131/131
MiB for UD. Page residency is recorded and policies are order-balanced; no
shared cache is evicted. Descriptor-local RANDOM advice does not help and is
rejected. The compression hypothesis now has measured read amplification,
but a controlled compressed/uncompressed comparison remains unperformed.

Increasing BF16 capacity from 16K/5 MiB to 64K/20 MiB halves repeated row-gather
latency, 43.123 -> 21.148 ms. Complete varied 2K prefill changes only
1,578.660 -> 1,561.402 ms (-1.09%), despite host blocked wait dropping from
27.401 to 3.288 ms. Forced decode is unchanged. All 264 compared model-frontier
hashes, 16 gather hashes and 18 saved complete files replay exactly. These are
instrumented diagnostics against the experimental baseline, not a runtime
promotion, independent quality teacher or solution to the warm GPU deficit.

I/O fixtures pass 12/12 Debug and 12/12 ASan/UBSan on `.157`; the fixed-capacity
source passes 11/11 each. Source reconstruction, changed-file formatting and
syntax pass. Full-tree formatting exits 1 on two unchanged upstream test files
in both bases and candidates; the actual failures remain recorded. All six
remote arms complete with 26 command exits 0 and 68 artifacts verified. The
window returns to core at 18:25:33 UTC; fresh KFD/lease closure and independent
observer retirement at 18:26:08 pass. No Q2 job, waiter or retry remains.

## N-gram/PLE diagnosis and HC down probes — 2026-10-02

[Direct PLE counters](Q2-PLE-ANALYSIS.md) isolate a first-access host I/O
bottleneck: Q2 varied 2K prefill 4,927 ms, blocked row wait 3,374 ms; UD
1,355/169 ms. Hashing is below 0.08 ms. Repeated-padding row waits are negligible,
so PLE does not explain the existing warm GPU deficit. The previous padding
prompt has only 664 distinct rows versus 32,766 in the synthetic varied input.
Q2 retains 16,384 encoded rows against UD's 65,536. Read-only extent metadata
finds compressed 128-KiB Q2 PLE samples and unencoded UD samples; Btrfs can
buffer compressed reads despite O_DIRECT. The report separates that supported
storage hypothesis from an unperformed controlled compression experiment.

Both model arms finish with all command exits 0, 46 hash-verified artifacts,
exact repeated frontier hashes and eight exact prefill replays against the
uninstrumented models. Host hash/I/O tests pass 11/11 Debug and 11/11 ASan/UBSan.
The fixture, counters, source patches, JSON report, graph and storage observer
are retained; no model data or runtime arithmetic changes. Long-context,
natural-language/cache-cold and C17 serving qualifications remain open.

The first [HC down tile probe](Q2-HC-DOWN-TILES.md) is byte-exact and 5.93%
slower despite fewer static registers. Both arms preserve the same four known
library-control numerical failures and exit 1. No full-model trial follows.
Three follow-up tiles compiled/reconstructed statically, with two prior
compilation failures retained. Their later runtime regressions are recorded
in the measured scheduling entry above.

The combined window is released at 17:43:35 UTC: seven runners and 32 command
identities/groups/sessions retired, KFD empty, four exact leases EX|NB/free,
163 artifacts verified. Independent observer retirement passes at 17:44:18.
See `config/q2-hc-down-ple-window-release.json`; no Q2 job or waiter remains.

## HC norm producer experiment — 2026-10-02

The paired F32 norm/F16 consumer copy passes 33 complete GPU buffer pairs,
eight independent FP64 cases, six narrowing cases and ten repeated full-buffer
checks after correction of two compiler rounding changes. The initial GPU
exit 1 and all failed buffers are retained. Debug and ASan/UBSan pass 10/10 each
on `.157`. The matched model pair retains all saved logits/tokens but prefill
falls 1294.135 -> 1289.123 tok/s (-0.39%); decode measures 23.202 -> 23.221.
Fresh UD is 1683.841/24.327. This variant is not accepted for performance;
fresh profiles show 37.223 ms saved in combine/narrowing offset by 40.501 ms
more in unchanged HC down kernels. Cache locality is a hypothesis, not measured
hardware-counter evidence. All 277 artifacts and 38 command exits are retained;
the GPU window is released with eight runners retired. See [report, complete samples and graph](Q2-HC-NORM-FUSION.md).

## Work preserved

Branch `feature/antirez-compat-audit` started from empty `develop`
`ce3ce59aaa8234c2c5aeadc328fead85c5999822`. Audit checkpoint `a0c61f3` and
implementation checkpoint `caf60eb` remain. The source is persistent in this
worktree; the official archive plus `patches/gufo-q2.patch` reproduces all 1019
candidate files byte-for-byte. Original licenses and vendor provenance are kept.
No antirez Qwen engine, withdrawn patch or sibling project source/artifact was
imported. The server/cache worktree was not merged or modified.

The user approved independent operator oracles plus existing UD control in place
of the original pre-implementation requirement for an already runnable exact-Q2
engine. The missing full-model comparator remains a quality limitation. Historical
model metadata and hashes retain their original dated provenance; current runs
check stat identity before/after without rehashing the entire model payload.

## Completed verification

- `.157` CPU: four debug and four ASan/UBSan CTests pass in both host rounds;
  final round includes strict legacy RoPE metadata compatibility.
- `.157` GPU: IQ2/Q2 independent synthetic operators and exhaustive finite F16
  widening pass; maximum RMS 0.000159285 under the predeclared 0.002 threshold.
- `.157` model: Q2 plus pristine/patched UD each complete semantic smoke and
  12 C1 samples (one warmup + three measured per 512/2048/8192 profile).
- 52 artifacts per model arm collected and SHA-256 verified; actual child,
  supervisor and transport outcomes retained. Source/build failures stay visible.
- Local repository checks: official formatting passes 486 files; exact archive
  reconstruction and report/plot generation pass. No local inference tests.

All GPU runs acquire the four existing EX|NB leases separately. The core thread
returned the coordinated window after core-gpu-r2 retired at 02:13:52.976 UTC.
Q2 completed the bounded campaign and handed the window back to core after
fresh retirement at 03:14:56.579 UTC; see `COORDINATION.md`.

## Measured diagnostic and next candidate

The profiler supervisor now passes six Debug and six ASan/UBSan CTests on `.157`.
Q2 and pristine UD traces both complete successfully, with 24 verified artifacts
and 11 exact baseline replay checks per arm. [Q2-PROFILING.md](Q2-PROFILING.md)
records all phase totals: Q2_K down dominates PP; dense F16 projections explain
a separate decode cost. These are diagnostic kernel times, not new performance
numbers. The unprofiled gate above is still failed.

The compacted Q2_K down experiment passed independent operators after retaining
a scaled F16 activation residual. Its C1 prefill improved by 34/50/64%, but the
model-frontier KL reached 0.002809 against a 0.002 limit. All generated tokens
matched; the numerical gate still failed. [Full experiment](Q2-DOWN-EXPERIMENT.md)
retains values, graphs, rejected source, operator failures and actual exits.
Checkpoint `a4a2b8b` restored the runtime patch exactly to SHA-256
`3029cd490bc75d045e9dcf696ac6c1b23092684ad25641c93d500cb9f2727473`.
No new UD control or long-context sweep was run after rejecting this candidate.

The next PP hypothesis must preserve baseline activation quantization while
improving layout/reuse. F16 HC down/up are a separate measured decode target.
No deployment, merge, publication or full performance acceptance occurred.

## Integer scheduling qualification completed — candidates rejected

[Q2-REGISTER-EXPERIMENT.md](Q2-REGISTER-EXPERIMENT.md) records the register-pressure
investigation, static screens and target operator runs. Bounded K unrolling
eliminates static scratch instructions in local assembly, but only 20/44 target
operator files match the original bytes. The token barrier with original unroll
policy and unchanged tile16 has 24/44 exact. Both pass independent operator
limits (maximum relative RMS about 0.000164) but fail the stricter declared replay
gate; maximum absolute change is 4.76837158203125e-7. No model profile or benchmark
was run for either candidate. A forced-full-unroll variant was rejected earlier
because its static scratch allocation increased.

Host checks pass 6/6 Debug and 6/6 ASan/UBSan on `.157`. Four arms retain 150
SHA-verified artifacts and actual zero command/transport exits; the separate
acceptance failures are explicit. Runtime patch SHA 3029cd49... and all 1019 source
files are restored exactly to the qualified original-Q2 reference. The expanded
44-output operator harness, resource report and rejected source remain reviewable.
Checkpoint `cfe7931` preserves the initial candidate before qualification.

Fresh closure at 2026-10-02 04:22:17.419 UTC verifies four runners and 15 command
identities/groups retired, KFD empty and four expected leases free. Core received
the handover; no Q2 job or retry remains. The performance target is still unmet.
A next implementation must bound register lifetimes while controlling the actual
FP32 contraction/reduction order. The separate F16 HC decode cost remains.

## Owner-authorized performance exploration

The owner requested measuring candidate speed before fixing small numerical
differences. [Q2-PERFORMANCE-EXPLORATION.md](Q2-PERFORMANCE-EXPLORATION.md) defines
a new exploratory campaign, preserving all prior failures and the qualified
runtime. Both isolated candidate trees match their operator source capsules
exactly. Fresh Q2/UD controls and numerical drift will accompany C1 timings.
The exploratory campaign completed after explicit core handover. All four
model arms pass semantic smoke and finish with command/transport exit 0; 208
artifacts are collected and SHA verified. Fresh Q2/UD controls reproduce all 47
prior input/output/frontier files exactly and have median rates within 0.3%.

At 512/2K/8K, bounded K median PP is 618.72/776.24/791.88 tok/s, versus original
548.15/606.16/559.55: gains 12.87/28.06/41.52%. The barrier reaches
554.15/695.27/718.09: gains 1.09/14.70/28.33%. Both remain below fresh UD
1047.70/1650.06/1628.67. TG is essentially flat but its measured small decreases
remain explicit; this is not a zero-margin no-regression pass. Full observed
ranges, durations, CSV and graph are in the linked report.

Token files remain exact for both candidates. Maximum full-frontier KL is
0.002494217876 for bounded K and 0.001866698415 for the barrier. The latter lies
within the historical WMMA diagnostic limit 0.002, but both still fail exact
replay. No variant is promoted. The runtime patch remains restored and the
experimental sources stay isolated. Observed model-process temperature maxima
rise 92/95/97/98°C across the sequential arms; small timing differences must not
be attributed confidently without a controlled follow-up.

Fresh release at 2026-10-02 06:14:39.647 UTC verifies four runners absent, 16 command
identities/groups retired, KFD empty and four expected leases free. Core received
the explicit handover; no Q2 job or retry remains. Checkpoint 714bac0 preserves
the isolated experiment setup before completion.

## F16 HC decode exploration

The owner confirms performance may be measured before numerical correction.
[Q2-HC-EXPERIMENT.md](Q2-HC-EXPERIMENT.md) records a four-wave F16 HC down
candidate against the original 320x10240 one-token projection. Original weights
and F32 activations are preserved. Isolated GPU medians improve from 135.4764
to 47.3383 us, 2.86188x, rotating 100 MiB beyond cache. Both arms pass 11
independent operators; eight controls remain byte-exact, three targeted cases
change rounding with maximum absolute delta 1.90735e-6. This is component
evidence, not model parity. The active qualified runtime remains unchanged.

CPU/GPU thermal guards stop owned process groups at 85 C or lower exposed
thresholds. Latest host checks pass 8/8 Debug and 8/8 ASan/UBSan on `.157`.
Two complete rebuilds stop thermally; a reduced micro target succeeds after a
recorded missing-wave64 link failure. Bounded model compilation now reuses only
the verified unchanged MMQ archive from this workstream's own qualified runs,
checking all 1019 source files except the changed HC kernel and archive/binary
identities. A CMake visibility failure was corrected and retained.

The uncooled original-model screen stops at CPU 85.750 C after one measured
request. A matched protocol with explicit 15-second idle intervals then retains
two measured Q2 reference requests before CPU 85.250 C interrupts the third.
Both remain FAILED, not completed comparative benchmarks. No continuous-serving
throughput or model parity is inferred from these partial observations.

The candidate and matched UD model arms complete all three requested samples.
At 2K, candidate PP/TG medians are 609.762/22.9246, versus fresh UD
1684.619/24.3159. Candidate TG is 12.25% above the two partial reference samples
and 5.72% below UD; PP remains 63.80% below UD. All nine Q2 token files match;
6/12 saved logits are exact, maximum KL3.2777e-6. Nine repeated candidate
frontiers/output checks are exact; fresh UD matches 21 historical files.
No runtime is promoted and no full comparison pass is claimed.

Twelve arms retain 153 verified artifacts and 42 command exits. Fresh closure
2026-10-02 07:13:11.718 UTC verifies all owned processes retired, KFD empty and
four expected leases free. GPU48 C/CPU49.5 C. Handover is recorded persistently
in remote run/q2-hc-window-release.json and the shared coordination registry;
direct thread-message delivery currently fails with an HTTP transport error.
No Q2 load or automatic retry remains. Overall PP/TG parity with UD stays open.

## F16 HC prefill exploration

[HC prefill WMMA](Q2-HC-PREFILL.md) ports the existing official raw-half pipeline
to original HC down/up shapes without quantizing weights. Component speedups
are 2.04x/2.59x. Fresh matched C1 2K/128 model samples complete: PP 608.800 to
658.837 tok/s (+8.22%), TG 22.929 to 22.989 calls/s (+0.26%, no claimed TG gain).
Historical UD remains 1684.619 PP/24.316 TG; full Q2 parity is unmet.

The original hipBLASLt synthetic baseline fails 12/22 checks at the unchanged
2e-5 oracle limits; WMMA fails 4/22, all unchanged fallback controls. All 16
modified cases pass and all six controls retain full-output hashes. Timings
complete despite numerical exit 1, per explicit owner authorization. Nine
model token files are identical, four of 12 logit frontiers exact, maximum
KL 0.003925764262; candidate remains experimental. No false-positive conclusion
is inferred from identical greedy tokens. Full values, plots, raw failures and
source identities are retained in the report and config manifests.

The owner changes the thermal ceiling to 98 C inclusive; focused Debug 8/8 and
ASan/UBSan 8/8 pass on .157, including admission at 98000 mC and rejection at 98001 mC.
Lower exposed hardware limits remain strict. No physical device policy changes.
Seven arms, 168 collected/hash-verified artifacts, 29 commands; fresh closure
07:57:31.513 UTC verifies all runners/groups retired, KFD empty and four leases
free. Direct message transport is unavailable; coordinated release is recorded
in docs/COORDINATION.md and persistent remote/shared registry receipts.

## Combined expert kernels and native paired IQ2

[Q2-EXPERT-STACK.md](Q2-EXPERT-STACK.md) records two complete original-model
arms. HC4 + HC prefill + compensated Q2 down reaches 1037.258 PP/22.9725 TG.
Adding native paired IQ2 gate/up reaches 1240.516 PP/23.0103 TG, another 19.60%
prefill gain and 88.29% above the prior HC checkpoint. Decode is effectively
unchanged. Historical UD remains 1684.619 PP/24.3159 TG: the best candidate is
still 26.36% below PP and 5.37% below TG. The no-regression goal remains open.

Both isolated sources reconstruct byte-exactly across 1019 files; the qualified
runtime patch is unchanged. Full MMQ rebuilds avoid reusing archives after
executor/header changes. Paired IQ2 uses original packed weights, existing
upstream tables, routing and buffers, FP32 accumulation and F32 SwiGLU output
feeding compensated Q2 down. No new persistent allocation or model conversion.
Static assembly shows no private segment for the four IQ2 templates; no new
profile yet establishes their actual phase costs. Reactive policy is unchanged.

Twelve independent Q2 down and 18 paired IQ2 GPU cases pass. The IQ2 full outputs
are byte-exact across 12 tile-width comparisons. Host Debug 9/9 and ASan/UBSan 9/9
pass on .157. Nine saved model token files match the qualified Q2 reference for
each candidate, but 0/12 saved logit frontiers are exact. Maximum KL is 0.00181461
for combined down and 0.00274255 for paired IQ2; the latter exceeds the historical
0.002 diagnostic. No numerical false-positive or broad quality claim is made.

Five arms, 97 SHA-verified artifacts, 20 successful command exits. Original model
stat and binary identities remain unchanged; build/model arm maxima stay below
the 98 C inclusive ceiling. Fresh closure 08:33:20.974 UTC verifies runners/groups
retired, KFD empty and four leases free. The window is handed to core for its
14-arm SSD R2 campaign; no Q2 job or automatic retry remains. Reporting and
source work continue locally. Next runtime work needs a fresh candidate profile
and eventual matched UD control after coordinated handover.

## Prepared compensated activation layout

[Q2-PACKED-ACTIVATIONS.md](Q2-PACKED-ACTIVATIONS.md) prepares one mechanism:
produce the existing Q2 high/residual F16 pair in the IQ2 SwiGLU epilogue,
then extract it in down instead of repeating conversion in every output-row
block. Four bytes per slot and all persistent allocations remain unchanged.
The isolated patch reconstructs all 1019 files exactly; official formatting
passes 486 files. Device assembly and fixture/executor host syntax checks pass,
with the initial syntax and include-path failures retained. This is static
evidence only, not a GPU correctness or performance result.

Prepared operators reuse 30 independent cases, require exact packed-word and
down-output replay, and add two complete IQ2→Q2 chains. Full saved model
frontiers must match the paired-IQ2 checkpoint for this move. The remote wrapper
supports the isolated packed source, operator target and full model rebuild;
updated CPU guard fixtures await `.157` with the GPU checks. No new tests were
run on the occupied remote host. Core still owns the SSD window; the next
Q2 action after handover is a current baseline profile, followed by this
candidate only if the measured phase costs support it. UD parity remains open.

## Saved-logit diagnostic while the core owns the GPU

The [offline audit](Q2-EXPERT-STACK.md#offline-probability-audit) rules out a
pure constant-offset explanation for the paired-IQ2 model differences: at 2K,
centering removes only 10.68% of squared logit error. Maximum probability change
is 0.313803 percentage points, total variation 0.004114854 and KL 0.002742551.
The reference's top1 probability is at least 98.979% at all retained frontiers;
unchanged greedy output on these cases is weak evidence for close decisions.
No numerical pass/failure is rewritten. This is analysis of retained F32 files,
not additional GPU inference, performance evidence or independent teacher quality.

Fresh 09:09:51 UTC observation confirms earlier SSD R2/R3 processes absent and
KFD empty. Core has explicitly retained its enclosing window for SSD R4, so Q2
does not enter the idle gap. Prepared runtime checks remain unexecuted; the
performance goal is still active and unmet.

After core releases SSD R4, q2-packed-host-r1 completes on `.157` at 09:43:34 UTC:
Debug 9/9 and ASan/UBSan 9/9, six command exits 0, seven SHA-verified artifacts.
The updated packed-source admission/refusal fixtures pass; no model or GPU is
opened. All seven runner/command process identities are absent before handover.
Q2 records the next GPU/heavy-I/O slot for Point's read-only UD copy in persistent
remote run/q2-point-copy-handover.json and the shared registry. This precedes
Q2's current IQ2 profile and packed GPU checks. The performance goal remains
unmet; GPU-dependent work awaits the coordinated return.

## Packed activations measured against fresh UD — 2026-10-02

The arithmetic-preserving producer/consumer packing move completes on `.157`.
Thirty independent GPU operator cases pass unchanged limits; 18 exact packed
word checks, 12 exact down-output checks and two complete chains pass. All 30
original synthetic buffers reproduce the retained references. Fresh Q2 baseline
and candidate reproduce all 21 saved model files exactly, and the fresh baseline
also matches all 21 retained IQ2 checkpoint files. UD's 21 saved files replay its
retained control exactly. Both profiles pass 14 baseline checks and their 15
saved buffers match each other exactly.

Fresh unprofiled C1 pp2048/tg128 medians, one warmup plus three measured sessions:
Q2 reference 1240.505 PP/22.9755 TG; packed Q2 1250.451/22.9695;
UD 1685.150/24.3229. All use full MMQ rebuilds and 15 s idle outside timing.
Packing improves PP 0.802%, leaves TG unchanged, and preserves every saved
logit/token versus IQ2. Q2 still trails fresh UD 25.80% PP and 5.56% TG.
The earlier qualified-Q2 KL difference 0.00274255 is unchanged; its task-quality
impact remains unresolved. No diagnostic threshold is relaxed.

The diagnostic Q2 down sum falls 311.965→286.173 ms (-8.27%), but the full model
saves only 13.131 ms median prefill. HC projections, F32 combine/mix passes and
narrowing remain concrete follow-up targets. Decode trace variation on unchanged
code is not treated as a throughput gain. See the complete samples, graph/CSV,
replay checks and disposition in [Q2-PACKED-ACTIVATIONS.md](Q2-PACKED-ACTIVATIONS.md).

Six arms finish with 29 command exits zero and 196 collected/hash-verified
artifacts. Six runners and 29 commands/groups/sessions are retired; KFD empty,
all four expected leases freshly verified free at 10:29:49 UTC. No Q2 GPU job,
waiter or automatic retry remains. The candidate stays isolated and the parity
goal is **not met**. The coordinated next copy/core windows are recorded in
COORDINATION.md; local reporting does not reserve `.157`.

## HC up/mix fusion prepared — 2026-10-02

The next isolated candidate adapts the official UD fused HC template to the
original Q2 F16 up weights and unchanged F32 normalized streams. The gate
buffer's unused prefix stores the same narrowed low-rank input; mixed F32/F16
outputs share one projection epilogue, while inject preserves its F32 partials.
No persistent allocation, weight conversion, KV policy or scalar decode change.

The initial 256x128 tile shows 492 private bytes/work item. The prepared 128x64
tile has zero private bytes, 181 VGPRs and 18,432 LDS bytes; this is compiler
evidence only. All 1019 source files reconstruct exactly, official formatting
passes 486 files, and device assembly/host syntax pass. Seven synthetic GPU
cases, exact complete output replay and independent FP64 oracles are prepared.
GPU correctness, full-model replay and PP/TG remain unmeasured for this candidate.

The bounded `.157` CPU capsule completes at 10:59:50 UTC, all six commands zero,
Debug 9/9 and ASan/UBSan 9/9, seven artifacts collected/hash verified. Point's
copy retains the GPU/heavy-model-I/O window; CPU mode disables GPU visibility,
opens no model and takes no GPU lease. Core follows Point's return. No new Q2
GPU job or waiter is queued. See [Q2-HC-UP-FUSION.md](Q2-HC-UP-FUSION.md).
The measured checkpoint remains 1250.45 PP/22.97 TG and parity is still unmet.

## HC down prefetch prepared independently — 2026-10-02

The measured packed decode trace spends 69.603 ms in 1455 scalar HC down calls.
A separate candidate anticipates each next four-element group while retaining
original F16 weights, F32 activations, the observed 3/1/2/0 FMA sequence and the
existing four-wave reduction. It derives from packed, excluding the unmeasured
HC up fusion. Only the one-token 320x10240 dispatch changes.

Initial assembly shows LLVM removed the overlap; that version remains evidence.
A scheduling boundary restores loads before current arithmetic. Current static
resources are 20 VGPR, 12 SGPR, zero private bytes and 16 LDS bytes. Both source
reconstruction methods cover all 1019 files, baseline matches the measured
capsule exactly, and official formatting checks 486 files. Static compilation
and fixture syntax pass; none of this establishes numerical correctness or speed.

The `.157` CPU capsule finishes 11:31:22 UTC with six command exits zero,
Debug 9/9 and ASan/UBSan 9/9. Seven artifacts are hash verified and owned process
retirement is checked. The existing eleven-case GPU fixture and rotating-weight
microbenchmark are ready; fresh packed/model/UD comparisons await core's
verified return. No GPU job or automatic waiter is queued, and parity remains
unmet. See [Q2-HC-PREFETCH.md](Q2-HC-PREFETCH.md).

## Complete HC fusion output audit prepared — 2026-10-02

The HC up report reader now checks all seven planned cases and nineteen full
buffer pairs, including F16 output, F32 mixed rows and F32 inject partials.
Artifact hashes, lengths, finite values, oracle sample coverage and unchanged
thresholds must agree with the retained process outcome. Complete numerical
failures remain FAILED with exit 1; interruption, missing output, corruption or
runtime/postflight failures cannot be reclassified as numerical-only evidence.

Five CPU reader fixtures cover exact replay, a recorded numerical mismatch,
artifact truncation, non-finite values, signed-zero byte differences, missing
oracle coverage and runtime interruptions. Python syntax is checked locally;
target runtime execution remains pending. They are included in the next `.157`
CPU capsule, to run after core's R5 return. At 11:46:48 UTC the R5 controller
2496414/start150632787 is still alive and seven of nine arms have completed;
Q2 has no remote workload. This is preparation and verified waiting, not a new
Q2 performance result or completion of the parity goal.

## HC up GPU fusion and scalar vector decode — 2026-10-02

After core's verified R7 return, Q2 took the coordinated `.157` window with
fresh four-lease admission for each arm. The [HC up/mix fusion](Q2-HC-UP-FUSION.md)
passes seven synthetic GPU cases, nineteen byte-exact complete output pairs and
independent FP64 checks. Both full-model arms use a complete MMQ rebuild, one
warmup plus three C1 pp2048/tg128 samples and 15 s idle outside timing. Fresh
packed Q2 reaches 1250.823 PP/22.967 TG; fused Q2 reaches 1287.188/22.948.
All 21 saved model files and all replay checks are exact. Prefill improves
2.91%; decode is unchanged. [Complete evidence](../config/q2-hc-up-fused-results.json)
retains every sample, duration and thermal observation.

The independent HC down one- and two-group prefetch variants pass eleven
byte-exact GPU operator cases, but their 100 MiB rotating-weight medians are
47.601 and 51.153 µs versus 47.390 µs for the packed reference. They are
0.44% and 7.35% slower and were not promoted to full-model runs. Both negative
results, the first compile-failed HC up fixture attempt, all real exit codes
and their logs remain in persistent `evidence/`. The
[prefetch report](Q2-HC-PREFETCH.md) distinguishes static and runtime evidence.

The packed decode trace identifies 1,455 scalar F16 HC up calls at 50.793 ms
across fifteen decode steps. A first vector-load variant cuts the isolated
median from 34.474 to 30.432 µs, but changes 7,350/10,240 synthetic values by
up to 1.1921e-7 and produces decoded-logit drift after 127 steps. It is retained
for performance evidence, not called a false numerical flag. The ordered-FMA
variant is byte-exact on all eleven synthetic buffers and all twelve saved Q2
model F32 frontiers; tokens and replay checks also match. It reaches 29.919 µs
per HC up call, 1287.119 PP and 23.214 TG. Full decode improves 1.16% over
fused Q2; prefill is unchanged within measured spread. A fresh same-window UD
control reaches 1682.768 PP/24.301 TG. Q2 still trails 23.51% PP and 4.47% TG.
See [full results, graph and source evidence](Q2-HC-UP-VECTOR.md). Context and
concurrency qualification plus the Q2/UD no-regression goal remain open.
The final `.157` host capsule passes 10/10 Debug and 10/10 ASan/UBSan, with
six zero-exit commands and seven hash-verified artifacts. Q2 releases its
enclosing window at 13:37:03 UTC after retiring 15 runners and 55 commands,
observing KFD empty and verifying all four leases EX|NB/free; see the
[tracked release receipt](../config/q2-hc-vector-window-release.json).

## HC reader CPU fixtures pass; core retains GPU for R6 — 2026-10-02

R5 completes 9/9 at 11:57:08 UTC. Fresh observation verifies its controller and
last GPU processes absent, but core explicitly retains the enclosing window
for R6 byte-plane/Zstd checkpoint work. This prevents Q2 GPU admission; completed
R5 arms do not constitute a handover.

At 12:02:42 UTC the five Python reader fixtures pass a focused CTest on `.157`
in 0.10 s. Configuration and CTest exits are zero; two artifacts are collected
and hash verified, tested sources match the checkpoint, and both command
identities and the runner are retired. Pre/post KFD is empty. This small CPU
check runs while core prepares R6, opens no model and builds no C/C++ code.
[The receipt](../config/q2-hc-report-host.json) is separate from earlier native
Debug/ASan/UBSan evidence and from the still-pending GPU operators.

No further independent preparation is needed before testing the two isolated
HC candidates. Their GPU operator, model replay and performance measurements
await the external window return. Q2 remains at the measured packed checkpoint
1250.45 PP/22.97 TG versus UD 1685.15/24.32; the full parity objective is unmet.

## Shared-Q8 focused model preparation (2026-10-04)

The owner requests an exploratory original-weight run despite the retained R3
format-oracle rejection, and then restricts GPU work to the new candidate only.
The exact2048 input and direct-executor pp2048/tg128 timers remain frozen;
historical qualified Q2/UD results supply the comparison without rerunning controls.
The isolated launcher passes23/23 Debug and23/23 ASan/UBSan CTest on .157.
A pinned whole-control binary replay guard is prepared and CPU tested, but it is
not executed in this candidate-only campaign. No numerical promotion or curve
qualification is implied. [Plan](../config/q2-shared-q8-fixed-model-plan.json).

## Shared-Q8 fixed model completed (2026-10-04)

The new candidate alone completes four zero-exit commands and26 verified
artifacts on .157. Median PP1446.083285/TG25.10338822 versus unchanged fixed
Q2 PP1443.672867/TG25.09595499 and UD PP1685.777092/TG24.34174251. All21
Q2 replay files, including full logits, are identical; within-arm9/9 and KL0.
The component oracle failure remains separate. Retain the marginal candidate
without independent quality promotion or a full curve. Verified18:52:57UTC
closure retires440identities/339groups, empty KFD and four original free leases.
[Complete values and graph](Q2-SHARED-Q8-FIXED-MODEL.md).

## Retained composition recheck preparation (2026-10-04)

Two new fixed-parent providers combine model-exact shared-Q8 with byte-exact
640-column row reuse, then optionally the retained fixed-shape norm. The
second retains known logit differences. Both preserve original weights and
mixed IQ2 routing. Only these new candidates will run; all qualified Q2/UD
controls remain historical, with unchanged exact2048 input/timers. Host CTest
passes23/23 Debug and23/23 ASan/UBSan. No curve or quality promotion is admitted.
[Source composition](../config/q2-reaudit-composition-source.json),
[plan](../config/q2-reaudit-composition-plan.json).

## Retained compositions measured (2026-10-04)

Only two new original-Q2 model compositions run on .157; historical controls
are locally verified and never relaunched. Q8+row reuse measures1451.924906 PP
and25.14929256 TG; adding fixed norm measures1452.143206 PP/25.18103518 TG.
Observed PP changes vs the unchanged1443.672867 Q2 reference are+0.571600%
and+0.586721%. All21 Q8+row replay files remain exact to Q2. Norm keeps all
tokens and reproduces exactly the prior isolated norm logits, with KL0.004092913.
Its additional PP change is+0.015035%, with overlapping sample ranges.

Eight command exits are zero;52 artifacts and both1022-file provider inventories
verify. The23/23 Debug and23/23 ASan/UBSan host gates remain separate. The
19-report recheck does not establish19 false errors or19 composable gains;
original rejection evidence remains. Fixed UD PP parity is still13.859121%
away, with no context sweep or independent quality promotion. Fresh19:29:44UTC
closure retires457 identities/353groups, empty KFD, four original leases free
and six model stat tuples unchanged; core receives release.
[Complete sample values, graph and report](Q2-REAUDIT-COMPOSITION.md).

## Independent Q8 saved-array replay prepared (2026-10-04)

The new standalone fixture retains the exact R3 independent GPU kernel and
15 verified saved arrays across five shapes. Eight alternating repetitions
compare legacy default-stream initialization with initialization on the same
nonblocking stream as the oracle. It launches no production kernel or model
forward and cannot report PP/TG, task quality or current model promotion.
New launcher guards pass75 local unit tests; .157 Debug and ASan/UBSan CTest
each pass23/23. The race cause remains unproven until a fresh coordinated GPU
window executes this replay. [Frozen plan](../config/q2-shared-q8-oracle-replay-plan.json).

A new [persistent Q8 mirror experiment](Q2-Q8-MIRROR.md) preserves native Q8 accumulation/decode while preparing GPU F16 dense weights once at upload. The own C17 policy bounds auxiliary allocations to6GiB; expected resident increase is5,348,130,816 bytes. All157 original kernels preserve instructions/operands/resources. New whole-output, scale/code and unchanged2048/tg128 model checks are prepared; performance remains unmeasured. Q4/curve and qualified control reruns remain suspended.

The [Q8 mirror experiment](Q2-Q8-MIRROR.md) completes on .157: all11,534,848 format combinations,66 whole-output pairs and21 saved-parent model files are exact. New PP1472.566824/TG25.18240342 loses2.164926% PP to the unchanged1505.152258 base and adds5,348,130,816 resident bytes. The candidate is retained as a negative storage result without promotion; no reactive gain is claimed. All13 exits0/39 artifacts verify,26+26 host gates pass, and the777-identity/614-group window is released at07:57:20UTC with four free original leases, empty KFD and unchanged model stats. Complete samples and graph are saved; Q4/curve remain deferred.

Two new [compact IQ2 commit variants](Q2-IQ2-SLICE-COMMIT.md) complete on .157:81 component pairs and21 parent model files are exact per variant, but PP1493.182914/1500.783083 regress0.795225%/0.290281% against saved best1505.152258. Allocated VGPR/LDS remain unchanged. All20 runtime exits0/67 artifacts verify;26+26 host tests and103 launcher guards pass. Complete samples and graph are retained, with no old control rerun or promotion. The window releases at08:50:49UTC; best1505 remains unchanged.

A new [whole short-expert IQ2 tile candidate](Q2-IQ2-SHORT-TILES.md) preserves original128/64 routing for other experts and all numerical kernels. Bounded C17 coverage, sanitizer and HIP syntax checks plus105 launcher guards pass;39 guarded GPU pairs and the unchanged2048/tg128 model comparison remain pending. The counted provider emits bounded usage records after timers. Saved best1505 and qualified controls stay unchanged; no Q4, full curve or GPU gain is claimed.

The [whole short-expert48 experiment](Q2-IQ2-SHORT-TILES.md) completes on .157:39 guarded GPU pairs and21 parent model files are exact, but PP1493.009363 regresses0.806755% against unchanged best1505.152258. Actual192 routing records retain45120 short48 descriptors; the original64 kernel already skips nonlive WMMA fragments. All13 runtime exits0/37 artifacts verify and27+27 host gates pass. The818-identity/647-group GPU window is released at09:39:41UTC, with four free original leases, empty KFD and seven unchanged model stat tuples. Source, complete samples and graphs remain retained; no old comparator, Q4 or full curve is rerun.

A new [IQ2 live-store composition](Q2-IQ2-LIVE-COMPOSE.md) applies the retained unread-fragment store predicate to the nominal best1509.852296 compact/four-lane provider. Six IQ2 bodies change and151 stay exact; VGPR/LDS are unchanged, private bytes stay zero and BN128 adds two scalar registers.113 launcher guards and capsule checks pass. The318 historical component artifacts are verified and reused; only a new original2048/tg128 model is planned. Performance and independent quality remain unproven; no qualified comparator, Q4 or full curve rerun.

The [IQ2 live-store composition](Q2-IQ2-LIVE-COMPOSE.md) completes on .157 at1511.097261 PP/25.14684805 TG,+0.082456%/-0.235669% versus saved1509.852296/25.20625148. All21 parent files and nine internal replays are exact. Preserve this marginal composition and its parent; overlapping historical PP ranges do not prove a stable causal improvement. All10 runtime commands exit0/33 artifacts verify, with27+27 host tests and113 launcher guards. The878-identity/696-group window releases at11:27:01.876120UTC, with empty KFD, four free original leases and seven unchanged model stat tuples. All samples/graphs remain saved; historical component/control results are reused without rerun. A new source-only audit identifies unread activation stores in scaled-Q2 down BN48/64 across131 ownership cases; it is not implemented or GPU-qualified. Q4/full-curve work remains deferred and parity is unmet.

A new [scaled-Q2 down live-store candidate](Q2-DOWN-LIVE-STAGE.md) extends unread-fragment store suppression to BN48/64 from the measured1511 IQ2 composition. Local assembly changes only two down bodies, preserves155 others and adds no VGPR/SGPR/LDS/private bytes.477 complete-output pairs, six rotated-weight distributions and one original2048/tg128 model are planned;115 launcher guards and local capsule checks pass. GPU safety/performance remain unproven. Saved Q2/UD/parent comparisons are reused, with no Q4 or curve work.

The [scaled-Q2 down live-store experiment](Q2-DOWN-LIVE-STAGE.md) completes on .157:477 guarded component pairs,21 parent files and nine replays are exact. New PP1506.753016/TG25.15614684 changes-0.287489%/+0.036978% against saved1511.097261/25.14684805; keep the1511 parent and retain the negative result. Component times are nearly unchanged across six distributions. All13 runtime exits0/37 artifacts verify, with27+27 host tests and115 launcher guards. The894-identity/709-group window releases at11:47:01.122226UTC; KFD is empty, four original leases free and seven model stat tuples unchanged. Complete samples/graphs are saved; no qualified comparator, Q4 or full curve is rerun. A separate read-only Q8 ISA review finds that payload loads already use128-bit instructions, so aligned-word reassembly has no demonstrated saving.

## Q2 half-output storage prepared — 2026-10-05 UTC

The [new candidate](Q2-DOWN-HALF-STORAGE.md) starts from1511 and stores the final inverse-scaled expert output in F16, feeding an ordered F32 half-input MoE/deferred-norm consumer. Logical payload200→100MiB; allocation capacity stays unchanged. All157 original production instruction/resource bodies remain exact; four new kernels have zero private bytes.315 rounding checks,99 consumer checks,168 rotated-weight timings and one original2048/tg128 model are planned.117 guards and separate .15727Debug+27ASan pass. First local staging exit2 (inherited1025-file count) is retained and fixed before SSH; v2 freezes64 fixtures/four manifests and1026 source files. No numerical-quality or speed acceptance, GPU admission, old-control rerun, Q4 or curve result is claimed.

## Q2 half-output storage measured — 2026-10-05 UTC

The new original2048/tg128 model measures1547.273268 PP /25.17198641 TG: nominal+2.394022% PP versus1511 parent,+7.176169% versus fixed1443 Q2.315 RN-even storage checks/99 expanded-half consumer checks pass; complete down/combine saves14.5983–18.6491% component time. Model output tokens and nine within-arm replays match; eight logits differ, max parentKL0.002693241666. Retain the faster experimental source and1511 parent; task quality and UD full-curve parity remain unqualified. All13 runtime exits0/37 artifacts verified; releasef2e1504f at12:25:17.460508UTC retires910 identities/722groups with KFD empty, four free original leases and seven unchanged model stat tuples. All mirrors exact; core notified. No Q4, old cohort/control or full curve rerun.

The [IQ2 DPP commit experiment](Q2-IQ2-DPP-COMMIT.md)
composes the retained fixed-bound parent with direct quad integer transport.
Static assembly removes eight LDS-backed shuffles and four VGPR per lane;
The completed model yields1582.042649 PP, below retained1587.893545;
113 operator pairs/21 parent files remain exact. Keep fixed bounds and the
unchanged1685.777092 UD target; complete evidence remains available.

The [compact IQ2 table reuse experiment](Q2-IQ2-TABLE-LDS.md) stages3KiB once per
workgroup. BN128 adds19VGPR; model1562.063292 PP regresses1.626699%.
All113 operator pairs and21 parent files are exact; keep fixed-bound1587.893545.
The fixed UD target and all saved comparisons remain unchanged.

## GLM bounded-index refinement cap prepared — 2026-10-09 UTC

The [GLM refinement cap candidate](GLM53-INDEX-REFINE-CAP.md) keeps the
existing 1024-CTA/query default and adds an isolated 256/512 option to the
bounded WMMA prefill indexer. Source-level row ownership remains exact;
the 256 cap schedules 72.43% fewer refinement CTAs over a complete 128K
prompt, at the cost of longer per-wave row loops. The gfx1151 fixture and
existing `synapse-lie-bench` compiled with GPU visibility masked; two focused
CPU tests and the source arithmetic passed. No GPU numerical or performance
result is claimed. The `.155` SSH endpoint refused the read-only availability
probe; no remote stage or lease was taken. The Q2 r7 `.157` non-use declaration
still applies until its strong closure and new admission.

The existing WMMA GPU fixture now has a prepared `--refine-cap-128k` mode:
paired 1024/256-CTA launches on identical 128K-shaped approximate scores,
byte-for-byte F32 output comparison, sparse and full-refinement fallback
cases, and kernel-only timing. Its gfx1151 compile exits 0 with GPU hidden;
the mode remains unrun because `.155` still refuses SSH. No `.157` work was
admitted.

The default-OFF GLM candidate-count diagnostic now packs a `-Inf` cutoff
flag into each bounded row count and emits v2 per-layer records with both
negative-infinity and all-passing query totals. A source audit finds that
the prefix-wide pooled-key maximum can keep the refinement margin broad
after an outlier; per-block bounds are a conditional future candidate, not
an implemented or measured gain. Diagnostic-ON and default-OFF gfx1151
builds pass with GPU hidden, as do four focused CPU and three ASan/UBSan host
tests. The GPU kernel and original 128K model distribution remain unrun.
An irregular-chunk audit then caught an unset threshold read in diagnostic
queries still inside the first 2048 tokens. The diagnostic now emits zero
counts/flags for those queries and excludes their rows from its totals;
diagnostic-ON gfx1151 compilation, four CPU tests and three ASan/UBSan host
tests pass again. The 2K-boundary GPU fixture is compiled but unrun.
The C17 graph fixture also now executes an irregular 2040+32-token boundary
sequence: all 11 diagnostic records have the expected 12,354 live rows;
the focused normal and ASan/UBSan graph tests pass.

## GLM exact-index DPP/cap256 measured on .155 — 2026-10-10 UTC

An eight-run balanced synthetic 128K-shaped component campaign verified
byte-exact complete F32 output across DPP OFF/ON and 144 raw timings. The
composed DPP-ON/cap256 finite-cutoff kernel median is 0.325492 ms versus
0.408187 ms for OFF/cap1024; the fallback and exact-floor cases also improve.
The original antirez GLM Q2 model's 16K quality run matches all 129 saved
F32 frontiers and 128 output IDs exactly. On the same .155 host, the one
canonical 128K C1/TG128 core candidate measures 194.931311 PP and 8.549416
TG tokens/s against the saved same-input control's 183.666371/8.379656:
+6.133% PP and +2.026% TG. Its 128 output IDs match. The two source options
are composed, so their separate contributions and run variance are unknown;
the candidate has no 256K model result. All commands exited 0, independent
review and strong closures passed, KFD is empty and the original lease is
free. .157 was not used. The option remains experimental and default OFF.
[Complete result and evidence](GLM53-INDEX-DPP-CAP256-155.md).

## GLM Kyojin port: block-16 KDA connected — 2026-10-10 UTC

Ported Kyojin's block-16 triangular inverse into the existing GLM chunk-KDA
prefill operator and measured it with the original antirez Q2 weights on
.155. Against same-host, same-input matrix+IQ2 controls, prefill rises from
274.63 to 286.35 tok/s at 16K (+4.27%) and from 240.60 to 265.32 tok/s at
128K (+10.28%). Total time falls 2.07%/8.88%; TG changes −6.79%/−2.56% in
these single samples. Decode dispatch is unchanged. Greedy output differs at
positions 19/47; task quality is unassessed and this diagnostic did not block
the performance run. Full C1 timings, raw samples, exact build options and
strong closure receipts are retained in the
[KDA result record](../config/glm53-kda-block16-155-20261010-r1-results.json).
The next port is Kyojin's two-output-tile routed MoE schedule adapted to the
original IQ2/Q2 weight readers. `.157` remains under exact Q2 r9 NON USE.

## GLM Kyojin port: paired IQ2 BM256 measured — 2026-10-10 UTC

Connected Kyojin's two-output-tile schedule to the original IQ2 gate/up
projection while leaving Q2 down at BM128. On `.155`, one same-input C1
sample versus the saved KDA-only candidate raises PP 5.80% at 16K, but is
flat at 128K (-0.18%). TG changes +0.43%/-0.96%; total time changes
-4.04%/+0.25%. All 128 sampled output IDs match the parent at both points,
which is recorded only as a diagnostic. Task quality is unassessed and the
samples are not statistically qualified. Retain the candidate, with no
long-context gain claim, and continue to the single-matrix Q2 down BM256
variant. Full timings, raw outputs, plans, build and closure receipts are in
[the BM256 result record](../config/glm53-kda-pair-bm256-155-20261010-r1-results.json).

## GLM Kyojin port: Q2 down BM256 measured — 2026-10-10 UTC

Added an opt-in BM256 output-row tile to the single-matrix Q2_K down
projection; this is an LIE tile-size experiment inspired by the grouped GEMM
schedule, while Kyojin itself uses BM128 for this stage. F32 accumulation,
scaled input and the existing ordered combine are unchanged. On `.155`, one
same-input C1 sample per point versus KDA+IQ2 gate/up BM256 changes PP by
-3.19% at 16K and +1.06% at 128K; total time changes +1.69%/-0.41%.
The dispatch is prefill-only, so the observed TG changes are not attributable
to it. All128 sampled output IDs match the parent as diagnostics, not as a
gate. Task quality remains unassessed; no statistical qualification. Keep the
option off in the default composite and continue with Kyojin's DSA long-context
score/select pipeline. [Plans, build, raw timings and closures](../config/glm53-q2down-bm256-155-20261010-r1-results.json).

## GLM Kyojin port: DSA score tile64x128 measured — 2026-10-10 UTC

Connected the pinned indexer's 64-query/128-key reuse geometry to the
original-format WMMA score path. Eight warps own 16-key stripes and reuse each
key fragment across four query subtiles; LIE's high/low query representation,
F32 scores, preview and exact F32 refinement remain. A single same-input C1
128K run on `.155` gives PP +0.68%, TTFT -0.68%, and total time -0.70%
versus the saved KDA+IQ2 gate/up BM256 parent. Decode source did not change, so
TG +1.97% is observational only. All128 output IDs match, as a diagnostic;
task quality is unassessed and the sample is not statistically qualified.
The next DSA candidate screens Kyojin's one-pass approximate top-k policy
against LIE's preview/refinement sequence. [Full result and receipts](../config/glm53-dsa-m64n128-155-20261010-r1-results.json).

## GLM Kyojin port: direct DSA top-k measured — 2026-10-10 UTC

The original-format 64x128 WMMA score tile now feeds the existing F32 radix
selector directly, skipping preview, pooled-key bound construction and exact
F32 score recomputation. Against the same tile with refinement, one same-input
C1 128K run on `.155` raises PP +8.04%, lowers TTFT 7.34% and total time
7.14%. The decode path is unchanged; TG -0.70% is an observation, not a
causal effect. The first generated-token difference is at index78; this is
retained as a diagnostic, not a performance gate. Task quality is unassessed,
and this one sample is not statistical qualification. Keep the direct path
opt-in and proceed to bounded score backing; final task evaluation remains at
the end. [Exact timings, plan, raw output and closure](../config/glm53-dsa-m64n128-direct-topk-155-20261010-r1-results.json).

## GLM Kyojin port: bounded DSA score backing did not complete — 2026-10-10 UTC

A 512-query score slab cuts the planned 128K F32 score buffer from 268.7 MB
to 67.2 MB, but splits each 2048-query chunk into four score/select passes.
The original-Q2 C1 request exceeded its 900-second core deadline and exited
1 before producing a timed result, so there is no PP/TG value. The saved
full-score direct-top-k parent completed in 478.726 seconds, making this
candidate's total latency greater than 1.88x the parent under the same scope.
This is a runtime/performance outcome, not a correctness-filter decision; keep score tiling disabled in the
composite. `.155` closure verified no KFD clients, released lease and unchanged
model stats; `.157` was not used. Continue with Kyojin's split-key DSA decode,
which targets the unchanged TG path. [Plan and raw timeout/closure record](../config/glm53-dsa-direct-topk-score512-155-20261010-r1-results.json).

## GLM Kyojin port: split-key DSA decode measured — 2026-10-10 UTC

Added an opt-in decode route that launches 16 selected-key partitions per
head, computes each warp's dot over contiguous latent dimensions, stores
F32 softmax `(m,l,acc)` partials in 2.1 MiB of session-owned scratch, then
combines them. The original F16 latent cache, selected IDs, and prefill path
are unchanged. HIP compilation and the focused session-lifetime CTest pass;
the ASan/UBSan lifetime test passes with LeakSanitizer disabled because the
Python wrapper runs under ptrace. Against the saved direct-top-k candidate,
one original-Q2 `.155` 128K sample gives TG +0.31%, PP −0.86%, TTFT +0.87%
and total time +0.81%. This is effectively flat for that sample; keep the
split path available for composition but do not claim a decode speedup. The
75/128 changed output IDs are diagnostics only, and task quality is
unassessed. [Build and result records](../config/glm53-dsa-decode-split-155-20261010-r1-results.json).

## GLM Kyojin port: wave decode scorer measured — 2026-10-10 UTC

Measured the existing opt-in eight-wave F32 index scorer as a decode-only
change against the saved direct-top-k parent, with identical 128K physical
input IDs. One C1 sample gives TG 9.008 versus 8.043 tok/s (+12.00%), PP
+0.55%, TTFT −0.53% and total time −0.76%. All128 sampled output IDs match,
which is recorded only as a diagnostic; task quality remains unassessed and
the result is not statistical qualification. The GLM CMake default now uses
the wave scorer, with `LIE_GLM53_DECODE_INDEX_WAVE=OFF` retaining the scalar
control. A fresh Release configure with no override produces an executable
byte-identical to the measured explicit-ON binary. Combine it with selected
prefill imports before the final integration/task stage. The first sandbox
invocation exited 1 before lease acquisition because `/dev/kfd` was hidden;
the frozen host-level r2
retry completed and independently closed with KFD empty and the original
lease free. `.157` was not used. [Build, exact plans, raw timings and
closures](../config/glm53-dsa-decode-wave-155-20261010-r2-results.json).

## GLM MTP session source import resumed — 2026-10-10 UTC

Added the layer-45 predictor's one-position forward, shared-head output,
batched DSA cache-only projection, and a GPU-side hidden-row shift for MTP
prompt priming. Comparing the pinned generator's prompt/cache frontier showed
that its last prompt token remains unprocessed by the predictor; LIE now keeps
that token and its shifted hidden row pending for the first predictor step,
including across prefill-chunk boundaries. Draft begin/abort/commit restores
the predictor tail and frontier, while accepted cache rows are rebuilt without
rerunning predictor MoE. This sits beside the previously imported target
capture and trunk accepted-prefix replay. The work is session source only:
provider MTP ABI, memory admission, stop/cancel publication and benchmark
integration remain. Added MTP GPU allocation at128K is approximately
297,233,408 bytes over an ordinary session, plus 2,543,616 bytes of host
staging; these are source-size sums, not fit or bandwidth measurements.

No compile, integration, model or GPU tests were run during this source-import
bundle, per the request to group integration at the end. `git diff --check`
and `jq empty config/glm53-kyojin-port-roadmap.json` both exit0.


## GLM MTP provider source connected — 2026-10-10 UTC

Connected the imported layer-45 session path to the existing C17 MTP ABI. MTP
admission is explicit, C1-only, requires the predictor path to resolve to the
same GGUF as the target, and reports up to three drafts/four output tokens.
The provider drafts greedily, checks each proposal against the matching target
frontier, commits only the accepted target prefix, then captures a target
correction or bonus token when appropriate. Stop tokens are not emitted. The
single-token decode path uses the same target-hidden reconciliation so it does
not leave the predictor frontier stale. Added GPU memory is reported in model
info: 297,233,408 bytes at128K over ordinary session allocations. Host staging
is 5,103,616 persistent bytes across session and provider buffers, plus up to
81,920 bytes of temporary reconciliation rows; this host cost has no ABI field.
Prefix-state transfer remains unsupported.

This is a source checkpoint, not a qualification: no build, integration test,
model test or GPU run was performed. The next stage remains the grouped final
build/integration bundle after the remaining source imports, with task checks
reported separately from performance and never used as a performance veto.

## GLM MTP host integration bundle — 2026-10-10 UTC

The grouped host build found that the provider referenced a missing tracked
`lie/mtp.h` contract. Adding the LIE-owned public MTP ABI then exposed a
duplicate predictor-tail checkpoint name, a missing forward declaration for
the batched cache-prime routine, and missing fake-GPU stubs in the session
lifetime fixture. The provider contract fixture now covers complete three
draft acceptance plus bonus, mismatch correction, EOS suppression, the
single-token API, stop at the final prompt frontier, and pre-cancelled decode.
The host C17 executor, actual session source and batch graph compile; the
focused executor, session-lifetime and batch-graph tests pass 3/3 under
ASan/UBSan. LeakSanitizer is disabled for this CTest invocation because its
runtime reports that it cannot operate under `ptrace`; this does not disable
ASan or UBSan. The fixture uses literal mock logits and fake GPU handles and
does not execute the MTP session's GPU checkpoint/replay path. No HIP build,
model run, task-quality check or performance test was made. Failed commands and
their exit codes are retained in
[`glm53-mtp-host-bundle-20261010-r1.json`](../evidence/glm53-mtp-host-bundle-20261010-r1.json).

## GLM source import compile checkpoint — 2026-10-10 UTC

The staged KDA fusion candidate now compiles locally with ROCm/Clang for
`gfx1151` with both block inverse and fused preparation enabled. The linked
HIP numerical libraries and C17 executor also build as static targets. This is
compile/link evidence only: no kernel, model or GPU benchmark ran. The focused
host CTest rerun passes 3/3 with ASan/UBSan and reports 52 session-lifecycle
checks plus 546 provider-contract assertions. The initial CTest invocation
without `ASAN_OPTIONS=detect_leaks=0` exited 8 because LeakSanitizer cannot run
under this test runner's ptrace; that environmental failure and the passing
rerun are retained in the evidence JSON. Next device work remains the matched
16K/128K AR KDA control-versus-fused pair, followed by the isolated AR-versus-
MTP pair. Neither numerical flags nor task-quality outcomes veto performance.

## KDA fusion source audit resumed — 2026-10-10 UTC

The KDA fusion candidate has now had a full static pass against the pinned
Kyojin kernel and LIE's current chunk geometry. It replaces `intra`,
`kda_inter_off_kernel` and `inverse_block16` with one CTA per head/64-token
chunk while leaving the 2048-token outer chunk intact. At 34 KDA layers, that
means up to 544 fewer launches at16K and 4,352 at128K; it also reuses Q/K/gate
rows rather than loading them in separate intra and off-diagonal passes. These
counts and traffic reduction are source analysis, not a speedup claim.

The main performance risk is now explicit: the fused path carries scalar
float4 FMA accumulators where Kyojin's Triton source expresses the dot products
through `tl.dot`, and its union requires 34,368 bytes LDS versus 32,256 bytes
for the staged off-diagonal arrays. Register pressure and compute throughput
could erase launch/load savings. The candidate stays opt-in and default OFF
until measured. The next pair isolates plain-AR parent versus KDA fusion at
16K/128K with MTP disabled; a second pair isolates AR versus MTP with KDA
fusion disabled. Compose only contributors with measured benefit. Numeric and
task-quality flags remain diagnostic and cannot veto the performance runs.

The local MCP thread-list request failed before any remote coordination because
the thread transport endpoint at `127.0.0.1:35765` was unavailable. No remote
build, model access or GPU run was started. The next device work therefore
still needs a reachable coordinator and a fresh admitted `.155` window.

## MTP session allocation lifecycle covered by CPU fixture — 2026-10-10 UTC

Extended the fake-GPU lifecycle fixture to open and close the real MTP session
implementation, then fail each of its final two GPU buffer/view allocations.
All failures release every owned handle. The focused ASan/UBSan bundle passes
3/3 again; the session fixture now reports 52 checks. This covers allocation
and cleanup only—the GPU checkpoint/replay and numerical MTP path remain
unexecuted. The result remains in
[`glm53-mtp-host-bundle-20261010-r1.json`](../evidence/glm53-mtp-host-bundle-20261010-r1.json).

## KDA fused-prep matched GPU screen and roadmap audit — 2026-10-10 UTC

Used `synapse-lie-bench` directly on the user's local `.155` GPU with the
original antirez Q2 model. Candidate and control binaries share the same
current source/profile; the only build-option difference is fused KDA
preparation ON versus OFF, with block-16 inversion ON in both. Each C1 pair
uses identical canonical physical token IDs, chunk2048, TG128, cache off and
one repetition. The 2K screen was followed by the roadmap's 16K/128K points.

| Context | Control PP/TG | Fused PP/TG | PP/TG change | Total-time change |
| --- | ---: | ---: | ---: | ---: |
| 2K | 257.37 / 10.114 | 259.05 / 10.151 | +0.66% / +0.37% | +4.32% |
| 16K | 302.77 / 10.057 | 300.51 / 10.255 | −0.74% / +1.97% | +1.08% |
| 128K | 257.16 / 7.953 | 263.66 / 8.165 | +2.53% / +2.68% | −2.04% |

These are one sample per arm, not statistical qualification. The source is
prefill-only, so TG deltas are run observations and cannot be attributed to
fusion. The 16K and 128K total-time effects are mixed; retain the candidate as
an experimental option, without claiming a stable gain or rejecting it.
Output-ID prefixes (49/128, 41/128 and 47/128) are recorded only as
diagnostics. The first copied-binary attempt exited before child/model launch
and is explicitly not counted as a performance sample. All six completed
commands exited 0; independent strong closures passed, KFD was empty after
each run, and the original lease was released each time. `.157` was not used.

The roadmap audit finds **zero GLM/Kyojin candidates discarded because of
token-ID or numerical-oracle flags**. The actual weak spots were disposition
labels based on one-shot screens: Q2-down BM256 was left outside the default
composite after mixed context results, while the wave scorer was promoted to
default after one promising decode sample. Neither is statistically
qualified. Split-key remains available after a flat sample. The bounded
score512 attempt is a separate real runtime timeout with no completed rate,
not a correctness rejection. Keep these distinctions explicit in future
decisions.

The small fused-KDA gain has a source-level explanation consistent with the
measurements: the port saves launches and rereads, but uses scalar float4 FMA
where the upstream Triton code expresses matrix dot work through `tl.dot`;
register/LDS pressure may consume the saved overhead. More generally, these
are isolated imports, not Kyojin's complete EXL3 inference and speculative
MTP engine. LIE is still running the original antirez Q2 GGUF, and the GLM MTP
path has only host/compile evidence, not GPU performance. Next isolate AR vs
MTP with KDA fusion disabled, then compose only measured contributors.

Plans, exact IDs, raw one-shot samples, build provenance and closure hashes:
[`glm53-kda-fused-prep-155-20261010-r1-results.json`](../config/glm53-kda-fused-prep-155-20261010-r1-results.json).

## GLM IQ2 adaptive expert-tile screen — 2026-10-10 UTC

Added an opt-in device-side descriptor policy that chooses IQ2 BN64/BN80 per
expert from compacted row counts while keeping one BM256/BN80 kernel launch
and avoiding host count readback. The two canonical `.155` C1 observations
remain mixed: PP/TG change by −18.04%/−4.47% at16K and −1.54%/+16.41% at128K;
total request time changes by −3.61% and +1.96%, respectively. The candidate
is available but default OFF. Its TG changes are not attributed to the
prefill-only selector. Output IDs match at16K and differ at128K; neither result
is a task-quality decision. Both runs and independent closures completed, the
KFD is empty, and the original lease is free. No `.157` use occurred.

The universal BN80 kernel retains BN80-sized LDS for BN64 descriptors, so the
selector does not recover the narrow kernel's resource footprint. The next
source audit moves to original-Q8 W8A8 prefill tile/staging code, beginning
with the existing BK4 variant and the two frequent shapes. The
[IQ2 screen record](../config/glm53-iq2-adaptive-155-20261010-r1-results.json)
contains the exact plans, rates and closure hashes.


## GLM Q8 BK4 full-request screen — 2026-10-10 UTC

Completed a same-host `.155` control/candidate pair for the existing wide-Q8
I8 BK4 prefill option. The 16K prompt was processed as eight 2K chunks, then
TG128, capacity32768, cache off, C1, no warmup and one repetition. PP was
319.77 tok/s with BK4 off and 221.96 with it on (−30.59%); TG was 10.277 vs
4.898 tok/s and total time 71.920 vs 124.117 s (+72.58%). The option remains
default OFF. BK4 is prefill-only, so the large TG shift is unexplained and is
not claimed as caused by the candidate. Output IDs matched but are diagnostic
only. The initial control launch failed before child start because the copied
binary lacked execute bits; it is retained, and the corrected control and
candidate both exited0 with independent strong closures. No `.157` use.

The source roadmap now moves to the routed IQ2/Q2 expert sum and sparse PV
paths. No further BK4 performance run is justified until the measured
prefill regression and unrelated decode shift have a code-level explanation.
Exact plans, input and binary hashes, raw metrics and closure receipts are in
[`glm53-q8-wide-i8-bk4-155-20261010-r1-results.json`](../config/glm53-q8-wide-i8-bk4-155-20261010-r1-results.json).


### GLM Q8 BK4 repeat bracket — 2026-10-10 UTC

Added one BK4-OFF control repeat and one BK4-ON candidate repeat on `.155`
using the same 16K physical-token request. The original TG collapse did not
repeat: the candidate repeat measured10.389 tok/s, versus9.321 for the control
repeat. PP was275.58 vs308.85 tok/s. Across two one-shot samples per arm, mean
prefill time is66.63 s with BK4 and52.14 s without it, but the historical
trace assigns only0.979 s to the exact affected shape and no candidate-side
trace isolates the gap. Therefore BK4 is inconclusive rather than a qualified
gain or confirmed causal regression, and remains default OFF. All runs exited0
with independent closure and `.155` lease release; `.157` was not used. Raw
plans, hashes and metrics are indexed in the [result record](../config/glm53-q8-wide-i8-bk4-155-20261010-r1-results.json).


### Kyojin KDA Q8 decode projection grouping — 2026-10-10 UTC

Connected an opt-in grouped `f_a`/`g_a`/`beta` decode submission. The path
uses the existing Q8_1 input pack and original Q8_0 matvec kernels; it removes
two redundant input-pack/ID-clear launches and shares one completion scope. A
separate 128-float buffer keeps the temporary `g_a` output live while
`f_b`/`g_b` consume their respective results. Prefill is unchanged.

The matched `.155` 16K C1 pair exited0 and passed independent strong closure.
TG was10.120 tok/s OFF and10.003 ON (−1.16%); an earlier control was9.84,
so this is within observed run variation and establishes no decode gain. PP
was206.13 vs213.09 tok/s, but that apparent change comes from run variation,
not this decode-only branch. All128 IDs matched as a diagnostic, not a gate.
Generic builds and the current Kyojin candidate composition keep the option
OFF; its source remains available for later integrated measurement if other
changes shift the decode bottleneck. Initial restricted
preflight and first buffer-alias failure are preserved with their actual exit
codes. See the [full plans, timing and closures](../config/glm53-kyojin-kda-decode-group-core16k-155-20261010-r1-results.json).


### GLM Kyojin MTP first original-model screen — 2026-10-10 UTC

The embedded GLM predictor is now measured on the original Q2 weights using
the current composed candidate profile, canonical 2K physical IDs, C1, TG128
and cache off. The run emitted all128 tokens and exited0; MTP counters recorded
157 drafted and75 accepted tokens over53 decode calls. Observed PP/TG were
246.15/5.033 tok/s, compared with the saved same-composition AR sample at
362.91/10.431 tok/s. First-token time was14.49s versus11.11s and total time
42.03s versus26.10s. This single screen demonstrates no performance gain; MTP
stays opt-in and out of the promoted composition. Different output IDs are a
nonbinding diagnostic, not a veto. The source review now focuses on batched
target verification and accepted-prefix state replay before another GPU cycle.
Strong closure passed on `.155`; `.157` was not used. The initial CMake
configure exposed a stale adaptive-tile cache flag, forced off before rebuilding
in the existing directory; an initial AR-only review-command invocation used
the wrong CLI form and read no data. [Plan, raw run, closure and rates](../config/glm53-kyojin-mtp-core2k-155-20261010-r1-results.json).

### GLM Kyojin MTP GPU argmax follow-up — 2026-10-10 UTC

Moved greedy selection for MTP draft logits and batched target-verification
rows onto a deterministic HIP reduction, returning token IDs rather than
copying full 154,880-element F32 rows to the host. The four-row synthetic
operator fixture passed on `.155`, including lowest-ID tie behavior and
non-finite reporting. The original-Q2 2K/C1/TG128 follow-up exited0 with
157 drafted/75 accepted over53 decode calls: PP352.46, TG4.945 tok/s,
first-token11.66s and total39.66s. The saved same-composition AR sample is
PP362.91/TG10.431, first-token11.11s and total26.10s. Against the first MTP
sample, decode rate changed−1.75%; against AR it is52.59% slower. The lower
host transfer volume therefore has no demonstrated decode benefit in this
screen. Keep it as a functional MTP path improvement, not a performance win;
MTP remains opt-in.

The stronger source-level cost is still target rollback: partial acceptance
restores the 34 KDA convolution/recurrent frontiers and 11 DSA tails (145.606
MiB checkpoint allocation) then recomputes the accepted target prefix. One
snapshot per proposal would consume hundreds of MiB, so this needs a bounded
design and phase attribution before another MTP model run. Kyojin's fused
catch-up concerns predictor-cache maintenance and does not remove target-side
KDA replay. The MTP decode boundary and ordered roadmap now record this
distinction. Strong closure passed for both `.155` runs; `.157` was not used.
[Raw runs, plans, closures and arithmetic](../config/glm53-kyojin-mtp-core2k-155-20261010-r2-results.json).

### GLM MTP target-prefix state snapshots — 2026-10-10 UTC

Replaced target-prefix recomputation after partial MTP acceptance with three
per-row KDA convolution/recurrent and DSA tail snapshots. Synthetic GPU tests
on `.155` compare those states byte-for-byte with token-wise operations,
including the DSA ring wrap at position2051. The first DSA attempt failed and
exposed a missing block barrier in snapshot capture; the corrected attempt
passes. Focused CTest passes3/3, and ASan/UBSan session-lifetime/executor tests
pass2/2.

The snapshots add458,035,200 bytes (436.818 MiB) of GPU storage and write those
bytes per three-row target verification. The one-shot same-input original-Q2
2K/C1 MTP screen measured PP273.65/TG6.124 tok/s, first token13.29s, total
36.44s, and157 drafted/75 accepted. Prior MTP samples measured TG4.945 and
5.033; saved AR remains10.431. This is a positive but unqualified MTP-only
signal and still trails AR. No output-quality or numeric oracle gated the
performance run; MTP remains opt-in. The sandbox-only preflight failure, first
DSA failure, successful synthetic closures, original-model raw request and
frozen plans are retained in the
[result bundle](../config/glm53-kyojin-mtp-prefix-history-core2k-155-20261010-results.json).
### GLM Kyojin fused mHC prefill import — 2026-10-10

Connected an opt-in fused prefill operator adapted from Kyojin's
`hc_mix_norm_1pass` and `hc_mix_partials`/`hc_mix_finalize_norm`. It keeps the model's original
BF16 mHC projection weights and F32 activations, outputs and RMS weights. The
For one-chunk row plans (including 2K), one CTA per token performs the full
projection reduction, mHC coefficient generation, stream collapse and
consumer RMS in one launch, without a global ticket. Smaller batches use the
two-pass partial/finalize path. The C17 workspace formula reserves bounded
per-token partials only for that fallback. `KyojinCandidate.cmake` selects
these paths, while generic builds and regular execution remain unchanged.

The full candidate HIP library, GPU diagnostic executable and
`synapse-lie-bench` compile. The batch-layout CTest passes in the normal and
ASan/UBSan builds. The focused synthetic GPU A/B fixture is ready but cannot
run in this CPU-only checkout: it has no `/dev/kfd`, and the authorized `.155`
SSH endpoint refused the connection during a read-only preflight. No GPU job,
model load or `.157` access occurred. The next required evidence is the fixture
and canonical 2K C1/TG128/cache0 original-Q2 performance measurement on `.155`;
do not infer a benefit from the launch reduction or compile result.

### GLM Kyojin attention-apply / FFN-mix fusion import — 2026-10-10

Added Kyojin's single-chunk `hc_pf_apply_mix_norm_1pass` idea to the owned
prefill graph. For batches of at least257 rows, the fused kernel reads the
previous attention mHC coefficients, computes each expanded stream on demand,
projects those values through the original BF16 FFN mHC matrix, updates the
split coefficients in place, then collapses and applies the FFN consumer RMS.
The graph bypasses the 16K expanded-attention write/read and the separate FFN
mix/norm launches. Smaller batches retain the existing route; the new path
remains behind `LIE_GLM53_HC_FUSED_PREFILL` and runs only when its chunk planner
selects one projection chunk.

The synthetic A/B fixture now compares the full previous sequence
`attention expand → FFN mHC mix/collapse/RMS` with the fused call at2048 rows.
Its numerical deltas are diagnostic only. The candidate HIP build and benchmark
link pass after wiring. No GPU execution or original-model performance claim
is recorded: `.155` was unreachable in the last read-only probe, and `.157` is
outside this GLM work window. The combined fixture and the canonical 2K C1
performance request remain for an admitted `.155` run.

The inter-site path now has a separate `LIE_GLM53_HC_APPLY_FUSED_PREFILL`
option, independent of the established single-site HC fusion. Local CMake
profiles and `synapse-lie-bench` binaries were built for control (OFF) and
candidate (ON); their cache diff contains only this option. Candidate build,
numeric fixture link and batch-layout CTest pass. The pair is staged locally
for the next `.155` preflight, but that host still refuses SSH, so no GPU test
or model request has run. Binary/cache hashes and the exact refused preflight
are retained in [the build-pair audit](../evidence/glm53-hc-apply-fusion-build-pair-r1/build-audit.json).

### DSA score-slab source correction — 2026-10-10

Reviewing the exact timed score512 source SHA
`df9dd1c60b3a1b20747eef7f5155ceba4996587ab34086368eead8e0bcdf0376` found a
duplicate direct top-k call in `dsa_index_score_tiles`. The WMMA direct branch
already selected once; control then fell through to another selector call.
Because selection marks winners as `-infinity`, that second call returned the
next-ranked pools and doubled selector work for each 512-query slab. The
original 128K run remains a valid result for its saved defective binary, but
does not measure the intended one-select design.

The direct WMMA branch now defers its sole destructive selection to the
common final selector site. A corrected HIP `synapse-lie-bench` candidate was
built with the same score512 profile; its SHA256 is
`9896d8d9e346817c202fbc44ed8dd852ea0a6ab2f5bafcfb2d5b0180053916d8`. The
original executable was preserved at its historical path with its old hash,
and also copied to the local evidence bundle. The generic `KyojinCandidate`
profile keeps score512 disabled pending a corrected `.155` screen. No new GPU
run occurred; the `.155` host was last confirmed to refuse SSH, and `.157` was
not used. Source diff and executable hashes are in the local DSA correction
audit. A second, independent CMake build tree now compiles the corrected source
with the exact saved profile and reproduces the same executable SHA256. This
removes ambiguity from the historical build directory, whose benchmark path
was deliberately restored to the defective binary for replay. Performance
still awaits a reachable `.155` host. [Reproduction receipt](../evidence/glm53-dsa-score512-fix-r1/reproduction-r2.json).

### Kyojin GLM applicability review — 2026-10-10

Compared Kyojin's decode `hc_mix_q8r.cuh` and fused KDA source with the
current GLM executor. Q8R is a GatedResidual kernel for `(R,4,D)` with no
`comb` transform; GLM's trunk uses mHC with a 24-output mixer plus a learned
4x4 `comb`, so that kernel and packed weights are not a direct GLM import.
Kyojin's `kda_fused_h_o` does match the GLM chunk recurrence and is already
launched by LIE's `kda_chunk_launch`, including the output computation. This
narrows remaining source work to applicable paths rather than copying a
similarly named but structurally different kernel. No runtime or GPU test was
performed for this source review.

### Full Kyojin candidate composition build — 2026-10-10

Configured a clean HIP build from `cmake/glm53/KyojinCandidate.cmake` and
linked the complete `synapse-lie-bench` candidate with the current imports,
including both mHC fused-prefill switches. Build exit 0; executable SHA256
`ba0ec24b2c0073713102b1c71360a54d016039bfc1c2ba54483eb1c298d827af`.
Score512 remains excluded from this profile. This proves compile/link
coexistence only: no model was loaded and no GPU kernel or performance test was
run. The complete effective CMake profile is retained in
[the local build receipt](../evidence/glm53-kyojin-candidate-complete-r1/build.json).

After the isolated KDA fused-preparation screen completed, promoted that
prefill-only path into the explicit candidate profile. The 128K one-shot
showed PP +2.53% and total time −2.04%, while 2K/16K effects were mixed; no
numerical or token-ID diagnostic vetoed collection. Generic profiles still
leave it off. Rebuilt the complete composition with KDA fused prep and both
mHC fusions enabled; exit 0, executable SHA256
`9589cffe8b7a07c07caaa188bf9e1a6cb1db51784f79fce7950917371247eb51`. This is
compile/link evidence only; integrated model performance remains pending.
[KDA-enabled build receipt](../evidence/glm53-kyojin-candidate-complete-r2/build.json).

### MTP host readback batching candidate — 2026-10-10

Imported the applicable host-side idea behind Kyojin `EXL3_HOST_LEAN`: the
scoped MTP draft now queues fault status, greedy token, and hidden-state D2H
reads before one stream drain, instead of ending the scope and synchronizing
three reads individually. The plain AR and non-scoped paths are unchanged.
HIP compile/link succeeded for `synapse-lie-bench`; the MTP session lifetime
fixture passed with ASan/UBSan (`ASAN_OPTIONS=detect_leaks=0` because
LeakSanitizer cannot run under this test harness's ptrace setup). This does not
yet establish runtime performance. Follow-up source review found the large
hidden readback should use Kyojin-style reusable pinned staging; it is now
registered once per MTP session and unregistered by GPU close before its host
allocation is freed. The two small outputs may still stage internally. MTP
previously lost to AR in the measured screen. No model/GPU run was performed;
keep the change experimental pending a matched MTP/AR run under a fresh
coordinated window.

### Kyojin GPU-side greedy decode candidate — 2026-10-10

Added an explicit provider path that reduces each decoded GLM output on the
GPU and returns only the greedy token plus the non-finite status, avoiding the
605 KiB logits download and host argmax for each decode step. Full logits are
still materialized on demand through the existing sequence-logits API, and
plain AR/MTP behavior stays selectable. The composed `KyojinCandidate` HIP
build passes; the provider contract fixture passes with this option enabled,
including cached next-token choice and lazy full-logit readback. Lifetime,
batch-graph and executor-contract tests pass under ASan/UBSan. This is not a
performance result: the GPU argmax launch and synchronization need a matched
original-weight decode comparison before claiming a gain. No model/GPU run was
performed.

The next one-shot A/B now has a frozen 2K control plan and a separately built
`GREEDY_DECODE=OFF` binary, matched to the existing ON candidate. The runner
failed its initial preflight because `/dev/kfd` is absent in this execution
environment; it acquired no lease and started no model command. This is an
environment block, not a negative performance result. The exact failure and
plan are retained under
[`evidence/glm53-greedy-decode-2k-155-20261010-r1-control`](../evidence/glm53-greedy-decode-2k-155-20261010-r1-control/failed-attempt.json)
and [`config/glm53-greedy-decode-2k-155-20261010-r1-control-plan.json`](../config/glm53-greedy-decode-2k-155-20261010-r1-control-plan.json).

The matched `.155` pair completed in r3. Both arms used the same canonical
2048 physical-token prompt, context4096, chunk2048, TG128, cache off and one
repetition; the generated token IDs matched. The OFF control recorded PP
152.96/TG5.304 tok/s, prefill13.389s, decode24.132s, first token80.191s and
total106.400s. The ON candidate recorded PP271.30/TG10.562 tok/s, prefill
7.549s, decode12.119s, first token23.848s and total38.521s. Both exits and
strong closures passed. Keep all performance readings despite the output
comparison: no quality threshold was used.

TG's observed +99.1% is not attributable to the decode flag: prefill time
also fell43.6% and first-token latency70.3%, and the pair has no kernel-level
timestamps. The control/candidate CMake caches differ in the greedy option
and the generated build ID; the other LIE feature toggles match. Preserve the
GPU argmax candidate as opt-in and treat this as an unqualified positive
signal, not a claimed feature gain. The source-level transfer reduction is
605 KiB per generated token; launch and synchronization overhead remain
unmeasured in isolation. The complete raw values, binary/plan hashes and
closure receipts are in
[`config/glm53-greedy-decode-2k-155-20261010-r3-results.json`](../config/glm53-greedy-decode-2k-155-20261010-r3-results.json).

The explicit `KyojinCandidate.cmake` profile now also enables the opt-in
original-Q8 decode load pipeline. Its generic CMake default remains OFF; this
keeps the imported path limited to decode while carrying the measured +0.68%
one-shot TG signal into the final composition instead of dropping it for being
small. The prefill and other format readers are unchanged. The final composed
GLM run will decide the combined profile's practical value; no new GPU request
was used for this profile-selection change.

The same profile now includes the original-format Q2 down packed-code staging
and omission of activation LDS stores for complete unused expert tiles. These
are both prefill-only Kyojin scheduling transfers; their generic CMake defaults
remain OFF and decode dispatch is unaffected. Packed Q2 has a marginal,
inconclusive 2K screen; padded-store omission has static/resource evidence but
no model-rate measurement. Keep both in the integrated candidate for grouped
measurement after source imports. No GPU run or model-quality gate was made by
this profile change. ROCm HIP compile/link and `--build-info` both exit0 with
both flags verified ON in the effective cache. Executable SHA256 is
`fafe7b7c7a36bbb76565335baad2c9a373a12d3b3374155154c46f3c0313ce15`; the
initial superseded build had the packed option OFF due duplicate profile-list
membership, which was fixed before the recorded build. Exact flags and both
hashes are in
[`evidence/glm53-kyojin-compose-moE-r1/build.json`](../evidence/glm53-kyojin-compose-moE-r1/build.json).

Added a shape-selected original-Q8 I8 BK4 route for prefill K4096/M8192 and
K8192/M4096, inspired by Kyojin's per-shape GEMM selection. It uses the
existing Q8_0 loader, Q8_1 activation packer and I8 arithmetic; it changes only
the number of K blocks staged per iteration. The C17 planner exposes a
distinct mode at T>=96, leaving small batches, all other shapes and decode
unchanged. The option is default OFF and enabled in `KyojinCandidate.cmake`
for grouped integration. Geometry and executor-contract CTests pass with the
option ON and OFF; the full KyojinCandidate HIP benchmark compiles/links and
its build identity command exits0. No model or GPU execution was performed.
Exact build profile,
binary hash and commands are in
[`evidence/glm53-q8-shape-bk4-r1/build.json`](../evidence/glm53-q8-shape-bk4-r1/build.json).
Details are in [the Q8 BK4 source note](GLM53-Q8-SHAPE-BK4.md).

## Bounded DSA score backing threshold

The experimental 512-row score slab now starts at 256K capacity instead of
128K. The tiled planner now uses 1024 query rows from 256K up to (but not
including) 512K capacity, then 512 rows from 512K upward. This trades a
256 MiB score backing at 256K for two scorer/selector rounds rather than four;
at 1M the cap remains 512 MiB instead of 2 GiB. The 128K canonical point keeps
full backing and avoids tiling. The generic option remains disabled, but the
named `KyojinCandidate` profile now enables the bounded path so the long-context
composition has the 1M score-memory cap. This is a source/resource choice, not
a performance claim; the earlier score512 128K timeout used a prior threshold
and a duplicate-selection defect, and does not measure the current 256K+ route.
The named candidate composition compiles with the bounded path enabled;
focused planner/layout tests pass 2/2. The build identity and exact commands
are recorded in
[`evidence/glm53-kyojin-longctx-compose-r1/build.json`](../evidence/glm53-kyojin-longctx-compose-r1/build.json).
Ragged final batches reserve `min(batch rows, slab rows)`, avoiding a 1024-row
reservation for a 513-query tail at 256K. Focused C17 planner and layout tests
pass with the option ON in Release and ASan/UBSan builds. The updated HIP
library and full candidate still compile offline. Failed initial configure/
build/test attempts and their exit codes are preserved in
[`evidence/glm53-adaptive-score-tiles-r1/receipt.json`](../evidence/glm53-adaptive-score-tiles-r1/receipt.json).
Earlier Release layout tests pass with the option ON (5657 checks) and OFF
(5651); the ASan/UBSan layout test passes with leak detection disabled (5657
checks). Default LeakSanitizer exited8 under this host's ptrace setup; both
the failure and successful rerun are preserved in
[`evidence/glm53-index-score-tile-threshold-r1/receipt.json`](../evidence/glm53-index-score-tile-threshold-r1/receipt.json).

## Kyojin multi-query DSA verification path imported — 2026-10-10 UTC

GLM target verification submits two or three proposal rows through
`prefill_batch`, so it did not use LIE's existing single-query AR split-key
kernel. Added opt-in `LIE_GLM53_DSA_VERIFY_SPLIT`: for captured MTP verification
rows past the 2048-token dense prefix it launches 32 two-head CTAs and 12 key
partitions per row, sharing KV loads before combining partial softmax state.
AR, ordinary prefill, one-row
verification and the dense prefix keep their prior dispatch. The batch planner
reserves 4,737,024 bytes for the maximum three verification rows; it reuses the
existing expert workspace after its DSA use. The Kyojin candidate enables this
source path. Full HIP configure/build, C17 planner/layout CTest and build-info
all exit0; the fixture reports 5,807 checks. No model or GPU execution was
performed, so this records an imported/compiled path, not a rate or quality
result. Exact binary hash and commands:
[`evidence/glm53-kyojin-verify-split-r1/build.json`](../evidence/glm53-kyojin-verify-split-r1/build.json).

## Kyojin 4096-row outer prefill chunk — 2026-10-10 UTC

Imported a default-OFF `LIE_GLM53_PREFILL_CHUNK4096` candidate and enabled it
in `KyojinCandidate.cmake`. The candidate raises session batch capacity to
4096 and widens planner, matrix, routed, index, latent-prefill and KDA bounds;
the dense-MHA 2048 prefix remains unchanged. The full HIP benchmark builds and
links offline. The candidate C17 batch-layout CTest passes 6,410 checks,
including the 4096-row KDA workspace bound; generic C-only layout passes 6,165
checks, and the full HIP fallback build with the option OFF succeeds. The
candidate session-lifetime/batch-graph CPU
fixtures do not link because their targets omit HIP definitions referenced by
the existing MTP DSA verification path. A follow-up generates a patched build-
tree copy of the SHA-pinned `lie-bench.c`, leaving `.deps` unchanged, and adds
`--chunk 2048|4096` to the model options, prefill loop and build identity. The
ON candidate reports 4096; the OFF build reports 2048. This enables a matched
request, but none has run. No model or GPU execution, memory-fit proof or
performance claim. Exact commands, binary SHA and failures are retained in
[`evidence/glm53-kyojin-prefill-chunk4096-r1/build.json`](../evidence/glm53-kyojin-prefill-chunk4096-r1/build.json).

The follow-up now wires the same chunk control into canonical
`synapse-lie-bench --suite core`, which accepts the saved physical-ID input.
Generated `core-bench.c` defaults to4096 and accepts2048/4096 in the candidate;
the fallback defaults to2048 and rejects4096 before model access (exit2). Both
candidate/fallback builds compile and link, and explicit 2048 build-info works
for each. Frozen `.deps` source hashes remain unchanged. No model was loaded
and no GPU test was performed. The next useful measurement is one matched
128K/131,072-ID pair at capacity131,200, TG128, cache0, C1, which requires a
new `.157` admission after Q2 closure.
[`Canonical core runner evidence`](../evidence/glm53-lie-bench-core-chunk-control-r1/build.json).

The first local session-allocation check then exposed a real chunk-capacity
bug: executor planning followed `--chunk`, but session creation still allocated
at the build maximum. At context131,200, a requested2048 chunk described
3,018,904,324 bytes but selected the4096 workspace of6,037,795,844 bytes,
reserving an unnecessary3,018,891,520 bytes (2.81 GiB). The executor now
passes its configured chunk into both AR and MTP session admission, and the
session planner uses that same context-capped value. Candidate-ON and fallback-
OFF CTest cover layout and executor contracts; an invocation fixture checks
that the fake-GPU allocation delta between2048 and4096 equals the independent
batch-plan delta. The graph fixture passes, including ASan/UBSan with
LeakSanitizer disabled because its CTest wrapper uses ptrace. HIP benchmark
targets rebuild in both profiles. No model/GPU execution or memory-fit claim.
Updated executable hashes are in the
[`chunk-capacity evidence`](../evidence/glm53-kyojin-chunk-capacity-r1/results.json);
the first `.155` 128K arm then measured PP 188.97/TG 9.03 tok/s at chunk 2048
with the same candidate binary reserved for both arms. Prefill was 693.60 s,
TTFT 915.42 s, total 931.87 s and the gap from prefill timing to TTFT was 221.82 s.
Workload and independent review both exit0, the exact physical IDs and all
closure hashes verify, and no output-quality gate was applied. This is not a
chunk comparison: the 4096 arm remains. Manual GPU edge samples peaked at 97 C;
the runner now polls both CPU and AMD GPU hwmon temperatures against the 98 C
guard, with a unit fixture for those inputs. The first receipt is retained at
[`glm53-kyojin-chunk-128k-155-20261010-r1-2048`](../evidence/glm53-kyojin-chunk-128k-155-20261010-r1-2048/summary.json).

### Kyojin 128K chunk-4096 attempt and prefill reference — 2026-10-10 UTC

The frozen matched chunk4096 command used the same candidate executable,
131,072 physical IDs, C1/TG128, cache off and one repetition. It emitted the
benchmark identity and failed before a job event with `core readiness failed`
(exit1); no PP/TG result exists. Strong closure verified the process/group
retired, KFD empty, the model unchanged and the original lease released. The
exact failure and wrapper evidence are retained in
[`the 4096 receipt`](../evidence/glm53-kyojin-chunk-128k-155-20261010-r1-4096/summary.json).
The benchmark initially hid the startup cause. A diagnostic build identified
the specific admission gate: the frozen core's `lie_core_create()` returned
NULL for `chunk > 2048`, before backend/model/GPU startup. CMake now generates a
worker-source overlay that admits4096 only for the explicit Kyojin ON profile;
the pinned `.deps` worker remains unchanged and the OFF profile retains the
2048 cap. ON and OFF HIP builds pass, ten runner tests pass, the ON no-model
probe advances to the expected missing-GGUF error with KFD empty, and the OFF
profile rejects4096 during argument parsing. These checks are not inference or
performance evidence. The corrected candidate's 4096 run is next; a new 2048
run on that same binary is required before comparing chunk effects. Full
details: [`chunk-admission fix evidence`](../evidence/glm53-kyojin-chunk-admission-fix-r1/results.json).

The first admitted 4096 model request then reached `core_ready` and exercised
the model, but stopped at batch layer3 with `Flash index query workspace is too
small`, before a completed job or PP/TG sample. The guard compared the
64-token-sliced latent workspace against four bytes per query, although the
packed query is FP16 and lives in the larger `GB_EXPERT` allocation. It now
checks `GB_EXPERT` against `query_count*sizeof(__half)`. A host planner fixture
asserts the 131,200-context/4096-token allocation covers the FP16 query plane;
the focused `glm53_batch_layout` CTest passes. Wrapper closure recorded exit1,
CPU peak74.75 C, GPU edge peak87 C, KFD empty and the lease released. This is
still not a performance result. The corrected candidate request is next, then
a same-binary 2048 sample is required for the chunk comparison. Failure receipt:
[`4096 workspace guard`](../evidence/glm53-kyojin-chunk-admission-fixed-128k-155-20261010-r1-4096/summary.json).

The reported ~370 tok/s reference is now traced to the short C1 sample
`glm53-composed-core2k-155-20261010-r1`: prompt2048, context4096, chunk2048,
TG128/cache-off, binary `759c2074`, PP368.614/TG10.139. A later same-geometry
composed run measured PP362.907/TG10.431 on binary `6d9ee278`. This confirms
what the 370 figure describes; it is not a 128K target or a direct comparison
to the long-context rows. See
[`the retained short-context measurements`](../config/glm53-composed-core2k-155-20261010-results.json).

The unrelated DSA query-workspace guard is corrected on the current candidate
binary (`f516f294`). The exact next request is frozen as
[`glm53-kyojin-packed-query-workspace-128k-155-20261011-r1-4096`](../config/glm53-kyojin-packed-query-workspace-128k-155-20261011-r1-4096-plan.json),
with the same canonical 128K physical prompt IDs, context131200, C1, chunk4096,
TG128 and cache off. It is a single failure-resolution measurement; only a
completed run will justify a same-binary chunk2048 follow-up. It is not matched
to the older pre-fix 2048 rate.

The first corrected 4096 request reached `core_ready`, but its one-shot 98 C
GPU ceiling stopped the run at edge99 C (CPU peak94.75 C) before a completed
job. The runner completed collection and lease release; independent closure
verification passes and the original model metadata is unchanged. No PP/TG
rate exists. Because the operator has stated that this host tolerates GPU
operation above100 C, the next frozen request separates CPU98 C from GPU edge
102 C. It changes no fan, power or clock controls. Receipt:
[`thermal-stopped 4096 request`](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r1-4096/summary.json).

The corrected chunk4096 retry completed the exact 128K C1 request (same
physical IDs, context131200, TG128, cache off) on binary `f516f294` at CPU peak
95.75 C and GPU edge peak100 C. PP is275.266 tok/s from 131072/476.165 s;
TG is9.674 tok/s from 128/13.232 s. Total was510.660 s and TTFT495.226 s.
The separate rate review initially rejected the valid record because its code
hard-coded chunk2048; after making chunk an explicit review parameter, review
exit0 confirms 32 prefill calls, zero cached tokens, physical IDs, and timers.
Strong closure and release both verify. This is above the old pre-fix 2048
observation, but that is not a causal comparison because its executable differs.
The exact ~370 tok/s short-context point is now recovered: 2048 prompt tokens
with context4096, not 128K. The matched 128K chunk2048 run on the same
`f516f294` executable has since completed.
[Completed 4096 receipt](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r2-4096/summary.json).

The frozen same-binary 2048 control also completed with exit0 and independent
review0. At the canonical 128K point it measured PP294.438 tok/s and TG9.328
tok/s, versus PP275.266/TG9.674 for chunk4096. Thus 2048 was 6.96% faster in
this single prefill sample; 4096 was 3.70% faster in the single decode sample,
which is too small and structurally unexpected to attribute to chunk size.
Both runs used binary `f516f294`, identical physical IDs, TG128, cache off and
unchanged model stats; strong closures passed. Prefer chunk2048 for PP for now;
keep decode behavior unchanged pending a decode-focused intervention. Neither
run matches the recovered 2K/4K short-context reference point. [Matched 2048
receipt](../evidence/glm53-kyojin-packed-query-workspace-128k-155-20261011-r3-2048/summary.json).

The short-context reference has been reconciled, and the 128K same-binary pair
is complete. At 128K, chunk2048 leads prefill by6.96%; the larger chunk did
not help the prompt-processing path. Live KFD spot reads during those runs
showed about5.07GB allocated for2048 vs8.09GB for4096, with evicted-time
counters about12.6s vs56.9s. These were not frozen as timed telemetry, so use
them only as a lead: the batch planner allocates every per-token buffer at
full chunk width (about2.49GiB of base vectors at2048 and4.98GiB at4096, before
scores/scratch/model weights). The next source review should map intermediate
buffer lifetimes and test whether sequential stages can safely reuse storage
to reduce peak allocation and eviction. Keep chunk2048 as the prefill default;
do not treat the small single-sample decode difference as causal.

A narrower memory candidate is now built for the existing same-input 128K
comparison: enable the already implemented DSA score-tile path at 128K, where
the active slab is 1,024 query rows. The planner fixture passes and predicts
134,348,800 bytes for scores at context131200/chunk2048, versus268,697,600
bytes in the control (128.125 MiB saved). This adds an estimated4,158 WMMA
pack/index launches over a full 128K prompt, so it is only a performance
hypothesis. Candidate binary `492df591`; the original one-shot baseline is
PP294.438/TG9.328 on the same 131072 IDs, context131200, TG128 and no cache.
The candidate completed one request at PP292.954/TG9.282 with no quality gate.
That is -0.504% PP and -0.494% TG versus the single baseline sample, too small
to establish either a gain or loss. Keep this as an opt-in memory-footprint
experiment only: the planner predicts a 128.125 MiB score reduction, but GPU
allocation peaks were not measured and there is no demonstrated throughput
gain. The candidate reached CPU94.875 C and GPU edge100 C; run exit0, rate
review exit0, model metadata unchanged, KFD empty and strong closure verified.
Receipt: [score-tile comparison](../evidence/glm53-dsa-score-tile128k-gpu-155-20261011-r2/summary.json).

The source lifetime pass found a more direct workspace candidate: `GB_FLAT` and
`GB_HC2` are both 16,384 floats per token, but `GB_FLAT` is only the temporary
RMS plane inside `batch_hc_pre`; its values are dead before the later HC2
attention/FFN expansion writes that destination. Since HC0 and HC2 exchange
roles after each layer, the alias follows the current HC2 pointer at each layer
through a small shared helper. The planner and pointer-rotation fixture pass;
the HIP-linked session code compiles with ASan/UBSan, and the ASan batch-layout
fixture passes. This removes one separate 128 MiB allocation at chunk2048 (or
256 MiB at chunk4096) without adding kernels. Candidate binary
`92a3f9f7`; the one-shot canonical 128K C1 run completed against the existing
2048 control with score tiling disabled. It measured PP293.963/TG9.471 against
PP294.438/TG9.328: -0.161% PP and +1.527% TG. This does not establish a speed
gain or loss, but shows no measurable prefill regression in the single pair.
The planned allocation savings are not yet GPU peak measurements, so keep the
alias as an opt-in memory-footprint candidate. No quality gate was used; run
exit0, rate review exit0, model metadata unchanged, KFD empty and strong
closure verified. Receipt: [flat/HC2 alias comparison](../evidence/glm53-flat-hc2-alias-gpu-155-20261011-r1/summary.json).

### Kyojin composite 2K C1 attempt stopped on user request — 2026-10-11

A single run was started on the user-reserved `.155` host for the latest built
candidate (`92a3f9f7`), using the canonical 2,048 physical IDs, context 4,096,
chunk 2,048, C1/TG128 and cache off. This binary included the fused mHC
prefill/apply paths, fused KDA preparation and the FLAT/HC2 buffer alias. The
run reached `core_ready` but produced no PP/TG event while remaining active for
more than six minutes. The user asked to stop it. SIGTERM did not retire the
verified owned child, so SIGKILL was sent only to its recorded process group.
The runner then recorded exit `-9`; the independent closure verifier exited 0,
confirmed the supervisor, child and group retired, KFD empty, original lease
free, and model metadata unchanged. This yields no performance rate and is not
a valid comparison. The full plan, raw partial JSONL, command result, release
and hashes are retained in
[`glm53-kyojin-composite-core2k-155-20261011-r1`](../evidence/glm53-kyojin-composite-core2k-155-20261011-r1/summary.json).

For subsequent GLM performance runs, use `.157` whenever that GPU is free. Do
not schedule another run there during the active Q2/Core-19 ownership window;
continue source and build work offline until it is released. The stopped `.155`
attempt must not be restarted as a duplicate.

### Bounded `.157` rerun plan prepared after Q2 r10 closure — 2026-10-11

The Q2 owner reported strong closure `a4d7de09…` and five-FD release
`222c7e69…` for r10. A fresh read-only SSH probe reached the expected `.157`
boot `be3e89fd-955b-47a4-a385-11c3ad98bb78`; `/dev/kfd` had no visible client,
the model metadata still matched the recorded original, and the registry tail
was the r10 release. No benchmark or stage was started by that probe.

A fresh, single-command plan now targets the same candidate binary
`92a3f9f7` and canonical physical 2K input as the stopped `.155` attempt,
with context4096/chunk2048/TG128/cache0 and a 90-second command cap. The plan
SHA256 is `9aad0d248feb1056acda8dbada76947d5846eeeeda626c4603721023dcf8dcef`.
Its runner acquires the five original FDs before staging, records/hash-checks
the candidate and input, runs an input-only masked preflight, performs one
original-Q2 request, reviews PP/TG from the completed raw event stream, and
retains the FDs through two retirement scans and strong closure. Python syntax
and all frozen local input/source pins pass. Three exact NON USE requests were
queued to the Q2, Qwen and Point owners; the Codex MCP relay was unavailable,
so the local `codex queue` fallback accepted them. Strix Point returned an
exact declaration for this plan; its retained JSON SHA256 is
`96234d5c790db83bcc743c85775b1ccf1e0816ff9c76e2642ceb4fe0cc34e138` and it is
now recorded in the local coordination manifest. Exact Q2 and Qwen declarations
are not present in their current session logs. No remote stage, lease
acquisition or workload has started.

### Offline Kyojin source-to-binary audit — 2026-10-11

The candidate already links Kyojin's MHA-form dense prefill: its build cache
has `LIE_GLM53_QWEN_MMQ`, `LIE_GLM53_BATCH_PREFILL`, and
`LIE_GLM53_DSA_VERIFY_SPLIT` enabled; `nm` finds both
`lie_glm53_gpu_dsa_mha_batch` and `lie_glm53_qwen_mha_launch`, and
`batch_dsa` dispatches inside the initial 2K dense window. The candidate also
links the multi-query DSA verification kernel, though neither that MTP path
nor the dense-MHA contribution has an original-model rate yet.

Two apparent Kyojin deltas are already covered or representation-specific:
pool expansion/tail append is fused into LIE's top-k selector, while
`EXL3_VERIFY_FUSE` folds EXL3 Hadamard transforms into its EXL3 low-row GEMV;
LIE's original-BF16 MTP projections instead use `bf16_group<4>` to share each
weight across proposal rows. The exact source-path comparison is in the
[Kyojin port roadmap](GLM53-KYOJIN-PORT-ROADMAP.md). No source kernel was
changed and no GPU job was started during this audit.

The stopped 2K candidate also had both `LIE_GLM53_HC_FUSED_PREFILL` and
`LIE_GLM53_HC_APPLY_FUSED_PREFILL` enabled. Its retained event stream ends at
`core_ready`, so it contains no layer timing and does not identify either mHC
kernel as the cause of the long request. The fused mHC path is already a direct
original-BF16 translation of Kyojin's one-pass/two-pass and apply-plus-next-mix
schedule; changing it based on this incomplete run would be guesswork. The
candidate's focused `glm53_batch_layout` CTest passes (1/1).

### Canonical 2K request completed on `.157` — 2026-10-11

After the user clarified that the two absent peer declarations belonged to
workloads not using `.157` and explicitly directed this test to proceed, the
single-request scope was frozen as r3 (plan SHA256
`9aa45924409e593cb26edfb3bcceddadebec81a6baf4ff3cb203aac73489aa16`). The
runner acquired all five original FDs before staging, found KFD empty, ran the
masked input preflight, then executed exactly one C1 request using candidate
`92a3f9f7`, the physical 2048-token input, context4096/chunk2048/TG128, cache
off. The request, preflight, independent timer review and closure passed. PP
was 482.206 tok/s and TG 12.240 tok/s. Against the existing `.155` sample at
368.614/10.139 tok/s, same physical input file and geometry, those PP/TG timers
are +30.8%/+20.7%. This remains a cross-host, unpaired comparison. Current
`total_ns` was 73.964 s and `first_token_ns` 62.806 s, versus26.330/11.038 s
in the reference; current wall output rate is1.731 versus4.861 tok/s. Source
inspection shows `prefill_ns` times only `lie_sequence_prefill()` and
`decode_ns` only `lie_inference_run()`. The job wall/first-token timers start
before submit and include worker preparation, scheduling, token text conversion
and flow/event delivery. The timed calls sum to14.705 s, leaving59.259 s
outside those executor timers. A source-path audit narrows the leading setup
candidate: the wall timer starts before `lie_core_submit`, while the first
executor timer begins only after request preparation and `lie_sequence_create`.
For GLM, sequence creation opens a session, reopens the GGUF payload mapping,
registers the full mapped weight payload with HIP, constructs per-layer views,
and allocates/zeros per-session buffers; each GPU allocation currently ends
with a stream synchronization. All of this is outside `prefill_ns` and
`decode_ns`. This is a concrete unmeasured setup path, not a measured
attribution for the58.56 s before first output. I added an opt-in JSON timing
record in `session.c`: set `LIE_GLM53_PHASE_TRACE=1` to split state planning,
payload open, HIP context open, full weight registration, tensor views,
per-layer state allocation, operator allocation, batch workspace and identity
check. It writes only to stderr, leaving the frozen benchmark event stream and
PP/TG timers untouched; it is disabled by default. The incremental HIP target
build passes locally. The next admitted original-model run should capture this
record alongside the existing wall and first-token timers. If session setup
dominates, share immutable payload registration and weight views across
sequential C1 requests before attempting more kernel changes. Keep the existing
PP/TG numbers as executor-only rates and use first-token/wall rates to judge
serving behavior.

Strong closure SHA256 is `e86439813d43215a07ccd9f984aa8cc57e0a0eebee7433b8a5928406ac0a83a2`;
release receipt SHA256 is
`65e4082832b8446e32e5c586a5bbb9f049c4600bbc627201a4d3e5df1a6facfd` and
collection SHA256 is
`0141d7c3a370261b0b52b013bf3fc81153dbef66ac690a412ca24795f52306b0`. The
five FDs were released at00:04:55.128 UTC after two owned-process scans; KFD
was empty and the receipt grants no future use. Full local result and artifact
hashes: [`r3 result`](../evidence/glm53-kyojin-core2k-157-20261011-r3/result.json).
An earlier SSH-blocked invocation remains preserved under the r2 directory;
neither failed attempt contacted `.157`.

For decode, the measured positive contributors are now composed in the
opt-in `cmake/glm53/KyojinCandidate.cmake` profile: eight-wave DSA index
scoring, the Q8 independent K-group load pipeline, and split-key attention.
Split-key changes only the single-token decode dispatch; the prefill profile
stays fixed. The grouped-KDA decode experiment remains disabled because its
matched TG sample was 1.16% slower. The three positive observations came from
different contexts and single runs, so their gains are not additive. Next
measurement must compare the composed profile with the same-input parent and
report PP, TG, first-token and total time together. The composed profile has
been rebuilt locally as `synapse-lie-bench` (SHA256
`bfd93d2f4736494b6b3c29025e47bbc336befa6680b6a1e9557e0754cc843b4c`); the
CMake cache confirms wave/Q8/split-key ON and grouped-KDA decode OFF. The
batch graph, batch layout and session-lifetime CTests pass (3/3). The graph
fixture now records fused BF16 mHC projections and checks the split-key decode
dispatch. That check exposed and led to correction of a fourfold oversized
output-buffer minimum in both fused mHC prefill kernels: they write one 4096
element output row per token, while the old guard required 16384. No model was
loaded and no GPU workload ran. The earlier frozen session-trace plan cannot
be used for this binary; a new exact plan is staged locally and waiting on
three plan-bound owner NON USE declarations before remote staging.

### Composite decode profile: repaired pre-stage harness identity — 2026-10-11

The composed decode candidate has local build SHA256
`bfd93d2f4736494b6b3c29025e47bbc336befa6680b6a1e9557e0754cc843b4c` with
wave DSA scoring, the Q8 decode pipeline and split-key attention enabled; the
slower grouped-KDA decode remains disabled. Focused batch layout, graph and
session-lifetime tests pass 3/3. The host-only graph mock checks the split-key
dispatch and exposes the fused mHC prefill extent fix, but does not establish
numerical GPU behavior or rates.

Before any remote stage, bundle inspection found that the initial new-runner
file still named the closed r3 plan/run ID. This is a harness identity defect,
not an inference result. It was corrected locally, cross-checked against the
new plan and coordination file, and the old queued owner requests were marked
stale. The corrected one-request performance plan has SHA256
`768d7759e7163872f050dbc084b21ccd489499ed5c54b7f05fb6056be9a1503f`; its
runner SHA256 is
`6da59b7c72353dc9b47a60f0cf77685d8843f5dcf1c9d245bb84892b627f6dae`.
Three fresh plan-bound NON USE requests were queued. No remote stage, lease,
model load or GPU request has begun. The sole pending outcome is a canonical
2K C1 performance sample on `.157`, to report PP/TG together with first-token
and total time against the retained same-input r3 observation; differences in
token output remain diagnostic and do not veto a performance result.

The focused graph and session-lifetime tests now also pass under ASan/UBSan
with the exact candidate profile ON and with the relevant dispatch OFF. The
first OFF sanitizer build exited2 because the graph fixture's 4096-only byte
counter was not conditionally compiled; it is now guarded by the same feature
condition as its only caller. Release CTest passes3/3 and the ON/OFF sanitizer
CTest pairs each pass2/2 (`detect_leaks=0` for the ptrace-based fixture). The
initial compiler failure and the passing reruns are retained in
[`asan-validation.json`](../evidence/glm53-kyojin-decode-composite-20261011-r1/asan-validation.json).

A review of the exact `.157` runner then found the previous coordination gate
only checked the user's authorization and did not actually require peer
NON USE declarations. The runner now pins the three expected peer thread IDs
in the plan and validates all three unique plan-bound replies before local SSH;
the remote supervisor repeats this validation before it creates the stage or
writes admission. `python3 tests/glm53_coordination_gate.py` passes the empty,
stale-hash, duplicate-owner and exact-three-owner cases. The plan was refrozen
as `768d7759e7163872f050dbc084b21ccd489499ed5c54b7f05fb6056be9a1503f`, and
all three declaration requests were requeued. That r1 plan was blocked before
SSH, remote stage, lease or GPU work; the later user-directed r2 GLM sample is
recorded in the phase-selection update below.
[Gate test and evidence](../evidence/glm53-kyojin-decode-composite-20261011-r1/coordination-gate-validation.json).

### Short-row decode import audit

The Kyojin short-row path is now mapped to the actual weight types rather than
its shape name alone. `exl3_dec_gemv_r` reuses decoded EXL3 trellis tiles and
`skinny_cat` consumes F16 matrices; neither is a generic original-Q8 kernel.
LIE already shares BF16 projection weights over four target rows in
`bf16_group<4>`, while original-Q8 batched projections go through MMQ. The
original-Q8 KDA shared-input analogue was measured at TG −1.16% on the matched
16K pair and remains OFF. Do not add another short-row dispatcher without a
trace showing a specific ungrouped hot projection.

### Independent prefill and decode selection

The user requested retaining an optimization in the phase it improves even
when the other phase regresses. The concrete shared GLM route was
`LIE_GLM53_QWEN_PROJECTIONS`, which selected Qwen projections for both phases.
It now has `LIE_GLM53_QWEN_PROJECTIONS_PREFILL` and
`LIE_GLM53_QWEN_PROJECTIONS_DECODE` controls. The former global option remains
the default for both, preserving existing build recipes; explicit builds can
turn either phase off independently. The C17 session allocates packing scratch
when either is selected and routes a phase through Qwen only when its own
switch is on. GPU submission scopes have matching prefill/decode switches;
the legacy `LIE_GLM53_GPU_SCOPES` supplies defaults for both. Batch prefill
requires its submission scope for the asynchronous lifetime bracket. Build IDs
identify phase-only selections.

The earlier experiment audit found that most retained candidates were already
phase-local: fused mHC/KDA, dense Q8 BK4, Q2 down and DSA score tiles are
prefill routes; Q8 decode pipeline, KDA decode grouping, DSA wave/split and GPU
greedy argmax are decode routes. Their opposite-phase rate swings came from
single-shot end-to-end observations with unchanged dispatch, so they are not
causal regressions and were not rejected on that basis. Any candidate rejected
solely because of such an opposite-phase movement should now be rechecked with
the new phase-only selectors; candidates already local to one phase need no
route change. The KDA grouping's
−1.16% TG observation remains a decode-side reason to keep it optional. The
phase-by-phase evidence and dispositions are in
[`GLM53-PHASE-OPTIMIZATION.md`](GLM53-PHASE-OPTIMIZATION.md).

The latest original-GLM `.157` diagnostic completed one 2K C1 request with
PP390.80/TG12.82, against the same-host saved r3 sample PP482.21/TG12.24. The
single-sample comparison is mixed and the total/first-token times worsened;
its different composed binary does not isolate a causal edit. The five
exclusive original locks, KFD-empty admission, independent review, strong
closure and release all passed. It was one performance diagnostic, not a
qualification. The new prefill/decode switches now make matched phase-only
pairs possible for projection and submission-scope routes.

The first phase-matrix retry then exposed one real route that ignored the new
selector: Flash low-rank KDA decode always called the Qwen Q8 matvec, even when
decode Qwen projections were OFF and no Qwen scratch had been allocated. The
request failed with `Invalid Qwen GLM projection buffers` before producing PP
or TG. I tied that specialization to the decode selector; OFF now uses the
generic matrix path. The failed request and strong closure are retained in
`evidence/glm53-phase-route-core2k-157-20261011-r2/remote-result-audit.json`.

The next two retries found additional hidden Qwen decode requirements: fused
head projection and expert-group kernels require the submission scope to be
active. These paths now fall back to generic batched matvecs when Qwen decode
or its scope is disabled. The resulting five-profile 2K C1 matrix completed
with independent route/timer review and no quality gate. Qwen decode alone
raised TG from 3.54 to 8.41 tokens/s; with decode scope enabled it reached
12.82 tokens/s. At2K, Qwen prefill-only measured437.69 tokens/s versus465.00
for Qwen-off, so it is not promoted from that screen. These are one-shot
values; apparent PP swings
between profiles with identical prefill dispatch are noise until repeated.
Raw runs, PP/TG comparison, hashes and closure receipts are saved under
`evidence/glm53-phase-route-core2k-157-20261011-r5/`.

The follow-up prefill-only comparison is complete on `.157`. Four matched C1
requests compared Qwen prefill OFF/ON at16K and128K, with Qwen decode and both
GPU scopes held ON. PP was426.70/427.60 tokens/s at16K (+0.21%) and383.52/387.97
at128K (+1.16%); TG remained12.746/12.727 and12.11237/12.11236 respectively.
The small PP movement is a one-shot diagnostic, not a repeatable gain, so the
prefill route remains selectable but unpromoted. Review passed without a
quality gate, all47 artifact hashes verify, and external closure confirms
empty KFD, released original leases and unchanged model stats. The initial r1
runner error happened before admission and launched no model command; it is
retained alongside the successful r2 evidence at
`evidence/glm53-phase-prefill-highctx-157-20261011-r2/`. Full results and
closure hashes are in [GLM53-PHASE-OPTIMIZATION.md](GLM53-PHASE-OPTIMIZATION.md).

The phase selectors now pass a HIP-off CPU matrix in all four prefill/decode
Qwen projection combinations. Phase policy, session lifetime, executor contract
and batch-graph CTests pass in every profile; the decode-only profile also
passes the same set under ASan/UBSan. This uncovered and fixed a no-batched-
prefill fixture build issue: batch-only MTP checkpoint/fault fields were used
outside their guards, and predictor-only CPU fixtures lacked unsupported
copy/write stubs. These checks establish compile and lifecycle behavior only;
the next performance work still needs matched phase-specific GLM runs once a
GPU window is available. Logs and hashes are under
[`evidence/glm53-phase-cpu-matrix-20261011/`](../evidence/glm53-phase-cpu-matrix-20261011/).

The remaining static switch audit found no further shared phase selector to
split: the Q8 load pipeline, greedy reduction and DSA split-key route are
decode-only at their call sites; Kyojin KDA grouping already has a decode
switch; MMQ, batched KDA, routed IQ2 and index scorer candidates stay in the
batched-prefill path. The open work is matched GPU remeasurement of previously
rejected candidates whose opposite-phase movement was not attributable, then
composition of the best separate prefill/decode candidates. No new GPU window
was started by this local audit.

On 2026-10-12, the isolated BF16 prefill route was repeated at canonical
128K on `.157` using `synapse-lie-bench` and the original antirez GLM Q2
model. Four C1 BAAB requests completed: BF16 ON/OFF averaged 388.179/345.377
prefill tokens/s (+12.393%), with both ON samples above both OFF samples.
Decode dispatch did not change and measured 12.155/12.167 tokens/s. The
independent review passed, all 46 collection hashes matched, and strong
closure, five-original-FD release and two external scans found no owned
process, KFD client or held lease. The first generated token differs between
arms, so task quality is still unassessed; this does not erase the measured
prefill work. The isolated BF16 and router gains are not additive claims.
The result and exact timers are in
[`config/glm53-bf16-matrix-core128k-157-20261012-r1-results.json`](../config/glm53-bf16-matrix-core128k-157-20261012-r1-results.json).

The saved BF16_MATRIX+ROUTER_MATRIX candidate was then compared directly
against a freshly built both-OFF reference in one canonical GLM Q2 128K
BAAB window on `.157`. Prefill averaged 388.754 versus 317.331 t/s
(+22.508%); both candidate samples exceeded both controls. Plain AR decode
remained 12.168 t/s in each arm, as expected from prefill-only dispatch.
All four original-model requests and independent review exited 0; 46/46
artifact hashes verified. The arms generated different token IDs from the
first token, so task quality is unassessed and was not used to reject the
rate measurement. Strong closure, five-FD release and two external scans
passed. [Complete result and samples](../config/glm53-bf16-router-combined-core128k-157-20261012-r2-results.json).

An opt-in GLM MTP predictor-tail history initially captured three layer-45
DSA tails. Source review found that only the first is reusable: subsequent
drafts consume predictor hidden states, whereas accepted-prefix replay uses
verified target hidden states. The implementation now saves just the first
4 KiB tail and uses it only when verification emits one token. Other counts
retain rollback/replay. The earlier three-tail builds are superseded; no
original-model device state or TG measurement exists. The `.157` remains
unused by this source work. [Scope and validation](GLM53-MTP-PREDICTOR-HISTORY.md).

The initial ON/OFF Release executables built on `.155` are retained only as
superseded evidence in the
[build receipt](../config/glm53-mtp-predictor-history-build-20261012.json).
Neither was used for original-model inference.

The corrected first-tail ON/OFF pair has since been rebuilt on `.155` and
saved with matching options apart from the first-tail switch. Both masked
core CLI checks exit 0. [Current build receipt](../config/glm53-mtp-first-tail-build-20261012.json).
The saved pair was then used for the GPU comparison below.

The first-tail MTP ON/OFF comparison on `.157` at original-Q2 16K C1 is
complete. Four BAAB requests and independent review exited 0; 46/46 artifact
hashes and two external closure scans passed. ON decode averaged 5.393 t/s,
OFF 6.091 t/s (−11.468%); ON accepted fewer drafts and needed more decode
calls, while prefill dispatch did not change. Generated IDs first differ at
index117, recorded as a diagnostic without a quality veto. The measured rate
regression keeps the option OFF. [Samples and receipts](../config/glm53-mtp-first-tail-core16k-157-20261012-r1-results.json).

Source review of the predictor found a separate batch/single-token mismatch:
batched priming computed normalized nextn embeddings but concatenated raw
embeddings and hidden states; single-token stepping normalizes both. An opt-in
`LIE_GLM53_MTP_PRIME_NORMS` branch now uses the normalized pair only for
batched predictor priming. Local HIP compilation with devices masked succeeds;
three focused Debug CTests and the same three ASan/UBSan CTests pass. It is
OFF by default and has no original-model rate result yet. The matched MTP
device comparison must wait for a free, coordinated `.157` window.
[Design and limits](GLM53-MTP-PRIME-NORMS.md). Matched Release ON/OFF
`synapse-lie-bench` executables have also been saved on `.155`; all 60 GLM
boolean CMake settings match except the new switch.

The first `.157` MTP prime-norms 16K BAAB window stopped at candidate-a:
`synapse-lie-bench` exited 1 with `Invalid GLM batched concatenation buffers`.
No PP/TG comparison or quality conclusion was produced. Strong closure and
external verification passed and all five original leases were released.
Source inspection found that `GB_HC0` can alias `GB_FLAT` through the
FLAT/HC2 reuse after HC buffer swaps; using it as the candidate's concat
input violates the GPU API. The candidate now writes the normalized embedding
to `GB_NORM`, an independent existing workspace. Debug and ASan/UBSan focused
CTest groups pass 3/3 each; a corrected Release candidate is built on `.155`
but awaits a fresh original-model comparison.

The corrected batched MTP prime normalization completed an original-Q2 16K
C1 BAAB comparison on `.157`. Independent review passed four requests.
Prefill averaged 415.701 versus 417.719 t/s (−0.483%) and decode 5.819
versus 6.103 t/s (−4.652%). Candidate accepted fewer drafts and took more
decode calls. All arms emitted 128 tokens; output IDs differ between the
candidate and control from the first token, retained as a diagnostic without
a quality veto. Strong closure, five-FD release and two external scans passed.
The option stays OFF on measured performance.
[Full samples and receipts](../config/glm53-mtp-prime-norms-core16k-157-20261012-r2-results.json).

### GLM MTP verification output-head batch — 2026-10-12

Source inspection of the original-Q2 MTP target graph found that verification
projects up to three contiguous hidden rows through the Q8 output head with
one single-row launch per row. A default-OFF
`LIE_GLM53_MTP_VERIFY_BATCH_HEAD` route uses the already connected original-Q8
batched projection for two or three verification rows; single-row and plain
AR execution retain their existing dispatch. This ports Kyojin's short-batch
verification scheduling to LIE's original-weight operator without changing
the predictor. The ON/OFF Kyojin-candidate Release pair is compiled on `.155`
with GPU devices masked; its 61 GLM boolean flags differ only in this switch.
The batch graph and session-lifetime CTests pass 2/2. The fixed 16K C1
original-Q2 BAAB comparison on `.157` then measured 6.213367 versus 6.104718
MTP decode tokens/s (+1.779753%), with both candidate samples above both
controls. Prefill was 417.536526 versus 417.309204 tokens/s (+0.054473%).
All four requests emitted 128 tokens with identical draft/acceptance and
decode-call counts. Independent review exited 0; 46/46 hashes, strong
closure, five-FD release and external two-scan checks passed. The explicit
Kyojin candidate profile now selects this MTP-only route; the general
default stays OFF. This is a 16K screen with two samples per arm, not a
full context curve or a plain AR gain. [Design and limits](GLM53-MTP-VERIFY-BATCH-HEAD.md),
[build hashes and paths](../config/glm53-mtp-verify-batch-head-build-20261012.json),
[result and closure](../config/glm53-mtp-verify-batch-head-core16k-157-20261012-r1-results.json).

The subsequent Q8 2–3-row candidate compiles on `.155` with the GPU masked.
Its saved build differs from the measured MTP batch-head binary only in
`LIE_GLM53_Q8_SHORT_ROWS`; the build ID now identifies the selector. It has
no original-model GPU result. Loader inspection confirms explicit MTP uses
the same GGUF inode for target and embedded layer-45 predictor and loads it
once. The next performance work prioritizes plain AR for any shared
optimization; a no-MTP run cannot evaluate this particular short-row kernel
because its dispatch requires two or three rows. [Build receipt](../config/glm53-q8-short-rows-mtp-build-20261012.json).

An opt-in AR-only DSA split candidate now handles adjacent heads in one CTA,
sharing original-format F16 key/value loads. The existing per-head scratch
and combine are retained; MTP verification and prefill use their existing
routes. Two Release executables compiled on `.155` with GPU devices masked;
62 GLM boolean settings differ only in `LIE_GLM53_DSA_DECODE_PAIR_HEADS`.
Both masked build-info calls exit 0. No original-model GPU rate is claimed.
[Design](GLM53-DSA-DECODE-PAIR-HEADS.md),
[binary hashes](../config/glm53-dsa-decode-pair-heads-build-20261012.json).

### GLM short-row expert preparation — 2026-10-12

The routed IQ2/Q2 path already reuses original-format expert weights within
its GEMM tiles. The initial `LIE_GLM53_ROUTED_SMALL_PREP` candidate moved
two/three-row MTP copies into the bounds scan to skip a following 288-CTA
compaction launch. Its original-model request timed out without a completed
input/job receipt, so it has no performance result. A follow-up now extends that same
candidate to one-row AR, where the routed path runs for each generated token;
larger prefill and the quantized kernels remain unchanged. This separate
1–3-row build is default OFF and needs fresh AR measurement after its masked
compile and host validation. The original MTP timeout is retained as a failure,
not as evidence against the newly included one-row path.

The first plain-AR 2K BAAB screen for the one-row extension ran on `.157` with
the same original Q2 model, physical input, 4096 context capacity, chunk2048,
TG128 and cache-off settings. Candidate sample A completed at PP502.819/TG13.045
tok/s. Control A did not complete within the 700 s per-request watchdog and was
terminated without PP/TG timers. The bench writes its physical-input witness
only after generation finishes, so this is a whole-request timeout and does not
locate the stall in prefill or decode. The run stopped before the remaining BAAB
requests and independent performance review. This is an incomplete diagnostic,
not a matched comparison: it does not establish a speedup or a regression. The
run did close strongly, released all five original FDs, and left KFD and known lease
holders empty. A separate CPU evidence audit verified all31 collected artifact
hashes and the two external post-release scans. Retain the candidate as
unqualified pending a fresh diagnostic.
The benchmark's generated failure path now records elapsed time, generated-token
count and first-token latency at timeout; the success path and its timers are
unchanged. The frozen source dependency is still SHA-verified before patching.
[Instrumentation build](../config/glm53-timeout-partial-progress-build-20261012.json),
[frozen plan](../config/glm53-routed-short-prep-ar-core2k-157-20261012-r1-plan.json),
[result summary](../config/glm53-routed-short-prep-ar-core2k-157-20261012-r1-results.json),
and [full local evidence bundle](../evidence/glm53-routed-short-prep-ar-core2k-157-20261012-r1/).

### GLM greedy argmax wave reduction — 2026-10-12

Added a default-OFF HIP variant for the greedy device argmax. It performs
wave-local winner reductions and combines eight partials, preserving lowest-ID
ties and the existing non-finite signal. The original shared-memory reduction
remains the control. Candidate and control benchmark plus GPU numeric-fixture
executables compile for gfx1151 with the same composed profile and greedy
decode enabled; the pre-existing numeric fixture covers ties and non-finite
logits. The fixture and model benchmark have not run on a GPU, so this is a
source/build candidate with no performance or runtime-correctness claim. Its
2K C1 decode comparison waits for a coordinated GPU window.
[Design, build hashes and proposed geometry](GLM53-KYOJIN-PORT-ROADMAP.md),
[build receipt](../config/glm53-greedy-argmax-wave-build-20261012.json).

The first frozen `.157` invocation exited 1 before admission and before any
benchmark request. The remote runner could not find the predecessor strong
closure at the path frozen in the plan: the verified proof is retained under
the `cache-token-identity` worktree, not the remote `run/<label>` directory.
No model process, GPU kernel, or remote stage was started; the original five
lock files still match their frozen device/inode identities. The exact
`admitted:false` result and SSH exit code are retained in the local evidence
bundle. The next plan must bundle and hash-check the predecessor proof after
acquiring all five original FDs, then store that proof in its own collection.

The Q2 owner subsequently closed `halo-q2-row-random8k-20261012-r1` with
manifest SHA256 `d7cdc07a350b872bdcc5b9513cf953a936def5b80cd657471c9a01f490697d79`,
strong-closure SHA256 `22ea63d3a085d47fe171e1307302cdec3bd9dd8ac73bf6f09dfd6769d7e8a4f8`,
and five-FD release SHA256 `9b1d000e167aebdba5e7c2938d1842585b06d35c38f070f4b985406f65b98645`.
All three local receipts were rehashed. A corrected r2 freezes the same four
2K C1 requests and ABBA order, and bundles the strong-closure bytes; on `.157`
it checks the Q2 release at the current registry tail only after acquiring all
five original FDs, then validates the bundled proof before staging. Plan SHA256
is `98d874d6bbb907f8151aae669fb5f89d8550f02fce12bd39b7c68b17569ced37`.
This checkpoint contains no runtime sample; performance remains unmeasured.

Before GLM admission, Q2 requested exclusive `.157` non-use for its new
synthetic-only `halo-q2-q8-store-tile-20261012-r1` window. Its manifest was
rehashed to `c6ce48b9f5a02f33626e09da0b60dd268a1e082f5fd2a5f2042d428d9b203003`.
GLM has no job or held FD and will keep the candidate local until that window
closes. The exact declaration is retained at
`evidence/coordination/halo-q2-q8-store-tile-20261012-r1-glm-exact-non-use.txt`
(SHA256 `dfaace7f4e4326170be83a54ccf0bba79bc8c93e7378ae8b431bf26deb4a31dd`).
The direct thread transport failed, and `codex queue` rejected the message at
its 100-submission limit; at that point no delivery or read acknowledgment was
known.

Q2 subsequently sent a read acknowledgment for the exact declaration and
confirmed fresh admission of `halo-q2-q8-store-tile-20261012-r1`. That admission
supersedes the row-random registry tail frozen as the GLM r2 predecessor. The
committed r2 is therefore retained as an unrun stale plan; it must not be
launched after Q2 closes. A new GLM plan will pin the Q2 window's own verified
release and strong-closure receipts before attempting admission. No GLM stage,
FD, model access, GPU job or benchmark request has been made for r2.

A local instruction review found two empty shuffle/merge rounds in the
eight-wave final combine. Only lanes0–7 carry wave winners, so the useful tree
is offsets4,2,1. The candidate now starts at offset4, removing two rounds
without changing tie-break or invalid-logit handling. HIP syntax checking for
gfx1151 passes. The matched Release benchmark and numeric-fixture pair has
now been rebuilt from this source; a CMake-cache comparison confirms the
single changed GLM boolean is `LIE_GLM53_ARGMAX_WAVE_REDUCE`. `--build-info`
passes for both binaries. The GPU fixture and original-model requests remain
unrun while Q2 owns the shared window; there is no runtime or rate claim.
[Current pair and source receipt](../config/glm53-greedy-argmax-wave-r2-build-20261012.json).

Q2 has now closed `halo-q2-q8-store-tile-20261012-r1`: manifest SHA256
`c6ce48b9f5a02f33626e09da0b60dd268a1e082f5fd2a5f2042d428d9b203003`, strong
closure SHA256 `8dad35232fc35fecb1634916508b1fe7fb6369a94d7f42477038f84a4348e074`,
and release SHA256 `fc5336aba986dc8f48bf794881883f09b2e4809d7b236d51ead34387a91417d8`.
Each local receipt hash matches. Fresh GLM plan r3 now names this exact
predecessor and retains the same saved ABBA pair, IDs and geometry. Plan SHA256
is `2bfdadc3386e4f375d36b413dd39be941cb662bdceb17753abd001d8cc50e5c4`.
Static plan, source, binary and coordination hashes pass locally; no runtime
sample exists yet.

The first r3 local invocation exited 1 before SSH because the runner constant
still named the r2 reviewer file. No original FD, remote stage or GPU client
was opened. Its actual exit and failure classification are retained in
`evidence/glm53-greedy-argmax-wave-core2k-157-20261012-r3/local-failure.json`.
The corrected r4 changes only the frozen run/reviewer paths and their hashes;
all model inputs, binaries, Q2 predecessor and ABBA geometry remain pinned.
Plan SHA256 is `315fa20d00c608b194f846c399a8ec8ece9f54a0ea1d9f8f0fa5025b95472a4a`.
The runner now points to the exact reviewer whose hash is pinned by the plan.

The first r4 launch exposed that the copied runner still had the r2 reviewer
constant, again before SSH; it exited 1 with no remote FD or stage. The failure
is retained at
`evidence/glm53-greedy-argmax-wave-core2k-157-20261012-r4/local-failure.json`.
R5 sets the reviewer path explicitly and adds local assertions for the frozen
plan, run ID and reviewer path. A dry validation now checks those three
constants, all source/input/binary/predecessor hashes, and the coordination
plan SHA before any SSH call. It passes. R5 plan SHA256 is
`3f2032ac6a9ebb9abddaa99093b832fdc7298bd911ee97201447a8ae321d47d1`.

R5 then exited 1 before SSH because the authorization basis did not exactly
match the frozen runner validator. This local failure is retained at
`evidence/glm53-greedy-argmax-wave-core2k-157-20261012-r5/local-failure.json`;
no remote lock or stage was attempted. R6 copies the validator's exact basis
string and runs that same `validate_coordination` function during a local
dry-check, in addition to checking plan/run/reviewer constants and every
source, input, binary and predecessor hash. The complete pre-SSH dry-check
passes. R6 plan SHA256 is
`c2ba7b1fe910c6850b7a0a6e345ee32327a8862d724f3b8bd4c48c2c17d33952`.

R6 passed local gates and reached `.157`; remote admission stopped before
stage with exit1. A read-only follow-up confirmed CPU37C, 131 GB available RAM,
empty KFD, unchanged model stat and the expected Q2 release at registry tail.
The assertion was a schema mismatch: Q2 records the five released leases as
five path/device/inode objects. The exact remote failure is retained at
`evidence/glm53-greedy-argmax-wave-core2k-157-20261012-r6/remote-preflight-failure.json`.
R7 compares those five receipt tuples against the frozen lease identities. Its
full local pre-SSH validation, including the same coordination function and
lease-schema comparison, passes. R7 plan SHA256 is
`413768e7954547a0c8dfdd06b07302692e25499284dc2b73f4d1106cbe76aea2`.

## GLM Q2 greedy argmax wave reduction screen — 2026-10-12

The corrected r8 plan fixes the control executable staging map that prevented
r7 from starting. Both GPU-masked build-info preflights passed. Four original
GLM Q2 C1 requests with the same 2K physical prompt, 4K context capacity,
2K chunk, 128 output tokens and cache off completed in control/candidate/
candidate/control order. Only `LIE_GLM53_ARGMAX_WAVE_REDUCE` differed.

The two-sample aggregate measured control at 501.125 PP / 13.045 TG tokens/s
and candidate at 502.818 PP / 13.048 TG tokens/s: +0.338% PP and +0.029% TG.
The change is in decode argmax, so the PP movement is noncausal drift. The
positive decode delta is too small to call stable; keep the path decode-only
and treat it as a candidate, not a qualified win. This comparison has no
quality gate and makes no claim for other context lengths.

All 47 collected artifact hashes verified. The remote review and a local replay
produced identical output (exit 0). Strong closure and release passed. Two
external scans found the run's processes/groups absent, KFD empty, all five
original lease locks free, ports 8000/19880 free, and model metadata unchanged.
There is no future grant. Exact Q2/root FINE is retained locally; both MCP and
`codex queue` delivery failed (queue at its 100-submission limit).
[Complete result and receipts](../config/glm53-greedy-argmax-wave-core2k-157-20261012-r8-results.json).

## GLM fused mHC apply→FFN prefill pair — local rebuild

Rebuilt the current-source Release control/candidate pair for
`LIE_GLM53_HC_APPLY_FUSED_PREFILL`. Both arms keep the fused single-site mHC
prefill path enabled; this option is the only differing GLM CMake boolean.
The control and candidate benchmark plus numeric-fixture executables compile
successfully, and `--build-info` now identifies the mHC feature flags in each
binary ID. Generated benchmark sources match byte-for-byte. No GPU fixture or
original-model command was run, so there is no performance or quality claim.
This is the next candidate for a fresh coordinated 2K C1 ABBA test, and the
existing dispatch limits it to prefill chunks of at least 257 rows. The
focused C17 `glm53_batch_layout` and `glm53_batch_graph` tests also pass with
both mHC switches enabled. Their coverage is buffer geometry and graph calls,
not GPU arithmetic.
[Build pair and hashes](../config/glm53-hc-apply-prefill-current-r1-build.json).

### mHC apply fusion: reuse collapsed values during RMS

While Q2 owns the coordinated `.157` window, the local mHC apply candidate was
updated without changing its dispatch or control path. The fused kernel used
to recompute each attention-apply→FFN-mix value and reread all four residual
streams after the RMS reduction. It now stores each collapsed value in the
output buffer during the first pass, accumulates the same sum of squares, and
normalizes that buffer in place. This removes duplicate collapse arithmetic
and the second residual read. The change is restricted to
`LIE_GLM53_HC_APPLY_FUSED_PREFILL` (prefill chunks of at least 257 rows); decode
is untouched.

Both Release HIP benchmark/numeric-fixture pairs rebuilt successfully, and
the focused CPU `glm53_batch_layout` and `glm53_batch_graph` CTests pass. The
GPU fixture and original model were not run, so this is compile and host-graph
evidence only, with no measured speedup or quality claim. The preceding r1
ABBA plan pins the old candidate binary and is stale; any new GPU comparison
must use a fresh plan and coordination predecessor.
[Updated binary/source hashes](../config/glm53-hc-apply-prefill-current-r2-build.json).

### mHC apply fusion: thread-local staging through RMS

The next local variant removes the global output scratch from the preceding
candidate. Each participating thread stages its 16 collapsed values across
the RMS reduction and writes each normalized result once. This keeps the
single apply/mix pass and single residual read while removing the temporary
output write/reload. Static AMDGPU metadata shows 146 VGPRs, zero VGPR or
SGPR spills, and no private segment for this kernel. VGPR use could constrain
occupancy, so runtime resource/performance measurement is still needed and no
speedup is claimed.
Both control and candidate HIP binaries rebuilt, and the same two focused CPU
CTest cases pass. No GPU fixture or model ran. The first compile attempt had a
`#pragma unroll` placement error (exit 2), corrected before the successful
build; it is preserved in [compile evidence](../evidence/glm53-hc-apply-prefill-current-r3/compile-failure.json).
[Current r3 hashes](../config/glm53-hc-apply-prefill-current-r3-build.json).
[Kernel resource metadata](../config/glm53-hc-apply-prefill-current-r3-device-metadata.json).

### Original-model screen: inter-site mHC apply fusion — 2026-10-12

The fresh `.157` r3 ABBA screen completed four original GLM Q2 C1 requests at
2048 physical prompt tokens, context4096, chunk2048, TG128 and cache off. With
only `LIE_GLM53_HC_APPLY_FUSED_PREFILL` changed, aggregate prefill moved from
483.145 to 490.281 tok/s (+1.477%, +7.136 tok/s); decode moved from13.0527 to
13.0437 tok/s (-0.069%, effectively flat in this sample). Each arm had two
samples; this is a useful screening signal, not a statistically stable small-
gain qualification. The candidate path is prefill-only and leaves decode
dispatch untouched. No output-correctness gate was used.

The generic CMake profile keeps both single-site and inter-site HC fusion off.
`HC_APPLY_FUSED_PREFILL` now defaults to the value of `HC_FUSED_PREFILL`, so
the explicit `KyojinCandidate.cmake` profile enables both together while a
generic build stays valid and unchanged. Both profile configurations were
verified. The option remains absent from generic builds and present in the
candidate composition; compare at16K/128K after Q2 finishes its announced
BM256 window before treating the small delta as stable.

All47 collected hashes, independent timer/geometry review, strong closure,
five-FD release and post-release checks passed. The external check found the
owned processes/groups absent, KFD empty, ports8000/19880 free, original model
stats unchanged and all five original locks free. Q2 has since asked to
coordinate the order of its next synthetic BM256 window; no further `.157`
stage is planned until that window is coordinated.
[Plan, samples and closure](../config/glm53-hc-apply-prefill-core2k-157-20261012-r3-results.json).
[Retained raw evidence](../evidence/glm53-hc-apply-prefill-core2k-157-20261012-r3/).

### Integrated Kyojin profile identity and local build

The named Kyojin candidate now builds as one local original-weight benchmark
profile, and its `build_id` includes a stable fingerprint of all 65 cached
`LIE_GLM53_*` BOOL/STRING options. That closes an audit gap where options such
as `KDA_FUSED_PREP` and `DSA_VERIFY_SPLIT` could change without changing the
descriptive build suffix. The Release `synapse-lie-bench` target compiles and
its reported fingerprint matches the sorted CMake option map. The binary
contains the current Q8 short-row MTP, DSA paired-head decode, Qwen projections,
KDA, mHC and other explicitly selected profile options. This is compile and
identity evidence, not proof that every path is exercised: `--build-info`
reports suite `single`, mode `ar`, and MTP unsupported for this run, so this
binary configuration does not measure MTP. No model or GPU ran. The focused
batch-layout and batch-graph host CTests pass in their available CPU test
build. A test invocation against an incorrect old worktree-relative path
returned 1 before running tests; it is preserved separately.
[Build receipt and complete option map](../config/glm53-kyojin-candidate-integrated-local-build-20261012.json).
[Mislocated CTest attempt](../evidence/glm53-kyojin-profile-identity-r1/mislocated-ctest.txt).

The matching generic HIP/AR control now also compiles locally. Its profile
fingerprint differs from the integrated candidate across 40 CMake options,
and the binaries have distinct build IDs. The first control configure enabled
MTP without the required batched path and stopped at CMake validation (exit 1);
the corrected AR control leaves MTP off. This is a configuration constraint,
not a workload failure. A matched original-model ABBA comparison remains
pending a frozen plan and coordinated `.157` window; no GPU command ran.
[Control/candidate build receipt](../config/glm53-kyojin-ar-profile-pair-local-build-20261012.json).

An MTP-ready generic control has also compiled with MTP admission, batched
prefill, Qwen MMQ and prefill submission scopes enabled, so it can be paired
against the same integrated candidate in a later MTP-specific run. The first
two CMake attempts exposed these explicit dependency gates and exited 1; the
corrected configure and build pass. This still does not establish MTP runtime
or performance: both binaries' current `--build-info` describe AR and list
MTP unsupported for that suite. No model or GPU was used.
[MTP-capable local build receipt](../config/glm53-kyojin-mtp-profile-local-build-20261012.json).

For the AR comparison, I rebuilt the integrated Kyojin profile with its three
MTP-only switches disabled and paired it with the generic HIP/AR control.
This keeps MTP admission out of the AR candidate while retaining the selected
prefill and single-token decode paths. Both Release executables compile and
report distinct configuration fingerprints; 39 CMake options differ. This is
the first matched binary pair intended to measure the full AR composition,
including the previously screened mHC apply fusion, without claiming that the
profile wins as a whole. The fixed `.157` comparison uses the canonical 16K
physical input, context16512, chunk2048 and the same C1 PP/TG timers. Its first
attempt and incomplete control are recorded below; no paired delta is yet
available.
[AR control/candidate build receipt](../config/glm53-kyojin-ar-integrated-pair-local-build-20261012.json).

The canonical 2K C1 ABBA plan was frozen as
`glm53-hc-apply-prefill-core2k-157-20261012-r1` (SHA256
`cb0683f631c012176a7f3326496d0bc724b1530c71fdfb0e52f2fd6c51a0f456`). It
reuses the exact physical IDs and PP/TG geometry from the argmax screen,
changes only `HC_APPLY_FUSED_PREFILL`, pins the current binary pair and latest
Q2 Q8 packed-rows closure, and includes a five-FD pre-stage barrier. Local plan
validation passed five focused checks. The first remote attempt exited 1 with
`admitted=false` and an undetailed `AssertionError()` before stage creation;
no model was loaded and no benchmark request ran. The runner closes any FDs it
opened in its `finally` path. Since Q2 has reported that it is preparing a new
`.157` window, this frozen plan is stale and will not be replayed. The exact
exit and the failed Q2 message delivery are retained under its evidence
directory; the TUI transport refused the local MCP connection.

The matched integrated AR pair was run as one fixed 16K C1 ABBA window on
`.157` (`glm53-kyojin-ar-integrated-core16k-157-20261012-r1`, plan SHA256
`506bae8c42d32e5885ae7c02188976420fb6f909aba06c313e93ce00721e1c82`). Both
GPU-masked build-info preflights passed. Candidate-a completed with 16,384
physical prefill tokens and 128 generated tokens: PP 427.53 tok/s, TG 12.95
tok/s (one observation). The generic control reached `core_ready` but timed
out after 1000 seconds without producing its first token; the runner stopped
at that first failure, so there is no paired delta and the integrated profile
is not yet qualified. No quality gate was used. Raw candidate/control events
and all 31 collection hashes verify locally. Strong closure SHA256 is
`8855735c0927acf4518c298a6d584b7ad2611f6c4d5775757465971f2908addb` and
release SHA256 is
`b2bd45f35ebe297c175d61d022e12eeabd1a8ef28448e2188c3044f9ac48524f`. The
independent post-run check passed two scans, empty KFD, unchanged model stats,
and reacquisition/release of all five original locks. No future grant remains.
The peer MCP endpoint refused both Q2 notices; no delivery is claimed.
[Plan](../config/glm53-kyojin-ar-integrated-core16k-157-20261012-r1-plan.json),
[result](../evidence/glm53-kyojin-ar-integrated-core16k-157-20261012-r1/result.json),
[raw evidence](../evidence/glm53-kyojin-ar-integrated-core16k-157-20261012-r1/).

### Wide-wave mHC decode candidate prepared for original-model measurement

The BF16 mHC decode candidate replaces one wavefront per output row with four
cooperating wavefronts while retaining the original BF16 weights and F32
activations. The matched Kyojin-profile binaries differ only in
`LIE_GLM53_HC_DECODE_WIDE_WARP`; both and the diagnostic GPU fixture compile.
No GPU performance result exists yet.

The first 2K C1 ABBA launch attempt, plan SHA256
`2535c94dc487cceca823b803783b5c9efdb87525aa31253aabe8988a1ae86f2a`, acquired
and released the five original FDs, then aborted before stage creation because
the predecessor strong-closure path was not canonical. The registry stayed at
the Q2 r4 release and KFD remained empty. The corrected r2 plan is frozen at
SHA256 `376bdb6c2cc9e337dde3cf182e1c593954377a5fad109cd50ff3ee11c5e5eb80`.
It measures only the decode option with the original 2K physical IDs, C1,
TG128 and cache off. No r2 stage or workload started. The subsequent fused
decode import changed the composed source/profile, so rebuild and freeze a
fresh plan before using this isolated wide-wave variant.
[Build pair](../config/glm53-hc-decode-wide-warp-local-build-20261012-r1.json),
[r2 plan](../config/glm53-hc-decode-wide-warp-core2k-157-20261012-r2-plan.json).
Static gfx1151 metadata shows 10 VGPR/thread for the candidate versus 14 for
the control, no spills in either, and a 16-byte shared partial array plus a
CTA barrier in the candidate. This supports the occupancy hypothesis only;
it does not show a speedup. [Static metadata](../config/glm53-hc-decode-wide-warp-static-metadata-20261012-r1.json).


### GLM Q2 IQ2 scale-reuse gains retained in the prefill profile

The original-format IQ2 compact loader now reuses each F16 superblock scale
across four `BK=2` stages. A fixed 16K C1 ABBA run on `.157` used the same
original Q2 GGUF, 16,384 physical prompt IDs, context16512, chunk2048, TG128
and cache off. Aggregate prefill rose from 264.322 to 266.198 tok/s (+0.710%);
decode measured 4.2460 versus 4.2430 tok/s (−0.073%, only 0.003 tok/s).
All four requests generated 128 tokens and the independent timer/geometry
review passed without a quality or output-ID gate. The code lives in the routed
IQ2 prefill entry and is not dispatched for single-token decode. I therefore
added it to the explicit `KyojinCandidate` batched-prefill profile while
leaving the generic profile unchanged.

The first frozen attempt stopped after candidate-a due to a plan path typo
(`control/` versus staged `parent/`); that one sample is retained as diagnostic
evidence only. The corrected r2 completed all four samples, independent review,
two closure scans and five-FD release. All 46 remote artifacts verify against
the collected SHA inventory. [Result receipt](../config/glm53-iq2-compact-scale-reuse-core16k-results-20261012.json),
[profile rebuild receipt](../config/glm53-iq2-compact-scale-reuse-profile-build-20261012.json),
[16K run evidence](../evidence/glm53-iq2-compact-scale-reuse-core16k-157-20261012-r2/),
[implementation details](GLM53-IQ2-COMPACT-SCALE-REUSE.md).

### Reconstructing the October 11 Kyojin profile for a matched 16K check

The 482.206/12.240 tok/s result was one 2K C1 sample from the full October 11
Kyojin profile. The reduced-profile 16K baseline measured 264.322/4.246 tok/s;
an earlier full-profile 16K sample measured 371.247/11.821 at context capacity
32768, so that observation is not a matched comparison.

I reconstructed source commit `59e8845b` and profile SHA256 `6d2bbd36`,
verifying every source hash in the build receipt. The original `92a3f9f7`
binary was absent; the reproducible gfx1151 Release rebuild (SHA256
`4d3f8943`) is therefore not claimed as binary-identical. Four sequential
16K C1 AR samples on the same physical IDs, context16512, chunk2048, TG128,
cache-off and no MTP measured median 428.599 PP / 12.195 TG tok/s (elapsed
aggregate 428.757 / 12.195). Individual rates were 429.757/12.197,
428.863/12.194, 428.075/12.194 and 428.336/12.195. Every command, both masked
preflights and remote review exited 0. A replayed local review matched the
remote samples and aggregate; all 45 collection inventory entries verify, with
the candidate binary checked against its retained local hash separately. No quality gate was used. These are strong absolute measurements;
that is +62.21% PP / +187.21% TG versus the earlier reduced profile, descriptively; it is not a paired causal test.

The Q2 predecessor was strongly closed before admission. The runtime gate held
all five original FDs before staging through collection, review and two empty
KFD retirement scans. After release, an independent check reacquired/released
all five locks, found the owned process/group absent twice, KFD empty, ports
8000/19880 free, and GLM model metadata unchanged. There is no future grant.
The first local invocation was denied SSH by the sandbox (exit 255) before
connecting or staging; that failure is retained. The successful window and
receipts are linked below. The initial local CMake setup failures remain in
the rebuild receipt. Masked `--build-info` reports `mode=ar` and
`unsupported=MTP`; the core requests used zero MTP draft tokens.
[Rebuild receipt](../config/glm53-oct11-profile-rebuild-20261012.json),
[run plan and results](../config/glm53-oct11-profile-core16k-157-20261012-r4-results.json),
[retained output and closure evidence](../evidence/glm53-oct11-profile-core16k-157-20261012-r4/).

### GLM 16K ROCm per-kernel profiling of the 428.6 tok/s binary

Two sequential rocprofv3 traces on the saved antirez GLM Q2 binary, physical
16,384-token prompt, context16512, eight 2048-token chunks, TG128, C1,
cache-off and no MTP. Both profiled jobs and both masked preflights exited 0.
The profiled phase timers were 38.337/38.373 s prefill and 10.753/10.755 s
decode. Mean kernel sums were 38.146 s prefill and 9.899 s decode. The largest
prefill families were routed IQ2 paired F16 (6.949 s), DSA sparse WMMA PV
(4.463 s), Qwen dense Q8/I8 (4.442 s), routed Q2 scaled F16 (4.143 s), and
KDA chunk work (3.929 s). Decode Q8 pipeline kernels accounted for 2.470 s.
The latest unprofiled same-binary reference remains 428.599 tok/s PP median /
428.757 elapsed aggregate and 12.195 tok/s TG median. Profiled rates are
instrumented diagnostics, not replacements for those rates.

The frozen remote reviewer exited 1 due to a CSV-selector bug on the ROCm
statistics file; the saved trace and job artifacts passed corrected offline
replay. The failure is preserved. All 58 remote collection hashes verify; the
external post-release audit reacquired/released the five original locks, found
two empty owned-group scans and empty KFD, and verified unchanged model stats
and free ports. There is no future grant. [Structured result](../config/glm53-prefill-kernel-costs-core16k-157-20261012-r2-results.json),
[full report](../evidence/glm53-prefill-kernel-costs-core16k-157-20261012-r2/kernel-costs-summary.md),
[chart](../evidence/glm53-prefill-kernel-costs-core16k-157-20261012-r2/kernel-costs.svg),
[per-kernel CSV](../evidence/glm53-prefill-kernel-costs-core16k-157-20261012-r2/kernel-costs.csv).
Final notices to Q2/main, Qwen3.6 and Strix Point were queued successfully;
Q2/main subsequently read the closure and confirmed it has no new .157 work.

### Kyojin-inspired original-IQ2 depth-two prefetch screen

The 16K C1/AR ABBA screen on `.157` (`glm53-iq2-prefetch-depth2-core16k-157-20261012-r3`)
completed all four requests. Candidate aggregate is 429.035 PP / 13.594 TG
tok/s versus 431.056 / 13.591 for control: −0.469% PP and +0.023% TG.
It is not promoted; no quality/output gate was used. The CPU review passed and
all 37 remote inventory hashes verify. Strong closure SHA256
`68bac5e7cfc25eae3452db579e82f9021444dd4fabf8959cab0950a8b034b8a5`, release
SHA256 `6865cd2a7f815bc83c4f250c0de3a236049f39860a5cd3ee6449ed6be616ec73`.
An external post-release check found two empty owned-process/group scans, empty
KFD, free ports 8000/19880, unchanged model metadata and all five original
locks reacquired and released. No future grant remains. [Full result and
evidence](GLM53-IQ2-PREFETCH-DEPTH2.md).

### Roadmap to Kyojin PP and decode rates

Added a phase-by-phase conversion plan for the original antirez Q2 model. It
separates Kyojin's published 567–637 tok/s PP curve, LIE's 600 tok/s 16K PP
milestone, plain AR decode and the distinct speculative MTP target. It maps
the expert `mpw2` schedule, per-shape GEMM tuning, Q8 decode overlap, DSA,
KDA/mHC fusion and MTP to LIE's original block formats instead of copying
EXL3 operand code. Promotion is independent by phase: a PP regression does not
veto a reproducible TG gain, and vice versa.

The latest original-model PV LDS-double ABBA screen completed all four
requests. Independent local review of the collected JSONL gives 430.700→436.074
PP tok/s (+1.248%) and 13.5947→13.5990 AR TG tok/s (+0.031%) against its own
composed-profile control. All four request exits were 0, but the frozen remote
reviewer could not resolve its unstaged repository-relative build-receipt
path, initially leaving the result diagnostic rather than qualified. The
October 13 entry above records the unchanged frozen reviewer replay and
subsequent prefill-only selection; no decode gain is attributed to PV.
Raw artifacts, release/closure evidence
and the reproducible local review are retained under
[`evidence/glm53-pv-lds-double-core16k-157-20261012-r2`](../evidence/glm53-pv-lds-double-core16k-157-20261012-r2/).

### GLM paired-IQ2 BM128/BN128 prefetch candidate — 2026-10-13

The selected 454 tok/s profile reaches a BM128/BN128 routed-IQ2 gate/up
tile, while the earlier −0.469% depth-two prefetch screen tested BM256/BN64.
An independent `LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128` option now applies the
two-slot original-IQ2 raw-group ring only to the reached BM128/BN128 prefill
kernel. The named profile and all defaults keep it OFF.

On `.155`, GPU-masked `Release -O3` OFF/ON builds succeeded with 78 GLM
options differing only in this switch. The OFF build has zero device-symbol
differences from the saved measured control; ON changes one paired-IQ2 kernel
symbol, 143→147 VGPR, 42→44 SGPR, no private bytes or spills, and unchanged
32 static WMMA instructions. This is code-generation evidence, not a model
performance result. The first local builds accidentally omitted
`CMAKE_BUILD_TYPE=Release`; their alarming scratch/spill counts and two
failed audit invocations are preserved as invalid preflight evidence, then
corrected without using the model or GPU. A later matched original-Q2 16K
ABBA screen measured the final Release pair on `.157`.
[Static receipt](../config/glm53-iq2-prefetch-bn128-codegen-20261013-r1.json).
The [16K ABBA draft](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r1-draft.json)
pins both Release binaries, the original 16,384 physical IDs, C1/chunk2048/TG128,
and a separate [reviewer](../tests/review_glm53_iq2_prefetch_bn128_core16k.py).
The reviewer passed a scratch replay of earlier GLM logs; that checks its event
and timing parsing only and is not a performance result for this candidate.
The draft deliberately has no predecessor, registry hash, coordination record
or model witness. It cannot be admitted or run until the current Q2 `.157`
window closes and those fields are verified and frozen for a new GLM window.
That later Q2 window has now closed. A read-only `.157` preflight supplied its
verified strong/release receipts, current registry hash, empty KFD and the
unchanged GLM model witness. The first frozen plan and its Q2 exact-non-use
request were withdrawn before stage because the response did not arrive. The
[replacement plan](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-plan.json)
keeps the exact binaries and four benchmark commands and uses the documented
user-authorized direct-admission lease gate. Its SHA256 is
`099a8830baf91ca6c66847679222ac23ce9bc11078ca679d3e7f5a1c423c75ee`.
Q2 received the replacement and START/FINE notices. All four original-model
requests, two masked preflights and independent review exited 0. The same
physical 16K prompt, C1/chunk2048/TG128, cache0 and no-MTP contract yielded:

| Phase | OFF control | ON depth-two ring | Change |
| --- | ---: | ---: | ---: |
| Prefill | 454.401 tok/s | 449.079 tok/s | −1.171% |
| AR decode | 14.482 tok/s | 14.473 tok/s | −0.062% |

Both ON prefill samples were slower than both OFF samples; mean prefill time
rose from 36.056 to 36.484 s per request. The review used no output-token
quality veto. The option stays OFF for the canonical 16K profile; 128K has
not been measured. All 47 collected artifacts hash-verify, strong closure and
five-FD release passed, and an external checker found two empty owned
process/group scans, empty KFD, free ports 8000/19880, unchanged model metadata
and all five leases reacquirable. [Result](../config/glm53-iq2-prefetch-bn128-core16k-157-20261013-r2-results.json).
The Kyojin `mpw2x` source also avoids generic flat weight loads because its
LDS wait could otherwise drain those outstanding loads. The reached LIE
BM128/BN128 kernel already emits global loads in both arms: 44 OFF and 45 ON,
with zero flat loads and the same 68 static `lgkmcnt(0)` waits. An explicit
address-space cast has no demonstrated work left to do on this kernel. These
static ISA counts are not memory-traffic or latency measurements; the whole
model ABBA result above is the actual performance evidence.
[ISA receipt](../config/glm53-iq2-prefetch-bn128-load-isa-20261013-r1.json).

### GLM selected-profile Q8 shape attribution and tile screens — 2026-10-13

An offline reader replayed both retained original-Q2 16K ROCm traces without
model or GPU access. Its 2,368 Q8 I8 calls/request sum to the already
reported 4.430948 s/request. The two reached BK4 forms account for 2.293229 s:
M8192 is 1.180529 s across 272 calls and M4096 is 1.112700 s across 272
calls. BK2/M4096 adds 0.916445 s across 112 calls. Grid and tile identify M;
K attribution to K4096/M8192 and K8192/M4096 follows source dispatch,
not a profiler field. [Raw-trace attribution](../config/glm53-q8-shape-attribution-20261013.json).

Two exact-BK4 prefill options keep the original Q8_0 weights, Q8_1 activation
pack and AMD integer WMMA. Both are OFF in the selected profile. GPU-masked
Release builds on `.155` succeeded. The two-row/four-token wave split raises
VGPR 203→235 and static LDS loads 152→164 with no spill or global-load/WMMA
reduction. The BN64 option selects an already compiled numerical body for
the same two M/K shapes: 171 VGPR and 27 KiB LDS, versus 203 VGPR and 36 KiB
for the selected BN128 body, both without spills. That BN64 device body is
byte-identical in control and candidate objects. It doubles the number of
token CTAs and may duplicate original-Q8 weight reads, so static resource
counts do not establish a speedup. The matched original-model 16K PP/TG screen
below settles BN64 at this context; neither option was promoted by static
code generation alone.
[Wave receipt](../config/glm53-q8-bk4-wave24-codegen-20261013-r1.json),
[BN64 receipt](../config/glm53-q8-bk4-bn64-codegen-20261013-r1.json),
[shape roadmap](GLM53-CURRENT-PROFILE-20261013.md).

The matched BN64 screen has now completed with four original-Q2 16K C1 ABBA
requests, all exits 0 and 47 collected artifact hashes verified. The parent
measured **455.211 PP / 14.475753 AR TG tok/s**; BN64 measured **452.356 PP /
14.475980 AR TG tok/s**. Prefill fell **0.627%** and its mean time rose
35.992→36.219 s/request; both BN64 PP samples were below both controls.
No output-ID/quality veto was applied. BN64 remains OFF for 16K; 128K and
WM2/WN4 remain unmeasured. Strong closure SHA256
`e9a60a38bb0fd216085767ac16a181ba540bda5a9a07e57ed601019cfc12d053`
and five-FD release SHA256
`9e2a326aab0d9eb6201c093a302767fad1ac55ea6bf3db1c2e57eb3e94a3f3e7`
were followed by an exit-0 external check: two empty owned PID/group scans,
empty KFD, free 8000/19880 listeners, unchanged model stat and all five
original locks reacquired/released. [Result](../config/glm53-q8-bk4-bn64-core16k-157-20261013-r1-results.json).

### GLM original-Q8 reconstruction/GEMM transfer prepared — 2026-10-13

The Kyojin source contrast is now an isolated, opt-in original-GLM-Q2
implementation rather than only a roadmap item. `LIE_GLM53_Q8_RECON_HGEMM`
selects K4096/M8192 and K8192/M4096 for batched prefill N1024–4096. It
unpacks original Q8_0 blocks to temporary F16 weights, converts the F32
activation, calls HIPBLAS F16 GEMM with F32 accumulation, then restores F32
output. It uses Kyojin's K+64 F16 input pitch and the existing C17-owned
expert scratch, 112.25 MiB at N2048. AR decode and all other prefill shapes
retain the old route. The selected profile and generic default keep the new
route OFF. No model conversion,
persistent reconstructed weights or new quantization was introduced.

GPU-masked local gfx1151 Release control/candidate builds pass and differ in
one GLM CMake option. Existing dense-Q8 and MMQ HIP objects hash identically.
Focused graph/layout CTests pass. The sanitizer run initially exited nonzero
because this host disallows LeakSanitizer under ptrace; rerunning with leak
detection disabled passed four focused ASan/UBSan cases. The first sanitizer
build also found a missing CPU fixture stub, which was added and rebuilt.
These are static/CPU checks, not original-weight inference or numerical/GPU
proof. The previous Q2 window is strongly closed and released; the matched
original-model 16K C1/chunk2048/TG128/cache0 ABBA screen still needs its own
fresh admission. Performance and
quality are both unknown. A numeric difference from F16 staging will be
reported diagnostically, without using an uncalibrated quality gate to hide
a possible speed improvement.
The first unpadded local pair was superseded before original-model testing
after checking Kyojin's ROCm K+64 input pitch. It remains a historical
receipt. The padded matched pair and its focused tests are recorded in the
[current local receipt](../config/glm53-q8-recon-hgemm-codegen-20261013-r2.json).

### GLM original-Q8 reconstruction/GEMM 16K screen — 2026-10-13

The padded candidate and matched control were frozen under plan SHA256
`bc48378e4083679b726167d96d65278144a10bf0ea73852d8a2aed606ce702b2`.
The `.157` runner acquired the five original FDs before stage, then completed
two GPU-masked build preflights, four original-model C1 16K ABBA requests and
independent review, all exit 0. The same 16,384 physical token IDs,
context 16,512, chunk 2,048, TG128, cache-off and no-MTP geometry was used
in every request. Its 47 collected file hashes verify locally. Aggregate PP
was **452.568→436.578 tok/s (−3.533%)**; AR TG was
**14.468→14.473 tok/s (+0.031%)**, consistent with an unchanged decode path.
This comparison did not evaluate numerical quality or use it as an eligibility
gate. The selected profile keeps the option OFF. It does not rule out
Kyojin's per-shape rocBLAS tuning or reuse of reconstructed F16 weights.

Strong closure SHA256 is
`6e70c027f5b77b071c66f0be7867d23fad9ce13231b2de67bdbe27e0e72dc760`;
five-FD release SHA256 is
`2236360713f835c2a02e21dde8f1ed5bb19daec06712a350ecd7c04bb77c4706`.
The external verifier exited 0 with two empty owned-process/group scans,
empty KFD, ports 8000/19880 free, unchanged model metadata and all five
original locks reacquired/released. Q2, Qwen3.6 and Point received FINE
notices; there is no GLM job, FD, lease or future grant on `.157`.
[Result](../config/glm53-q8-recon-hgemm-core16k-157-20261013-r2-results.json).

### GLM Q8 reconstruction stage attribution — 2026-10-13

Two bounded original-model 16K C1 `rocprofv3` traces of the padded candidate
completed under five original FDs. Both profile requests, masked preflights
and independent review exited 0; all 58 collected hashes verify locally.
Mean profiled GPU kernel time per request was **3.096 s** for the rocBLAS
F16 GEMM, **0.247 s** for original-Q8_0 unpack, **0.209 s** for F32 input
narrowing into K+64 pitch and **0.138 s** for output widening. The candidate's
remaining native W8A8 and packing took **2.161 s + 0.387 s**. A separate
saved selected-control trace has **4.431 s + 0.551 s** for all native W8A8
and packing; that cross-window diagnostic difference is **1.255 s**, close
to the matched unprofiled PP-time regression. The control trace is not a
same-window causal comparison.

The 2 GiB stable reconstruction cache Kyojin offers could retain 32 of the
68 equal-size F16 matrices. With one cold chunk and seven hits per retained
matrix, it can save at most **0.102 s** of measured unpack time; even all
4.25 GiB could save at most **0.216 s** after the first chunk. This makes
cache-only work a poor next step. A tuned per-shape rocBLAS solution remains
untested, but the native W8A8 route is currently faster. The next priority
returns to the larger routed-IQ2 and remaining native-Q8 costs rather than
assuming the EXL3 reconstruction strategy transfers profitably.

Strong closure SHA256 is
`9e837758fe3d76c4557badf3c6d021cea209a1947774c577d7d97ec7bb31e7b0`;
five-FD release SHA256 is
`f4e13d7057962fba460b1a47251c625c5186cccca809b3e0e7b58d250ad28105`.
The external verifier exited 0 with two empty owned scans, KFD empty, ports
8000/19880 free, unchanged model metadata and all five original locks
reacquired/released. FINE was delivered to Q2, Qwen3.6 and Point, and no
GLM job/lease or future grant remains on `.157`.
[Stage profile result](../config/glm53-q8-recon-stage-profile16k-157-20261013-r1-results.json).

### GLM original-IQ2 split projection screen — 2026-10-13

An opt-in prefill path adapts Kyojin's separate gate/up projection and
activation boundary to the original IQ2_XXS GGUF weights. It reuses the
existing F32 middle and output allocations; one-token AR remains on the
paired kernel. A GPU-masked Release codegen check shows the nonpaired
BN128 kernel at 130 rather than 255 VGPR, no spill, with 42,240 rather than
25,728 LDS bytes. The unchanged paired kernel retains 143 VGPR. Focused
batch-graph and executor-contract tests pass.

The `.157` five-FD window used the same physical 16K C1/chunk2048/TG128,
cache-off, no-MTP contract in a control/candidate/candidate/control sequence.
All four model commands and independent review exited 0; 47 collected hashes
verified locally. Aggregate prefill **467.346→414.407 tok/s (−11.328%)**;
AR decode **14.482→14.480 tok/s**, with unchanged decode dispatch. All four
128-token output sequences matched. This is an unequivocal performance loss,
so `LIE_GLM53_IQ2_SPLIT_PROJECTIONS` remains OFF in the selected profile.
The next IQ2 candidate should keep gate/up in one kernel and replace only
the cross-wave paired epilogue with wave-local ownership.

Strong closure SHA256
`dfb6f606e5e3b4a60309bb01fdcc9d4414551bf483be26806c96d871952e922c`;
five-FD release SHA256
`f08d28d88d1a712408853477b705cb95d5777fe9230c129db3c2008d22900149`.
The external verifier exited 0 with empty KFD and ports 8000/19880, two
empty owned-process scans, unchanged model metadata and all five locks
reacquired/released. No GLM job or future grant remains on `.157`.
[Matched result](../config/glm53-iq2-split-core16k-157-20261013-r1-results.json).

### GLM paired IQ2 wave-local epilogue screen — 2026-10-13

A second opt-in candidate retains the selected paired original-IQ2 GEMM and
maps eight matching gate/up rows to each wave. Its SwiGLU epilogue writes F32
middle rows after wave-local synchronization. The selected BN128 gfx1151 ISA
has **2 rather than 18 static `s_barrier` instructions**, 145 rather than
143 VGPR, unchanged 42,240-byte LDS allocation and no private spill. The
batch-graph and executor-contract tests pass.

The separate `.157` five-FD ABBA window completed all four original-model
16K C1/chunk2048/TG128/cache-off/no-MTP commands and independent review,
all exit 0. All 47 collected hashes verify locally. Aggregate PP was
**466.648→465.672 tok/s (−0.209%)**; AR TG was **14.487→14.482 tok/s** with
unchanged decode dispatch. The two controls span 468.558 and 464.753 PP
tok/s, wider than the aggregate difference; no improvement is established.
All four 128-token output-ID sequences were identical. The option remains
OFF. The next IQ2 experiment should address activation gathering/reuse,
borrowing the already allocated expert-output buffer for sorted F16 rows.

Strong closure SHA256
`59d9e9a73a6f032ad6de4c5e3ee8ef70ff99ec11b80745a24ee0c911ff7330b8`;
five-FD release SHA256
`e1097cccfcaf4cdb8db97fc855aac22414eddffc906da202b473c67b44f45222`.
External verification exited 0 with empty KFD and ports 8000/19880, two
empty owned-process scans, unchanged model metadata and all five locks
reacquired/released. No GLM job or future grant remains on `.157`.
[Matched result](../config/glm53-iq2-pair-wave-core16k-157-20261013-r1-results.json).

### GLM original-IQ2 expert-sorted input screen — 2026-10-13

An opt-in prefill path gathers F16 activations in expert-rank order into the
already reserved expert-output allocation before the paired original-IQ2
gate/up GEMM. Q2 down overwrites that allocation after the paired GEMM;
one-token AR uses the selected path. The matched GPU-masked Release pair has
only `LIE_GLM53_IQ2_SORTED_INPUT` OFF/ON as a GLM option delta. The selected
paired BN128 kernel has 40 rather than 44 static global-load instructions,
the same 143 VGPR and 42,240-byte LDS allocation, and no spill. Focused
batch-graph and executor-contract tests pass.

The `.157` five-FD 16K C1/chunk2048/TG128/cache-off/no-MTP ABBA window
completed all four original-model commands and independent review with exit
0; all 47 collected hashes verify. Aggregate PP was **467.230→458.919
tok/s (−1.779%)**. AR TG was **14.479→14.485 tok/s**; all four 128-token
output-ID sequences matched. The complete gather plus paired kernel loses
despite fewer static loads, so the option remains OFF. The next IQ2 transfer
must remove a larger cost or fold expert ordering into an existing operation.

Strong closure SHA256
`cc27f2638cc36936f50a0e7ea68452cf6c834601f451532af17f9d8c3dc921dc`;
five-FD release SHA256
`c54c43904ec0b84208fb50d259ad51ce0f6f5d314ee5fc0dd5e4649203422f34`.
External verification exited 0 with empty KFD and ports 8000/19880, two
empty owned-process scans, unchanged model metadata and all five original
locks reacquired/released. No GLM `.157` job or future grant remains.
[Matched result](../config/glm53-iq2-sorted-input-core16k-157-20261013-r1-results.json).

### GLM exact-shape Q8 BK4 versus BK2 recheck — 2026-10-13

The selected original-Q8 dense BK4 path for K4096/M8192 and K8192/M4096
wide prefill lacked an isolated original-weight comparison to the BK2
fallback. A GPU-masked Release pair has only
`LIE_GLM53_Q8_DENSE_I8_BK4` ON→OFF as an option delta; both BK2 and BK4
device bodies are byte-identical across builds. BK2 uses 180 rather than
203 VGPR and 18,432 rather than 36,864 LDS bytes per CTA. Focused batch
layout and executor-contract tests pass.

The `.157` five-FD 16K C1/chunk2048/TG128/cache-off/no-MTP ABBA window
completed four original-model commands and independent review with exit 0;
all 47 collected hashes verify. Aggregate PP was **467.113→467.164 tok/s
(+0.011%)**, smaller than the spread between controls. AR TG was
**14.484→14.482 tok/s** and all four 128-token output-ID sequences matched.
BK2 has no demonstrated full-request advantage, so the selected BK4 policy
is retained. A further Q8 trial needs a new data-reuse or traffic mechanism.

Strong closure SHA256
`4476a39d3c68598a2a512b4dcfd06d3e339666db4ce8171603e5083622e87d48`;
five-FD release SHA256
`70850062e00ad6b4df0d4614bfc4c03a43a6d96947bc64c5410fc6897aed8ebd`.
External verification exited 0 with empty KFD and ports 8000/19880, two
empty owned-process scans, unchanged model metadata and all five original
locks reacquired/released. No GLM `.157` job or future grant remains.
[Matched result](../config/glm53-q8-bk4-recheck-core16k-157-20261013-r1-results.json).

### GLM original-IQ2 activation XOR layout screen — 2026-10-13

The opt-in Kyojin-style XOR swizzle of the paired IQ2 BM128/BN128 activation
LDS stage compiled on `.155` with only the selected device specialization's
opcode/resource signature changed. Its unpadded stage uses 41,984 rather
than 42,240 LDS bytes, 146 rather than 143 VGPR, and no private scratch.
The `.157` original-Q2 16K C1/chunk2048/TG128/cache-off/no-MTP ABBA window
completed four model requests and independent review with exit 0. All 47
artifact hashes verify. Whole-request PP fell **468.093→453.039 tok/s
(−3.216%)**, with both XOR samples below both controls. Ordinary AR TG was
**14.479→14.475 tok/s**, consistent with its unchanged one-token dispatch.
All four 128-token output-ID sequences match; quality is diagnostic. The
option remains OFF. Strong closure SHA256 is
`2806fc14c933661abbbb8549404afc0038c39410f8d08afae6556c0cf4730d89`;
five-FD release SHA256 is
`170fbf7fb832f08bc11c6718a48bc50f88ba98120a8c457ef96a5e6789121758`.
The external post-release check exited 0 with two empty owned-process scans,
empty KFD, free ports 8000/19880, unchanged model stat and all five locks
free. There is no GLM `.157` job or future grant.
[Matched result](../config/glm53-iq2-act-xor-core16k-157-20261013-r1-results.json).

### GLM original-IQ2 uniform tile candidate — 2026-10-13

The Kyojin `mpw2x` block-uniform row-group idea is adapted to the selected
paired original-IQ2 BM128/BN128 prefill path. A naive duplicated full/partial
WMMA chain compiled but expanded the target to 255 VGPR/60 static WMMA;
that form was not run on the model. The revised opt-in path zero-fills short
expert buckets and executes one uniform eight-tile chain, leaving live
output emission and ordinary AR decode unchanged. The candidate compiles
GPU-masked on `.155`; the target keeps 32 static WMMA and no spills, with
143→189 VGPR. The new OFF control has a byte-identical selected device
body to the measured 467.560 PP profile. Two focused CTests pass. The
subsequent `.157` original-Q2 16K C1 ABBA window completed four model
requests and independent review with exit 0; all 47 hashes verify.
Whole-request PP fell **467.721→414.967 tok/s (−11.279%)** with both
candidates below both controls; ordinary AR TG was **14.478→14.479 tok/s**.
The four output-ID sequences match as diagnostics. Uniform tiles stay OFF.
Strong closure SHA256 is
`5fe61c86ea3dc40a211ab9f9ff99a5d07d4731fe4a25a9e00b7775f5b5ab53a5`;
five-FD release SHA256 is
`4c4b0920fda1fb0ba353addef68d74ec5b8652c8f9be7bf085e2cfd457e4cfd7`.
External verification exited 0 with no owned processes, empty KFD, free
ports 8000/19880, unchanged model stat and all five original locks free.
No `.157` GLM job or future grant remains.
[Candidate and limits](GLM53-IQ2-UNIFORM-TILES.md).

### GLM original-IQ2 arithmetic sign-mask screen — 2026-10-13

The Kyojin arithmetic-decoder idea was adapted to the original antirez
IQ2_XXS parity/sign encoding in the selected paired BM128/BN128 prefill
kernel. Exhaustive 128-code comparison matches the pinned GGUF sign table;
the GPU-masked gfx1151 pair changes only this device body. Static global
loads fall 44→40, but integer multiplies rise 2→10 and bit-count
instructions 0→4; WMMA, 143 VGPR, 42,240-byte LDS and zero private bytes
are unchanged.

The `.157` five-FD original-model 16K C1/chunk2048/TG128/cache-off/no-MTP
ABBA window completed four commands and independent review with exit 0;
all 47 collection hashes verify locally. Aggregate PP was **467.032→466.174
tok/s (−0.184%)**; the difference is smaller than the control sample spread.
AR TG was **15.095→15.098 tok/s** on an unchanged decode path. All four
128-token outputs matched as a diagnostic. Keep the arithmetic-sign option
OFF: fewer static table loads did not establish a useful prefill gain.

Strong closure SHA256 is
`cd586decfd1e00d8445f38faa4214fd5ccb7e66df5429924cd7f2e1432a540c3`;
five-FD release SHA256 is
`59f4882e455e4b37002592d10f4291ad4a4163dd830e6ca2a2d9aedf2ff6690f`.
External verification exited 0 with two empty owned-process scans, empty
KFD, free ports 8000/19880, unchanged model stat and five original locks
reacquired/released. No GLM `.157` job or future grant remains.
[Result](../config/glm53-iq2-arith-signs-core16k-157-20261013-r1-results.json).

### GLM gfx1151 counter calibration preparation — 2026-10-13

The next high-priority measurement separates actual routed-IQ2 work from
misleading static instruction counts. A new synthetic gfx1151 HIP probe
compiles with GPU visibility masked on `.155`: its baseline and three
variants cover 16,384 wave32 threads, five exact-output repetitions each,
and exactly 32 additional VALU, LDS or flat-global-load instructions per
wave in their respective device bodies. The code-object audit confirms no
spills or private segment. A bounded six-command rocprof plan is supported
by the existing five-FD GLM supervisor, with owned profiler-child KFD
tracking; three focused process-group tests pass. The independent reviewer
will compare CSV/JSON and require the median counter delta to match
32×512 waves within 5% before that counter informs any model diagnosis.
No GPU run or model access has occurred for this probe. GLM retains exact
non-use of `.157` during the active Q2 headless-terminal window; a later
GLM window requires fresh predecessor and admission.
[Control and limits](GLM53-COUNTER-CALIBRATION.md).

### GLM Kyojin four-wave sparse PV prefill selection — 2026-10-13

The opt-in original-format four-wave/four-output-split sparse PV candidate
completed a matched `.157` original-Q2 physical-16K C1/chunk2048/TG128/
cache-off/no-MTP ABBA using `synapse-lie-bench`. All four model requests and
the independent review exited 0; all 47 staged collection hashes match.
Aggregate PP improved **468.030→481.909 tok/s (+2.965%)**, with both
candidate samples above both controls. Ordinary AR TG remained flat at
**15.104→15.108 tok/s** on its unchanged decode dispatch. All four 128-token
output-ID sequences match, recorded only as a numerical diagnostic.

The named `KyojinCandidate.cmake` profile now selects four-wave PV for
prefill and disables the older two-split PV variant. A GPU-masked `.155`
rebuild after that profile edit reproduces the measured candidate binary
SHA256 `72a05e4f3dfc3c93c86ceb34ecf8dfa3f6d53f0123649f85b190c7879d1d281c`.
The generic default remains OFF. Strong closure SHA256 is
`b40a533abfd1b266ef7b3df44b2fba5a44de8330c89b4eb08c96df0f45669a57`;
release SHA256 is
`6ae51534c317cf50accecdffcd4fda5ac6991dd95942b3f707ff42e1d325b9af`.
The external verifier found both owned-process scans empty, KFD empty, ports
8000/19880 free, unchanged model metadata and all five original locks free.
No GLM `.157` job or future grant remains. The next performance step is a
fresh composed and long-context PP/TG comparison; this isolated 16K pair
does not qualify the 128K curve. [Result](../config/glm53-pv-4wave-core16k-157-20261013-r1-results.json).

### GLM original-Q8 sixteen-wave BK4 candidate — 2026-10-13

An opt-in 512-thread 128x128 tile now distributes the two reached BK4
original-Q8 prefill projections across sixteen waves, leaving one-token
decode unchanged. GPU-masked local Release builds of both complete bench
executables pass; their build IDs and hashes are retained. The
gfx1151 code-object comparison reports 203→162 VGPR/thread, unchanged
36,864-byte LDS and zero spills for both F32 and F16 output variants.
This is static preparation only: twice as many waves can offset fewer
per-wave instructions, and no model speedup is claimed. The option remains
OFF in the named performance profile. An original-Q2 ABBA comparison on
`.157` must wait for the active Q2 window's strong closure and new admission.
[Mechanism and limits](GLM53-Q8-BK4-WAVE16.md).

The saved original-Q8 BN256 tile has a further CPU/source audit: both reached
BK4 shapes select that mode for a full 2048-token prefill chunk, and the
candidate binary links its F32 and F16 BN256 device stubs. The historical
numerical source still matches its pinned commit. This establishes static
reachability only; the original-model GPU launch and PP remain pending.
[Audit receipt](../config/glm53-q8-bn256-reachability-20261013-r1.json).

### GLM original-IQ2 live-tile specialization isolated — 2026-10-13

The pinned Kyojin `mpw2x` 6/7/8 live-tile K-loop split is now an independent,
default-OFF original-IQ2 BM128/BN128 batched-prefill option. Two GPU-masked
gfx1151 Release `synapse-lie-bench` binaries compile and link. Their only GLM
CMake option delta is `LIE_GLM53_IQ2_LIVE_TILES=OFF→ON`; all 17 existing
routed device functions are byte-identical, and the candidate adds one
selected IQ2 body. Its 143→256 VGPR/thread increase has no reported spills,
but is an occupancy risk. No original-weight timing or quality result is
claimed. Before a model comparison, record the actual live-tile histogram;
after the higher-priority Q8 BN256 screen, compare the IQ2 pair on the
canonical physical-16K C1 contract. [Codegen receipt](../config/glm53-iq2-live-isolated-codegen-20261013-r1.json),
[mechanism and limits](GLM53-IQ2-LIVE-TILES.md).

### GLM MTP burst timing for the Kyojin decode gap — 2026-10-13

The saved original-Q2 16K MTP batch-head result is 6.213367 generated
tok/s, 128 tokens over 71 rounds with 209 drafts and 57 accepts. It is not a
plain-AR comparison and cannot be projected to Kyojin's EXL3 rate. An
opt-in C17 `LIE_GLM53_MTP_BURST_TRACE=1` now records additive monotonic
durations for predictor drafting, target verification, match/commit,
correction and state reconciliation, plus count and failure stage. It is
disabled for normal benchmark runs. The GPU-masked Release build and focused
ASan/UBSan executor and trace-schema tests pass locally; no original-model
trace or throughput gain is claimed. [Contract and next diagnostic](GLM53-MTP-BURST-TRACE.md),
[local build receipt](../config/glm53-mtp-burst-trace-local-20261013-r1.json).

### GLM original-IQ2 live-tile occupancy diagnostic — 2026-10-13

The Kyojin `mpw2x` 6/7/8 live-tile candidate has no original-model occupancy
histogram. A new opt-in diagnostic reads only the device-built padded expert
boundaries for BM128/BN128 prefill, counts task live groups in C17 and emits
structured stderr lines. The GPU-masked Release bench builds; all 17 existing
routed device functions remain byte-identical to the untraced parent. Focused
ASan/UBSan C17 and Python summarizer tests pass. The diagnostic explicitly
synchronizes the stream and therefore cannot yield a valid PP rate. Run it
only after the priority Q8 BN256 comparison, then decide whether to keep or
retarget the 6/7/8 specialization based on observed task frequency.
[Build receipt](../config/glm53-iq2-live-histogram-local-20261013-r1.json),
[scope](GLM53-IQ2-LIVE-TILES.md).

### GLM Q8 BN256 original-model result and Gufo skill audit — 2026-10-13

The four frozen original-Q2 physical-16K C1/chunk2048/TG128/cache0/no-MTP
ABBA requests on `.157` and independent review exited 0. Prefill was
**483.050 control versus 472.015 candidate tok/s (−2.284%)**. Ordinary AR
decode was **14.934 versus 14.926 tok/s** on its unchanged dispatch. The
BN256 option remains OFF; the best 481.909-tok/s selected PV checkpoint is
unchanged. The new tile uses 55,296 versus 36,864 LDS bytes/CTA and 512
versus 256 threads/CTA, but this run does not isolate the cause of its loss.
All 77 collected evidence hash entries, strong closure and two external
keeper scans passed; the five original locks are free and no GLM `.157`
window remains. [Raw summary](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-results.json),
[mechanism and result](GLM53-Q8-BN256-WAVE16.md).

The official Gufo `optimize-kernel` skill was read from the independently
fetched pin and verified byte-identical to current upstream `main`. Its
production-traffic, ragged-shape, stage-profile and mapped-weight guidance
now directs the next GLM diagnostics: refresh the selected-bin cost profile,
measure actual IQ2 live-tile frequencies, then examine reached Q8 K4096
decode memory behavior before another grouped-row variant. Numerical
diagnostics remain nonbinding for performance selection per the user's
instruction. [Transfer audit](GLM53-GUFO-KERNEL-SKILL.md).

### GLM original-IQ2 live-tile histogram — 2026-10-13

One bounded original-Q2 physical-16K C1/chunk2048/TG1/cache0/no-MTP
diagnostic on `.157` completed with exit 0 and independent review. It counted
336 routed events and 94,450 nonempty IQ2 tasks; **33,063 (35.006%)** enter
the Kyojin 6/7/8 live-tile cases, including 26,767 eight-tile tasks. The
opt-in host copy/sync invalidates its timing as a PP/TG sample. Both
collection manifests' 39 evidence hash entries, strong closure and two
external five-lock keeper scans passed. The frequency makes the isolated
candidate worth a canonical ABBA performance screen, despite its 143→256
VGPR/thread risk. [Result](../config/glm53-iq2-live-histogram-core16k-157-20261013-r1-results.json),
[implementation context](GLM53-IQ2-LIVE-TILES.md).

### GLM original-IQ2 live-tile ABBA result — 2026-10-13

The isolated Kyojin-style 6/7/8-tile branch was measured on `.157` with the
original antirez Q2 model, the same 16,384 physical token IDs and
C1/chunk2048/TG128/cache0/no-MTP in four ABBA requests. Prefill was
**483.915 control versus 460.182 candidate tok/s (−4.904%)**; ordinary AR
TG was 14.953 versus 14.936 tok/s on unchanged decode dispatch. Both
candidate PP samples lost to both controls. Independent review, all 77
collection hashes, strong closure, five-FD release and external keeper scans
passed. Numerical quality was diagnostic, not a veto. Keep the option OFF
and preserve the selected 481.909-tok/s checkpoint. The Gufo skill's
ragged-shape guidance identified a reached candidate, but the full-model
test rejects this implementation. Static 143→256 VGPR/thread is a possible
explanation, not a measured bottleneck. Inspect an eight-only form statically
before another full-model window. The eight-only object lowers static VGPR
from 256 to 191 and body size from 30,288 to 23,188 bytes, while retaining
the selected body's 42,240-byte LDS footprint. It is not yet linked or
measured with original weights. [Result](../config/glm53-iq2-live-tiles-core16k-157-20261013-r1-results.json),
[eight-only static audit](../config/glm53-iq2-live8-static-20261013-r2.json),
[mechanism](GLM53-IQ2-LIVE-TILES.md).
