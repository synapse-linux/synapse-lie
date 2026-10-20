<!-- SPDX-License-Identifier: MIT -->
# MTP development

October18 lookup candidate: the C17 copy-aware prepare/finish/commit and its
Session source binding are implemented, with7,040 original-source control
comparisons,840 commit cases and twelve normal/sanitizer host CTests. The
internal `LIE_QWEN_MTP_PROMPT_LOOKUP=1` route is for qualification only and
remains OFF; public `--mtp` continues to select the qualified reduced-head
DS4 path. Wider target verification, original-Q2 probability/RNG/state and
performance acceptance are pending. R91/r93 now build the provider and both
products. R92 exposed an actual singleton caller still capped at three rows;
the corrected opt-in caller is under a separate r94 model diagnostic. Build
success and host selector tests do not qualify the wider target arithmetic.
See the
[cycle receipt](validation/refactor-e09-v-prompt-lookup-cycle-2026-10-18.json)
and the existing E09.V checklist; neither116TG nor repair of the normal6/8K
deficit is claimed.

The numerical capture client accepts optional `--prompt-text TEXT` (nonempty,
at most65,536 bytes) to exercise copying on fixed repetitive requests across
its existing six sampling profiles. It records the actual physical prompt IDs;
this is a qualification input, not a new MTP production option or a benchmark.
The default prompt remains unchanged and `--tools` retains its fixed oracle.
Empty/oversized prompts and mixing tools with a custom prompt fail before
creating the output directory. The native AR/MTP format contracts pass normally
and under ASan/UBSan; no new original-model sampled-copy result is implied.

`feature/mtp` adds verified multi-token generation to the shared C17 core,
HTTP server and core benchmark client. The contract is model-neutral; the first
real binding delegates predictor execution, target verification, sampling and
rollback to the pinned Gufo Qwen3.8 Flash Next provider.

**Status:** original-weight functional checks pass on `.157`: verified output,
greedy target-AR control, sampled rejection, RAM/SSD continuation and reactive
backpressure/cancellation. The [GPU receipt](validation/vision-mtp-gpu-2026-10-03.json)
records the tested C17 sampler/vision checkpoint (`bec0955`), scope and retained
failures. Later [Point functional checks](validation/point-functional-integration-2026-10-04.json)
and [reactive/vision gates](validation/point-r5-integration-2026-10-04.json) also
pass within their frozen binary scope. Served AR/MTP comparisons are available
through near 256K in the [Point results](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md).
Independent numerical/quality, allocation-exact memory and broader fault gates
remain open; these results do not qualify MTP at 1M.
[Joint configuration](../guides/USAGE.md#mtp-with-images) uses the same core,
reactive output flow and RAM/SSD state.

The October 18 original Qwen Q2 integrated-predictor checks load and execute
the embedded layer-48 predictor after the selected wrapper was taught to
admit MXFP4 expert-down rows to the existing owned HIP vector kernel.
The pre-fix `--mtp` path failed numerical qualification: the repeated original
2K C1 AR/MTP comparison first differed at output index 13 (AR token 26, MTP
token 185527). Limiting the predictor to one proposal did not remove the
mismatch.
A fresh session prefilling the original 2K IDs plus the first 13 AR outputs
produced 16 identical AR/MTP outputs, but cannot establish equivalence with
the earlier decode history: that fresh AR run itself differs from the original
AR continuation at its third output. Its frozen reviewer correctly exited 1
because the reviewer assumed those two histories were interchangeable; the
same-session comparison is retained separately.

A two-row scalar HC gate/mix experiment compiled and ran on the original Q2
model, but reproduced the same first mismatch. It was reverted rather than
promoted. The experiments are recorded in local
[r5](../../evidence/refactor-e09-v-mtp-20261018/r5/),
[r6](../../evidence/refactor-e09-v-mtp-20261018/r6/) and
[r7](../../evidence/refactor-e09-v-mtp-20261018/r7/) evidence. R7's independent
diagnostic review passed, all 21 artifacts hash-verified and the GPU window
strongly closed; its review is not a parity pass. No Q2 MTP quality or speed
claim follows from these timings. The earlier Point and fixture receipts do
not qualify this Q2 weight format.

The opt-in r8 cycle trace shows that the first divergent continuation follows
an accepted draft: after accepting token 192537, MTP selected token 185527
where AR selected 26. The predictor proposed 26 at that point, so the trace
alone did not identify whether target verification or retained state was wrong.
The bounded r9 diagnostic forced rejection of every proposal. It accepted zero
drafts, yet AR/MTP output first diverged at index 6 after three rejected
speculative cycles and a return to ordinary decode. Thus repairing only the
accepted-draft branch cannot establish parity. R8 and r9 each completed their
diagnostic review, verified 21 artifacts, strongly closed and released the five
original FDs; neither used a quality or performance gate. The temporary trace
and forced-rejection code was removed from the source after r9. Evidence is in
[r8](../../evidence/refactor-e09-v-mtp-20261018/r8/) and
[r9](../../evidence/refactor-e09-v-mtp-20261018/r9/).

The relevant DS4 source is the **Qwen3.8 branch on `.157`**, not the older
local DS4 checkout: `/home/paperboy/ds4-launcher/llm/antirez-main`, branch
`main`, commit `0aaea5a238fb41a35106a551e73c8409dfb751ac`. Its `ds4.c`
SHA256 is `8f546837c0032a24b381052253244a34e10b7eea2647e97862cb4967b8604b89`;
its MIT `LICENSE` SHA256 is
`4a8a1358f5b048627d71e4988de0bafd386f4988991929629e6cb9e29b7b9b2f`.
The source was read remotely without modifying DS4. The user authorized
copying necessary MIT portions with attribution; none has yet been copied.

DS4's Qwen3.8 verifier snapshots the state after each accepted prefix row:
GDN state and convolution history, PLE history and n-gram context, position,
and the relevant target logits. It restores that whole frontier on a rejected
draft. An optional pre-verification snapshot supports exact-sampling rewinds.
The separate DSpark/Metal verifier warns that a batched pass can differ from
one-token decode because floating-point reductions change order, and includes
a sequential fallback. That fallback is not part of this Qwen3.8 cycle and
cannot be assumed to qualify it. LIE already restores GDN/convolution,
PLE/ngram and position on a partial speculative rejection. Source comparison
alone therefore does not prove which field or numerical path caused the Q2
divergence.

The [same-prefix diagnostic receipt](validation/refactor-e09-v-mtp-frontier-2026-10-18.json)
records four bounded original-Q2 windows. R10 failed before output comparison:
the host `Session` snapshot refuses an unsynced context after `PrepareDecode`.
R11 used the device snapshot and found different scalar and two-row verifier
logits on the same prefix. R12 added a scalar snapshot/restore replay: its
logits matched the original scalar logits exactly in all 11 measured cycles,
while the batched verifier still differed. R13 also compared the second row
with two sequential one-token forwards. At position 2059, after draft token
192537, sequential scalar row 1 chose 26 and batched verifier row 1 chose
185527. Those are precisely the first different AR/MTP output tokens at
output index 13. An earlier row-0 top-token mismatch at position 2053 did not
immediately change the output stream. These measurements identify the
batched-verification numerical path as the immediate cause of the observed
index-13 choice; they do not prove all rejected-draft paths correct.

The temporary diagnostic code was removed and the clean bench binary was
restored to its original SHA256. Each window strongly closed and recorded a
registry release. The owner had waived the five original FD locks, so these
windows did not acquire them; live admission and external checks still ran.
The r10 failure and all review results remain retained.

R14 proved that singleton `kVerify` and ordinary scalar decode produce exactly
the same logits, while the two-row verifier does not. R15 replaced the two
verifier logit rows with exact scalar logits but kept the two-row device state;
AR/MTP then diverged earlier, at output index 6. The logits-only repair is
therefore insufficient. R16 ran two scalar target forwards, captured the
first-token GDN/convolution and PLE/ngram state for rollback, and retained the
two trunk hidden rows in order. On the original Q2 model, the 2K C1, 16-output
AR and depth-one MTP runs produced identical output IDs; MTP drafted 10 tokens
and accepted 5. The independent review passed, all 21 collected artifacts
verified, and external retirement passed. This is a functional parity result
for this one geometry. The serial diagnostic took 0.813 s to decode versus
0.581 s for AR; these single samples are not a speed benchmark or promotion.

The selected provider now records the exact serial target route in a tracked
source recipe, limits Qwen MTP to one draft per verification, and executes
MTP batch sessions through the same scalar path until a batched numerical
route passes parity. The generated, F32-attention-OFF bench/server product
links. Its original-model r17 comparison at physical 2K and 8K, C1/TG64
produced identical AR/MTP output IDs in both cases. MTP drafted/accepted
23/9 tokens at 2K and 25/13 at 8K. The independent review passed, 31
artifacts hash-verified and the external retirement check passed. Decode
took 2.957 versus 2.294 seconds at 2K and 2.933 versus 2.295 seconds at
8K (MTP versus AR); each is one diagnostic sample, and MTP is not promoted
for speed.

The r18 C2 AR benchmark stopped before its MTP arm because its own two AR
users disagreed at output index 13; the benchmark correctly reported
`reproducible output drift` and exited 1. R19 therefore tested the separate
MTP C2 path against r17's hash-pinned scalar AR first 32 tokens. Both MTP
users matched those IDs exactly; each drafted 21 tokens and accepted 9.
R18's failure remains evidence of a distinct batched-AR numerical problem;
its cause relative to the earlier build has not been isolated. It is not an
MTP parity pass. R18 and r19 both strongly closed and passed external
retirement checks. The [limited original-model receipt](validation/refactor-e09-v-mtp-exact-q2-2026-10-18.json)
records all hashes and scope. Serving, longer contexts, fault recovery and
speed qualification remain open. DS4 Qwen source remains a read-only MIT
reference; no project code was copied. Synthetic bench/HTTP contracts alone
are not numerical qualification.

The subsequent [shared-core corpus walk](../../evidence/refactor-e09-v-mtp-corpus-20261018/r3/)
uses `synapse-lie-bench --suite corpus-walk-core` on the original Q2 model,
the same physical 2K/4K/6K/8K prefixes, C1, chunk 2048 and TG128. Two AR and
two MTP arms passed independent full-128-token ID parity at every frontier.
The matched per-arm mean executor rates were:

| Physical prefix | AR PP | MTP PP | AR TG | MTP TG |
| ---: | ---: | ---: | ---: | ---: |
| 2K | 1557.49 | 1488.72 | 27.96 | 22.67 |
| 4K | 1429.84 | 1455.37 | 27.97 | 22.65 |
| 6K | 1443.71 | 1453.08 | 28.01 | 21.33 |
| 8K | 1457.13 | 1448.88 | 27.97 | 23.51 |

The PP/TG rates are tokens/s under `core-corpus-walk-v1`, excluding prefix
cache transfer and queue time. MTP decode is 16–24% slower here, so the exact
serial verifier remains a correctness path, not a performance promotion. It
executes two singleton target forwards even when the draft is rejected;
batched two-row verification remains numerically divergent. An exact faster
verification path still needs a separate numerical gate. The prior direct
`corpus-walk-v2` historical/current AR ABBA evidence is retained under
[r2](../../evidence/refactor-e09-v-mtp-corpus-20261018/r2/); those absolute
rates use a different measurement contract and cannot be merged with this table.

The later r7 same-geometry comparison, after the exact-serial latency guard,
passes output-ID parity but stays below AR. Matched MTP/AR PP is
1521.08/1587.13 at 2K, 1484.40/1510.67 at 4K, 1460.20/1496.92 at 6K and
1460.68/1484.14 at 8K. Matched MTP/AR TG is 27.05/27.90, 27.24/27.94,
27.28/28.00 and 27.24/27.97 respectively. The guard produced only one draft
at each frontier; it is almost an AR fallback and cannot meet a +50% TG target.
The earlier r6 product crashed before inference from a misplaced policy-setter
call; its failure and corrected r7 build are both retained in the local evidence.

The pinned DS4 Qwen production source (`.157`, commit
`0aaea5a238fb41a35106a551e73c8409dfb751ac`, `ds4.c` SHA256
`8f546837c0032a24b381052253244a34e10b7eea2647e97862cb4967b8604b89`,
`ds4.c` prompt-sync path around line 75313 and decode path around line 74102)
does not run its predictor across prompt chunks. LIE does: each prefill chunk
except its last row runs `MtpForward`, and the next chunk calls `catch_up`.
This is a concrete PP cost candidate, not yet a measured attribution of the
entire delta. The opt-in `LIE_QWEN_MTP_LAZY_PREFILL=1` source recipe ports the
phase boundary with LIE-owned code and retains exact target verification;
its [r8 original-Q2 matched core corpus walk](../../evidence/refactor-e09-v-mtp-corpus-20261018/r8/)
passes all 128 output-ID comparisons at 2K/4K/6K/8K and independent review.
The per-arm means in tok/s are:

| Physical prefix | AR PP | Lazy MTP PP | AR TG | Lazy MTP TG |
| ---: | ---: | ---: | ---: | ---: |
| 2K | 1587.623 | 1588.308 | 27.945 | 27.005 |
| 4K | 1509.051 | 1507.032 | 27.964 | 27.245 |
| 6K | 1495.768 | 1495.637 | 28.007 | 27.277 |
| 8K | 1472.319 | 1478.508 | 27.989 | 27.021 |

The PP delta is -0.13% to +0.42%; the r7 MTP prefill loss no longer appears
in this matched scope. Decode is still 2.57–3.46% below AR. The serial target
verifier caps drafts at one and the observed 128-token walks drafted only one
token per frontier. Earlier predictor KV slots remain zero-filled in this
candidate, so acceptance, snapshot continuation and serving need further
qualification before it becomes the default. The r8 strong closure SHA256 is
`42ba8734026d991cdb3d16fdc45ee571cab4d89a0ffdfb345204ce0e54d43e86`;
release SHA256 is `1221f43fa6560c290dbf224a20bf2c2623db0b35e97871800a6a6208069658b2`.
No DS4 runtime dependency was added; the MIT prompt/decode phase behavior was
adapted inside LIE.

The opt-in `LIE_QWEN_MTP_DS4_VECTOR=1` r9 corpus diagnostic then used a
multi-row greedy target verifier. It did not qualify: 128-token output streams
first differ from matched AR at index 13/6/28/24 for physical 2K/4K/6K/8K,
and TG is 5.13–5.53% lower than AR. PP stays aligned. The independent review
passed data collection and strong closure, but `quality_assessed=false` means
it was not a numerical or task-quality pass. Evidence is
[retained here](../../evidence/refactor-e09-v-mtp-corpus-20261018/r9/).

The next selected opt-in recipe adds the DS4 MIT cycle's initial ordinary
target step, predictor position after that step, and adaptive 2/3-row greedy
depth from an eight-cycle first-draft acceptance window. These are LIE C17
control decisions; HIP numerical execution still uses the selected provider.
The scheduler's runtime window resets conservatively after snapshot restore,
because the existing draft-policy snapshot stores only the older Gufo length
history. This candidate still needs original-Q2 numerical and task-quality
checks, a measured kernel/host cost attribution, sampled-path and cohort
checks, and a versioned policy snapshot before it can be the default. No
accelerated decode or full DS4 equivalence is claimed.

The follow-up [r10](../../evidence/refactor-e09-v-mtp-corpus-20261018/r10/)
and [r11](../../evidence/refactor-e09-v-mtp-corpus-20261018/r11/) original-Q2
greedy core walks qualified collection and resource closure, but not MTP. Both
diverge from matched AR output at physical 2K/4K/6K/8K. In r11, MTP PP is
within -0.21% to +0.84% of AR; TG changes -3.39%, -4.18%, +6.84% and
-6.68%. The r11 recipe also retains the DS4 cycle's tagged session-depth
state, prompt-change invalidation and point-mass sampled proposal. The
[r12 sampled 2K diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r12/)
used temperature 0.8 and seed 42: both AR repetitions match, both MTP
repetitions match, but AR and MTP differ from token 5. MTP accepted 32 of 94
drafts and decoded at 16.16/16.42 tok/s versus AR 26.06/26.77 tok/s;
PP remained about 1,590 tok/s. These are four single diagnostic arms, not a
quality or performance promotion. All 31 r12 collected hashes verify and the
external post-release check passed. The opt-in sampled route in r12 used two
serial target forwards per draft; DS4 uses a two-row target pass. A separate
manifest for that two-row sampled route remains a candidate until its
numerics, task quality, cache continuation and speed are checked. The
default remains the previously selected AR path.

The [r13 sampled 2K diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r13/)
used the same original Q2 model, seed, temperature and four-arm order as r12,
with the two-row target verifier enabled. Both masked preflights, four model
commands and independent review exited 0; all 31 collected hashes and the
external closure check passed. Mean PP was 1587.676 AR versus 1590.170 MTP
tokens/s. Mean TG was 26.858 AR versus 23.706 MTP tokens/s, an 11.7% MTP
regression. The MTP arms drafted 92 tokens and accepted 35. Each mode repeated
its own output IDs; AR and MTP differed first at index 5. Exact speculative
sampling can consume random draws in a different order, so this comparison
does not assess answer quality. The two-row verifier removed most of r12's
sampled decode penalty but did not make MTP faster than AR. The next candidate
replays a rejected residual token in the same cycle, matching the read-only
MIT DS4 implementation; it remains opt-in until original-model and quality
checks pass.

The [r14 eager-correction diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r14/)
then replayed a rejected point-mass residual token after target rollback in
the same cycle, following the MIT DS4 sequence. All four original-Q2 model
commands and independent review exited 0, 31/31 collected hashes matched,
and the external closure scan passed. Mean PP was 1589.051 AR versus
1590.102 MTP tokens/s; mean TG was 26.849 AR versus 23.041 MTP tokens/s.
The MTP arms drafted 63 tokens and accepted 16, producing repeatable but
different continuations from r13. A subsequent code audit found that the
singleton residual forward overwrote verifier hidden row 0 before predictor
catch-up could consume it. Thus r14 is a **failed numerical candidate**:
its rates describe that defective build and must not qualify the algorithm.
The follow-up candidate writes the residual hidden row into slot 1 and retains
the verified anchor in slot 0. Its core C17 replay ordering and replay-failure
path pass focused ASan/UBSan checks; original-model qualification remains open.

The [r15 corrected-hidden diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r15/)
uses that dedicated hidden row and prepares the next predictor draft before
the following target cycle. The original Q2 model completed all four 2K
sampled arms and independent review; all 31 collected hashes and the external
release check passed. AR decoded at 26.724/26.904 tokens/s and MTP at
20.655/23.899 tokens/s. MTP accepted 21 of 63 draft tokens in each repetition.
Prefill remained about 1,590 tokens/s in both modes. Within-mode output IDs
repeat, but AR and MTP differ from token 5. This confirms execution and
resource retirement at one sampled geometry, not answer quality, numerical
equivalence, or a performance gain. The candidate remains opt-in. Greedy
2K–8K equivalence, cache continuation, three-row verification, and task
quality remain qualification gates for complete DS4 behavior.

The [r16 greedy corpus diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r16/)
used the same corrected binary at physical 2K/4K/6K/8K. Four original-Q2
walks, independent review and 31/31 artifact hashes passed; the external
release check also passed. MTP and AR output IDs still first diverge at
tokens 22/4/4/22 respectively, exactly as in the earlier r11 candidate.
This isolates the greedy divergence from the r15 residual hidden-row change.
MTP decode rates were 26.94/26.69/29.80/26.01 tokens/s in the first MTP
walk, against approximately 27.97/27.97/28.00/27.96 for AR. These timing
samples cannot qualify an implementation whose greedy outputs diverge. The
next diagnostic compares host verification of the same multi-row target logits
with the GPU argmax route to locate that fault before any promotion.

The [r18 greedy serial control](../../evidence/refactor-e09-v-mtp-corpus-20261018/r18/)
uses the same corrected binary without the multi-row verifier. Its original
Q2 2K output IDs match AR across all 128 tokens, and 31/31 artifacts plus
external release verification pass. The first draft is rejected; the serial
cost policy then waits 128 tokens before another try, so this control tests
the fallback path rather than sustained MTP throughput. It narrows the
remaining mismatch to the multi-row route or its GPU verification decision.

The subsequent r17 host-logit check retained the multi-row target forward but
used host verification instead of the GPU argmax. Greedy AR/MTP still first
diverged at output token 22; the argmax kernel is therefore not the cause of
that mismatch. The [r19 DS4-cycle serial check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r19/)
uses the DS4 pending-parent/depth policy with sequential exact target rows.
All 128 greedy output IDs matched AR in both repetitions, with 40 accepted
of 86 drafted tokens per MTP arm. All 31 collected hashes, independent review
and external five-lock closure passed. AR decode was 27.980/27.974 tokens/s;
MTP was 18.158/18.959 tokens/s. Prefill stayed within 0.12% across arms.
This proves one sustained two-row numerical path but rejects speed promotion.
The [r20 sampled check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r20/)
completed two repeatable seeded MTP runs at 2K/128 with 19 accepted of 63
drafts each. All 31 collected hashes and external closure passed. Sampled
AR/MTP output IDs differ, which is not by itself an exact-distribution failure;
answer quality and distribution equivalence were not assessed. AR decode was
26.727/26.899 tokens/s, MTP 15.492/18.317 tokens/s. The exact serial target
route is still a diagnostic, not the complete fast DS4 implementation.

DS4 MIT commit `0aaea5a238fb41a35106a551e73c8409dfb751ac` uses fused
numerical paths for verification rows and splits some three-row stages into
two plus one to preserve singleton rounding. LIE's current generic two-row
provider path changes the original Q2 target's logits and recurrent state.
The remaining implementation gate is an exact, efficient two/three-row HIP
verifier, followed by forced-depth-three, RAM/SSD continuation, sampled
quality and representative context/task qualification. The current C17 depth
policy and snapshot tag follow DS4, and the provider recipe now keeps the
serial-cycle selection when restoring a fresh session snapshot. A diagnostic
`LIE_QWEN_MTP_DS4_DEPTH=2|3` can force row depth; auto remains the default.

The [r21 depth-three check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r21/)
stopped at the first MTP request because its second rollback row had the
compact vector layout and could not store a complete recurrent state. It
strongly closed and released all five locks. The corrected allocation and
exact serial restore passed the [r23 depth-three check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r23/):
128/128 greedy output IDs matched AR twice, with 151 drafted and 50 accepted
tokens in each MTP arm. Its prefill was 1589.9-1591.5 tokens/s versus
1588.6-1589.3 AR, while MTP decode was only 14.137-14.145 versus
27.971-27.974 AR. This qualifies the forced-depth-three serial numerical
fallback at this 2K geometry, not a fast MTP route.
The [r24 vector stage diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r24/)
still first diverged from AR at output token 22. A row fingerprint at target
position 2049 matches through layer-zero attention but differs after its FFN;
all 48 FFN-layer fingerprints differ, and attention first differs at layer 12.
The r24 measurements include per-layer synchronization and are not performance
evidence. A finer norm/mix/MoE/combine trace is required before selecting the
numerical kernel to port from the read-only MIT DS4 source.
The [r25 fine trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r25/)
isolated the first difference within layer-zero FFN: attention and its following
normalization are bit-identical, but the HC mix output differs before the MoE
projection. Both diagnostic arms remain repeatable, and their final IDs first
diverge at token 22. The C17 HC route distinguishes one-row scalar F16 up/mix
from the generic two-row path. An opt-in two-row verifier route now runs the
scalar up/mix independently per row; original-model parity must confirm this
candidate before it can replace the serial fallback.
The [r26 opt-in pair route](../../evidence/refactor-e09-v-mtp-corpus-20261018/r26/)
did not change the layer-zero HC mix fingerprint or the first final-token
mismatch at output 22. It remains a rejected numerical candidate. The next
diagnostic separates the actual normalized HC input and low-rank projection;
the C17 route test passed 14,784 host cases, but those tests do not establish
GPU parity.

The [r27 route trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r27/)
confirmed that the two-row verifier reached the scalar HC up/mix route. The
normalized HC input matched AR, while the F16 low-rank down output differed.
LIE's single-row F16 down kernel uses a specialized reduction; two rows used
the generic small projection. The [r28 rowwise-down diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r28/)
restored bit parity for that low-rank output at the traced position. Its four
original-Q2 requests and independent review passed, all 31 collected hashes
verified, and external release checks passed. AR/MTP output IDs still first
differ at token 15, so the two-row route is not qualified. Prefill stayed near
1,586–1,592 tokens/s in this trace. The traced MTP decode rates of
29.285/30.659 tokens/s include forced per-layer synchronization and are not
valid promotion evidence. This investigation also found that the diagnostic
`mixed` fingerprint used the HC residual stride (10,240 values) rather than
the mixed row width (2,560). A subsequent trace corrects that diagnostic
before attributing the remaining numerical difference.
The [r29 corrected trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r29/)
confirms that the first-layer HC `mixed` row also matches bit for bit.
The first trusted difference is the following MoE output. Greedy output IDs
still first differ at token 15; all 31 collected hashes and independent
post-release checks pass. The next opt-in candidate executes the two MoE rows
with the one-row dispatch before considering a fused version.

The [r30 two-row MoE diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r30/)
uses the one-row expert dispatch for each verifier row. The first row now
matches AR at every traced stage, but greedy output first differs at token 22.
The [r31 second-row trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r31/)
shows bitwise agreement through layer 12 and the first difference in the
attention output of layer 13 at position 2050. Both windows completed four
original-model requests, verified 31 artifacts and passed external retirement
checks. Their review checks repeatability, not AR/MTP parity.

An opt-in row-ordered attention candidate was first built in
[r32](../../evidence/refactor-e09-v-mtp-corpus-20261018/r32/), but its build
recipe selected F32 prefill attention by default while r30/r31 used it OFF.
The AR prefill control fell from about 1590 to 1313 tokens/s. R32 therefore
cannot isolate the MTP change or support a performance claim. Its release and
external checks passed. A matched F32-OFF rebuild is required before judging
the row-ordered attention route.
The matched [r33 F32-OFF diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r33/)
restored the AR prefill control to about 1590 tokens/s. Row-ordered
non-linear attention still changes greedy IDs (first mismatch token 6);
the first traced second-row difference is its layer-3 attention output.
Its apparent MTP decode rate of about 35.6 tokens/s is not a valid gain:
the path is numerically different and the per-layer trace synchronizes
execution. The next diagnostic fingerprints the input to that attention
before choosing another numerical change.
The [r34 input trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r34/)
finds the first second-row mismatch earlier: the input to attention at layer 2
already differs, although the preceding layer's residual agrees with AR.
Layer 2 applies PLE before the mixer. The causal PLE history is therefore the
next numerical hypothesis. R34 is also diagnostic only; its independent
review and external closure pass, while greedy IDs first differ at token 6.
The [r35 PLE candidate](../../evidence/refactor-e09-v-mtp-corpus-20261018/r35/)
does not change that first attention-input mismatch: the complete stage trace
places it at layer 0. This corrects the earlier attribution to PLE at layer 2.
The two-row exact HC route had been applied to the FFN mixer but was omitted
from the attention mixer call. A separate candidate extends the same route
there. R35 remains unqualified despite four successful requests, 31 verified
artifacts and an external release check.
In [r36](../../evidence/refactor-e09-v-mtp-corpus-20261018/r36/),
the attention HC mixer also uses the one-row numerical route for each
verifier row. The traced attention inputs through layer 3 now match AR bit
for bit. The first remaining difference is that layer's attention output
with the separate rowwise attention candidate; greedy IDs first differ at
token 8. R36 is diagnostic only and remains unqualified. The next build
removes only rowwise attention to test the original batch attention with the
corrected HC input.
The [r37 matched diagnostic](../../evidence/refactor-e09-v-mtp-corpus-20261018/r37/)
keeps the corrected attention HC mixer and restores the original batch
attention route. Every traced stage of verifier position 2050 now matches
AR bit for bit. Greedy IDs still first differ at token 13, so a later
verify/reject/correction cycle must be examined before any parity or speed
claim. R37 completed four original-model requests, 31 verified artifacts and
external release verification; its review only establishes repeatability.

The [r38 trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r38/)
starts at the later verifier position 2061. Its attention input differs from
AR at layer 0, but that row may contain a draft that the target will reject;
the hash alone cannot establish a kernel error. The
[r39 host-greedy check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r39/)
disables the GPU argmax for the same binary and input. It still first differs
from AR at output token 13, with the same 85 drafted and 42 accepted tokens.
Thus GPU argmax is not the immediate cause. Both windows collected 31 verified
artifacts and passed independent external release checks. They remain
diagnostic only; cycle decisions, rollback and predictor continuation still
need a direct trace.

The [r40 cycle trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r40/)
identifies the first incorrect continuation. At target base 2059, the second
draft token 192537 is accepted and matches AR. The next target prediction is
185527, while AR predicts 26. The earlier rejected cycles have already been
committed, so a simple host-versus-GPU argmax change cannot repair this.
The [r41 stage trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r41/)
compares the accepted second row at physical position 2060. Its layer-0
stages match AR bit for bit, and the first mismatch is the HC attention mixer
output at layer 1, before the attention kernel. Both windows completed four
original-model arms, independent diagnostic reviews, 31 verified artifact
hashes and external release checks. Their traced decode rates are invalid for
performance qualification. The next diagnostic separates the mixer's
normalized input from its low-rank projection.

The [r42 mixer detail trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r42/)
shows the same layer-0 residual at physical position 2060 in AR and the
two-row MTP verifier. The first observed difference is the layer-1 attention
HC normalized input (`s_.xn`); the low-rank projection and mixer output differ
after it. That layer recomputes the grouped RMS norm from its residual. The
r42 trace samples `s_.xn` after the whole mixer, so it does not yet establish
whether the norm kernel itself is responsible: PLE may edit the residual
before the mixer, and the mixer may reuse scratch. R42 completed four
original-model arms, 31 verified artifact hashes, independent diagnostic
review and external release verification. It remains unqualified. The next
trace samples the residual immediately before the mixer, after any PLE.
The [r43 pre-mixer trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r43/)
shows that this residual differs already at the PLE layer 1 entry to the
attention mixer, while its value at the end of layer 0 agrees bit for bit.
The mixer's RMS norm therefore receives different data; it is not the first
observed cause. R43 again completed four original-model arms, 31 verified
hashes, independent diagnostic review and external release verification.
Greedy IDs still first differ at index 13. The next trace separates the
n-gram embedding, PLE projections, convolution history and injected output.
The [r44 PLE detail trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r44/)
finds identical n-gram embedding, projected key/query/value and normalized
gate at physical position 2060 in AR and MTP. The causal PLE convolution
history differs before convolution, so its output and injected residual differ.
This is the first observed state difference in the trace. R44 completed four
model arms, 31 hash checks, independent review and external release. The next
check traces the immediately preceding token to determine whether the history
was already wrong after an earlier rollback or changes within the current
two-row verifier. Neither r44 nor its predecessors qualifies MTP performance.
The [r45 predecessor trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r45/)
shows the PLE history is already different at position 2059, immediately
after the rejected second draft in the preceding cycle. The n-gram embedding
and PLE projections still match. Source inspection finds the concrete bug:
the MTP verifier calls `PleConv` once per row, but the generic convolution
plan emits prefix snapshots only when one call has more than one row. A
one-row call updates the live history without updating its rollback snapshot.
After a rejection, `Rollback` restores stale history. R45 completed four
model arms, 31 verified artifacts, independent diagnostic review and external
release. A candidate now copies the completed first-row history into the
rollback snapshot on the same HIP stream before processing the second row.
It still requires original-model parity and untraced performance tests.
The [r46 correction check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r46/)
copies the completed first-row PLE history into its allocated rollback
snapshot on the HIP stream. At position 2060, the PLE history, convolution,
injected residual and HC mixer now match AR bit for bit. Both MTP repetitions
produce all 128 greedy IDs identical to both AR repetitions. Four original
model arms, 31 hashes, independent review and external release check passed.
This establishes greedy parity for the traced 2K case only; trace overhead
invalidates its performance numbers, and graph replay is disabled while the
position trace is active. The next window must test the same binary without
trace and with the GPU greedy check restored.

The embedded Qwen Q2 MTP port is complete only after all of these gates:

- [x] `--mtp` selects the predictor inside the GGUF without a sidecar path;
  a model without an embedded predictor fails admission.
- [x] The DS4 pending-parent, adaptive depth-two/depth-three policy and
  rollback semantics have a serial numerical reference. Greedy depth three
  matched 128 AR IDs in the r23 original-weight check.
- [ ] The two-row and three-row GPU target verifiers match the serial AR
  numerical path and retain identical greedy output IDs across corpus
  prefixes, including rejected second drafts and empty continuation space.
- [ ] Exact sampled point-mass acceptance, residual replacement, RNG rewind
  and subsequent predictor state match the DS4 cycle across repeated seeds.
- [ ] Session handoff, KV-cache restore and prompt continuation preserve the
  predictor's pending parent and recurrent snapshots without replay errors.
- [ ] An untraced `synapse-lie-bench` corpus walk at physical 2K/4K/6K/8K,
  PP2048/TG128/cache0 compares AR and MTP against the same binary and input;
  prefill does not regress and decode benefits are demonstrated separately.
- [ ] The model path passes the focused quality/regression suite (loop,
  malformed output, tool calls and long context) before default promotion.

## Use

Build as described in the [build guide](../guides/BUILD.md). `LIE_MTP=ON` is the
default build option; `-DLIE_MTP=OFF` removes runtime admission. For a GGUF that
contains its predictor, `--mtp` enables it in both bench and server. The loader
validates the predictor block and refuses a model without compatible MTP weights.
Omitting `--mtp` preserves AR execution. Models with a separate predictor keep
their explicit predictor configuration.

```sh
build/release/synapse-lie-server \
  --model /models/qwen-with-mtp.gguf --mtp \
  --model-id local-model --port 8000 --context 4096 --max-active 2
```

The provider selects the draft limit for its model. The core maximum of 31 is
an allocation limit, not the Qwen predictor length. A model with a separate
predictor uses `mtp.path` in its profile; `--mtp` remains the only CLI switch.

```sh
cat > profiles/separate-mtp.yaml <<'YAML'
version: 1
id: separate-mtp
model:
  path: /models/target-00001-of-00004.gguf
mtp:
  enabled: true
  path: /models/predictor.gguf
YAML
build/release/synapse-lie-server \
  --config-dir . --profile separate-mtp --mtp \
  --model-id local-model --port 8000 --context 4096 --max-active 2
```

Use ordinary Chat Completions or Responses requests; no MTP-specific HTTP request
fields are needed. An omitted profile `mtp.draft_tokens` selects the admitted
provider's default.
The current Qwen Q2 exact target route admits one proposal per verification.
The provider has capacity for up to seven, but wider verification remains
disabled pending numerical qualification. Other providers report their own
limits; seven is not a core constant. The core bounds completed bursts at 32
output tokens to keep reservations finite.

The same engine path is available without HTTP:

```sh
build/release/synapse-lie-bench --suite core \
  --config-dir . --profile separate-mtp --mtp \
  --prompt-file prompt.txt --context 4096 --chunk 2048 \
  --users 2 --tg 128 --repetitions 3 \
  --output mtp.jsonl --graphs mtp-graphs
```

These are usage recipes, not a GPU run authorization on shared machines; follow
[coordination](../COORDINATION.md). Predictor and target must be compatible.

## Core and reactive behavior

`include/lie/mtp.h` defines opaque-model entry points and versioned capabilities.
`lie_core_options.mtp_model_path` and `mtp_draft_tokens` configure admission.
The core owns scheduling, output reservations, validated token publication,
resource bounds, cancellation and metrics. No Qwen types or predictor topology
are exposed to clients.

Each ready row reserves at most its demand, remaining generation/context budget
and admitted burst bound. Proposals are private to the provider; only target-
verified tokens consume consumer credit. Short output returns unused credit.
All rows are validated before any output from a completed call is published.
Cancellation suppresses late results; a corrupt peer outcome fails the shared
call. Sequences have independent samplers.

There is still one device owner and completed synchronous provider calls. MTP
adds no worker per request, GPU preemption or internal asynchronous forward.
Any throughput benefit must come from less target work per confirmed token and
must be measured separately from scheduling responsiveness.

`lie_timings` exposes `decode_mode`, `max_decode_output_tokens`,
`mtp_drafted_tokens` and `mtp_accepted_tokens`. `decode_calls` counts completed
row calls, not tokens. The native HTTP client validates the declared burst bound.
Core benchmark identity records mode, predictor path and requested draft bound;
job records include admitted bound and draft/acceptance counts. The actuator
executor snapshot includes aggregate completed, non-cancelled draft/acceptance
counts. Proposals and rejected tokens are never counted as generated output.

## Ownership after the core refactoring — October 15, 2026

Bench and HTTP submit to the same owner below. AR and MTP use the same output
reservation, result validation and retirement path; predictor mathematics and
rollback remain model-specific. No additional scheduler or per-job thread is
introduced.

| Resource or transition | Current source owner | Release/publication rule |
| --- | --- | --- |
| Admitted predictor and burst bounds | `core_model_admission.c:admit_mtp`, provider `lie_backend_open_mtp*` | Capability/version checks precede jobs; model closes on the one worker owner. |
| Job sequence and initial demand | `core_submit.c:lie_core_submit`, owner admission | Each flow receives `LIE_OUTPUT_SLOTS` initial credits. Additional consumer demand adds credits; it does not replace them. |
| Per-row generation/context/steering budget | `core_decode.c:decode_step_budget`, `collect_decode_rows` | Existing slot order and provider maximum are preserved; unsupported burst controls keep scalar behavior. |
| Output reservation | `inference.c:lie_inference_prepare`, `flow.c` | Reserve/begin before numerical dispatch; blocked rows do not steal another row's credits. |
| Target/predictor checkpoint and rollback | Qwen private `Session::DecodeStep/DecodeBatch`; GLM `executor.c:sequence_decode_mtp_burst` plus `session_mtp.c` | Provider retains speculative state until target verification/reconciliation; this refactoring does not change either algorithm or claim Qwen ownership retirement. |
| Failed selected cohort | `inference.c:fail_selected_rows` | One shared clearing operation preserves the initiating diagnostic, suppresses selected outputs and leaves unselected rows alone. It does not free running reservations. |
| Confirmed bytes/IDs and draft counters | `core_decode_validate.c`, `core_decode_publish.c` | Validate the whole completed call before publication. Cancelled late bursts add no output or draft/acceptance counters. Previously confirmed output remains. |
| Cancellation and final sequence close | `core_retire.c:lie_job_cancel`, `lie_core_finish_job` | Cancellation latches only. Numerical completion precedes reservation abort and sequence destruction; detach under the job gate, close once on the owner, then expose retired metadata. |

The [refactoring checkpoint](validation/refactor-mtp-ownership-2026-10-15.json)
adds an independent-C2 core witness: one consumer holds a complete 13-token
loan while its peer is cancelled during the next speculative call. The peer's
initial eight confirmed tokens survive; no late token escapes. The survivor
then completes its six-token tail, and both sequences close exactly once.
The reservation remains pinned until the mock numerical barrier returns.
Four distinct inference/core/MTP checks pass normally and with ASan/UBSan;
these are synthetic ownership checks, not original predictor or rollback
numerical qualification. Two initial test assumptions about automatic demand
failed and remain in the receipts. Original-current-provider feature and
client acceptance remains in roadmap 3.3/5.2.

## Cache and remaining gates

The C state codec now describes DS4 predictor K/V, raw index and pooled keys,
plus typed residual/kept hidden rows and a validated adaptive controller.
The extra Gufo continuation components use the common authenticated auxiliary
trailer; DS4 payload offsets and ordinary AR files remain unchanged. CPU fixtures
exercise predictor frontiers at 5–9 tokens and reject missing catch-up rows, budget refusal, corruption,
capture/restore and SSD index reconstruction in a new live domain.

The live binding now copies these components and commits both trunk and
predictor frontiers after complete upload. It validates the controller and
available hidden history before mutation, retires partial/cancelled transfers,
and leaves the new request's sampler/RNG untouched. This is prefix reuse;
exact generation-session resume is not implemented.

Live predictor/trunk sessions remain enabled independently. Serialized RAM
snapshots default off, and SSD remains explicit opt-in:

```sh
build/release/synapse-lie-server \
  --model /models/target-00001-of-00004.gguf \
  --config-dir . --profile separate-mtp --mtp \
  --port 8000 --context 4096 --max-active 2 \
  --kv-cache-ram-mb 4096 \
  --kv-disk-dir /absolute/kv-mtp --kv-disk-space-mb 16384 \
  --kv-disk-staging-mb 4096
```

The bound identity uses the actual model-owned target/predictor descriptors,
not a pathname reopened for hashing, and includes the admitted draft limit and
concurrency. Preload/postload file witnesses reject replacement or modification
during model loading. Changed predictors or draft policies cannot restore a matching-text
record. Weight hashing occurs only for explicit SSD admission and still requires
coordinated ownership on shared hardware. Incompatible providers advertise
`prefix_state_supported=0`: leave RAM at zero and omit the disk directory for
those builds, or startup refuses readiness. Disable live sessions separately
when a true cold path is required. `LIE_DS4_RUNTIME_CACHE=OFF` retains this refusal for
MTP while allowing its uncached execution.

The independently rebuilt provider variant now pools completed MTP groups of
four in scalar and batch paths before sparse selection. Existing kernels are
reused; no uninitialized pooled history is captured. This adds work before the
sparse threshold and **has not been measured**. The current AR and MTP state
schedule remains a correctness-first development variant, with a default-ON
build option; it is not qualified as faster than pristine Gufo.

Original-weight checks now cover greedy AR parity, capture after prefill and
verified bursts, RAM restore and independent SSD restart. The sampled text
case proposes 35 drafts, accepts 32 and rejects three, with exact restored
tokens, counters and full logits. A separate direct-core test covers a stalled
consumer with a retained output loan, peer completion and observed in-flight
prefill/decode cancellations. It adds no HTTP layer or device owner thread.

Remaining gates include an independent predictor/verification numerical oracle,
broader rejection/rollback and long-context coverage, quality scoring, fault
behavior, and matched PP/TG, complete-window throughput and allocation-exact
memory comparisons with AR. Same sampling seed alone does not imply equal
AR/speculative token streams. Additional real model families require their own
bindings and qualification.

The numerical source remains official Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`, with the hash-verified LIE state-access and complete predictor-history
variant. Numerical kernel implementations and DS4 project files were not changed;
pooling launch schedules and descriptor access were changed. Two synthetic
provider geometries (8- and 13-token bursts) exercise the generic contract;
these fixtures are **NOT-INFERENCE**. See the
[validation receipt](validation/mtp-2026-10-03.json).
The subsequent state-codec checks are recorded separately in the
[state validation receipt](validation/mtp-state-2026-10-03.json).

Live cache integration checks are recorded in the
[MTP cache validation receipt](validation/mtp-cache-2026-10-03.json).

Combined integration validation is recorded in the
[source-bound receipt](validation/mtp-vision-integration-2026-10-03.json).

## Embedded Qwen Q2 DS4 cycle qualification (October 18)

The original-Q2 2K r46 trace found a missing PLE rollback snapshot. The
two-row verifier called PLE once per row, while the old snapshot operation
only ran for a multi-row PLE call. After explicitly saving the first row's
completed PLE history on the same HIP stream, its PLE, HC mixer and 128 greedy
output IDs matched AR. The untraced r47 check retained 128/128 ID parity.

The subsequent [r48 default `--mtp` check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r48/)
ran four original-model 2K C1 arms in AR/MTP/MTP/AR order with PP2048,
TG128 and cache off. MTP used no diagnostic environment flags. Independent
review passed full 128-ID parity; 31/31 artifacts and post-release ownership
checks passed. Mean core rates were AR 1587.47 PP / 27.896 TG and MTP
1586.06 PP / 28.858 TG tokens/s. The prefill difference was -0.09%; decode
was +3.45%. These are 2K screening numbers, not a full 2–8K curve or a
DS4-speed qualification.

The [r49 forced depth-three check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r49/)
passed full 128-ID greedy parity, but its singleton exact verifier cut TG
from 27.97 to 14.18 tokens/s. The [r50 sampled check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r50/)
passed same-mode repeatability at temperature 0.7, top-p 0.9 and top-k 40;
it did not establish AR/MTP distribution equivalence, and MTP TG was 20.09
against 27.51 AR tokens/s. The [r51 original-model corpus walk](../../evidence/refactor-e09-v-mtp-corpus-20261018/r51/)
passed full greedy 128-ID parity at physical 2/4/6/8K, PP2048/TG128,
with PP within 0.33% of AR. MTP TG changed by +3.61%, +7.12%, -3.71%
and -3.16% at those frontiers respectively. It is not a decode-speed
qualification.

The [r52 C1/C2 check](../../evidence/refactor-e09-v-mtp-corpus-20261018/r52/)
completed one C1 and two independent C2 jobs with identical 128-ID greedy
outputs. Its frozen reviewer exited 1 because it expected two input records
for C2, whereas the bench emits one shared input record and two job records.
The separate saved-artifact review records the parity and preserves that
reviewer failure. External post-release ownership checks passed. The
[r53 repetitive-input attempt](../../evidence/refactor-e09-v-mtp-corpus-20261018/r53/)
was stopped by the core corpus cache witness: the model continued the repeated
32-token sequence, so the next frontier reused 128 generated tokens beyond
the expected 2048-token prefix. Its failure and release are retained. The
[r54 retry](../../evidence/refactor-e09-v-mtp-corpus-20261018/r54/) changed
one token at each later 2048-token boundary, keeping the rest of the 8K
physical input periodic. AR/MTP/MTP/AR passed full 128-ID parity at every
frontier; 31 artifact hashes and external ownership checks passed. Mean MTP
draft acceptance was 73.86% at 2K and 71.91% at 4/6/8K, yet TG was 8.31%,
8.69%, 8.60% and 8.59% slower than AR respectively. PP differed by +0.36%,
-0.01%, +0.02% and -0.04%. Repetition improves acceptance but does not
amortize the current speculative cycle cost; this favorable input does not
qualify a general speedup. The qualified r49 source recipe routes
depth-three and sampled target verification through
singleton exact arithmetic, and serializes multi-session MTP numerical calls
until vector paths pass the same numerical gate. Outstanding qualification
includes automatic depth-three accept/reject coverage, sampled residual/RNG
distribution checks, snapshot/cache restore, and original loop, malformed,
tool-call and long-context tasks. The requested decode gain of about 50%
has not been demonstrated.

The [r55 runtime trace](../../evidence/refactor-e09-v-mtp-corpus-20261018/r55/report.md)
attributes the repetitive 2K regression on the retained r49 binary. The
profiled decode phase grew by 416.823 ms: 292.227 ms of additional kernel
interval union, 1.002 ms of nonoverlapping copy work, and 123.594 ms of
remaining host/capture/wait time. Dispatches grew from 187,452 to 203,371.
The source-family classification covers every observed dispatch; byte budgets
are not priced, so this is not a bandwidth-ceiling verdict. The trace contains
26 three-row predictor forwards but no three-row target forward: the target
has 78 singleton and 35 two-row forwards, consistent with the depth-three
singleton fallback in the source. The next candidate extends the causal
greedy vector verifier to three rows without changing adaptive depth or the
per-row numerical HC/MoE leaves. The trace itself proves no new throughput gain.

The [r56 three-row qualifier](../../evidence/refactor-e09-v-mtp-corpus-20261018/r56/)
passed full 128-ID greedy parity in two forced-depth-three MTP arms against
two AR arms. Both products link the same provider; focused normal host and
source-contract checks and ASan/UBSan route checks passed (LeakSanitizer was
disabled for the recorded environment limitation). Mean PP was 1591.15 AR
versus 1587.59 MTP, and TG was 27.913 AR versus 26.297 MTP tokens/s. The
earlier singleton depth-three screen was much slower, but this candidate
still does not beat AR on the normal input at forced depth three.

The [r57 default-depth normal walk](../../evidence/refactor-e09-v-mtp-corpus-20261018/r57/)
also passed full 128-ID parity at 2/4/6/8K with 31 artifact hashes and external
release checks. MTP TG changed by +3.33%, +7.19%, -3.57% and -2.57%
respectively. This closes neither the long-prefix decode-cost issue nor the
remaining sampled, serving, fault and state gates.

The [r58 default-depth repetitive walk](../../evidence/refactor-e09-v-mtp-corpus-20261018/r58/)
uses the same physical IDs and boundary sentinels as r54. All four frontiers
pass 128-ID parity; 31 hashes and external retirement checks pass. MTP decode
is 36.219, 35.743, 35.735 and 35.752 tokens/s against AR 27.969, 27.970,
27.986 and 27.977 respectively: +29.50%, +27.79%, +27.69% and +27.79%.
PP differences stay within 0.14%, and draft/acceptance counts match the r54
input's counts. The greedy short-vector repair therefore makes repetition
useful without improving acceptance itself. This remains a favorable-case
result, not the requested general 50% gain. The
[partial E09.V receipt](validation/refactor-e09-v-mtp-ds4-greedy-2026-10-18.json)
binds source, linked products, host checks, four windows and remaining gates.

The [r59 sampled serial/vector comparison](../../evidence/refactor-e09-v-mtp-corpus-20261018/r59/)
keeps DS4's sampled depth-two policy and changes only target verification
within the same binary. Eight original-Q2 C1 2K requests use PP2048/TG128,
cache off and two sampling profiles, each serial/vector/vector/serial.
All 128 output IDs and draft/accept counters match within each profile.
The frozen reviewer exits 1 because it compares emitted F32 penalty values
with Python F64 literals. That failure remains unchanged; the separate
saved-artifact review uses the exact F32 representations and passes.
TG is 20.343 serial versus 27.847 vector for nucleus sampling, and 19.617
versus 26.836 for the penalty profile. These approximately 37% gains compare
two MTP verifier routes, not MTP against AR. All 49 artifact hashes and
external retirement checks pass; the frozen failed-review receipt is retained.

The [r60 host capture/replay checks](../../evidence/refactor-e09-v-mtp-corpus-20261018/r60/)
add capture schema v4 for embedded `--mtp`: deterministic point-mass
proposals consume no proposal-draw RNG, and a rejected proposal's residual
token can be published in the same cycle. V3 compact-proposal/deferred
correction evidence remains readable with its original contract. Normal
and ASan/UBSan fixtures exercise acceptance, rejection, eager correction
and deliberate malformed witnesses. LeakSanitizer is disabled under the
recorded ptrace environment limitation; these fixtures are not inference.

The [r61 original-weight observation](../../evidence/refactor-e09-v-mtp-corpus-20261018/r61/)
uses the current provider and the native C17 capture client. It records
six fixed profiles with a 43-token chat prompt and 16 generated tokens each;
context capacity is 8192 and chunk is 2048, not an 8K physical-input run.
All 96 completed full-vocabulary target rows (248,320 F32 logits each),
35 point-mass verifications, 20 acceptances and 15 eager residual corrections
pass all three independent saved-row replay variants. Their complete
probability/RNG/history/penalty/controller witnesses have identical hashes.
The replay consumes no model and performs no neural forward. The GPU
capture is observational and intentionally unsuitable for throughput
measurement; its greedy profile uses the one-token host-head route.
All 110 collection hashes and external release checks pass. The
[sampled partial receipt](validation/refactor-e09-v-mtp-ds4-sampled-2026-10-18.json)
binds these scopes; normal 6/8K cost, current-source C2/HTTP, state restore,
cancellation/device faults and provider `Session` retirement remain open.
Neither E09.V nor phase E is closed by this bounded sampling gate.

The [r62 production-core session gate](../../evidence/refactor-e09-v-mtp-corpus-20261018/r62/)
reuses the existing native `--prefill-probe ram|live` paths in the same
selected bench/provider binary, with default embedded `--mtp`. Both original
model process commands and independent review exit 0; 21 collected hashes
and the external post-release checks pass. This gate does not add or alter
any numerical algorithm or product path.

The RAM case runs five 4K physical-input requests with 32 generated tokens,
context 8192, initial chunk 2048 and capacity 4096. All five full output-ID
sequences match. The cold requests use two and one prefill calls respectively;
the initial-hot, changed-hot and original-chunk-restored-hot requests reuse
all 4096 prompt tokens with zero prefill calls. This qualifies the reached
typed MTP prefix-state restoration, not exact generation/RNG resume or SSD.

The live case compares the complete peer output with a C1 baseline while
one C2 user retains a borrowed output loan. The active job retains chunk 2048
and its queued peer retains chunk 4096 across subsequent configuration
changes. The held job's decode cancellation and a separate in-flight
prefill cancellation retire successfully: each cancellation counter advances
once, the prefill cancellation emits no output, and failed requests do not
increase. A fresh request then reproduces the baseline. Actual MTP work is
observed (33 drafted and 3 accepted tokens in the held/peer scope). The
[partial session receipt](validation/refactor-e09-v-mtp-session-2026-10-18.json)
records these functional observations without making a throughput, physical
GPU-fault, HTTP or task-quality claim. HTTP token witnesses and device-error
recovery remain separate open acceptance gates.

The [r63 original-model HTTP gate](../../evidence/refactor-e09-v-mtp-corpus-20261018/r63/)
compares the same default embedded-MTP provider through the native C17
bench and a bounded private server. Its six complete HTTP requests cover
Chat JSON and SSE, two Chat choices, transient Responses JSON and SSE,
and a fresh Chat request after client cancellation. The existing server
debug witness saves all physical prompt and output IDs after job retirement;
all seven completed HTTP jobs match the bench's 83-token prompt and all
32 output IDs. Initial Chat is cold, and later complete requests restore
the entire prefix from RAM. This is not a text-only or count-only comparison.

The separate seventh HTTP request disconnects after actual generated SSE
content. Its cancellation counter advances exactly once, failed requests
stay zero, and the following complete request matches the reference.
The server finishes with seven completed jobs, one cancelled job and no
active/queued jobs; graceful shutdown exits 0. Both commands and independent
review pass, all 68 collected hashes verify, and external checks prove both
private ports free, owned processes absent, KFD empty and model metadata
unchanged. The [HTTP partial receipt](validation/refactor-e09-v-mtp-http-2026-10-18.json)
does not qualify durable Responses storage, tools, Vision, statistical
sampling quality, throughput or actual GPU/driver faults. Device-error/retry
and provider retirement remain open in E09.V; phase E is not complete.

The [Gufo compatibility audit](MTP-GUFO-COMPATIBILITY-2026-10-18.md)
independently pins official source `a38917ab` and reads only the original Q2
GGUF descriptors. Its embedded predictor uses Q8_0 projections/head, F16 HC
mixers, Q4_K gate/up experts and MXFP4 down experts. Matching predictor
geometry supports reuse of the donor operator families; the Q2 filename
does not exclude them. Several scalar/selection leaves are already identical.
The newer reduced proposal head, prompt lookup and wider verification path
are not integrated by this source audit. Donor-only host tests pass normally
and under ASan/UBSan; no LIE speed or inference claim follows. The published
116.94 tok/s combines these newer paths and is not a per-kernel ablation.

R65 implements the reduced Q8 proposal head as an internal candidate,
`LIE_QWEN_MTP_DRAFT_SUBSET=1`, without changing the public `--mtp` CLI.
The C17 vocabulary owner retains special IDs and first-use rare IDs, bounds
all storage, preserves the donor's 32-token miss window and selects the full
head when the subset is unsuitable. Reset and successful snapshot restore
invalidate the derived map; a runtime epoch invalidates the device row table.
The original committed token history reconstructs it without a new snapshot
payload or RNG draw. Target verification still scores the complete vocabulary.

The numerical bridge copies original Q8 rows without requantization, uses a
shared prefix view, and preserves Gufo's isolated and mixed-batch projections.
New view descriptors reset copied matrix-plan IDs so the full-head plan cannot
be reused with a different row count. The pending predictor's hidden/KV state
is retained while its head is refreshed against the current table. Device
allocations and byte estimates use the existing C17 GPU resource owner;
host policy/storage belong to the C17 session child shared by both clients.

Three focused CPU contracts pass normally and under ASan/UBSan, including
72,000 donor-policy comparisons, allocation failures, restore/reset and host
retirement. Provider libraries, bench, server and capture client link with
F32 prefill OFF. The r67 synthetic GPU fixture links those provider leaves
and passes all 27 cases and 82,962 bitwise elements/guards; an independent
negative check proves its comparator rejects one-bit corruption. The frozen
r66 inventory failure before admission is preserved. R67 review, all 11
artifact hashes and external process/KFD/model-stat/release checks pass.

At that r65/r67 checkpoint, the [partial head receipt](validation/refactor-e09-v-mtp-vocab-2026-10-18.json)
does not qualify original-weight reduced-head selection, sampled/C2/cache/HTTP
behavior, output quality or performance. The candidate is OFF at that checkpoint.
Prompt lookup and wider copy verification remain separate unfinished parts
of the existing E09.V middle-regime item; phase E remains open.

The [later head delivery](MTP-GUFO-HEAD-2026-10-18.md) corrects the r68
tokenizer bridge and the r71 duplicate pending projection. C17 tags the
completed pending head with the row-map epoch, count and subset mode; the
existing parent/position checks remain mandatory. Empty replay does not
publish a fresh tag, and reset/restore or a changed map forces refresh.
The fixed trace executes 27 subset heads instead of 53 with unchanged
tokens and acceptance. No neural arithmetic or target vocabulary is changed
by the reuse correction.

R73 passes current-route sampled correction/RNG replay, RAM/C2/cancellation
and bench/HTTP gates. R81 automatically enables the reduced head with the
existing `--mtp`; R82 proves selection without any MTP environment override.
`LIE_QWEN_MTP_DRAFT_SUBSET=0` remains an internal full-head diagnostic.
R83/r84 retain the canonical core corpus-walk contract and all 128 output
IDs through 8K. Repetitive TG measures 37.33–37.87 tok/s, 33.36–35.42% above
AR; normal 6K/8K still trails AR by about 2%. The
[receipt](validation/refactor-e09-v-mtp-vocab-head-2026-10-18.json) preserves
the earlier failures, source-only promotion difference, all hashes and the
initial r79 port-bind failure followed by a passing unchanged external check.
These are bounded head/runtime gates, not a claim of full MTP, task-quality,
116 tok/s, exact sampled snapshot resume or phase-E completion.
