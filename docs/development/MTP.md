<!-- SPDX-License-Identifier: MIT -->
# MTP development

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

RAM caching keeps its default 4 GiB budget. SSD remains explicit opt-in:

```sh
build/release/synapse-lie-server \
  --model /models/target-00001-of-00004.gguf \
  --config-dir . --profile separate-mtp --mtp \
  --port 8000 --context 4096 --max-active 2 \
  --kv-disk-dir /absolute/kv-mtp --kv-disk-space-mb 16384 \
  --kv-disk-staging-mb 4096
```

The bound identity uses the actual model-owned target/predictor descriptors,
not a pathname reopened for hashing, and includes the admitted draft limit and
concurrency. Preload/postload file witnesses reject replacement or modification
during model loading. Changed predictors or draft policies cannot restore a matching-text
record. Weight hashing occurs only for explicit SSD admission and still requires
coordinated ownership on shared hardware. Incompatible providers advertise
`prefix_state_supported=0`: use RAM zero/no disk directory for those builds, or
startup refuses readiness. `LIE_DS4_RUNTIME_CACHE=OFF` retains this refusal for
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
