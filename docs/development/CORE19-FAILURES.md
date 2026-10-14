<!-- SPDX-License-Identifier: MIT -->
# Core-19 failure analysis

## Original Mini r9: headless-terminal agent deadline — October 10

The unchanged r9 suite stops after eight passes and one failed task; ten tasks
remain unattempted. `headless-terminal` runs from 11:05:52.655559 to
14:07:42.211980 UTC. Its agent reaches Harbor's unchanged 10,800-second
deadline; the task reward is zero. The traceback cancels an outstanding model
request and is not evidence of an HTTP transport failure by itself. The harness
command exits zero while the window correctly records the failed task and
exits one. Independent review and strong closure are complete; no restart.

The native trajectory retains 110 steps and 256,298 completion tokens. The
first stuck observation follows step 10's **27,343-byte heredoc**. Its closing
delimiter is present. The parsed argument contains 564 LF characters and no
other control characters; its four `\x13` occurrences are literal escape text,
not XOFF bytes. The assistant history echoed into the next HTTP request matches
the trajectory's command byte for byte. The agent's subsequent XOFF explanation
is therefore unsupported by the retained payload. Actual control characters
appear later during its unsuccessful recovery attempts.

The frozen installed Harbor code routes this oversized argument through
`tmux paste-buffer`. A local recorder running only its inspected routing and
construction methods retains the exact bytes through base64. It executes no
shell or generated command. Both inspected source hashes still match the run
manifest; this is not an independent upstream package provenance check.
**91 observations repeat the same terminal screen.** The verifier eventually
reports an unimportable `headless_terminal` module in all seven checks.

The subsequent [local transport replay](validation/headless-recorder-local-2026-10-10.json)
reproduces a recorder deadlock with the same heredoc. It uses private tmux 3.5a
and official, unmodified asciinema sources; only the destination filename is
relocated. The quoted body is written as data and never executed.

| Recorder | Exact 27,294-byte body received | Terminal responds after Ctrl-C |
| --- | --- | --- |
| None | Yes | Yes |
| asciinema 2.2.0 | No | No |
| asciinema 2.4.0 | Yes | Yes |

Asciinema 2.2.0 can block writing pasted input while the child blocks writing
echoed output. Upstream [PR 556](https://github.com/asciinema/asciinema/pull/556)
fixes this mutual PTY blockage; [PR 569](https://github.com/asciinema/asciinema/pull/569)
handles a subsequent nonblocking-write race. Original r9 logs confirm that
recording started after an apt installation in a Bookworm task image.
[Bookworm supplies 2.2.0](https://packages.debian.org/bookworm/asciinema), but
r9 did not retain the installed version: attribution to that exact historical
binary remains an inference. The local reproduction and its paired controls
are direct evidence. All private processes and sockets were retired.

The prepared [Harbor profile](../../config/core19-headless-no-recording.json)
sets its existing `record_terminal_session=false` option. This removes the
recorder and its installation from this path; pane logs and the native agent
trajectory remain available. Model kwargs, summarization, command delivery,
deadlines, task and verifier are preserved. The profile relocates only job
output and the pinned task source. Mini's pinned CLI has no agent-kwargs
passthrough, so this profile is consumed by the **original Harbor** command
`harbor run --config PROFILE --yes`, under a newly admitted supervisor.
It must be labeled as a recorder-disabled profile, not as the identical r9
configuration. No new task run or score is claimed. No dependency was installed
or benchmark source patched. Re-enabling recording requires a separately
qualified fixed recorder; neither command truncation nor task-specific prompts
are a remedy. Token penalties do not detect repeated tool observations.

Core counters show 69,511 new PP tokens in 72.029 seconds and 260,626 TG tokens
in 9,471.273 seconds. The 4,328-token difference from native completion usage
matches the final cancelled, still-open reasoning response. These durations
are separate completed-call observations, not the task wall time. The decode
ledger ends with one failed/cancelled call and is invalid for its published
lifetime rate; a raw token/duration ratio is diagnostic only. Prometheus and
core counters agree. Six additional thought-only empty completions and three
loop log records also remain in this task's evidence. The final cancellation is
the only recorded failed decode; it does not establish a preceding executor
fault. End-to-end verification of the recorder-disabled profile remains open.

Sources retained locally under
`evidence/halo-original-core19-q2-full-20261010-r9/`: independent review,
`collected/q2/task-metrics/headless-terminal-audit.json`, the original task
`result.json` and `agent/trajectory.json`. This frozen runtime is `c9f686f7`;
later host-only changes are not tested by this run.

## Local source audit: tool constraints — October 10

The core previously attached tool constraints when a selected tool was strict;
required/named non-strict calls depended on final output validation. The local
format-selection change now attaches their envelope/name constraints before
generation. Renderer and sampler share the same native/JSON decision. CPU
controls cover actual token masking plus required/named core dispatch; no
Terminal Bench task or harness is changed by this repair.

A separate CPU diagnostic confirms an existing limitation: a strict JSON
schema with a string constant `\u0000` compiles and accepts that escaped value,
but the semantic output parser rejects its decoded NUL. Its output is retained
in `evidence/gufo-native-tools-20261010/format-nul-diagnosis01/command.log`.
Exit 0 confirms the discrepancy at that checkpoint. Raw native parameters
reject NUL consistently. A later
[host-qualified admission guard](validation/schema-nul-admission-host-2026-10-10.json)
now refuses schemas containing decoded U+0000 before queue/format selection;
literal backslash text remains supported. No strict schema is rewritten.
This fixes known unrepresentable literals, not the full JSON/history domain:
generic string schemas still permit U+0000, so length-aware output, history and
transport representation remain open. There is no evidence connecting this
diagnostic to an observed Core-19 failure.

The [host receipt](validation/native-tool-format-host-2026-10-10.json) records
the fixes, diagnostic, initial failures and uncompleted original-model gates.

## Reasoning-close repair and remaining empty replies — October 10

The `.157` correction replay qualifies source `c9f686f7` in
`feature/sampling-penalties`, with original Q2 weights, C1, greedy AR and cache
disabled for HTTP. The same captured request bodies and physical input IDs
reach both binaries. This is a diagnostic replay, not a Terminal Bench score.

| Long replay | Output tokens | Finish | Retained Harbor parser | Exact repeated periods |
| --- | ---: | --- | --- | --- |
| Old r8 server | 10,240 | Length limit | No JSON object | 78, 171 and 115 tokens; final 115-token run has 13 copies |
| Complete reasoning close | 8,646 | Stop | Three commands; Markdown fence warnings | 78 and 171 tokens during reasoning |
| Complete close plus optional DRY | 8,570 | Stop | Three commands; no warnings | None at detector thresholds |

Neutral outputs are identical through token 8188 (zero-based); the first
difference is the forced close. The new core accepts the complete physical
sequence `[198, 248069, 271]` for `\n</think>\n\n`. This prevents the observed
post-close repetition in this replay. DRY uses multiplier 1, base 1.75, allowed
length 128, history 4096 and no sequence breakers. It is soft suppression and
remains optional: reasoning still reaches its ceiling. Observed decode is
27.97 token/s neutral and 27.51 with DRY in this single ordered pair; task
quality and a repeatable cost estimate remain unassessed. No generated command
is executed by the offline parser check.

SQLite remains a distinct issue. The later
[four-arm EOS diagnostic](validation/q2-eos-frontier-gpu-2026-10-10.json)
varies token spelling and prefill boundary separately using unchanged c9f
numerical libraries on `.157`. Chunk capacity is 2048 throughout.

| Physical input | Intermediate boundary | First greedy token | Result |
| --- | ---: | ---: | --- |
| Saved 9765 IDs | 9475 | EOS 248044 | Immediate empty stop |
| Same saved IDs | Full frontier | 760 | Nonempty 16-token prefix |
| Canonical 9753 IDs | 9475 | 20043 | Nonempty 16-token prefix |
| Same canonical IDs | Full frontier | 760 | Nonempty 16-token prefix |

All three fresh/restored/capture-only pairs have exact full logits and tokens
at matched frontiers in each arm. EOS is observed, never inferred from an empty
array or masked. The saved full frontier selects token 760 at logit 17.8694,
above EOS at 16.5804. Splitting at 9475 instead selects EOS at 17.7627, above
token 760 at 16.2838. Thus prefill partition changes the numerical result before
sampling; this evidence does not identify a faulty kernel or prove KV corruption.
Canonicalization alone is not established as a repair, and compatible generated
BPE history must not be discarded without qualification.

The two spellings decode to exactly the same rendered bytes; their first
difference is at index 844, where two separate newlines correspond to one
combined newline token. Full task output and other generated cache histories
remain unqualified. The earlier short SQLite HTTP controls truncated JSON at a
deliberately reduced 256-token cap; neither those controls nor the new 16-token
diagnostic qualifies Mini's 16,384-token answer contract. The four diagnostic
commands, independent review, strong closure and three notices are complete.

The [activation localization](validation/q2-eos-activations-gpu-2026-10-10.json)
uses the retained observer ABI without changing numerical libraries. All
attention and FFN rows for layers 0–2 are byte-identical. The first differing
row is layer 3 attention: maximum absolute delta `1.3113e-6`, RMS delta
`3.0523e-7`. By layer 47's FFN residual, the maximum delta is `1.2292`.
Both final full-logit hashes exactly reproduce the previous factorial run,
so the observation itself did not change those outcomes. This narrows the
numerical investigation to attention before downstream amplification. The
local sparse-query-isolation candidate is not promoted by this diagnostic.

The subsequent [query-isolation gate](validation/q2-eos-query-isolation-gpu-2026-10-10.json)
removes that partition drift on the saved 9765-token case: all 96 observed rows
and both final full-logit hashes are byte-identical. Both arms still select
natural EOS 248044, so the gate fails and stops before the remaining boundaries,
state controls and performance measurements. The candidate changes sparse
query grouping and causal partial-tile accumulation; it is not promoted and
is not an EOS repair. A separate precision diagnostic compares the existing
F32 attention path without suppressing EOS or changing the input history.

## Completion evidence and prefill timer correction — October 9

The r6 suite is now closed at the owner's request after **two passes**. The
third task was interrupted and sixteen were unstarted. The unchanged Q2 walk
recheck reaches 1588.45/1515.70/1500.85/1487.92 PP token/s at 2K/4K/6K/8K,
with identical outputs and phase-logit hashes to the previous optimized walk.
This does not explain the agent's smaller, differently bounded prefill calls.

Source review finds a timing-scope defect: core prefill started its clock before
the metadata lock and begin-trace publication. The corrected interval starts
immediately before the executor call, as decode already does. A synthetic-clock
regression includes trace reads and requires PP to retain exactly two 1 ms
executor calls. This fixes accounting; its effect on previous GPU rates is
unknown and no numerical speedup is claimed. Full-chunk/remainder partitions
now use the same completed-call ledger in core, API, stdout and Prometheus.

The core also retains physical completion state: actual terminal ID when
available, observed reasoning closure, pending marker bytes and answer presence.
The transitional source variant records only the target stop predicates in
prepare/verification; scalar, batch and MTP have separate scoped row identities.
No EOS is inferred, added to usage or injected. This supplies the missing
observation for distinguishing unclosed reasoning, closed-but-empty output and
immediate EOS. It does **not** establish which case occurred in the old r6 run.
Default generation and loop reporting remain unchanged. Sequence suppression,
matched cold/restore diagnosis and C2 numerical parity remain open. See the
[CPU receipt](validation/completion-prefill-host-2026-10-09.json).

## Original Mini r6: repeated thought-only replies — October 9

The first task finishes at **18:05:17 UTC with reward 1 and no exception**;
the 18:10:46 collection observes the suite on `fix-ocaml-gc`. Its final audit
reconciles all 14 core requests with 13 saved agent replies and one length
warning. Seven empty replies consume **64,295 tokens** and match seven
`No valid JSON object found` warnings and seven core thought-only STOPs.
One additional response reaches the **16,384-token limit while reasoning**;
its usage is absent from Harbor's final 71,076-token count. The core records
87,460 generated tokens, of which 85,789 are reasoning. Together the empty
and truncated replies consume **80,679 tokens (92.2%)**. Executor failures,
semantic errors, cancellation and forced reasoning-close counters are zero.

The saved empty reasoning contains no valid JSON object with the agent's
command keys and none of the pinned Gufo tool markers. This does not establish
the exact original bytes: ATIF normalizes responses. Local C17 framing replay
of all 13 saved reasoning bodies passes **351 controls** with ASan/UBSan/LSan,
including byte-at-a-time input and a synthetic close marker plus canary JSON.
Shared-core reasoning and HTTP channel fixtures also pass. These checks do
not reproduce a lost answer in the channel layer; they do not qualify logits,
state restore or an actual sampled EOS. The
[final first-task audit](validation/core19-r6-first-task-final-audit-2026-10-09.json)
supersedes the incomplete result count below, while preserving that earlier
observation. The running benchmark and its profile remain unchanged.

The unmodified original Mini/Harbor run has passed container setup. At
17:55:25 UTC it has 11 saved trajectory steps and no first-task verifier result.
Steps 3–7, 9 and 10 contain empty answers and nonempty reasoning: **64,295
completion tokens** in seven replies. Some reasoning paragraphs repeat verbatim
38 times. These are not seven malformed nonempty JSON documents. Terminus has
no answer to parse into commands. The core independently records thought-only
stops before HTTP/client interpretation; its 17:45 snapshot has zero executor
and semantic failures. Scope and exact times are in the
[retained observation](validation/core19-r6-empty-answers-2026-10-09.json).

The decode rate remains about 27.8 token/s. At a subsequent pipeline snapshot,
2,336.269 seconds are completed decode, versus 2.338 seconds of other owner
work, 0.234 seconds of overlapping decode gaps, 0.035 seconds of restore and
0.441 seconds of capture. These cumulative diagnostic boundaries overlap and
are not a per-turn decomposition, but they do not support attributing the long
delay to host scheduling. The generated work itself dominates.

The source still treats only tokenizer EOS/end-of-text as numerical stop tokens;
`</think>` is handled by the channel decoder. Neither the adapter nor the
saved trajectory retains the actually selected terminal token. Also, absence
of `</think>` inside a separated reasoning field proves nothing about its
presence in the original stream. Do not infer a new stop-token bug from that.
The original Mini profile omits a temperature override; LIE's documented
default is greedy. Gufo's model preset is a distinct control, not an assumed
matching request. The earlier short preset experiment used a different runtime
and an 8K output budget; it cannot qualify this optimized r6 continuation.

Next compare byte-identical requests and physical IDs, recording the effective
sampling and each prefill boundary. Separate cold uninterrupted, capture-only
and capture/restore with identical chunk schedules before varying full-chunk
prefill or text-prefix tokenization. Compare complete logits before sampling
and fixed continuations. Request reconstruction from normalized ATIF must be
labelled as reconstruction. All GPU work is deferred; no task, grader, client,
generation setting or running binary is changed by this audit.

## Corrected launcher reaches container setup, then times out — October 9

The r4 retry passes private-module verification, all three C1 RAM/state checks,
the HTTP reasoning/API probe and doctor. The first trial lasts **156.587 seconds**
and fails while installing `tmux`/`asciinema` in its container. Harbor gives the
combined `apt-get update && apt-get install` command 120 seconds. Its Docker
transport converts the expiry to `RuntimeError`; `_attempt_tmux_installation`
only catches `asyncio.TimeoutError`, so its documented best-effort fallback
does not handle this path. The command's partial output is discarded, leaving
the underlying package/network stall undetermined.

No main-chat attempt, task prefill/decode or verifier runs. This is **one setup
exception, no task score**; 18 tasks remain unstarted. The
[final r4 receipt](validation/optimized-core19-q2-r4-closed-2026-10-09.json)
preserves diagnostics, source hashes, independent review and strong closure.
No automatic retry starts. Before the next inference run, qualify the pinned
container's tools/session setup without loading a model and retain stdout/stderr
on timeout. Catching the exception alone would not supply the missing `tmux`.
Host packages, original tasks and verifier files remain unchanged.

## Optimized full-suite launcher failure — October 9

The optimized Q2 run stops on its first trial after **94.93 seconds**, as
requested. Harbor receives HTTP 400 `unsupported_request_field`; no verifier
runs and the remaining 18 tasks never start. Saved canonical API counters show
zero task prefill/decode calls, tokens and duration. The successful initial
HTTP probe is excluded from those deltas. This trial supplies no task PP/TG
rate or model-quality score.

The pinned Mini `sitecustomize.py` imports Terminus during Python startup,
before our entry script inserts the private patched Harbor directory.
Tracebacks identify the installed modules. A real SDK CPU reproduction with
that same hook confirms that `lie_recovery` and `require_response_format`
leak onto HTTP. The corrected optional launcher sets `PYTHONPATH` before
starting a fresh interpreter and verifies all four loaded module paths,
versions and hashes before invoking Harbor. Six real transport controls pass
under the active Mini hook; installed packages remain unchanged.

The initial watcher also rejected the actual
`terminal-bench/break-filter-js-from-html` identity. Review-only recovery
preserves that raw receipt and permits strong closure. The reusable trial
reader now accepts only the exact bare or Mini-qualified expected name;
twelve CPU controls cover pass, non-pass, exceptions and malformed receipt
boundaries. An exception with no verifier remains unscored. These are fixes to
our benchmark launch/review code; the server's strict request validation stays
unchanged. The [portable receipt](validation/optimized-core19-launcher-2026-10-09.json)
includes the failure, closure and CPU qualification. A corrected original-model
task has not yet run, so optimized full-suite quality remains open.

## Corrected Q2 first task passes — October 9

Source `1ce36d29` passes `break-filter-js-from-html` with **reward 1 and no
exception**. This is one attempt on the original Q2 weights, pinned Mini
`07034484`, unchanged task, harness, grader and inference settings. The trial
finishes at 11:47:29 UTC after 66 minutes 20 seconds; 16 saved agent responses
include 12 command batches and 17 terminal commands. All collection, independent
review and owned-process/container closure checks pass; the five original leases
are released. The [completion receipt and raw evidence](validation/reasoning-eos-q2-first-complete-2026-10-09.json)
bind the result to the admitted runtime. No further job starts.

This qualifies **1/1 selected task**, with the other 18 still untested on this
runtime. It clears the earlier first-task obstacle, but does not isolate the EOS
correction as its sole cause: the fresh container changes the prompt. The
historical failures and unresolved numerical cache controls below remain evidence.

Final accounting also confirms queued AUD-02 on this real run. The harness
reports 60,952 completion tokens; completed server counters, after subtracting
the saved initial HTTP probe, report 77,336. The difference is exactly one
length-exhausted response: 16,384 output, 2,159 input and 919 cached tokens.
The final server counts come from canonical debug stdout; no final API snapshot
was captured. The original harness totals are preserved, and the harness remains
unmodified. See the [queued corrections](../BACKEND.md#collateral-fixes-queued--october-9-2026).

## Recovery analysis and proposed corrections — October 9

### Where the successful first task spent its time

The [retained timing reconciliation](validation/q2-first-task-timing-2026-10-09.json)
compares **66m20s** for the corrected LIE Q2 trial with **17m24s** for the
historical Gufo first-task pass (3.81 times longer). Most elapsed time is extra
generation, not prefill:

| Exclusive part of the LIE trial | Time | Evidence |
| --- | ---: | --- |
| Decode of four thought-only final responses | 32m47s | 42,755 accepted tokens; ATIF steps 3, 4, 8, 9 |
| Decode of one truncated response | 12m34s | 16,384 accepted tokens omitted from harness usage and request durations |
| Decode of the other responses | 13m58s | 18,197 accepted tokens |
| Actual prefill execution | 21s | 9,504 tokens; reused tokens excluded |
| Agent time outside those executor calls | 4m18s | Terminal/client/cache/transport/other gaps; not separately instrumented |
| Setup, verification and other time outside the agent | 2m22s | Trial and agent timestamps |

The four empty responses and the truncated response consume **45m22s of
decode**, 76.5% of generated tokens. Their ordinary decode rates remain near
21.7 t/s; the available evidence does not show a throughput collapse during
these long turns. Task-wide prefill averages 455.7 executed t/s and decode
21.73 t/s. These use the canonical executor ledger, subtracting the initial
probe; final stdout durations are rounded to milliseconds.

The recorded command requests include **175.6 seconds of minimum waits**,
including 30-second waits for attempts that report a missing `pytest` module
or a wrong `/tests/filter.py` path. Terminus passes these durations as
`min_timeout_sec` even with `block=False`; ATIF timestamps are recorded after
command execution. These are requested waits, not separately measured command
runtimes. They explain much of the smaller non-inference remainder, but cannot
explain the 45-minute generation cost. Do not change task files or the grader
to hide these agent mistakes. The final independent verifier passes.

The client lists only 47m07s of HTTP requests: the omitted length call contains
another 12m34s of executor decode alone. Treating the difference as idle server
time would therefore be wrong. The accounting repair must retain failed-attempt
duration as well as usage and both output channels.

The Gufo reference reports 16,415 completion tokens over 11 saved agent turns,
versus LIE's physical 77,336 over 17 received responses (16 saved). However,
Gufo used **UD-Q4, ROCm 10 and MTP7**, while this LIE run used **Q2, ROCm 7.2.4
and AR**. Gufo's effective sampling overrides and a matched executor PP/TG
ledger are not retained. This comparison identifies wasted work; it cannot
quantify an engine speed gap or establish a quantization cause. Removing that
work arithmetically is not a prediction for a corrected run: generation policy
and recovery change the subsequent trajectory. Matched cold/restore numerical
controls and effective sampler/stop/grammar parity remain open.

The [offline recovery audit](validation/q2-recovery-analysis-2026-10-09.json)
executes retained client method bodies with synthetic transport and the retained
parser against the four failed saved answers. It starts no model, terminal
command or remote job and changes neither LIE nor the installed harness.

**The four JSON warnings are empty answers, not four malformed JSON documents.**
ATIF steps 3/4/8/9 contain reasoning but no answer or commands, and account for
42,755 completion tokens: 55.3% of the trial's 77,336 physical output tokens.
Terminus feeds only `LLMResponse.content` to its JSON parser, so all four produce
the same `No valid JSON found in response` error. The first mixed-content reply
is recovered by that parser; its original wire text was not saved, so its exact
format cannot be reconstructed from the normalized ATIF record.

| Boundary | Code finding | Proposed correction and verification |
| --- | --- | --- |
| Truncated usage | Harbor `LiteLLM.call` extracts usage, then raises with only `truncated_response=content`; `Chat.chat` never reaches accumulation. `_call_responses` has the same usage loss. | Attach the complete response, usage and request identity to truncation; record each received attempt exactly once before retry. Preserve the original harness score and separately report reconciled engine work. Verify empty/partial length responses, repeated retries, Responses incomplete, cancellation, cost and no double counting. |
| Retry termination | Terminus `_query_llm` handles length internally and recursively calls itself. The outer episode counter does not advance. Five synthetic length responses followed by STOP produce six calls within one query, but only one request duration and one call's usage. | Use an iterative recovery policy with explicit attempt, cumulative output and deadline bounds. Record every attempt, including exhausted ones; never execute partial JSON commands. The three-attempt exception decorator does not bound internally handled length results. |
| Empty answer | `_handle_llm_interaction` parses only `content`; `Chat` defaults to omitting reasoning from later history. Even enabling `interleaved_thinking` cannot recover truncated reasoning already discarded by the length exception. | Classify thought-only STOP separately from malformed nonempty JSON. Retain both channels as evidence and apply the bounded recovery policy. Test history preservation as an explicit profile; do not copy reasoning into executable commands or fabricate an answer. |
| JSON contract | `src/worker.c` installs constraints only for requested JSON/schema output or strict tools. This run config supplies neither; the agent requests JSON in prose. | For a separately named structured-output profile, send the Terminus schema through `llm_call_kwargs.response_format`, then verify the actual HTTP body. The retained client can silently replace this with prompt instructions when its capability lookup says unsupported; the offline audit proves both branches, not the installed lookup result. |
| Reasoning length | `lie_reasoning_options` has mode/effort/history flags, but no token budget. Qwen's low/medium/xhigh mapping changes template instructions. The worker enforces only total output; Harbor's `max_thinking_tokens` forwarding applies to Anthropic/Claude names, not this Qwen endpoint. | If bounded reasoning is desired, implement a shared-core policy with model-declared closing-token support and an answer allowance. Count actual accepted tokens, process the closing tokens through inference, preserve context/KV state and expose the policy in all clients. Qualify AR/MTP, batching, cancellation, cache restoration, JSON constraints and output-limit interactions before a model run. |

The JSON/schema path already has reasoning-aware grammar composition. For a
plain JSON/schema answer it permits EOS only after the reasoning-close marker
and a complete answer. This can prevent a thought-only STOP when explicitly
requested, but it does **not** force a timely close: reasoning can still consume
the entire total-output budget. `json_object` alone also does not enforce the
Terminus fields (`analysis`, `plan`, `commands`); that requires a schema.
The source path is `adapters/gufo.cpp:lie_sequence_constrain`, the existing C17
composition/vocabulary implementation and its independently pinned upstream
reference. No new constrained-Q2 performance or quality result is claimed.

Implementation order: first repair attempt accounting and diagnostics without
changing generated requests; then qualify bounded recovery and a schema profile
separately; add a model-neutral reasoning budget only as an explicit, tested
generation policy. Increasing the total cap alone can extend repeated reasoning.
Changing effort alone already failed the recorded bounded diagnostic controls.
All generation-changing profiles need separately admitted quality runs; the
existing first-task result and its original configuration remain unchanged.

For LIE diagnostics, a finalized-job counter for thought-only STOP and a length
split by active reasoning/answer phase would make the problem visible without
inventing a backend failure. Update these once in the shared core and expose the
same counters through API, Prometheus and human debug output. This is a proposed
observability addition, not an implemented metric or a remedy for model quality.

A separate source finding is queued for the unused Harbor Responses route:
`_call_responses` initializes `reasoning_content=None` and collects only message
`output_text`, omitting reasoning output items. It is not involved in this Chat
run. Its repair must preserve typed reasoning items rather than assuming they
all contain a plain string.

The matched physical-input cold/restore check remains open. These client-side
findings explain lost evidence and repeated work; they do not prove that the
current Q2 numerical execution is correct or identify why it emits long thoughts.

### Implemented locally after this audit

The complete retained Q2 numerical provider is integrated at `900f5914`.
Matched direct corpus walks recover PP from 481–497 to 1,503–1,590 token/s
and TG from 21.77–21.85 to 27.42–27.65 token/s through 8K. Identical physical
inputs, allocation, chunk and timing contracts confirm that the missing
optimized path accounts for the major performance gap. This does not attribute
the smaller remaining differences to any single component. Output IDs and
logits differ from the format-only provider; task quality and optimized C2
parity remain open. [Full results and evidence](../benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#q2-optimized-corpus-walk-through-8k--october-9).
The earlier unresolved-throughput discussion below is historical.

The shared core now has an explicit, default-disabled reasoning token budget,
with model-declared closing IDs processed through actual inference, AR/MTP burst
boundaries and normal reactive credits. Chat/Responses expose the same policy.
Core/API/Prometheus/human debug share thought-only STOP, length-phase and forced
token counters. See the [ABI contract](../reference/ABI.md#reasoning-budget-and-generation-policy-abi-2).
CPU tests cover forced-ID/logprob accounting, disabled/default override behavior,
structured output, cancellation, a stalled C2 consumer and restored prefixes.
Original-weight quality and performance with forced closure remain pending.

The [optional Harbor patch](../../compat/harbor-recovery/README.md) implements
attempt accounting, bounded recovery, thought-only classification, typed
Responses reasoning and explicit schema forwarding. Twelve synthetic patched-
method controls pass, followed by six real SDK loopback controls in an isolated
Harbor copy. The installed package and historical benchmark remain unchanged.
The original-weight recovery diagnostic passes its first two cases before
intentional interruption for the direct benchmark; the complete task/recovery
profile is not yet qualified.

For the throughput concern, the October 8 [current-provider receipt](validation/develop-q2-halo-functional-2026-10-08.json)
contains Q2 walk-auto **21.460–21.787 t/s**, replay **21.925–21.944 t/s** and
sampler-OFF control **21.898–21.927 t/s**. The Core-19 Q2 value **21.727 t/s**
falls in this observed range. These Q2 controls have only one sample per frontier;
they do not establish an additional HTTP slowdown or exclude provider and
clock differences. Why this Q2 configuration occupies the slower band remains
unresolved without a matched component/clock comparison.

The prefill ledger contains **21 individual completed calls**, each 52–1,129
new tokens, totaling 9,504 in 20.857 s (**455.67 t/s**). Seven 33–128-token
calls account for 470 tokens/2.038 s; six 129–512-token calls account for
1,824/4.158 s; eight larger calls account for 7,210/14.661 s (**491.77 t/s**).
All consecutive boundaries are retained; durations inherit stdout millisecond
rounding. Small tails therefore do not explain the whole observation. The
direct Q2 controls above process 2,048 new tokens per call at about 628–660 t/s.
Input shape, context capacity, runtime identity and clocks are not matched to
the agent trial, so the difference is a diagnostic target, not an established
HTTP/reactive penalty. Cache restoration/capture is outside both PP timers.

**The owner's approximately 1,600 t/s Q2 reference is real.** The retained
[counting diagnostic](../Q2-COUNTING-FULL-PREFILL.md) measures full 2,048-token
prefill with chunk 2,048 at **1,569.83–1,577.63 t/s**, and full PP8192 with
the same chunk at **1,540.27–1,544.15 t/s**. Its full TG128 spans **27.42–27.55
t/s**. The [original Q2 corpus walk](../Q2-MAIN-HANDOFF.md#closed-gates-and-limits)
also reports **1,598.535459 PP / 27.877890 TG** at 2K, then 1,485.978589 PP /
27.964465 TG at 8K. The later 628–660 PP / 21–22 TG functional checks are
not a replacement performance target. The selected original-format transfer
and the historical optimized numerical provider have different source/build
lineages. No matched operator/clock comparison yet attributes the gap, and
historical quality failures do not prove a defect in the current provider.
Recover both runtime recipes and compare matching physical inputs and timing
boundaries; do not dismiss the gap as quantization or reactive-loop overhead.

Optional shared-core pipeline diagnostics now expose these boundaries in
server/API/Prometheus and the native core client. CPU/sanitizer checks pass;
they have not yet measured this original-Q2 discrepancy. The remaining-task
window was deliberately interrupted to prioritize corrected-client validation,
with no new graded receipt and complete collection/review/release.

The timing boundaries also differ. The core/server ledger sums completed
`lie_inference_run` calls; its C1 per-job and aggregate decode durations agree.
The direct corpus walk times its decode loop, including flow/dispatch and token
validation between calls. Both exclude prefill, but only the latter includes
that outer control work. Therefore the lower server number cannot be explained
by assuming that it includes more loop overhead. A matched comparison must use
the same Q2 weights, prompts, generated-token budget, sampler, context/cache
profile and observed clocks, and distinguish executor time from the intervals
between calls. Reactive scheduling alone proves neither asynchronous device
completion nor a single-stream speedup.

## Reasoning-enabled Q2: interrupted first task

The October 9 `581c6d8b` run passes the selected original-Q2 HTTP reasoning,
tools and metrics controls, then stalls after its first terminal action batch.
It is deliberately stopped for diagnosis with zero graded tasks. This is not a
timeout result or a 0/19 score. All owned processes are closed and leases released.
The [interruption receipt](validation/core19-reasoning-interruption-2026-10-09.json)
preserves the complete collected evidence, actual failures and closure.

The server accounts for 53,567 generated tokens, 53,323 reasoning tokens and four
semantic validation errors, including the initial control probe. Only one agent
step reaches the saved trajectory. The installed Harbor client raises on a
`length` finish, discards the separate thought from the truncated continuation,
and recursively retries. Failed replies do not become saved agent steps.
The whole-agent deadline bounds this repeated work. In that frozen runtime, EOS
inside an unclosed thought produces a distinct semantic error; reaching the
length cap alone does not. The old logs cannot identify all four validation
failures because those raw responses were not retained. The EOS handling is
corrected in source below; these GPU diagnostics still use the frozen runtime.

The admitted profile is greedy. The independently pinned Gufo `f783fedb`
model preset for Qwen with thinking is `temperature=1`, `top_p=0.95`, `top_k=20` when
the client does not override them. That difference is established in source;
the bounded intervention below does not resolve the stall. The successful historical Gufo 19/19 run
uses UD-Q4 and unknown effective sampling overrides, so it is not a matched Q2
comparison. The native template already passes 11,028 upstream oracle cases.
The short prompt also fits the RAM checkpoint budget with no eviction; cache
saturation cannot explain this stall, while numerical restore parity remains open.

### Controlled prompt replay

The five-request [GPU diagnostic](validation/q2-reasoning-diagnosis-2026-10-09.json)
is collected and closed. First-turn replay matches the saved message, commands,
reasoning and token counts (917 input, 213 output). ATIF normalized the original
assistant JSON, so the second prompt remains a verified reconstruction rather
than a recovered original HTTP body.

The next 512 tokens match byte-for-byte when reusing 917 prefix tokens and when
restoring the complete 2,320-token prompt. This establishes parity for the sampled
short continuation; it does not qualify all cache states or a cache-disabled run.

| Second-turn profile | Effort | Generated tokens | Reasoning tokens | Answer tokens | Wall time | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Greedy | xhigh | 8,192 | 8,192 | 0 | 372.86 s | `length` |
| Pinned model preset, seed 77 | xhigh | 8,192 | 8,192 | 0 | 379.54 s | `length` |
| Pinned model preset, seed 77 | medium | 8,192 | 8,192 | 0 | 382.43 s | `length` |
| Pinned model preset, seed 77 | low | 5,393 | 5,033 | 360 | 252.93 s | `stop`; invalid answer JSON |

Only temperature/top-p/top-k differ between the first two requests. Greedy repeats
some complete reasoning paragraphs 16 times. The preset also exhausts the budget.
Changing sampling alone therefore does not resolve this case at 8,192 tokens.
All five raw SSE streams independently reassemble, and their usage exactly matches
the core counters; no semantic validation error occurs. The earlier four errors
and full task quality remain unresolved. No commands or grader actions execute.
The separately admitted [medium/low controls](validation/q2-reasoning-effort-2026-10-09.json)
are also collected and closed. Only the effort field differs between those two
requests; the native renderer supplies the corresponding model instruction.
Low ends reasoning, but the captured answer opens another object where a
property name is required. The exact original Harbor parser rejects the reply
with `No valid JSON found in response` and returns no commands. This offline
check uses the saved answer without running it. Neither a task reward nor
agent progress is inferred from `stop` or HTTP 200. The two additional raw SSE
streams independently reassemble and their token usage matches the core ledger.

All four controls have an 8,192-token cap and use the same reconstructed history,
original Q2 weights and unchanged runtime. These are diagnostic observations,
not performance comparisons. Sampling and effort defaults remain unchanged.

The [cache-control audit](validation/q2-cache-control-audit-2026-10-09.json)
re-reads the saved counters: both xhigh 8,192-token requests restore 2,320 tokens.
Medium and low each record a cache miss and no reused-token field, with RAM
retention still enabled. They use 2,277 and 2,307 prompt tokens respectively,
because effort changes the rendered instruction. They are cold misses, not
cache-disabled controls for the 2,320-token xhigh prompt.

### Confirmed thought-only EOS defect

The C event layer treated natural EOS before `</think>` as
`unclosed_model_reasoning`; HTTP then reported an invalid request instead of
returning the generated reasoning and its usage. The independently pinned Gufo
`ParseGeneration`/`NonStreamingResponse` path preserves such plain thought-only
responses. LIE now does the same in its shared core: STOP, reasoning retained,
empty answer and no invented callable tool. Required/named tools still fail
with `required_tool_call_missing`; JSON object/schema output still fails with
`invalid_structured_output`. Length exhaustion remains LENGTH.

Six focused normal and unsuppressed ASan/UBSan fixtures pass. The
[CPU receipt](validation/reasoning-eos-host-2026-10-09.json) binds the source,
upstream behavioral reference and actual commands. Initial test assertions
incorrectly excluded the existing empty Responses message envelope; their
failures are retained. The corrected runtime builds locally for gfx1151 with
GPU visibility masked and passes the selected original-Q2 HTTP controls. Its
unchanged first-task rerun now passes the verifier, as recorded above.
It cannot itself stop excessive reasoning or repair malformed answer JSON, and
the old four errors cannot be attributed to it without their missing raw replies.

The corrected LIE runtime has cleared the same original-Q2 first-task gate,
with the original harness and the previous inference settings. A separate Gufo
build was not required. The remaining 18 tasks need their own admitted window;
this completed window authorizes no restart. Tasks, instructions, grader and
defaults remain unchanged.

The following observations are retained snapshots from the completed run.

The corrected first-task run starts at 10:41:03 UTC. Its first action batch
executes; at the 10:44 UTC observation only that one agent step is saved and
the next response is still generating. There is no verifier result or output
validation error yet. The initial prompt has 919 tokens versus 917 in the old
run because the fresh container changes the terminal banner. This is the same
evaluation profile, not a bit-identical prompt replay.

At 11:24:17 UTC the same run has five recorded agent responses: three batches
containing six terminal commands, and two responses containing reasoning only.
The latter have 11,240 and 13,382 completion tokens and no callable commands.
The agent resumes commands at 11:14:29 UTC. This clears the earlier single-step
stall, but neither establishes a verifier pass nor isolates the EOS change as
the sole cause. There is still no task verdict at that observation.

The trajectory totals 30,196 completion tokens across those five responses.
The client also logs a length-exhausted call that is absent from these totals.
Do not equate that sum with all model work: retained `LiteLLM.call` extracts
usage, then raises on `length` before `Chat.chat` can accumulate it. An offline
transport fixture executes those exact retained method bodies and confirms
that a 17-token length response contributes zero input/output/cache/cost, while
the otherwise identical normal response contributes its usage. Core counters
remain authoritative for total engine work; live totals also include the probe
and the currently active response, so they cannot simply be subtracted from
the trajectory as a finalized per-trial discrepancy. See the
[secondary audit](validation/q2-secondary-audit-2026-10-09.json) and queued
[collateral corrections](../BACKEND.md#collateral-fixes-queued--october-9-2026).

### Model-handling audit

The current evidence does not attribute the failure to weight quantization.
Successful short inference does not establish complete model integration either.
The audit separates confirmed integration behavior from unqualified numerical
paths:

| Boundary | Established behavior | Remaining check |
| --- | --- | --- |
| EOS and answer channel | LIE rejected plain thought-only EOS; the shared-core fix preserves it. The corrected runtime passes the original first task. | Qualify the remaining 18 tasks. This fix does not itself end repetitive reasoning. |
| Conversation history | Installed Terminus defaults to `interleaved_thinking=false`; `Chat.chat` omits the returned reasoning from subsequent messages. LIE preserves reasoning when supplied. | Measure supplied versus omitted history separately, without silently changing the reference harness. |
| Output exhaustion | `LiteLLM.call` throws on `finish_reason=length`, carrying only visible `content`. Terminus appends that truncated answer and recursively requests another response. Thought-only output therefore becomes an empty assistant history item. | Capture the exact request/response sequence before attributing repeated work to the engine or the model. The agent deadline still bounds these retries. |
| JSON commands | The original harness requests JSON in its instructions but sends neither `response_format` nor strict function tools. LIE activates constrained decoding only when requested, as does the pinned upstream path. | A malformed reply here does not demonstrate that the JSON/schema implementation is missing. A structured-output intervention would be a separate test profile. |
| Prefix restoration | The binding copies tokens, logits, recurrent and convolution state, PLE history, K/V, compressed block keys and index state. Ngram history is rebuilt from the physical token suffix and validated. | Compare cold prefill against restoration on the failing conversation. The previous 512-token match compared two cached paths. Source inspection alone does not prove numerical parity. |
| Physical prompt identity | DS4-style text-prefix reuse preserves the cached token IDs and tokenizes only the suffix. The same request text can therefore have different physical IDs from cold tokenization. The pinned Gufo continuation cache instead matches prefixes of the already-tokenized prompt. | Capture complete input IDs, not just text or token counts. Compare with `--kv-cache-text-prefix off` while keeping RAM retention enabled. This difference has not been demonstrated on the failing Q2 prompt. |
| Prefill boundaries | Checkpoint frontiers may shorten a configured chunk. Model execution can use different batch boundaries after a prefix restore. | Compare accepted tokens and logits at matched frontiers; distinguish rounding differences from missing state. |
| Template and sampling | Native rendering passes 11,028 pinned upstream cases; it uses the same tokenizer. Pinned Gufo also defaults to xhigh reasoning. The model sampling preset alone did not resolve the replay. | Do not treat the text fixture as GPU numerical evidence, or changing effort as proof that integration is complete. |

Source anchors are `src/core_events.c`, `src/models/qwen_chat.c`,
`src/worker.c`, `adapters/gufo.cpp`, `adapters/gufo-state/access.hpp` and
`src/models/kvc_qwen_state.c`. The installed harness witnesses are retained in
`evidence/halo-reasoning-core19-q2-20261009-r1/installed-harbor-reference/`;
their `llms/chat.py`, `llms/lite_llm.py` and
`agents/terminus_2/terminus_2.py` explain the history and retry behavior.
These findings do not justify changing Q2 weights, hiding output-limit errors,
inventing missing reasoning history or forcing JSON on ordinary text requests.
The harness behavior can amplify a bad continuation, but by itself does not
explain a difference between servers using that same harness.

The [physical-input audit](validation/q2-physical-cache-audit-2026-10-09.json)
adds an explicit CPU control to `cache-ds4-policy`. With the synthetic merge
tokenizer, `abcdx` has IDs `[500,227,228,248]` cold or with text-prefix reuse
disabled. Warming `abcd` and enabling text-prefix reuse instead gives
`[225,226,227,228,248]`, with four tokens restored. The saved five-token spelling
also survives SSD restart. The fixture passes normally and under unsuppressed
ASan/UBSan/LeakSanitizer; it establishes policy behavior, not Q2 numerical drift.
The first sanitizer attempt cannot run LeakSanitizer under the sandbox's ptrace;
that exit is retained, followed by a successful host run with detection enabled.
No runtime policy or active GPU profile changes.

The next cache comparison retains the byte-identical saved xhigh request
(`3db4959f`, output cap512), greedy sampling and native context/chunk settings.
Its historical restored count is 2,320; that count is not assumed for cold input:

1. Fresh server with `--kv-cache-ram-mb 0`, SSD off and text-prefix reuse off.
2. Fresh RAM4096 server, text-prefix reuse off, no warm-up.
3. Repeat in that server, requiring a complete restore of the exact physical
   prompt from step2.
4. Fresh RAM4096 server warmed only by the saved first request, with text-prefix
   reuse on to reproduce the historical policy.
5. Repeat step4 on another fresh server with `--kv-cache-text-prefix off`.
   Record whether token-prefix reuse still succeeds or becomes a miss.

Capture full physical input vectors through `lie_job_prompt_tokens`, accepted
output IDs and completed prefill frontiers, as well as raw response bytes and
canonical usage. A physical witness collector for these replay arms still needs
qualification; HTTP usage alone cannot supply that witness. Disabling retention
also removes checkpoint boundaries, so even equal IDs need the prefill schedule
recorded. The LIE adapter and pinned Gufo runner both call `Session::Sync` on a
growing prefix; this audit finds no omitted prefill update at that boundary.
Neither source inspection nor short text parity qualifies numerical restoration.
The local `evidence/q2-matched-cache-plan/plan-v2.json` supersedes the preserved
v1 plan and adds the fifth control. It is not admitted and starts no workload;
the active first-task window must close before a separately coordinated test.

The follow-up sampler audit passes four focused CPU contracts normally and
under unsuppressed ASan/UBSan/LeakSanitizer: dense selection/filtering, history,
owned storage and distributions. The AR adapter resets request history from
the complete restored session tokens before its first sample; it starts a fresh
sampler per request. Its plain greedy tie/finite-value handling follows the
pinned reference. No additional sampler defect is established by these checks.
They do not supply the missing original-Q2 cold-versus-restore logits.

Current Q2 format qualification uses the same provider at 2K/4K/6K/8K and C2;
it is not an independent Q2 numerical oracle. Historical optimized-branch KL,
operator and F16 discrepancies cannot be attributed to `1ce36d29`/`9e95` without
reproducing them in that composition.

## Source corrections

The gaps below describe the frozen failing runtime. `feature/core-reasoning`
adds thinking/history to the C core, Chat/Responses channels and configurable
output, default 16,384. CPU/sanitizer qualification passes; original-weight
causal verification remains pending. The owner requests unchanged full Core-19
on Q2 first. Historical rewards and failures remain unchanged.

Date: October 9, 2026. Scope: the stopped UD-Q4 campaign and the completed
original Q2 first-task diagnostic on Strix Halo `.157`.

UD-Q4 exhausts the agent timeout while repeating unsuccessful commands.
Q2 completes its first task normally, but submits an incorrect artifact after
mistaking an unexecuted test for a passing test. These are different failures.

| Model / server | Task | Agent steps | Result |
| --- | --- | ---: | --- |
| LIE UD-Q4 | `break-filter-js-from-html` | 236 | Three-hour agent timeout; reward0 |
| LIE UD-Q4 | `fix-ocaml-gc` | 414 | Three-hour agent timeout; reward0 |
| LIE original Q2 | `break-filter-js-from-html` | 9 | Verifier failure; reward0; no exception |
| Gufo UD-Q4 reference | `break-filter-js-from-html` | 11 | Pass at first attempt |
| Gufo UD-Q4 reference | `fix-ocaml-gc` | 45 | Pass at first attempt |

The official [published dataset](https://github.com/kyuz0/terminal-bench-mini/blob/main/docs/data.json)
confirms Gufo19/19 at first attempt. The suite fingerprint, all nineteen task
provenance records and the instruction prefixes match LIE. The terminal banner
and container IDs differ. Gufo uses commit439a73a3, ROCm10, MTP7 and context133760;
LIE uses providerf783fedb, native ROCm7.2.4, AR and context262144. The historical
server's effective CLI sampling overrides are not recorded. Its sampler struct
also defaults to greedy; newer Gufo model presets cannot establish the actual
sampling parameters used by the September reference.

## What caused the observed failures

UD's two dominant analysis messages occur181 and232 times. They first occur
at prompts38860 and50645, respectively, with38556 and49327 tokens reused.
The agent continues receiving terminal observations but does not correct its
approach. Harbor's whole-agent10800-second deadline expires. Summarization
count is zero; the configured8000-free-token trigger has not fired before the
last224186-token prompt at capacity262144. Longer context allows the loop to
continue; it does not correct the agent's decisions.

Q2's agent claims success after `python /app/test_outputs.py` returns0.
The exact original file, SHA31ba6a0b, contains imports, a path insertion and a
function definition, with no call that executes the test. The original verifier
executes that function and reports `No alert detected after filtering`.
Q2 has nine distinct agent messages, no repeated UD loop and no timeout.
Agent execution lasts274.63 seconds; the complete trial lasts420.75 seconds.
The runner's exit0 indicates a completed evaluation; the task reward remains0.
No task, instruction or grader was changed to obtain this diagnosis.

## Confirmed engine limitations and causal uncertainty

- **Thinking is forced off.** `adapters/gufo.cpp` sets `enable_thinking=false`;
  `src/chat.c` rejects true. The successful Gufo trajectories contain reasoning
  in10/11 and44/45 agent steps, respectively. LIE contains none. This is the
  leading quality hypothesis and a confirmed feature gap. A paired intervention
  is still needed to establish how much it explains each failure. The current
  chat message contract also lacks separate reasoning history.
- **The output cap blocks reference parity.** Gufo's two successful trajectories
  contain responses of5198 and4381 completion tokens. LIE's hard limit is4096.
  Current thinking-off failures never reach that limit: maxima are521 and736.
  Output truncation therefore does not explain these recorded failures, but
  enabling thinking without changing the budget cannot reproduce the reference.
- **Checkpoint saturation amplifies later latency.** The4GiB budget retains
  prefixes around131–132K. Last requests recompute36571 and93057 input tokens,
  and wall time grows to43.67 and100.58 seconds. The raw size is rejected before
  compression; all1124 observed compression attempts retain uncompressed states.
  Dominant loops begin well before this plateau, so budget saturation cannot be
  their initial trigger. A numerical/state-restore defect remains unexcluded.

Server observations show backendREADY, failed requests0 and output-validation
errors0. That is evidence of completed execution, not proof of answer quality
or full numerical equivalence. MTP throughput, reactive responsiveness and
reasoning quality need separate controls; none is inferred from these counters.

## Implementation and verification order

1. Add model-neutral thinking/reasoning controls to the shared C core and chat
   history, then map them into the provider. Expose separate reasoning in Chat,
   Responses and streaming, using the same authoritative token/usage accounting.
   Make the output budget configurable, retaining explicit request limits and
   resource admission. Verify parsers, lifetime, templates and streams with
   focused CPU tests and ASan/UBSan before original-weight checks.
2. Record effective sampling and thinking settings. Re-run the original UD-Q4
   first task with paired thinking controls and a sufficient output budget.
   Independently compare cold and restored execution around38K/51K with matching
   physical input, logits and output witnesses. Preserve original HTTP bodies;
   normalized ATIF messages alone are not an exact prompt replay.
3. Complete unchanged Core-19 after the quality gaps are addressed. Retain
   per-task rewards, exceptions and attempts. Keep performance qualification
   separate; do not change instructions, reward criteria or deadlines to hide
   these failures.

Both owned `.157` windows are collected, independently reviewed and strongly
closed. Q2 doctor, runner, server, session and supervisor exit0; its task fails.
Forty-five Q2 artifacts verify, the original five lease identities are free and
released, and all four peers receive final notice. Root owns no job, lease,
waiter or future reservation. No additional GPU test is admitted here.

The [source-bound analysis receipt](validation/core19-failure-analysis-2026-10-09.json)
records hashes, counts, source URLs, actual exits and retained diagnostic-helper
failures. The [model-switch receipt](validation/core19-model-switch-2026-10-09.json)
preserves the original start witnesses and final Q2 outcome.

## Precision repair for the retained immediate EOS — October 10

The [F32 attention diagnostic](validation/q2-eos-f32-attention-gpu-2026-10-10.json)
replaces only half-WMMA attention with the existing F32 HIP attention path.
Both the saved 9765-token input and canonical 9753-token input have byte-exact
full/split activations at all 96 observed rows and identical final logits.
Both choose token 760 instead of EOS at the 9475-token boundary. All nine
fresh/restore/capture-only arms then emit the same 16 IDs, without masking EOS.
This identifies attention arithmetic as a sufficient repair for the reproduced
case. It does not establish that every empty response has the same cause.

The owned source enables this policy through the default-ON compile option
`LIE_QWEN_F32_PREFILL_ATTENTION`. OFF retains the previous numerical control;
SSD identities prevent mixing its checkpoints with F32 attention. Full-response
and task qualification and the prefill cost remain open. The diagnostic window
is reviewed and strongly closed; no new task score is claimed.
