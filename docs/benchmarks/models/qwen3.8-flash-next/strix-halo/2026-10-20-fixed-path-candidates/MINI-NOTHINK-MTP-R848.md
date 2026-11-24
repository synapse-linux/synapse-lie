<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, no thinking and embedded MTP: R848

## Completed, 2026-11-07

All **19/19 original tasks** finished: **12 PASS, five verifier FAILs with
reward0 and two context-budget exceptions without a verifier score**. The
original keeper strongly closed and released at **09:02:42 UTC**. Independent
evidence review and external retirement pass; all790 collected artifact hashes
verify. Evidence-review success does not turn a failed task into a pass.

`headless-terminal`, `sparql-university`, `extract-elf`, `overfull-hbox` and
`mteb-retrieve` fail their native verifiers without an agent exception.
`break-filter-js-from-html` and `mailman` end with `BadRequestError`, reward `{}`.
Complete trajectories contain230consecutive identical first-task turns,
288mailman turns and100extract-elf turns. The latter also records tolerated
extra text before JSON. Their root cause remains unproven. Historical live
observations below remain timestamped; they are not current activity.

Fresh owner-requested execution of the original 19-task Core-19 Mini. Admission
occurred at **02:53:30 UTC** on `.157`; keeper725898/start142118029 owns the
bounded scope. Both GPU-masked server preflights and original Mini doctor exit0.
The first original task, `break-filter-js-from-html`, starts at02:53:58UTC.
No task verdict is inferred from successful admission.

| Setting | Actual frozen configuration |
| --- | --- |
| Model | Original Qwen3.8-Flash-Next Q2, read-only GGUF |
| Thinking | `--thinking off`; actual reasoning counter remains0 |
| MTP | `--mtp`, embedded predictor; actual drafts and accepted tokens observed |
| Context | 262144, Yarn2 |
| Prefill chunk/capacity | 2048/2048 |
| Concurrency/attempts | C1, one attempt per task |
| RAM KV | Automatic capacity; live session cache on |
| Output cap | 16384 tokens per request |
| Agent timeout | Original10800 seconds per task |
| Temperature ceiling | CPU100C with live GPU exposed thermal limits |

The unscored application guard verifies no-thinking output, actual MTP drafts
and22855cached tokens before starting the original suite. This is functionality
evidence, not a task-quality or throughput result. The original Mini CLI, Harbor
sources, task prompts, verifiers, sampling and timeout settings are unchanged.
Reward0 and task exceptions remain original results; no automatic task retry.

The saved R790 metadata-corrected server is reused without rebuilding. Server
SHA256: `579ae5798f02a491f547413c344beb3e40c8a8529cc4d3ecbe8ff32f63605c0b`;
its39numerical GPU images match selected R757. Private indexer/HC experimental
routes are not promoted for this run. Previous R792 results remain separate.

Plan SHA256:
`2be1c22b3cf4aa6026db8016c3f3cb78c56b9fd681f9e97aa7aa0edc855298d5`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r848/`, including
`window-plan.json`, `initial-application-proof.json`, read-only status records
and the completion monitor start/handle. The monitor observes only this scope,
then collects and independently summarizes after verified release. The remote
keeper owns process/group/container retirement, strong closure, release and
external checks. No further GPU window is authorized by this monitor.

R843 has fully retired before admission. R847 was frozen but never staged or
admitted and is deferred until this Mini closes; its old plan cannot admit
against the changed registry. Owner-waived leases/ports remain explicitly empty.
The original suite took hours; an observation timeout was not task failure,
termination or authority to restart. Final results and phase counters are
retained below. No task, verifier, sampling policy or live server was patched
or retried during the run.

## Live trajectory finding, 03:50:08 UTC

The first task is still active, with zero completed task verdicts. A bounded
read-only snapshot of its original Harbor trajectory contains 147 agent steps;
the last **90 consecutive agent messages are identical**, step59 through148.
The latest recorded tool call runs and returns normal terminal output, but the
agent keeps returning to the same unsuccessful browser/DOM investigation.
This is a cross-response agent repetition, not a completed task failure yet.

The preceding03:47:34UTC LIE snapshot reports MTP drafts/accepts, zero formal
reasoning tokens, zero failed executor calls and zero within-response token
loop episodes. Those counters do not detect identical responses across separate
requests and therefore do **not** establish that the agent is making progress.
The sampled original trial/job logs have no matches for the specified
ERROR/WARNING/JSON-parser error strings; that limited check is not a blanket
claim that all harness errors or loop types are absent.

Evidence: `native-repetition-observation-20261107T035008Z.json` and
`native-trajectory-observation-20261107T034923Z.json` in the R848 directory.
They retain the native-file hashes, timestamp, count and latest tool/terminal
observation. No root cause is assigned to MTP, cache or model from this live
snapshot. Harness, sampling, server, deadline and task sequence remain frozen;
the original keeper and completion monitor continue on this same admitted run.

## First native task result and context protocol finding

The first original trial lasts **7411.0307 seconds (2h03m31s)** and ends with
`litellm.BadRequestError: OpenAIException - context_budget_exceeded`.
Its reward is `{}`, with no verifier score. The wrapper command exits0;
that command exit is not a task pass. The full native trajectory has287agent
turns and230consecutive identical message/complete-tool-call turns, steps59
through288, after removing only generated `tool_call_id` values. All230turns
have matching recorded tool observations. This proves cross-response repetition,
not its cause or the correctness of the repeated tool commands.

| First-task application counter | Observed |
| --- | ---: |
| Prefill phase | 756.585 tok/s |
| Decode phase, embedded MTP active | 51.877 tok/s |
| MTP drafted / accepted | 92847 / 91647 |
| Reasoning tokens | 0 |
| Failed prefill / decode phase calls | 0 / 0 |

These are aggregate application-phase measurements with cache reuse and varying
requests, not fixed-prompt canonical throughput benchmarks. Recorded core phases
sum to2548.953826seconds; the remaining4862.076874seconds are unassigned by
these counters. They do not establish GPU idle time or a harness defect.

The original SDK traceback records HTTP400 with `error.code=invalid_request`
and `error.message=context_budget_exceeded`. Read-only copies of the actual
installed Harbor0.20.0/LiteLLM1.103.2 sources show that neither context-error
predicate recognizes that response. Harbor's context recovery is enabled in
the original trial (`enable_summarize=true`), but its recovery branch requires
a recognized context-length exception. The generic error bypasses that branch.
The response is a LIE compatibility defect; it does not explain why the agent
repeated230turns before reaching the limit. No kernel, KV or MTP cause is proven.

The local C17 HTTP projection now maps only the exact400/`invalid_request`/
`context_budget_exceeded` combination to `context_length_exceeded`, with a
recognizable message retaining the internal diagnostic. Core admission budgets,
model execution, sampling, cache and finish reasons stay unchanged. Backend
and vision-close failures are not reclassified. Sixteen actual C serializations
and HTTP framing checks pass normally and with ASan/UBSan/LSan1; their produced
JSON also passes the unchanged saved Harbor/LiteLLM predicate bodies. This is
not a full SDK recovery replay or a new task-quality result. CMake/CTest are
unavailable locally; the registered CTest and extended synthetic Chat/Responses
context tests have not run. Local peak80.875C is below98C.

Two earlier local test errors are retained: an invalid assumption that the
byte-counted wire buffer was NUL-terminated, and an unsupported null error key.
Their original source/log/exit bytes and diagnostic sanitizer stack are saved;
the final checks respect the existing transport contract. No production
termination or unrelated error-handling change is introduced.

Evidence under the R848 directory: `first-task-terminal-20261107T050330299741Z/`
contains the hash-verified native artifacts and `first-task-reconciliation.json`;
`context-protocol-reference/` retains read-only client sources;
`context-error-fix-cpu-v3/review.json` and `context-error-fix-thermal-v3/`
retain actual local checks; `context-error-fix-failed-attempts-bytes.json`
preserves the failed local attempts. The first trial result hash is
`8a5d8089d544a77e6676d61e9c50fbedb4d0132c35a1489abdf2b080d5b72202`;
trajectory hash `c32690cc2627e5e3d546febd5380c327793cf00e2604e2e8b63b5dac1f207ce8`.

The live R848 server, original Harbor and frozen task sequence remain unchanged.
The HTTP source fix requires a later qualified server build; it is not present
in this run. The completion monitor still owns observation/collection after
the existing keeper releases this scope.

## Second original task PASS, 05:25:10 UTC observation

`fix-ocaml-gc` passes with reward1.0 and no exception after1545.588259seconds
(25m45.59s). Per-task application PP/TG are857.009/43.934tok/s, with5338MTP
drafts,4176accepted and zero reasoning tokens. These retain the same varying
request/cache/MTP measurement scope as the first task, not a canonical speed
comparison. The third original runner862318/start143017529 starts05:23:25UTC;
keeper/server identities are unchanged. **2/19terminal,1PASS,1exception,17pending**.
Evidence: `two-task-observation-20261107T052510Z.json`; no restart or new GPU scope.

## Six native results, 05:42:22 UTC observation

| Original task | Verdict | Native wall time |
| --- | --- | ---: |
| break-filter-js-from-html | BadRequestError, reward{} | 2h03m31.031s |
| fix-ocaml-gc | PASS, reward1 | 25m45.588s |
| pypi-server | PASS, reward1 | 4m06.073s |
| nginx-request-logging | PASS, reward1 | 4m23.582s |
| git-leak-recovery | PASS, reward1 | 2m39.569s |
| fix-git | PASS, reward1 | 3m19.779s |

The seventh original runner885417/start143106571 is live from05:38:15UTC;
keeper725898/start142118029 and server725903/start142118048 are unchanged.
Thirteen results remain pending, including that active task. Source-bound
read-only receipt: `evidence/q2-ar-prefill-recovery-20261019/r853-q8-weight-hint-machine-gate/Mini-observation.json`.
The unmodified original suite and completion monitor continue; local R853
auditor preparation introduces no GPU scope or live server/harness change.

## Headless native verifier failure, independent of the first context exception

`cobol-modernization` passes in895.191032seconds and `regex-log` in480.572098seconds.
`headless-terminal` then ends in219.335046seconds with **reward0.0 and no agent
exception**. Its original verifier runs all seven checks: six PASS, one FAIL,
zero skipped/pending. The failed check is `test_background_commands`.

The recorded verifier sends `python -m http.server 8000 --directory /server &`
to the generated terminal, then sends Enter with `wait_sec=5`. Its subsequent
`requests.get("http://localhost:8000")` fails with connection refused. This is
the background server that the task solution must start, not an inference API
call. The failed check's recorded call duration is0.114875seconds. The overall
task reward remains0; six passing subchecks do not make this task PASS.

The model's recorded implementation passes `wait_sec` as the timeout of a
prompt expectation and has no explicit minimum wait. A prompt can return while
its background child is still starting. Together with the short verifier call,
this supports an early-return/readiness-race hypothesis. The original server
process readiness, output and exit status are not captured, so the exact cause
is unproven. There is no kernel, MTP or KV root-cause attribution from this
failure. The historical tmux/Harbor exception is not the result observed here.

The complete native trajectory has ten agent turns and no consecutive
identical message/complete-tool-call turns under the same strict normalization
used for the first task. This excludes that exact repetition pattern in this
trajectory, not every form of semantic repetition. AST inspection reads the
recorded generated method without executing it or changing its solution.

Six native files are hash-verified, including original result, trajectory,
trial log, CTRF summary, reward and verifier stdout. Local CPU reconciliation
passes with peaks49.875C/50.75C. The first review's source hash excludes the
recorded heredoc's final newline; revision2 preserves that newline and clarifies
that neither hash is a captured container-file hash. Both reviews and the
original reviewer bytes remain retained. No original task, verifier, Harbor,
server, kernel, model or reward is patched or rerun.

Evidence: `headless-terminal-20261107T060720974778Z/partial-read-receipt.json`,
`headless-review-v2.json` under that directory, plus `headless-review-thermal/`,
`headless-review-v2-thermal/` and `headless-review-first-source-bytes.json`.
Native result SHA256:
`5daf4cd37c079af10aab9c94ca69523781d38a856a7373649f57d9aa46c80485`;
CTRF SHA256 `572f91d80b28a719404890c3263c9f376b59f243058c298a3bbe30f834fe7b3c`.
At06:06:16UTC the same keeper/server run task10, PID913000/start143267729,
from06:05:07UTC. **9/19terminal:7PASS,1reward0,1exception;10pending.**
The same identities are independently re-observed live at06:15:44UTC in
`suite-after-headless-20261107T061544Z.json`, with no release or restart.

## Mailman cross-response repetition and original client source

At06:38:00UTC the original mailman runner913000/start143267729 is live.
Its trajectory has172agent turns, with152consecutive identical message and
complete-command turns, steps22through173. Normalization removes only generated
`tool_call_id` fields and preserves all native step boundaries. The first turn
in that span records19711prompt tokens and216completion tokens; the last
records146913prompt tokens and216completion tokens. All152batches contain two
commands and one nonempty combined terminal observation. This is observed
cross-response repetition; no final mailman verdict is inferred.

Read/hash verification of the actual installed Harbor source explains the
observation layout. Terminus2 parses text commands and generates trajectory
call IDs after command execution. Multiple commands share one combined terminal
output; only a single-command batch has an individual source-call link.
The earlier reader's `all_tool_results_recorded=false` for these multi-command
batches tests individual ID linkage, not whether execution output is missing.
These synthetic trajectory IDs do not establish a native LIE tool-ID collision.
The Chat wrapper sends the previous text messages plus the next user prompt;
this is distinct from replaying these synthetic IDs as native tool calls.

The full saved first-task trajectory is independently recounted locally:
230identical consecutive turns, steps59through288, with47350prompt tokens at
the first exact repeat. Two exact-string onset points do not prove or exclude
a particular context threshold: semantic repetition may begin earlier. Growing
prompt/cache counters also do not prove the correctness of consumed KV or GPU
inputs. No cache, MTP, numerical kernel, chat-template or sampling cause is
established by these observations.

The existing R792 CPU request-parser/preset comparison remains a conditional
sampling-default difference. It does not capture the effective sampling policy
of these live R848 requests. No sampling change is applied from that comparison.
The frozen Mini continues unchanged; any causal comparison needs matched inputs
and effective-policy evidence in a separate qualified scope after release.
HC R845/R846 actual build remains first after the existing Mini closes.

Evidence: `native-prompt-metrics-20261107T063801014211Z.json` retains the exact
bounded reader and native trajectory hash; `mailman-repetition-source-review-20261107T063800Z.json`
reconciles all152observation records, independently recounts the saved first
trajectory and pins all three original Harbor sources. Review SHA256:
`e74f0a463d6a573c3b3fb1069421ae1eb52dee4f54b88b6770f04f70d5c6fa20`.
There is no new GPU request, live server/harness change or task retry.

## Mailman terminal result: second original context exception

`mailman` ends after **3632.146483seconds (1h00m32.146s)** with reward{} and
`BadRequestError: OpenAIException - context_budget_exceeded`. Its wrapper exits0;
this is not a task PASS. The native verifier supplies no reward. Three original
files are independently read/hash-verified: result, trial log and full trajectory.

The complete trajectory has308agent turns and288consecutive identical
message/complete-command turns, steps22through309. All288two-command batches
have one nonempty combined terminal observation. Prompt counters in that span
grow from19711to261689tokens; each response reports216completion tokens.
This recount extends the earlier bounded live observations; it does not
identify the cause of repetition or validate consumed KV/GPU inputs.

The original SDK traceback contains exactly the same HTTP400/error payload
as the first task: `type=invalid_request_error`, `code=invalid_request`,
`message=context_budget_exceeded`. The already checked local HTTP correction
in525639a18 covers this exact combination, but is not deployed into R848.
The repeated native failure confirms the compatibility issue in the frozen
server; successful client recovery and task completion remain unproven.
The correction does not establish a cure for the preceding288repeated turns.

Application PP822.217/TG51.271tok/s includes actual MTP50256drafted/49224accepted
tokens and zero reasoning tokens. These are varying-request, cache-reusing
phase counters, not canonical fixed-prompt throughput. Recorded core phases
sum to1528.216303seconds; the remaining2103.930180seconds are unassigned,
not evidence of GPU idle time or a harness defect.

Read-only evidence: `mailman-terminal-20261107T070715023980Z/partial-read-receipt.json`
and `mailman-reconciliation.json`, produced by `review-mailman-terminal.py`.
Native result SHA256:
`2830b4840ec8a029b6abc9fbed4c7da30fdbcb52f6ddeceb1de4d314dd8f3d92`;
trajectory SHA256:
`246c90130fa20b2afa2ed47ec1ca10897d2d3787c84fea4a3ad9859770c30883`.
The review executes no generated solution, changes no server/harness/task and
performs no GPU work. Task11runner1000553/start143631456 begins07:05:44UTC;
original keeper/server are verified live at07:08:58UTC. **10/19terminal:
7PASS,1reward0,2context exceptions;9pending.** No release or new GPU scope.

## SQLite PASS and SPARQL verifier FAIL

| Original task | Verdict | Native wall time |
| --- | --- | ---: |
| sqlite-with-gcov | PASS, reward1, no exception | 321.186248s |
| sparql-university | FAIL, reward0, no exception | 345.245374s |

SQLite application PP 1006.177/TG 45.380 tok/s records 1812 MTP drafts/1420 accepts
and zero reasoning tokens. SPARQL application PP 946.909/TG 45.940 tok/s records
3810 drafts/3097 accepts and zero reasoning tokens. These retain the varying
request/cache/MTP scope, not canonical fixed-prompt performance.

The original SPARQL verifier executes all three checks: file existence and
query execution pass; `test_sparql_query_results` fails. Expected country lists
include `CH, ES, US` for Alex Dimakis and `GR, US` for Giorgos Stamou; actual
lists are `ES` and `GR`. The other two professor/country pairs match. Reward0
is preserved; two passing subchecks do not make the task PASS.

The native task asks for all countries where each selected professor works.
The recorded final `cat /app/solution.sparql` output filters the same aggregated
`?country` variable to 27 EU codes, excluding US and CH. This explains the specific
native result mismatch at the submitted-query level. The original container-file
hash is not captured: the review hashes an explicitly bounded substring of the
recorded terminal output, without executing or changing the query. No kernel,
KV, MTP, sampling or template root cause follows from this task-level error.

The complete SPARQL trajectory has 14 agent turns and no consecutive identical
message/complete-call pair under the existing exact normalization. This does
not exclude every semantic repetition. The original verifier also reports 581
dependency deprecation warnings while executing all checks; its failing
assertion concerns returned countries, with no agent exception. No dependency
installation or harness/verifier patch is performed.

Six native files hash-verify under `sparql-terminal-20261107T071823934369Z/`.
`review-sparql-terminal.py` and `sparql-reconciliation.json` retain the review;
`review-invocation.json` records exit0 and actual output hashes. The first local
reader matches pytest's displayed format-string source instead of rendered
error output and exits1. `sparql-review-local-failure-bytes.json` preserves that
exact source and repeated failure capture; the corrected reader targets rendered
pytest error lines. Neither reader executes a generated solution or GPU code.
Native result SHA256:
`2da50e1fd4de5c57bf742ed20de91e4f00907eb7f234a5e217452be9c64c23a8`;
CTRF SHA256 `9945ef34b0eebf30bcb1764c624f74a65cf2022d710a116625bbf1d577b1dfde`.

The compact twelve-task projection is retained in
`suite-after-sparql-20261107T071749Z.json`; full-suite collection remains pending.
Task 13 runner1017977/start143699187 begins at 07:17:02 UTC and is independently
verified live at 07:21:43 UTC with the same keeper/server. **12/19 terminal:
8 PASS, 2 reward0, 2 context exceptions; 7 pending.** No release, restart or new GPU
scope. HC/Q8 qualification remains after complete Mini retirement and release.

## Three more PASS results and Cython timing attribution

| Original task | Verdict | Native wall time |
| --- | --- | ---: |
| llm-inference-batching-scheduler | PASS, reward1, no exception | 1060.362298s |
| configure-git-webserver | PASS, reward1, no exception | 262.357497s |
| build-cython-ext | PASS, reward1, no exception | 2026.813321s |

All three task projections report actual MTP use and zero reasoning tokens.
The original Cython result, trial log and complete trajectory are independently
read/hash-verified. Its native metadata records 40 API intervals, 40 agent
episodes and no summarization, matching the 40 native agent turns.

| Cython timing scope | Seconds |
| --- | ---: |
| Complete native task | 2026.813321 |
| Native agent-execution phase | 1959.107640 |
| Sum of recorded successful API intervals | 258.274767 |
| Agent time outside those intervals, derived by subtraction | 1700.832873 |
| Task time outside the agent phase, derived by subtraction | 67.705681 |

The pinned installed Harbor source times awaited successful `chat.chat` calls
with `time.time`. Those intervals occupy 13.1833% of the native agent phase.
This is not a complete request-attempt trace: unrecorded retry intervals, if
any, remain outside that sum. The derived remainder also includes command
execution, waits, terminal I/O and bookkeeping without separately pricing them.
It is not measured GPU idle time, CPU busy time or a harness-defect finding.

The 71 recorded bash commands request a total of 1546.7 seconds of duration;
these requested waits are not measured command execution times. Independently,
application core counters sum to 246.181675 seconds for prefill/decode. These
use a separate measurement source and do not prove a hardware-utilization
ceiling or canonical fixed-prompt throughput. The 33m46.8s complete task time
must not be presented as the duration of GPU inference alone. No harness,
command duration, strategy, sampling or server setting is changed.

`review-cython-timing.py` reads only saved artifacts and the pinned timing-source
AST; its invocation exits0. Evidence: `cython-terminal-20261107T081511461365Z/`
contains the partial read receipt, `cython-timing-reconciliation.json` and
`review-invocation.json`. Three new PASS projections and the 15-task aggregate
are retained in `three-native-passes-20261107T081408Z.json`. Full-suite
collection remains pending. At 08:18:30 UTC runner16 PID1049765/start144035737
is live from 08:13:07 UTC under the same keeper/server: **15/19 terminal,
11 PASS, 2 reward0, 2 context exceptions; 4 pending.** No release or new GPU scope;
HC/Q8 qualification remains after full Mini closure.

## Live extract-elf repetition and tolerated JSON warning

At08:30:19UTC original runner16PID1049765/start144035737 is live. Its native
trajectory has75agent turns, with54consecutive identical message/complete-command
turns, steps23through76. All54single-command turns have one nonempty observation;
the latest observation links to its exact call ID. This is a bounded live
observation, not a terminal task verdict or an independent final-file recount.

The repeated command searches the container filesystem for references to the
input/output filenames and verifier-related strings. The recorded terminal
returns to its shell prompt without search output. It is not merely an
unchanged poll waiting for an already-running compilation to finish.
The same observation contains the original warning:
`Extra text detected before JSON object`. Harbor tolerates that response,
parses the command and records its execution output. The warning must not be
reported as absent or as a task exception; its cause remains unproven.

The first repeated turn reports21720prompt tokens; the latest reports a larger
prompt while the response/command remain identical. Earlier first-task/mailman
onsets differ. These observations do not establish a common context threshold,
native tool-ID failure, incorrect KV reuse, MTP error or kernel defect.
The captured telemetry does not witness effective per-request sampling policy;
the older conditional default comparison remains insufficient for that claim.
The HTTP400context classification correction covers a separate response case
and does not rewrite successful response content to remove this warning.

Evidence: `active-native-detail-20261107T083019422508Z.json` retains the exact
bounded reader, original last command/message/output and live identity.
`extract-live-repetition-20261107T083019Z.json` pins its SHA256 and reconciles
all54observation records. The native task, harness, sampling, server and limits
remain unchanged. No command is executed by this read-only diagnostic, no new
GPU request or admission occurs, and task16remains unscored at this observation.

## Extract-ELF terminal FAIL and OpenSSL PASS

| Original task | Verdict | Native wall time |
| --- | --- | ---: |
| extract-elf | FAIL, reward0, no exception | 1710.314272s |
| openssl-selfsigned-cert | PASS, reward1, no exception | 131.984872s |

The ELF verifier executes both checks: script existence passes; reference-output
coverage fails. Its recorded assertion reports0.00% of expected entries against
the required75%. Candidate and reference execution and JSON loading reach this
coverage comparison without error. Valid JSON and a zero script exit do not
establish correct extraction or correct values at the required addresses.

The complete trajectory has126agent turns and100consecutive identical message/
complete-command turns, steps23through122. All100turns have a single command
with an exact native call-ID link to a nonempty observation. Every one of these
turns records the tolerated extra-text-before-JSON warning;119agent turns in
the complete trajectory mention that warning. This is a count of native
observations, not rejected HTTP requests or a proven model/template defect.

The agent leaves the repeated search and writes a JS solution at step124, then
confirms completion. The recorded heredoc reads raw-file little-endian32-bit
words and assigns keys at fixed `0x400000 + file offset`. The original verifier
independently reports the failed coverage. The review hashes the exact recorded
513-byte heredoc, including its final newline, without claiming a captured
container-file hash. It does not execute, replace or correct the submitted JS.
The loop, content warning and wrong solution are distinct observations; no
kernel, KV, MTP, sampling or template root cause is established.

Six native artifacts hash-verify under `extract-terminal-20261107T084349161957Z/`.
`review-extract-terminal.py` and `extract-reconciliation.json` retain the full
recount and native verifier checks; `review-invocation.json` records exit0.
Original result SHA256:
`e617524743c29aaa307af23a3c4360279aaefab3d5c0f61c4acd69a40a205a1f`;
trajectory SHA256:
`68cf74829d75236828ce002124ec25fc44b45b0d6149bc4932862c4bbd66b428`.
No original task, dependency, verifier, harness, server or sampling is changed.

OpenSSL passes with no exception and zero reasoning tokens. Its original
application counters record1133MTPdrafts/932accepts. Partial projections are
retained in `suite-after-extract-20261107T084255Z.json` and
`suite-after-openssl-20261107T084830Z.json`; full-suite collection is pending.
At08:48:30UTC task18overfull-hbox is live,runner1083197/start144220959 from
08:43:59UTC,under the same keeper/server. **17/19terminal:12PASS,3reward0,
2context exceptions;2pending.** No release or new GPU scope. HC/Q8 qualification
remains after full Mini retirement,release and external verification.

## Final original results and verified retirement

All19 native task results were collected after actual release. The evidence
review exits0 and inventory verification passes790/790 hashes, including the
saved server binary checked locally. These operational checks are independent
of the **12/19 task PASS rate (63.16%)**; five native reward0 failures and two
unscored context exceptions remain unchanged.

| Original task | Result | Task wall h:mm:ss | Application PP tok/s | Application TG tok/s |
| --- | --- | ---: | ---: | ---: |
| break-filter-js-from-html | Context error | 2:03:31 | 756.585 | 51.877 |
| fix-ocaml-gc | PASS | 0:25:46 | 857.009 | 43.934 |
| pypi-server | PASS | 0:04:06 | 671.613 | 48.008 |
| nginx-request-logging | PASS | 0:04:24 | 934.932 | 47.762 |
| git-leak-recovery | PASS | 0:02:40 | 750.209 | 45.650 |
| fix-git | PASS | 0:03:20 | 795.721 | 44.861 |
| cobol-modernization | PASS | 0:14:55 | 1047.338 | 48.163 |
| regex-log | PASS | 0:08:01 | 1155.011 | 50.682 |
| headless-terminal | FAIL | 0:03:39 | 722.692 | 44.238 |
| mailman | Context error | 1:00:32 | 822.217 | 51.271 |
| sqlite-with-gcov | PASS | 0:05:21 | 1006.177 | 45.380 |
| sparql-university | FAIL | 0:05:45 | 946.909 | 45.940 |
| llm-inference-batching-scheduler | PASS | 0:17:40 | 1029.309 | 44.210 |
| configure-git-webserver | PASS | 0:04:22 | 884.192 | 45.614 |
| build-cython-ext | PASS | 0:33:47 | 859.749 | 44.079 |
| extract-elf | FAIL | 0:28:30 | 625.516 | 52.453 |
| openssl-selfsigned-cert | PASS | 0:02:12 | 876.998 | 46.972 |
| overfull-hbox | FAIL | 0:05:18 | 843.264 | 44.503 |
| mteb-retrieve | FAIL | 0:13:10 | 811.300 | 46.326 |

Task wall times are rounded from native Harbor seconds. Their sum is
22019.019447seconds (6h06m59s). Admission-to-release is approximately6h09m12s;
it includes server/preflight/control/retirement work and is a separate scope.
Application PP/TG use varying histories and live RAM KV reuse; they are not
fixed2048-token, cache-off corpus-walk benchmarks. No AR-to-MTP acceleration
factor can be inferred without a matched AR comparison. All19 reasoning-token
deltas are0. MTP records252257drafts and233668accepts; drafts are not output
throughput tokens.

### Final two native failures

`overfull-hbox` finishes317.559835seconds, reward0, no agent exception.
Three of four verifier checks pass, including compilation and no-overfull
checks. Input preservation fails: `natures -> traits` uses a synonym outside
the native allowed family. The complete18-turn trajectory has no adjacent
exact repeated turn; no observation contains the specifically checked JSON
prefix warning. This does not exclude semantic repetition or every warning.
The read-only reconciliation exits0 without executing TeX or modifying a task.
The R848 root retains `review-overfull-terminal.py`; its small receipts are
under `overfull-terminal-20261107T085510895352Z/`.

`mteb-retrieve` finishes790.329410seconds, reward0, no agent exception.
File existence passes; `test_data_matches` fails. The original verifier reads
`HumanEval: Benchmarking Python code generation via functional examples`
where it expects `MTEB: Massive Text Embedding Benchmark`. The native result
SHA256 is `23989527db6632aa10582e49d5f4ca8ba4ddf09e41ead7d54f923e17ec39c9fa`;
CTRF SHA256 is `1e7d29156dce06837a53121409a9811e4f91e07c75dd9e36df28b1f4dc64b83f`.
This records a wrong submitted result, not a demonstrated kernel/KV/MTP cause.

### Closure and remaining limitations

Strong closure at09:02:42UTC has SHA256
`b9f7d5c733484a87ddd3fc9eb87e9ef419914795a1f335294e9fb1effd7cef44`;
release SHA256 is
`4fd98024a5fbe4849fdaa42741559afbc024c6bf4b55f61033a78776cdeaa2f1`.
Two external scans find no owned PID/group or KFD client, no owned container
remains and model metadata is unchanged. The registry tail matches this
release. The owner-waived FD/port policy remains explicit; no lock or port
verification is invented. No future window is granted.

The pinned completion monitor collects once after release. Actual collection
and summary commands both exit0; local thermal peaks are53.25C and51.875C.
`collection-verification.json`, `task-summary.json`, `task-summary.csv` and
`final-reconciliation.json` retain the result/receipt bindings. Raw original
trajectories, task logs and verifier files remain in the local collected tree.
No harness/verifier/sampling/server change or retry occurred in this run.

Cross-response repetition remains observed in the first task, mailman and
extract-elf. Effective per-request sampling policy and the loop root cause
remain uncaptured/unproven. The local HTTP context-classification correction
is committed and CPU/sanitizer checked, but was not deployed into this frozen
Mini; SDK recovery and new task quality with that correction remain untested.
The Mini is retired. HC/Q8 candidate qualification remains separate; no new
candidate, kernel default or performance improvement is established here.
