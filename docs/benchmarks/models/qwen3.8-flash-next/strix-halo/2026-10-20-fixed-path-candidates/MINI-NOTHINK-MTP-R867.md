<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, no thinking and MTP: R867

**Completed: 19/19 tasks, 12 PASS, 6 verifier FAILs and 1 exception.**
Released on 2026-11-07 at 15:18:52 UTC. All792 collected artifact hashes,
independent operational review and both external retirement scans pass.
This verifies complete execution and retirement; the suite does not pass every task.

Original Mini/Harbor/tasks/sampling/timeouts remain unchanged, with one attempt
per task. `--thinking off --mtp` uses the embedded predictor. All19 tasks
have zero reasoning tokens and actual MTP drafts: 182257 drafted /
161249 accepted tokens in their original task diagnostics.
Draft/acceptance counters do not establish causal throughput or quality gains.

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| break-filter-js-from-html | BadRequestError | 62m50.376s |
| fix-ocaml-gc | PASS | 23m09.716s |
| pypi-server | PASS | 4m01.667s |
| nginx-request-logging | PASS | 4m31.159s |
| git-leak-recovery | PASS | 3m26.878s |
| fix-git | PASS | 2m54.362s |
| cobol-modernization | PASS | 4m50.418s |
| regex-log | FAIL | 8m38.484s |
| headless-terminal | PASS | 4m04.945s |
| mailman | FAIL | 13m29.058s |
| sqlite-with-gcov | PASS | 6m13.534s |
| sparql-university | FAIL | 11m15.280s |
| llm-inference-batching-scheduler | FAIL | 18m00.429s |
| configure-git-webserver | FAIL | 3m41.190s |
| build-cython-ext | PASS | 27m12.769s |
| extract-elf | PASS | 6m51.602s |
| openssl-selfsigned-cert | PASS | 2m43.245s |
| overfull-hbox | FAIL | 3m51.664s |
| mteb-retrieve | PASS | 15m21.754s |

Sum of original task wall times: **227m08.531s**.
Admission-to-release scope: **229m21.700s**. These are different
timing intervals and include task execution beyond inference. Per-task server
PP/TG diagnostics are retained in the CSV; they are heterogeneous request
measurements, separate from canonical PP2048/TG128 corpus-walk throughput.

Plan SHA256: `5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3`.
Strong closure SHA256: `94bfbfdfeb4ed3e5c6a893ceda3212cf7d1832ca260c82ee71b8fc8ed0412193`.
Release SHA256: `5b849664b8ad1a59fbbc23711ccd721c7f15c21597fe09db245ea413e9e3e7a4`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r867/`, including
`final-summary-projection.json` and `final-task-results.csv`. Original failures
and native task receipts remain unchanged. No retry or future grant.
R848 remains preserved as a separate free-generation trial; these results
do not isolate a causal gain from the HTTP-only relink.

## Earlier observations during the run

Read-only verifier inspection at14:13:33UTC classifies two more finished
failures. No extra model request,task retry,server/harness change or raw
interaction/log transfer is involved. The current original task13 continues.

| Finished task | Native failed node | Last native summary count mentions |
| --- | --- | --- |
| mailman | `test_outputs.py::test_join_announce_leave_flow` | 1failed,2passed,9warnings |
| sparql-university | `test_outputs.py::test_sparql_query_results` | 1failed,2passed,581warnings |

Both original receipts have reward0,no exception and original runner exit0.
Their stdout contains assertion markers;none of the checked file-not-found,
syntax,permission,collection,JSONDecode or missing-command markers is present.
The fixed-category inspection does not establish the precise assertion cause,
warning categories,whole-task infrastructure health or a model/MTP/kernel cause.
Six positive/negative node-format controls pass before reading the files.
Original receipt SHA256 values are
`338dab59aa98a1714c422dd980860025643869697af26052b38cb7a423a1b87f`
and`133c051d1f008c24981fddcd0995e3a0a58859958d25f880dc5bd6cd58afed2b`.
Evidence:`terminal-verifier-metadata-reader.py` and
`terminal-verifiers-metadata-20261107T141333493575Z.json` under the R867evidence
directory. Only hashes,counts and public test node names are exported.

The original scheduler-task receipt now reports reward0, no exception and
1080.429467 seconds (18m00.429s) of native task wall time. Original runner14
PID1277334/start146228569, keeper and server are live in the14:21:02UTC
observer snapshot. Six original tasks remain unresolved. This is neither a
retry nor final collection or canonical PP/TG evidence.
Evidence:`interim-task13-projection.json`, bound to the unchanged observer's
saved status SHA256. The Q8 controller still awaits complete Mini retirement.

At14:24:34UTC, `configure-git-webserver` is also terminal: reward0, no exception,
221.190424 seconds (3m41.190s) native task wall time. Original runner15
PID1283683/start146251179 is live under the unchanged keeper/server. Five tasks
remain unresolved. Evidence:`interim-tasks13-14-projection.json`. The eight
passes and six non-passes are partial outcomes, not a final suite score or a
causal comparison with the previous free-generation run.

At14:28:14UTC, the same six-control metadata reader is applied to the completed
task13/task14 receipts. Only the target indices/names change; the base source
SHA256 and exact derived source are retained. Both original CLI commands exit0,
both task rewards are0, and neither task has an exception.

| Finished task | Failed public pytest node | Last native summary count mentions |
| --- | --- | --- |
| llm-inference-batching-scheduler | `test_outputs.py::test_performance_thresholds` | 1failed,5passed |
| configure-git-webserver | `test_outputs.py::test_hello_html_exists` | 1failed |

Both stdout files contain assertion markers and none of the checked file,
syntax,permission,collection,JSONDecode or missing-command markers. This names
the failing task checks; it does not establish the exact assertion cause,
whole-task infrastructure health or a model/MTP/numerical-kernel cause. In
particular, a node named `test_performance_thresholds` is not a canonical LIE
PP/TG measurement. No inference throughput verdict follows from these counts.
Only hashes,fixed categories and public test names are exported; no raw log,
response or command text. The original Mini and its sampling remain unchanged.
Evidence:`terminal-verifier-tasks13-14-metadata-reader.py` and
`terminal-verifiers-tasks13-14-metadata-20261107T142814770919Z.json`.

At14:50:31UTC the original Cython task is PASS/reward1/no exception after
1632.769395 seconds (27m12.769s) native task wall time. Its original task
diagnostics contain7651MTP drafted tokens,5902accepted tokens and zero
reasoning tokens. This proves actual speculation during that task, not only
a configured switch or admission probe. Acceptance counters are not a causal
throughput or model-quality comparison.

Original runner16PID1296857/start146414948 is live under the same keeper/server;
four tasks remain unresolved. No retry, task/sampling/timeout/server change or
final collection claim. Evidence:`interim-tasks13-15-projection.json`, with the
exact original observer status/reader hashes. Task wall time and heterogeneous
server diagnostics are separate from canonical PP2048/TG128 measurements.

At14:58:14UTC, extract-elf is PASS/reward1/no exception after411.602010seconds
(6m51.602s) native task wall time. Its diagnostics record6995MTP drafted and
5477accepted tokens with zero reasoning. The original runner17PID1305779/start
146456660 is live under the same keeper/server. Three tasks remain unresolved.
Evidence:`interim-task16-projection.json`; no retry, new inference, final
inventory or causal quality/performance claim follows this interim projection.

At15:02:16UTC, OpenSSL is PASS/reward1/no exception after163.245408seconds
(2m43.245s), with1708MTP drafted/1423accepted tokens and zero reasoning.
Original runner18PID1310462/start146473567 is live under the same keeper/server;
two tasks remain unresolved. Evidence:`interim-tasks16-17-projection.json`.
This records original task results, not final inventory or canonical throughput.

At15:03:48UTC, overfull-hbox is reward0/no exception after231.664436seconds
(3m51.664s), with1303MTP drafted/1030accepted tokens and zero reasoning. The
last original runner19PID1318292/start146497279 is live under the same keeper
and server. Evidence:`interim-task18-projection.json`; final collection and
the last task verdict are pending.

A bounded metadata-only verifier read at15:05:05UTC identifies
`test_outputs.py::test_input_file_matches`, with last native summary counts
1failed/3passed. Assertion markers are present; checked file/syntax/permission/
collection/JSONDecode/missing-command markers are absent. This names the check,
not the exact assertion cause or infrastructure health. Six reader format
controls pass; only the finished target index/name differs from the qualified
base reader. Original receipt/stdout hashes are bound in
`terminal-verifier-task18-metadata-20261107T150505836322Z.json`; no raw log,
response or command export, new inference, retry or harness change.

| Setting | Frozen value |
| --- | --- |
| Target/model | .157, original read-only Qwen3.8-Flash-Next Q2 |
| Thinking/MTP | `--thinking off --mtp`, embedded predictor |
| Context | 262144, Yarn2 |
| Prefill chunk/capacity | 2048/2048 |
| Concurrency/attempts | C1, one attempt per original task |
| RAM KV | Automatic, live session cache ON |
| Output cap | 16384 tokens per request |
| Task timeout | Original 10800 seconds |
| Thermal bound | CPU100C, exposed GPU limits |

Admission at 11:29:31 UTC: keeper1102428/start145214081; both masked
preflights exit0. Original Mini doctor exit0. Initial application telemetry
confirms actual MTP366drafts/363accepts and zero reasoning tokens. These counters
include the unchanged unscored admission probes; they are not task quality
or canonical performance evidence. No task verdict is available yet.

R866 links only the already committed HTTP response classification fix
`525639a18` into the qualified R790 server. Two actual normal/sanitized CTests
pass with ASan/UBSan/LSan. The complete numerical fatbin and all39 GPU images
are byte-identical; original model archives remain unchanged. Experimental
Q8 hints and the incomplete R865 host repair are not selected in this run.
HTTP recovery and task improvement remain unproven until actual results.
Original Mini, Harbor, tasks, prompts, verifiers, sampling and timeouts are
unchanged; no retries or harness patch.

Plan SHA256: `5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3`.
Server SHA256: `42263a12997be5119f20f0972fcb9d518582f19d1d05bdc3c1b3d92c677b26a6`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r867/`.
The bounded remote keeper owns retirement/strong closure/release/external
verification. The original CPU-only observer remains live and collects after
verified release. Earlier sandboxed `/proc` reads incorrectly inferred local
observer termination: an unsandboxed PID/start/script check proves both local
observers live. Only the duplicated observer is retired by verified identity;
its actual exit130 is retained. No server/task restart or extra GPU scope.
Standing owner-waived FDs/ports remain explicit; no future grant.

## Read-only live findings, 12:04:52 UTC

The first task is still active. Compared with its original pre-task snapshot,
the core records93completed requests, zero failed core requests, zero output
validation errors and two additional answer-length stops. The native trial log
contains two exact `Output length exceeded:` markers. The report-only token
loop detector records11new suspected exact-token repetition jobs and stops0.
These detections are not11proven semantic agent loops or task failures.

The main on-disk trajectory still has10agent turns, one recorded parsing-error
turn and no adjacent identical complete message/call pair. All present normal
continuation segments are inspected;none is pending and no summarization
artifact is present. This is a serialized snapshot,not all live client activity.
The pinned original Harbor source appends a parsing-error step and `continue`s
before the regular trajectory dump. Its output-length exception handler can
also recursively query the model before a normal agent turn is recorded.
Those source paths explain why a disk snapshot can lag;the exact live Python
control path and cause of the generated content are not established.

The original trial/server/runner tails are reduced remotely to fixed-category
counts. They contain no checked HTTP400,context-limit,transport/GPU exception
or task-timeout marker in the inspected windows. Marker absence in a bounded
window is not a clean whole-task verdict. No task quality or canonical PP/TG
result exists yet. Model, KV, MTP, sampling and numerical root causes remain
unproven. The original Mini, task, server, timeout and sampling stay unchanged.

Automatic approval review rejects a raw live-log copy before execution because
it could include sensitive prompts/model interactions. Subsequent reads export
only category counts, numeric completion/loop metadata and timestamps;no raw
log/prompt/response/command text is transferred by those readers. The rejected
action and a local expanded-reader preparation error remain recorded. The
latter fails before SSH and is corrected locally. No new inference or GPU run.

Evidence: `live-delay-reconciliation.json`, SHA-bound metadata/count readers,
`observer-visibility-correction.json` and duplicate-observer exit130. The earlier
10-turn payload snapshot stays local;the compact published findings contain
no generated command or response body. Q8 qualification follows actual Mini
retirement; its candidate remains unselected in this suite.

## First terminal receipt and continued execution, 12:40:32 UTC

The original first-task receipt is finished at12:32:53UTC and hashes to
`a843f89ea58c91d915ae7f8acd1c9c4e8426ad93835338847d2b8c6ea9e61f61`.
It reports `BadRequestError` and no reward; the exception's detailed cause is
not inferred from its type. The metadata-only reader transfers no exception
body, prompt, generated command, response or raw log. No retry, harness patch,
server restart or duplicate suite is launched. The original suite continues
under its frozen19-task scope. The original local completion observer is
independently verified live by exact PID/start/script hash outside the sandbox.

Evidence: `metadata-live-state-20261107T123939827084Z.json` and
`terminal-task01-metadata-20261107T124032359063Z.json`.


The original first-task exception message has54bytes and its SHA256 equals
an independently constructed static LiteLLM/OpenAI wrapper of the generic HTTP
status reason `Bad Request`. It contains none of the inspected context-budget,
output-policy,invalid-JSON or payload-size protocol markers. This proves the
saved client exception is generic;it does not prove which server condition
caused HTTP400 or that the context-classification fix was removed or sufficient.
Only fixed-category counts, size and hash were transferred;no raw exception or
interaction payload. Detailed cause remains open until source-bound transport
or terminal artifacts can establish it. No speculative fix, retry or live
server/harness change follows this observation.

Evidence: `first-task-bad-request-projection.json` and its SHA-bound protocol
category reader. At12:45:18UTC runner02 remains live under the same keeper/server;
both original Mini observer and post-Mini Q8controller are independently live.


## Terminal first-task trace and parser boundary, 12:55 UTC

The finished native trajectory now contains510agent turns,417with parsing-error
observations and a final318-turn run of identical full messages/call tuples.
All present continuation segments are covered;there is no copied context or
recorded summarization boundary. These are exact recorded repetitions,not an
inference from the earlier report-only token detector. No response or command
text is exported. Repetition content/cause remains unproven.

Its original before/after snapshots independently record512completed requests,
112053generated tokens,zero failed core requests,zero output-validation errors,
zero reasoning tokens and two additional answer-length stops. They also expose
an unchanged1024-message limit. The generic client HTTP400 is therefore not a
recorded failed inference job;this does not prove the location of its rejection.

A CPU-only fixture compiles the unchanged C17chat parser and its original
helpers. Both normal and ASan/UBSan executions accept1/1023/1024short messages
and reject1025with `invalid_messages`,despite a body of only33343bytes. The
fixture accesses no original task history,model or GPU. Original CPU helper
archive reuse is explicit;not all dependencies are sanitizer-instrumented.
Eight parser cells pass,peakCPU81.25C. The first diagnostic linkage omits JSON
parse/DRY helpers and exits1;its source/log/result/thermal record is preserved.
The corrected linkage adds those original helpers;no product code is modified.

Pinned original Harbor `Chat.chat` appends one user/assistant pair per successful
call. The output-length recovery also appends the truncated pair;LiteLLM adds
the next user message. Thus510recorded turns plus two length recoveries are
consistent with1025messages on the next request. This is a source-supported
cause candidate;the actual rejected request/error code is not captured here.
Simply raising the limit would not fix the preceding417parse errors/318repeats.

Open work is to establish the parser/transport rejection code and the separate
cause of repeated malformed responses,then design the smallest LIE-side fix.
The original Mini/harness/server/sampling remain unchanged. Q8controller pins
and source stay intact;the Q8 build still follows actual complete Mini release.
Evidence: `terminal-task01-counter-deltas-20261107T125317555519Z.json`,
`terminal-task01-native-metadata-20261107T125522141951Z.json`,and
`message-count-diagnostic/{check.c,run.py,result.json,custody.json}`.

## First three native verdicts, 13:04:10 UTC

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| break-filter-js-from-html | BadRequestError, no reward | 62m50.376s |
| fix-ocaml-gc | PASS, reward1, no exception | 23m09.716s |
| pypi-server | PASS, reward1, no exception | 4m01.667s |

All three original CLI commands exit0;only the latter two task receipts pass.
These are actual native task wall times,not API-only time or canonical PP/TG.
Sixteen tasks remain unresolved,including the live fourth runner. Same original
keeper/server,source,timeout and sampling;no retry or suite restart. Q8controller
remains alive in local wait and has made no remote call.
Evidence: `terminal-tasks01-03-metadata-20261107T130410877404Z.json` and
`metadata-live-state-20261107T130327813367Z.json`.

## Original observer projection through task6, 13:12 UTC

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| nginx-request-logging | PASS, reward1, no exception | 4m31.159s |
| git-leak-recovery | PASS, reward1, no exception | 3m26.878s |
| fix-git | PASS, reward1, no exception | 2m54.362s |

The same source-pinned original observer checks the live keeper/server and
runner07identities before reporting these results. This local projection makes
no additional remote or model call. FivePASS/oneexception are observed across
six terminal tasks;thirteen remain unresolved. It is not final suite collection,
an independently rehashed full inventory or canonical PP/TG evidence. The Q8
controller remains live and waiting for actual complete collection/release.
Evidence: `interim-tasks01-06-projection.json`,which binds the original saved
status and reader hashes;no interaction/command payload is published.


## Original parser replay of first-task failures, 13:26:54 UTC

The unchanged installed Harbor0.20.0JSON parser is read/hash-verified against
its wheel RECORD and inspected before a CPU-only replay of the finished
trajectory. Apache-2.0license/provenance is retained. The replay sends no model
request and executes no generated command;only fixed category counts are
returned. Three synthetic parser checks pass first.

All417native parsing-error turns are reproduced by the original parser:
416have no recognizable JSON object and one has invalid JSON syntax. None is
a missing-required-field or command-field-type rejection. Direct standalone
JSON parsing also rejects all417responses. There are18distinct failed response
hashes;one recurs355times overall. This is separate from the318consecutive
identical turns in the earlier full-message/call-tuple count.

The result identifies the violated output contract,not why generation entered
that behavior. Model state/MTP/cache/sampling/numerical causes remain unproven.
An increased message limit alone would extend the same malformed-response
recovery loop. Original Mini, Harbor, sampling and live server remain unchanged;
current Q8hint candidate is not selected in this Mini. No parser permissiveness
change or automatic output rewrite is introduced.

Evidence: `parser-protocol-review/{source-intake.json,PROVENANCE.md,review-terminal.py,category-replay.json}`.

## First-task failed-response shape check, 14:38 UTC

The exact same finished receipt and trajectory now yield an additional bounded
metadata observation: none of the417 failed responses is empty or whitespace.
All contain an opening brace;416 contain no closing brace. The most frequent
identical response appears355 times and is255 UTF-8 bytes with60 native ATIF
completion tokens every time. Other failed responses reach18138bytes, so these
observations do not establish a uniform255-byte response ceiling.

The frozen original Harbor error branch stores `message=llm_response.content`
directly. Its source is read/hash-verified and retained with Apache-2.0
provenance; the inspected branch does not construct a shortened preview.
This does not prove byte equivalence all the way back to the HTTP response.
The355 repeated responses have native prompt counts100842–145501. These are
ATIF usage counts, not a physical-KV fit measurement. Their finish reason is
not available in these inspected fields. The seven shape controls pass first;
all417 native token metrics are present.

This narrows the observation to nonempty incomplete JSON at the recorded
client boundary. It does not locate where it becomes incomplete or establish
a model,MTP,cache,numerical,transport or output-budget cause. No patch,retry,
new inference or raw interaction/log transfer occurs. Mini continues under the
same keeper and source-pinned post-release collection/build controllers.
Evidence under `parser-protocol-review/`: `response-shapes-projection.json`,
the two pinned readers and observations, plus the original error-step source
excerpt and exact first-party reader bytes.

Separately, the saved before/after task snapshot already records the single
last core completion: before task, job4/length/128tokens; after task,
job516/stop/60tokens, both with zero reasoning. This uses existing saved
metadata and makes no remote call. It is not a per-response finish-reason
inventory or a verified mapping of all355repeated responses to core jobs.
The specific trigger behind `stop` remains unknown. Evidence:
`first-task-last-stop-projection.json`, bound to the original counter-reader
result. The ATIF field limitation and unknown causal origin above remain.

## Original observer projection through task9, 13:29 UTC

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| cobol-modernization | PASS, reward1, no exception | 4m50.418s |
| regex-log | Verifier FAIL, reward0, no exception | 8m38.484s |
| headless-terminal | PASS, reward1, no exception | 4m04.945s |

`regex-log` is a native verifier failure,not the first task's client exception;
its cause is not established by the outcome projection. No retry or task fix
is applied. SevenPASS/one verifierFAIL/oneexception are observed through nine
terminal tasks;ten remain unresolved,including original live runner10. Same
keeper/server and original task/agent/sampling configuration. The Q8controller
still waits for complete collection;no new GPU/model/build scope is admitted.
Evidence: `interim-tasks01-09-projection.json`,bound to the original observer's
saved status and reader hashes. Full final inventory verification is pending.


## Regex native verifier failure and previous-run comparison

The finished regex receipt binds reward0/no exception to its original hash.
Its native verifier output has four AssertionError mentions and a final one-test
failure summary. The public failed node is
`test_outputs.py::test_regex_matches_dates`. No inspected file-not-found,
syntax,permission,test-collection,JSON-decode or missing-command marker occurs.
These are bounded markers,not proof that every infrastructure condition is
absent. The detailed assertion/coverage cause remains open;no generated regex,
command,response or raw verifier log is transferred.

The first metadata reader recognizes bare/absolute test paths but misses the
relative pytest path. Its original result is preserved;four positive path
fixtures and one negative fixture qualify the corrected reader. Rereading
identical saved stdout/receipt hashes finds the public node. This changes
only the analysis reader,never Harbor,its verifier or native verdict.

Previous completed R848regex is PASS(480.572098s) versus current FAIL(518.484290s).
Headless changes from previous FAIL(219.335046s) to current PASS(244.945441s).
The first task is BadRequestError in both,7411.030700s versus3770.375963s.
Shorter failure wall time is not a throughput gain. Original benchmark files,
Harbor source pins,model metadata and argument/evaluation comparisons are
retained in `partial-outcome-comparison.json`. These are single free-generation
trials,not a fixed-activation replay or causal quality/performance estimate.
The evaluation dictionaries differ only in the19per-run `job_name` fields;
the suite/agent/limit settings themselves match. The literal dictionary-equality
flag remains false and the exact difference paths are recorded separately.

Evidence: `regex-verifier-metadata-20261107T134107187175Z.json`,
`regex-reader-controls.json`,`regex-verifier-metadata-reader.py`,and
`regex-verifier-metadata-corrected-20261107T134309508731Z.json`.

## Original observer projection through task12, 14:02 UTC

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| mailman | Verifier FAIL, reward0, no exception | 13m29.058s |
| sqlite-with-gcov | PASS, reward1, no exception | 6m13.534s |
| sparql-university | Verifier FAIL, reward0, no exception | 11m15.280s |

EightPASS/three verifierFAILs/oneexception are observed through twelve original
task receipts. Seven remain unresolved,including the live scheduler task.
Same keeper/server,source-pinned observer,original suite and sampling;no task
retry or harness change. Between13:55:03and14:02:41UTC the existing snapshots
record19new completed core requests and6759generated tokens with zero new
failed-core/output-validation/reasoning tokens. This interval spans SPARQL and
the next task;it is a liveness observation,not task-only or canonical throughput.

Final inventory/retirement verification remains pending. The Q8controller is
still waiting for complete collection;no new GPU/model/build scope is admitted.
Evidence: `interim-tasks01-12-projection.json`,bound to the original observer's
saved status and reader hashes. Native task wall times remain separate from
per-request/server phase times and model benchmarks.

## Final-task live snapshot and saved-core reconciliation

At15:15:02UTC the exact original task19 runner is live. Its serialized native
trajectory contains21agent turns, zero parsing-error/warning turns and maximum
exact within-segment repeat1. All present segments are covered, copied context
excluded. This is a saved-file snapshot; it does not cover unwritten live history
or establish final quality. Original Harbor can defer trajectory writes.

Twelve existing core snapshots from15:10:58to15:16:35UTC span336.387702seconds.
Every sample has active0/queued0, with unchanged completed854/generated228080/
observed228080 counters. This does not prove continuous idle or identify the
precise executor, transport or client wait. It is not a model-speed measurement.
Only metadata is read; no response/command/log text is exported and no task or
server is restarted. The final native MTEB verdict is subsequently PASS in
921.753530seconds, as recorded in the complete result table above.

Evidence: `task19-native-metadata-reader.py`,
`task19-native-metadata-20261107T151502875326Z.json`,
`task19-serialized-core-reconciliation.py` and its source-bound JSON result.
The final projection reuses the unchanged qualified retirement verifier and
rehashes all792 artifacts plus every original task receipt. Peak localCPU53.75C.
The original observer exits after verified collection and summary; no duplicate
observer, retry or implicit GPU grant remains.
