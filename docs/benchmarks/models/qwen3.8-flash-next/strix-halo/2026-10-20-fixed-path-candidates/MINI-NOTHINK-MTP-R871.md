<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, thinking off and embedded MTP: R871

Completed original suite: **13 PASS / 19 (68.42%)**, with five verifier
failures and one `AgentTimeoutError` (`fix-ocaml-gc`). All19 tasks use embedded
MTP and record zero reasoning tokens. The original operational review and
797 artifact hashes pass; these checks do not turn failed tasks into PASS.
The owned scope is strongly closed, independently verified and released.

## Final original task results

Native task wall time totals **21104.691964s (5h51m44.692s)**. It includes
terminal commands and the original task lifecycle. PP/TG below are shared-core
phase rates from each task, with its own prompt mix and cache reuse. They are
not the fixed PP2048/TG128 corpus-walk benchmark, an AR control or an isolated
MTP speedup. The10800s agent limit is distinct from whole-task wall time.

| Original task | Result | Task wall, s | PP tok/s | MTP TG tok/s |
|---|---|---:|---:|---:|
| break-filter-js-from-html | FAIL | 341.301 | 744.27 | 43.87 |
| fix-ocaml-gc | TIMEOUT | 11138.107 | 908.83 | 36.79 |
| pypi-server | PASS | 269.507 | 760.15 | 47.31 |
| nginx-request-logging | PASS | 163.262 | 1019.97 | 48.58 |
| git-leak-recovery | PASS | 152.351 | 783.97 | 45.92 |
| fix-git | PASS | 156.970 | 825.13 | 45.59 |
| cobol-modernization | PASS | 1005.454 | 942.52 | 56.34 |
| regex-log | PASS | 643.718 | 1049.06 | 52.50 |
| headless-terminal | PASS | 224.377 | 799.12 | 43.92 |
| mailman | PASS | 1977.643 | 653.71 | 48.60 |
| sqlite-with-gcov | PASS | 403.470 | 784.91 | 44.29 |
| sparql-university | FAIL | 394.235 | 987.40 | 44.41 |
| llm-inference-batching-scheduler | PASS | 1349.071 | 1051.67 | 44.71 |
| configure-git-webserver | FAIL | 233.976 | 1018.36 | 45.73 |
| build-cython-ext | PASS | 996.011 | 883.05 | 43.84 |
| extract-elf | FAIL | 399.318 | 1002.25 | 43.43 |
| openssl-selfsigned-cert | PASS | 166.923 | 873.90 | 48.63 |
| overfull-hbox | FAIL | 214.396 | 1070.80 | 43.44 |
| mteb-retrieve | PASS | 874.602 | 900.44 | 41.50 |

Only `fix-ocaml-gc` has an exception. The other five failures have reward0
without an exception. No original task, verifier, sampling, timeout or harness
was patched, and no task was retried.

## Saved native verifier audit, 2026-11-08

CPU-only reinspection binds each original trial receipt, CTRF verifier report,
task audit and both counter snapshots to its collected strong inventory.
The five reward0/no-exception tasks contain11 native verifier subtests:
six PASS and five FAIL. Each task has exactly one failed native subtest with
an assertion marker in its saved trace. Marker occurrences are not a count
of distinct exceptions or proof of the primary cause.

| Original failed task | Native subtests passed / total | Failed scheduler requests | Recorded repetition episodes |
|---|---:|---:|---:|
| break-filter-js-from-html | 0 / 1 | 0 | 0 |
| sparql-university | 2 / 3 | 0 | 0 |
| configure-git-webserver | 0 / 1 | 0 | 0 |
| extract-elf | 1 / 2 | 0 | 0 |
| overfull-hbox | 3 / 4 | 0 | 0 |

All five original CLIs exit0, all five have positive MTP drafts/zero reasoning
tokens and zero failed completed prefill/decode calls. Those operational facts
do not turn task reward0 into PASS, prove GPU numerical equivalence or exclude
an unobserved engine issue. The closed trace categories find assertion markers;
they do not identify which model/server/kernel behavior caused the assertions.
The separate context-recovery timeout and passing cobol repetition episodes
described below remain unresolved in their original scope.

Reader and thermal wrapper exit0,local peak80.625C<98C. No log/interaction text,
commands or output token values are exported; only task names, native counts,
closed categories and hashes are retained in `verifier-failure-audit.json`.
This is historical R871 evidence, not a result from the newly requested R890
Mini. No GPU work, task retry, harness patch or quality promotion is introduced.

The retained diagnosis distinguishes two output-ID repetition episodes in
passing `cobol-modernization` from the context-recovery/fallback cycle in
`fix-ocaml-gc`. The latter has895 native fallback-literal parsing-error records
with zero recorded usage, not895 demonstrated malformed neural outputs.
The exact physical input/output budget of the rejected histories remains
unobserved. Detailed partial observations below are historical snapshots.

Final collection and release:

- Plan SHA256: `b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b`.
- Strong SHA256: `ac884f2bcf9a5191199e48aad0b936dbe7fee47d604b5554db64fb76db7fc62d`.
- Release SHA256: `a196b60bb134a049cd2db194c66470da730e1a93865846d8b0e92f83b359ec62`.
- Released: `2026-11-07T23:57:06.853137+00:00`; external retirement verification passes.
- Final numeric projection: `evidence/halo-q2-mini-nothink-mtp-20261107-r871/final-publication.json`.
- Exact task timings: `evidence/halo-q2-mini-nothink-mtp-20261107-r871/task-summary.csv`.
- Original summary SHA256: `70054d9343af883c19d7388f3ec5ecd8a17a25e0c681cb1747318e4f6bd0ca2e`.

The owner-waived FD policy is recorded as `owner-waived-five-fds` with
empty lock/port lists; no five-lock acquisition is claimed. The release
grants no future window. No new GPU work is introduced by this publication.

## Frozen configuration and chronological observations

- Original Qwen3.8-Flash-Next Q2, embedded predictor: `--thinking off --mtp`.
- Original Mini/Harbor 0.20.0 and Terminus-2, Core-19, one attempt per task,
  C1, original task order, prompts, sampling, verifiers and timeouts unchanged.
- Context262144/Yarn2/chunk2048, output cap16384, automatic RAM KV and live
  session cache enabled. Original agent timeout10800s per task.
- Exact qualified R866 server SHA256
  `42263a12997be5119f20f0972fcb9d518582f19d1d05bdc3c1b3d92c677b26a6`.
  Its39 numerical images and model implementation are unchanged. The unfinished
  normal Q8 weight-hint delivery is excluded from this artifact.
- Standing owner-waived FD/port policy remains explicit. Boot, registry,
  KFD, model metadata, source identity, resources and temperature are checked
  before stage and again before admission. CPU ceiling100C; owned closure,
  independent review, release and two external retirement scans are automatic.

Plan SHA256:
`b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b`.
Predecessor R870 release:
`9009c963d6ed07d9c08ddb3385e59cd9122ed852a61b9a7049e9aeb6f95ab890`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r871/`.
No retry, concurrent optimization window, deployment or future grant.

R871 admitted2026-11-07T18:03:09.831352UTC,keeper1329241/start147575952,
server1329246/start147575971. Both masked preflights and original doctor exit0.
First task break-filter-js-from-html running from18:03:38UTC; at18:04:24UTC,
actual MTP510drafts/475accepted and0reasoning tokens are observed, including
the unscored admission requests. No task verdict yet. One read-only completion
monitor314306/start29841016 waits for this exact keeper's actual retirement,
then collects/rechecks hashes and publishes the original task summary; it has
no task restart path. Automatic owned closure/release/external checks retained.

At18:13:45UTC the original first task is complete: reward0, no exception,
341.300739s native task wall time. Original task2fix-ocaml-gc is live from
18:09:25UTC under the same keeper/server. MTP is active and reasoning tokens
remain0. This is a partial result; no task retry, final score or causal claim.

At19:18:39UTC the same task2 runner,keeper and server remain live. MTPtrue,
reasoning0;422 server requests are counted as failed. This is an unresolved
request-level diagnostic,not422 failed tasks or proof of a numerical/GPU fault.
There is still only one completed task. The original scope and timeouts stay
unchanged. No token-ID loop was detected at the earlier19:12:57UTC snapshot;
that detector does not exclude conversation/tool/parse loops.

## Partial task2 context-recovery diagnosis, 19:22–19:32 UTC

Six read-only, source-bound observations separate the native trajectory,
request counters and context recovery. The original task, Harbor, server,
timeouts and sampling are unchanged; no model request or retry is added.

- The serialized task2 trajectory has299 new agent turns, one parsing-error
  turn and a maximum275 identical consecutive message/call tuples. All present
  segments are covered, excluding copied context. Its last saved timestamp
  is18:58:05UTC while the original runner is still live at19:22:34UTC. This
  proves recorded exact repetition, not whether it is erroneous terminal polling
  or a semantic model loop. It is a partial serialized snapshot.
- At19:26:52UTC public metrics record587 POST4xx, no POST5xx,587 failed core
  jobs and latest finish `invalid`; completed prefill/decode failure counters
  are both0. Before-inference admission-rejection and tool-output-error meters
  are0. Failed admitted requests are distinct from parser refusals, GPU call
  failures and native task verdicts. The measurements are successive snapshots,
  not a transaction or a physical GPU-fault qualification.
- An initial closed-category log scan matches none of its error-code strings.
  That is not absence of errors. After reading/hash-verifying the actual
  original Harbor logging templates, the refined fixed-category scan at
  19:30:25UTC finds221 context-recovery entries,221 failed full summaries,
  221 successful short summaries and220 failed subsequent history calls. No
  full summary succeeds. These are log-category mentions, not an independently
  deduplicated request census. No log line or interaction text is exported.
- The original context-recovery branch is therefore reached: this evidence
  contradicts treating the R866 HTTP context-error mapping as absent. Original
  source shows that the short-summary fallback retries `chat.chat` with the
  existing history; successful full summarization would replace the history.
- The actual original client configuration and live backend both use262144
  context tokens. Proactive summarization is enabled at8000 estimated free
  tokens. Neither `max_tokens` nor `max_completion_tokens` is explicitly set
  in its saved `llm_kwargs`; this does not prove the final wire request's
  effective output budget.
- At19:32:17UTC,234 recorded unwind observations retain592–598 messages and
  estimate23218–23906 free tokens. The original unwind target is4000, so these
  estimates do not require further removal. This observed history is below
  LIE's1024-message limit. Approximate client tokens do not establish the
  rejected request's physical Qwen prompt length. The backend output cap is
  16384; output reservation alone is not proved to explain the discrepancy.

The recovery cycle is located; its primary LIE rejection diagnostic and physical
prompt/output-budget discrepancy remain unproven. Next diagnosis must compare
the exact rendered/tokenized rejected history and effective output budget,
without changing Harbor, silently truncating input or requantizing weights.
The preceding275-turn repetition remains a separate issue. Current results do
not justify a numerical-kernel or cache-policy change.

Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r871/`:
`task02-diagnostic-summary.json` (SHA256
`30576d3a5a7af9940513f1af851f4bdabedc59effb2ada61cfbc6748b2ce45c2`),
six bounded reader sources, exact metadata observations and source references.
Raw interactions/logs remain on the original host; the public-source projection
is retained locally and represented by hash/name references in the small
`task02-context-budget-projection.json`. This is not a final suite/quality score.

## Native usage and repeat classification, 20:27–20:44 UTC

The same saved trajectory has298 positive recorded prompt-usage rows and one
0/0 row. The last positive row, saved at18:58:05UTC, records261872 prompt and
190 completion tokens against262144 configured tokens:82 remain after that
recorded output. This is native usage metadata, not a fresh tokenization or
the refused request's required prompt length. Actual requested output budget
and the same-request client estimate remain unavailable. The0/0 metadata row
does not establish an empty model inference; its capacity arithmetic is left
unavailable in the corrected projection.

All275 identical turns, steps24–298 from18:15:34 to18:57:38UTC, contain one
nonempty40-byte file-reading command with a newline and requested duration0.3s.
They are not empty-key polling. The275 feedback records have14 distinct exact
hashes;the largest identical group has177 entries. None matches the reader's
closed parsing-error/warning-prefix or missing-tmux-server categories. This
does not exclude other errors. Repeated file reading can itself be legitimate
polling;these categories do not establish command effects, process progress,
a semantic model loop or a numerical/MTP regression.

The first repeat reader exited1 because a broad filename glob also counted
two non-segment JSON files. Its source, original status and metadata-only
failure localization are preserved. The corrected reader covers the single
canonical segment and refuses unhandled native continuations. Four successful
read-only projections and the two failed reader observations are digest-bound
in `task02-usage-repeat-diagnostic.json`, SHA256
`cf33eba64c847d75e97836c6d18e0d4a5dfed4b9dcef66ea5458c4aa58cbd1c8`.
No raw interaction, command or log text is exported;the original server,
Harbor,tasks,sampling and timeouts remain unchanged.

At20:44:25UTC the exact original keeper,server and task2 runner remain live,
with one completed task,MTPtrue/reasoning0 and no release. Both local observers
are independently verified live at20:44:44UTC. All34 R874 source pins and both
package pins still match;no normal-build plan exists. The pending Q8 delivery
and larger PP/ordinary-AR objective remain open. No new model request,build,
task retry or GPU window is introduced by these observations.

## Task2 final result and source-bound fallback records

`fix-ocaml-gc` finishes with reward0 and `AgentTimeoutError`. Native whole-task
wall time is11138.106520s; this includes the native lifecycle, not just model
execution or the10800s agent limit. The native CLI itself exits0; this does
not turn its failed trial into a PASS. Original reward and exception remain.

The final single canonical trajectory hashes to
`da1e65462e8f2760138adfdfbb97b51c4d3cf46610636b67ac9a3779cfafddf7`.
All present segments are covered, excluding copied continuation context:

- 1193 agent turns:298 have positive recorded prompt usage and895 have0/0
  usage metadata. The last positive row is still261872prompt/190output.
- 895 recorded parsing-error turns. Every one also has0/0 usage and its exact
  message matches the54-byte literal constructed by the original pinned
  client's `_query_llm` fallback. There are no recorded parsing-error turns
  outside that exact literal match in this task's final export.
- The longest identical consecutive message/call sequence is894 turns.
  The earlier275 valid file-reading repeats remain a separate observation.

The fallback match is derived from the AST of the original source, rehashed
to `c6b72b8c6289809b2ff3a3009b8f118fa1edb1da205f48d0b56c6938a49cb12f`.
Only hashes,lengths and joined numeric counts are exported. An initial reader
incorrectly searched only direct return constructors;the actual source also
constructs the response before returning it. Both failed observations and its
original source remain preserved;the corrected constructor scan exits0.

Do not count these895 source-literal/zero-usage records as895 demonstrated
malformed neural outputs or as an MTP-kernel regression. Together with the
earlier source-bound context-recovery log categories, they locate the repeated
fallback/parsing problem. They do not correlate every individual wire request
or identify the exact physical requirement of LIE's refused histories. That
primary refusal diagnostic and the earlier file-reading behavior remain open.
No Harbor/task/sampling/timeout/server patch, retry or new inference is applied.

At21:37:21UTC, six original tasks are complete:four PASS (`pypi-server`,
`nginx-request-logging`, `git-leak-recovery`, `fix-git`) and two FAIL (task1
reward0 without exception,task2 timeout). Original task7 is active under the
same keeper/server. Every completed task records MTP drafts and zero reasoning
tokens. This is a partial6/19 outcome, not the final suite score.

`task02-final-diagnostic-summary.json` SHA256
`d400f7392dd1a955e77f737eaa374592497ed151e4a58589e227f98107bf41a5`
binds the three successful final metadata readers, two preserved reader
failures, original source/trajectory hashes and current task-status projection.
The304814-byte final usage detail stays local; its complete digest and bounded
counts are committed in `task02-final-prompt-usage-projection.json`. The first
small-evidence publication check refuses the full file without changing it.
The complete scope and subsequent build remain governed by actual retirement;
R874's34 source and two package pins still match,no build plan is present.

At23:14:34UTC, the original keeper/server and task15 runner are verified live:
14/19 tasks completed,10PASS/4FAIL. The four failed original trials are
break-filter-js-from-html,fix-ocaml-gc(timeout),sparql-university and
configure-git-webserver;no retry is added. MTP remains active, and all14
completed trials report zero reasoning tokens. This is a partial suite result,
not a final score or isolated MTP speed measurement. Original closure and
collection continue;the pending normal Q8 build has not started.

At23:32:25UTC the original keeper/server and task16 are verified live:
15/19complete,11PASS/4FAIL. Original task15 `build-cython-ext` passes in
996.011324s native whole-task time with zero reasoning tokens. This remains
a partial original-suite result,not a final score or isolated MTP timing.
No task retry,server change or overlapping build is introduced.

## Source-bound repetition attribution through task18

At23:49:46UTC a read-only numeric projection covers18 completed tasks and
verifies their consecutive before/after counter boundaries. Each task audit
matches the exact saved session record, its before/after snapshots and original
result digest. The frozen plan and actual remote session source hashes match.
Only task names,numbers,closed categories and hashes are exported;no interaction
or log text,output token values,task retry or new inference is introduced.

The detector records two exact-output-ID repetition episodes in two requests.
Both belong to task7 `cobol-modernization`, which ultimately passes. Its last
reported episode is answer-phase job3954:offset570,detected at698,end16384,
period1,15814 repetitions,active suffix,not stopped. The detector policy is
report-only. Only this last episode's details are available in the snapshots;
the projection does not invent separate first-episode details. These counters
record suspected repetition,not a semantic correctness or MTP-causality verdict.
Task7 has zero failed scheduler requests and zero failed prefill/decode calls.

All2687 failed scheduler requests in the18 task intervals belong to the
`fix-ocaml-gc` timeout. That task has zero token-detector episodes. Its earlier
source-bound native fallback/summary-retry diagnosis remains separate from
these two output-ID episodes. The exact primary physical rejection budget
remains unobserved;the saved R866 server does not contain the later R875 budget
telemetry. No Harbor or task patch is applied.

The18 task intervals record zero output-validation errors and zero failed
completed prefill/decode calls. This is not a physical GPU-fault qualification
or a numerical correctness certificate. Six original task failures remain:
break-filter-js-from-html,fix-ocaml-gc,sparql-university,configure-git-webserver,
extract-elf and overfull-hbox. Task19 is still active;no final score is claimed.

Evidence:`task-loop-attribution-summary.json` and
`task-loop-attribution-20261107T234946959067Z.json` under the R871 directory.
The latter hashes to
`e1f48219f4c9e63bf8917d0261bf9844c7ca4145f12bc46155654ad791d6d154`.
The reader's actual exit is0. Read-only attribution changes neither the saved
Mini server nor the pending normal-Q8/SSM experiment sources.
