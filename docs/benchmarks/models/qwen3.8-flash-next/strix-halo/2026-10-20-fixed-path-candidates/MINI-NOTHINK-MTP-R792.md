<!-- SPDX-License-Identifier: MIT -->
# Original Mini Core-19, thinking off and embedded MTP: R792

## Final collected result, 2026-11-06

The requested original Mini completes **19/19 tasks: 11 PASS (57.89%), eight
nonpasses**. Three tasks end with exceptions; five return reward 0 without an
exception. Thinking is off, embedded MTP is on, C1 and automatic RAM KV cache
are unchanged. All task reasoning-token deltas are zero. Original Mini/Harbor,
task prompts, verifiers, timeouts and attempt counts are unchanged.

The original session ends at 15:05:51 UTC; strong closure and release follow at
15:05:54 UTC. The existing completion monitor then collects and summarizes with
both commands exiting 0. **795/795 artifact hashes verify**. Two independent
external scans find no owned process/group or KFD client; owned containers are
absent and model metadata is unchanged. The scope is retired. Operational
review success does not mean that all original task verifiers passed.

| Original task | Original result | Wall time (hh:mm:ss, rounded) | PP tok/s | TG tok/s |
| --- | --- | ---: | ---: | ---: |
| break-filter-js-from-html | AgentTimeoutError | 03:01:11 | 533.78 | 52.56 |
| fix-ocaml-gc | BadRequestError | 00:47:28 | 875.63 | 49.00 |
| pypi-server | PASS | 00:04:28 | 715.56 | 48.09 |
| nginx-request-logging | PASS | 00:02:35 | 833.12 | 47.83 |
| git-leak-recovery | PASS | 00:02:31 | 787.28 | 43.14 |
| fix-git | PASS | 00:02:38 | 752.33 | 44.88 |
| cobol-modernization | reward 0 | 00:27:48 | 961.64 | 48.10 |
| regex-log | PASS | 00:15:14 | 1080.05 | 49.84 |
| headless-terminal | VerifierTimeoutError | 00:20:04 | 867.14 | 44.92 |
| mailman | PASS | 00:13:11 | 851.82 | 44.85 |
| sqlite-with-gcov | PASS | 00:05:11 | 924.39 | 47.07 |
| sparql-university | reward 0 | 00:09:48 | 931.22 | 44.55 |
| llm-inference-batching-scheduler | PASS | 00:13:46 | 992.13 | 41.78 |
| configure-git-webserver | reward 0 | 00:04:39 | 958.15 | 46.12 |
| build-cython-ext | PASS | 00:22:40 | 978.65 | 47.92 |
| extract-elf | reward 0 | 00:03:40 | 1000.42 | 42.11 |
| openssl-selfsigned-cert | PASS | 00:02:13 | 927.46 | 47.86 |
| overfull-hbox | reward 0 | 01:30:00 | 734.36 | 51.67 |
| mteb-retrieve | PASS | 00:17:25 | 710.00 | 45.28 |

The task wall-time sum is 29,191.338472 seconds; the complete session child
including loading takes 29,320.024181 seconds (about 8 h 8 min 40 s). The core
phase aggregates are 836.739 PP and 50.145 TG tok/s, computed from summed actual
tokens divided by summed phase durations. These are cache-on application/MTP
measurements across different task histories, including repeated generation;
they are not canonical corpus-walk gains or proof of model quality.

Exceptions are the agent timeout in `break-filter-js-from-html`,
`context_budget_exceeded` in `fix-ocaml-gc`, and the verifier timeout in
`headless-terminal`. The five other nonpasses are `cobol-modernization`,
`sparql-university`, `configure-git-webserver`, `extract-elf`, and `overfull-hbox`.
The retained task18 parser/repetition and forbidden-substitution findings below
remain valid; a resumed response or high MTP acceptance does not repair them.
No MTP, KV, sampling, template or kernel cause has been established here.

Final evidence is retained under
`evidence/halo-q2-mini-nothink-mtp-20261106-r792/`: `task-summary.json`,
`task-summary.csv`, `collection-verification.json`, `final-reconciliation.json`,
and the collected original strong/release/external-review records. Strong SHA256:
`cc2dddbc893857abbea5c5317d4bb4cbc411fae4ee5763d6016702d369ef63cb`;
release SHA256:
`1ba9ec7250bf8d097ee7174cac1a4cbf3ba5d84a09212122edb3ae62f51bd228`.
No new GPU window, model request or optimization is launched by this collection.

## Historical progress observations before final collection


At15:05:40UTC the original Mini is on its last task,`mteb-retrieve`,under
runner702492/start137767083. **18/19terminal tasks,10passes**. Same keeper/
server;release absent and local completion monitor54013 remains responsible
for the existing collected-results sequence. No restart or harness change.

`overfull-hbox`finishes with original reward0 and **no exception** after
5399.841410seconds. The original verifier has three passing checks and one
failed constraint check:`test_input_file_matches`rejects the disallowed
`confidences`to`exposures`substitution. Compilation and no-overfull-box checks
pass. The agent eventually declares completion;this outcome is not a timeout
or a passing task merely because generation resumes.

The final native trajectory now contains114steps/111agent turns. All81real
parser-error turns replay as errors/no commands under the unchanged installed
parser. Sixty-five consecutive agent responses are byte-identical at steps36
through100;an independent full-order check includes valid turns as boundaries.
This confirms the earlier saved-history lag and shows both a prolonged output
loop and a separate final solution-constraint failure. No task-specific prompt,
verifier or model-output correction is applied.

Evidence:`task18-final-error-replay.json`,`task18-full-order-verification.json`,
`task18-native-verifier-summary.json`and`live-progress-20261106T150540849634Z.json`.
Raw responses/verifier output remain private local evidence. Actual offline
parser replay exits0,peak79.875C<98C. Final task19/suite results are pending.

## Conditional sampling-default compatibility finding

A real CPU program links the retained LIE C17 HTTP parser and independently
fetched official Gufo`f783fedb`Qwen preset/request parser. It executes eight
identical text-request cases;five reported controls match in two fully explicit
cases and differ in six omitted/null/partially explicit cases. No stubs,model
forward,dependency installation or GPU runtime are used. Original C17 source
bytes match R790;all72actual compiler dependencies are hashed. The reference
assumes a Qwen preset with thinking off and **no server CLI sampling override**.

| Omitted control | LIE HTTP parser | Gufo Qwen no-thinking preset |
| --- | ---: | ---: |
| temperature | 0 | 0.7 |
| top_p | 1 | 0.8 |
| top_k | 0 | 20 |
| presence_penalty | 0 | 1.5 |

An explicit temperature0alone still leaves the reference presence penalty1.5
and the LIE value0. Supplying all four controls makes the compared values
identical,including the fully explicit greedy and no-thinking presets.
The explicit positive-temperature case retains the C17 random-policy branch
and disables raw/verification argmax eligibility. No unconditional greedy
bypass is identified by these CPU controls;this is not GPU sampling proof.

This is a demonstrated conditional API-default difference,**not a demonstrated
cause of the Mini failures**. The saved native agent metadata has no explicit
temperature,but exact HTTP requests and the backend's effective request controls
have not been reconstructed. Actual comparison with a Gufo deployment may have
server/client overrides. Neither the current Mini nor LIE defaults,shared
sampling policy,kernels or benchmark settings are changed. A later causal test
must declare matched inputs and effective controls,with Harbor unchanged.

The final ordinary host batch exits0 in4.290156s,peak70.375C. Six local fixture
preparation failures remain:missing link modules,vision compile definition,
incomplete historical CPython header subset,missing canonical JSON-float flags,
binary64 link input and Ryu include path. These are local CPU build failures,
not model runs or new Mini outcomes. CMake/CTest and GPU numerics are not run.
The text-only fixture excludes the unexercised vision decoder. Evidence:
`sampling-defaults-audit/{conditional-scope,verification}.json`,
`attempt7/analysis.json`,actual command/thermal records and source probes.

At14:26:17UTC a local completion monitor starts under tool session54013,
PID2772621/start19893568. It actually observes the same original keeper/server/
runner18,17/19terminal tasks and10passes. Its local PID is verified in the
privileged exec namespace;default sandbox`/proc`does not expose that identity.
An absent PID in that separate namespace is not evidence that the job died.

The monitor reads existing status every30seconds and pins the original plan,
reader,collector,summary and local thermal wrapper. Only a real release and
absent original keeper/server trigger the existing bounded collector,which
independently demands strong/release hashes,successful external retirement,
empty KFD and exact registry tail before any transfer. It then runs the
existing summary under the98C local thermal guard. A command failure is retained
and stops the local sequence;there is no automatic workload/collection retry.
Its six-hour observation deadline never means Mini termination.

This monitor launches no model,GPU build or follow-on GPU window. Original
Mini configuration/harness remains unchanged. Actual collection/summary has
not yet executed. Evidence:`completion-driver-start.json`,
`completion-driver-tool-handle.json`,`completion-driver-initial-observation.json`;
the live append-only event log stays local. After collection,the Q8build still
needs fresh predecessor-bound freezing and admission by the active agent.

Latest direct process observation,14:16:03UTC: **17/19terminal tasks,10passes**.
The same keeper/server/task18runner remain live,release absent. Repetition
counter45;no detector stop. No additional GPU/model request is started.

The read-only14:09:29UTC native task snapshot contains19steps:18distinct
normalized agent turns and47tool calls,ending13:23:52.792340UTC. The original
trial log also contains28`No valid JSON object found`warnings and three
output-length-limit messages. The saved trajectory is2736.446478seconds
behind that observation;this is not proof that generation stopped or that
all subsequent responses are identical semantic turns.

The agent source matches its exact frozen SHA`c6b72b8c...`. Its parser-error
branch appends the raw response to the in-memory trajectory and then continues
before command execution and the normal on-disk trajectory dump. Therefore
the active file can omit those error turns until a later dump/finalization.
The separately observed installed JSON parser maps a missing object to a
nonempty error and no commands. Its SHA`ba7eeaeb...`is an observed source
identity,not an additional source pin originally present in the plan.
Neither source file is edited,imported into product code or patched.

This explains why the native saved file lags while completions and parser
warnings continue;it does not establish an MTP/cache/template/kernel cause
for malformed output. Raw invalid responses and exact physical HTTP history
have not been reconstructed. Final collection must inspect the full native
trajectory after the error turns are flushed,preserving all original failures.

Evidence:`task18-native-recording-analysis.json`,
`task18-parser-source-mapping.json`,`live-progress-20261106T141603.json`and
their hashed read-only input receipts. Private source/trajectory bytes remain
local. The actual CPU analysis exits0,peak51.25C;its initial relative-path
reporting failure1 is also retained. No harness/server/kernel changes.

Latest read-only observation,14:01:27UTC: **17/19terminal tasks,10passes**.
Task18`overfull-hbox`still runs under the same PID681825/start137226587;
keeper292953/start134940193 and server292958/start134940212 remain live.
The release is absent;task19`mteb-retrieve`has not started. The original
three exceptions and four nonexception reward0 outcomes remain unchanged.

The within-response counter is now21episodes in20jobs overall,compared with
one episode/one job in task18's original before-snapshot:20new episodes occur
inside its still-active interval. They are report-only,answer-phase,and none
is stopped by the detector. This is separate from cross-turn semantic loops.
A13:57:37UTC snapshot binds both job974's period30/92repetition counter and
its original normal`stop`completion after2838tokens. Repetition therefore also
occurs in a response that does not reach the16384-token output cap.

Thinking remains off,MTP on,reasoning tokens zero. Nine failed requests and
zero per-phase failed executor calls are separate counters. Neither these
counters nor MTP draft acceptance establish correct output. No MTP/cache/
template/kernel cause or final task verdict is inferred. No test setting,
prompt,harness,timeout,retry or stop policy changes. Evidence:
`live-progress-20261106T140127.json`and
`task18-token-repetition-update-20261106T140127.json`,which bind the original
before-snapshot and the exact saved observations by SHA256. The bounded local
observer ending at its observation deadline is not workload termination;
the direct read-only check confirms the original scope remains live.

Latest observation,13:33:56UTC: **17/19terminal tasks,10passes**.
`build-cython-ext` passes in1360.478048s,`extract-elf` returns reward0/no exception
in219.594316s,and`openssl-selfsigned-cert` passes in133.049383s. Task18
`overfull-hbox` remains live under PID681825/start137226587,started13:18:16UTC;
`mteb-retrieve` follows. Original keeper292953/start134940193 and server292958/
start134940212 remain live. Three task exceptions and four nonexception
reward0 outcomes are retained. No whole-suite score/release is available.

Two new within-response repetition episodes occur inside task18. Its original
before-snapshot contains one episode;the live snapshot contains three. The
last observed job960counter reaches557repetitions of period29 through offset
16384,and that response finishes`length`at the unchanged16384-token cap.
Job961then has period30,repeated483times through offset14671 at13:33:56UTC.
Both are answer-phase,report-only episodes;no loop stop is enabled. Thinking
remains off and accumulated reasoning tokens are zero. These observations
establish repetition within the active task interval,not its cause,a task
failure or an MTP/cache/template/kernel attribution.

The first-task semantic178-turn repetition and its within-response episode
remain separate earlier evidence. Zero per-phase failed calls or many accepted
MTP drafts do not imply loop-free/quality-correct execution. No original
prompt,agent,harness,timeout,retry or stop setting is changed. Read-only
evidence:`task18-token-repetition-observation.json`,
`task18-token-repetition-followup.json`and`live-progress-20261106T133356.json`
in the R792 evidence directory. Final collection/review must retain all of it.

Latest read-only observation,2026-11-06 at12:58:23UTC: **14/19terminal tasks,
8passes**. `llm-inference-batching-scheduler` passes in825.761032s;
`configure-git-webserver` returns reward0/no exception in278.989819s.
Task15 `build-cython-ext` is active under PID657016/start137053732,
started12:49:27UTC. Original keeper/server identities remain live;five tasks
have no terminal receipt,including the active task. The suite has three task
exceptions and three nonexception reward0 outcomes. Whole review/release are
pending;settings/harness/prompts unchanged. Compact status:
`live-progress-20261106T125823.json` in the R792 evidence directory.

Latest read-only observation, 2026-11-06 at12:31:10UTC: **12/19terminal tasks,
7passes**. Original keeper292953/start134940193 and server292958/start134940212
remain live. Task13 `llm-inference-batching-scheduler` runs under
PID640341/start136942203,started12:30:52UTC. Seven tasks have no terminal
receipt yet,including the active task. Thinking is off; embedded MTP is active.
The suite has not released and has no final quality verdict.

| Newly terminal original task | Result | Original trial wall seconds |
| --- | --- | ---: |
| mailman | PASS, reward1 | 791.243294 |
| sqlite-with-gcov | PASS, reward1 | 311.087869 |
| sparql-university | FAIL, reward0, no exception | 587.751327 |

The twelve results include three task exceptions and two reward0 results
without exception. The latest server counter records nine failed requests;
that is distinct from the currently zero per-phase executor failed-call
counters. One report-only within-response token-loop episode remains recorded.
No prompt, harness, task, retry, timeout or MTP/cache setting is changed.
Compact status: `live-progress-20261106T123110.json` in the R792 evidence directory.

R792 is admitted on `.157` at 2026-11-06T06:57:12.233246Z. The original
Mini doctor exits 0 and `break-filter-js-from-html` starts at 06:57:40Z.
This is an active quality run, not a completed score or a performance
comparison. The original 19 tasks, agent, prompts and verifiers are unchanged.
There is one attempt per task, with sequential C1 execution. A task reward 0
or task exception remains an original result; an executor/safety failure stops
the workload. No retry or benchmark-harness patch is applied.

The server uses the original Qwen Q2 model with embedded `--mtp`,
`--thinking off`, context 262144, Yarn2, prefill chunk/capacity 2048,
automatic RAM cache, live-session KV and the existing DS4 cache policy.
There is no separate MTP model. The command, source inventory, CPU 100 C
limit, task deadlines, owned closure and external retirement are frozen in
plan `41b74f4c32f61faa198d8515d8e878ef199d64444eb69ff7038bb00b2ab823c3`.
Original FD/port checks remain owner-waived; no acquired locks are claimed.
Fresh boot/registry/KFD/model-stat/resource checks still precede admission.

Before any scored task, four unscored application requests verify actual MTP
drafts, zero thinking and real prefix reuse. The successful admission proof
records 22855 cached tokens across three prefix extensions. This establishes
working application-level cache reuse; it does not identify the exact
internal cache-only branch or establish task quality. Future observations
must inspect semantic repetition separately from within-response loop counters.

## Corrected server build and preserved failures

R787 failed with the strict matrix-catalog identity error and HTTP 503.
The source correction is described in [R788](MTP-MATRIX-VIEW-RECOVERY-R788.md).
R789 then failed an isolated CPU fixture link because its CMake recipe lacked
dead-section elimination for unused GGUF helpers. That failed build, its real
exit 1, 7086 collected hashes and clean external retirement are retained.

R790 corrects only those isolated fixture compile/link flags. The complete
public source-composition recipe passes, four actual normal/sanitized CTests
pass, and bench/server/captured frontends link. Only the host executor object
changes in the retained model archive. All other archive members and all 39
GPU images remain exact; no numerical translation unit is compiled. The
original strict parent-catalog rejection remains enabled. Build/review/driver
exit 0, with 7370 collected hashes and independent external retirement.

R790 server SHA256:
`579ae5798f02a491f547413c344beb3e40c8a8529cc4d3ecbe8ff32f63605c0b`.
This corrected server is used for Mini; the previously selected R757
performance reference is retained. No new throughput gain is claimed.

R791 ran four successful MTP requests and closed the server with exit 0,
but our own cache-reuse admission guard failed: prompt lengths were
33/180/337/504, all below the existing 512-token cache minimum. No original
task started. Its failed review and 272 verified artifacts are retained.
R792 changes only that unscored prompt geometry to include a longer prefix;
cache settings, scored prompts, task definitions and scoring remain unchanged.

| Closed scope | Strong SHA256 | Release SHA256 |
| --- | --- | --- |
| R789 failed fixture link | `44320bc196e4cb50ce247a5eaaed52a37035c02fb8d6c9d07f57a83e12af363f` | `7e69bfc700d7c642ce8ff7aefc4f693acc4a1346946ac649bf32263526e02c15` |
| R790 corrected host build | `59ea5b0b618320d50a90f5545900e4a342faae31009a67cc29f803ccbed4fe6e` | `96ddbe714c96277052938f273d2b5bb2418131a652c2040a354fe8c2b7ce3fa8` |
| R791 failed admission guard | `f2db50d855f5ac3b011cfeb2362b66bf4466fe9ba9e87dec441256a12c3daaad` | `515cf69b796906cc07b56888141a60f999a5d7acc762285daf2320ee468e041a` |

All three external checks contain two empty owned-process/group scans and
empty KFD. They establish retirement independently of the original failure
verdicts. R792 has no release or final quality verdict yet. Its detached
keeper owns task execution, collection inventory, review, strong closure,
release and external verification. No other GPU optimization window runs
in parallel and no future window is granted.

Evidence directories:

- `evidence/q2-ar-prefill-recovery-20261019/r789-mtp-matrix-views-normal-build/`
- `evidence/q2-ar-prefill-recovery-20261019/r790-mtp-matrix-views-normal-build-r2/`
- `evidence/halo-q2-mini-nothink-mtp-20261106-r791/`
- `evidence/halo-q2-mini-nothink-mtp-20261106-r792/`

Full raw logs, source capsules and binaries stay in local evidence. Git keeps
the text recipes, plans, checks and compact receipts, not build artifacts or
raw task trajectories. Per-task wall times/rewards/exceptions and canonical
PP/TG/MTP counters will be collected after this scope terminates.

## Live anomaly observation, not a final task verdict

The native trajectory snapshot through07:13:49Z contains14consecutive equal
agent messages/tool arguments at steps14..27 after removing only generated
tool-call IDs. The commands rerun the same unsuccessful checks and receive
terminal output. Native parsing-error feedback occurs at steps6and11; step11
specifically reports an invalid JSON escape. The previous R787 trajectory
also contains repeated turns, independently of its later fatal backend error.
The corrected host identity binding therefore does not establish a remedy
for this semantic repetition.

The07:10:54Z server snapshot also records one within-response token-loop
episode: period14,31repetitions,report mode,not stopped. The cross-turn
repetition and within-response detector are separate observations. Zero
executor failures or zero reasoning tokens do not imply absence of loops.
No model/MTP/cache/template causal attribution or all-task quality claim is
made. The original test remains running with its original frozen limits;
no prompt, agent, harness, sampling or stop policy has been changed.

Read-only evidence: `semantic-repetition-comparison.json`,
`native-first-repetition-*.json` and stamped `status-*.json` in the R792
evidence directory. The comparison records input digests; full live
trajectory copies stay local.
## First original task terminal; suite still live, 2026-11-06

`break-filter-js-from-html` ends with original reward0 and
`AgentTimeoutError` at the unchanged10800second agent bound. Original total
trial wall time is10871.345589s; original CLI returns0while reporting the task
failure. Do not interpret that CLI code as a passing task. The same keeper/
server remain live and the original sequential runner advances to task2,
`fix-ocaml-gc`; no retry or restart is launched.

The complete first-task native result and private trajectory are read-only
collected separately from the still-live suite. Their hashes reconcile with
the wrapper receipt. The final trajectory has311agent turns,134distinct
normalized message/tool pairs and178consecutive identical turns at steps14–191
after removing generated call IDs. Reasoning tokens remain0; MTP drafts86039
and accepts84417tokens. Neither acceptance nor zero executor failures proves
task quality or identifies the repetition's cause.

Recorded task-core phases are PP112.257096296s and decode2150.527371766s,
2262.784468062s together,20.8142% of original trial wall time. The remaining
8608.561120938s is outside those two recorded intervals, **unassigned**: this
does not establish GPU idle time, CPU utilization or a Harbor defect. Per-task
phase rates PP533.783627/TG52.561526tok/s are cache-on live-serving diagnostics,
not the canonical corpus-walk performance comparison.

Native timestamps have no UTC offset and are preserved verbatim; only their
common-clock elapsed time is used. Observation at10:00:19UTC verifies
runner02PID439681/start136030672 and the original keeper/server identities.
Score so far:1/19terminal receipts,0passes,1timeout;18tasks remain without a
terminal receipt. Whole-suite review/closure/release remain pending.

Evidence: `evidence/halo-q2-mini-nothink-mtp-20261106-r792/first-task-terminal-20261106T100253834929Z/first-task-reconciliation.json`.

## Live update at 11:00:51 UTC: six terminal tasks

The same original keeper/server remain live; runner 7, PID542711/start136391429,
is executing `cobol-modernization`. Six of the original 19 tasks have terminal
receipts: four passes and two exceptions. Thirteen tasks have no terminal
receipt yet, including the active task. Thinking remains off, embedded MTP is
active and the accumulated reasoning-token counter is zero.

| Original task | Result | Original trial wall seconds |
| --- | --- | ---: |
| break-filter-js-from-html | AgentTimeoutError, reward 0 | 10871.345589 |
| fix-ocaml-gc | BadRequestError: context_budget_exceeded, reward absent | 2848.364434 |
| pypi-server | PASS, reward 1 | 268.194507 |
| nginx-request-logging | PASS, reward 1 | 155.173057 |
| git-leak-recovery | PASS, reward 1 | 151.140433 |
| fix-git | PASS, reward 1 | 157.975136 |

The context-budget error is retained verbatim; this observation does not prove
its cause or establish a new kernel, cache or MTP defect. The server snapshot
now has nine failed requests, so the earlier zero-failure observation must not
be presented as current. No live settings, prompts, task code, retry policy or
harness were changed. This is a partial read-only report, not the independent
whole-suite review or final release.

Evidence: `evidence/halo-q2-mini-nothink-mtp-20261106-r792/live-progress-20261106T110051.json`
binds the compact report to the saved status snapshot by SHA256.

## Live update at11:38:09UTC: seven terminal tasks

`cobol-modernization` finishes with original reward0 and no exception after
1668.238132seconds of original trial wall time. Its result does not identify
the failure's cause. The same original keeper/server remain live and runner8,
PID587331/start136558757, executes `regex-log` from11:26:57UTC.

Partial total:7/19terminal receipts,4passes,2exceptions and1reward0 without
exception. Twelve tasks have no terminal receipt yet, including the active one.
No retry, restart, live fix or task/harness change was applied. Final independent
suite review, strong closure and release remain pending.

Evidence: `live-progress-20261106T113809.json` in the R792 directory binds the
partial original-result snapshot by SHA256.

## Live update at12:05:44UTC: nine terminal tasks

`regex-log` passes with reward1 after914.392021seconds of original trial wall
time. `headless-terminal` reports `VerifierTimeoutError` after1203.824157seconds.
That exception alone does not attribute the failure to the model, MTP, kernel
or harness. The original keeper/server remain live; runner10,
PID605330/start136771625, executes `mailman` from12:02:26UTC.

Partial total:9/19terminal receipts,5passes,3exceptions and1reward0 without
exception. Ten tasks have no terminal receipt yet, including the active one.
No retries, restarts, task patches or live settings changes. Final review and
release remain pending. Evidence: `live-progress-20261106T120544.json` in the
R792 directory binds the saved observation by SHA256.
