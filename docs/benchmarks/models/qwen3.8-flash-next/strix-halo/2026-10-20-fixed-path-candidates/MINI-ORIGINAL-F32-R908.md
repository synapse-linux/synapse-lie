# Original-F32 Mini R908 — final native results

The optimization campaign is closed. This is the original19-task Mini on the
saved R897 original-F32 server, thinkingON and embeddedMTP, C1/one attempt.
The unqualified tiled candidate is excluded. Original Mini/Harbor prompts,
sampling, history, verifiers and timeouts are unchanged. Context262144,
Yarn2,chunk2048,output cap16384,automatic RAMKV and live cache stay enabled.

## Final result

All **19 tasks completed: 18 PASS, 1 FAIL, zero native exceptions**.
`mteb-retrieve` receives reward0; its original verifier passes the result-file
existence check and fails `test_outputs.py::test_data_matches` (one of two
checks). Its runner exits0; a native task failure is distinct from a process
exception or a successful operational review. The failure remains unchanged.

The scope releases at2026-11-09T23:33:44UTC. Keeper2764398/start161796795
and server2764403/start161796815 are retired, with two independent external
scans. Local collection, summary and final CPU comparison exit0. All795
collected hashes verify. Frozen plan:
`06b4c56d516b8c96d6cb6e2b786c8deac4a74f56b91debc9ed1fd4d2f990d194`.
The requested verification is complete; full-suite success is not qualified.
No task retry, verifier patch, runtime change or further GPU run is added.

| Task | Native result | Native task seconds | Shared-core PP tok/s | Shared-core TG tok/s |
|---|---|---:|---:|---:|
| break-filter-js-from-html | PASS, reward1, no exception | 1954.370730 | 1284.862476 | 36.938809 |
| fix-ocaml-gc | PASS, reward1, no exception | 2130.753156 | 1283.389973 | 41.522504 |
| pypi-server | PASS, reward1, no exception | 1762.024521 | 1275.764035 | 38.587466 |
| nginx-request-logging | PASS, reward1, no exception | 484.140961 | 1216.871705 | 40.921691 |
| git-leak-recovery | PASS, reward1, no exception | 294.288969 | 1220.469630 | 38.360208 |
| fix-git | PASS, reward1, no exception | 286.370578 | 1296.614745 | 39.940275 |
| cobol-modernization | PASS, reward1, no exception | 4864.720151 | 1280.984141 | 40.340274 |
| regex-log | PASS, reward1, no exception | 1374.592457 | 1286.232041 | 39.767477 |
| headless-terminal | PASS, reward1, no exception | 9377.684135 | 1258.808641 | 37.279677 |
| mailman | PASS, reward1, no exception | 9119.869210 | 1252.685310 | 35.635329 |
| sqlite-with-gcov | PASS, reward1, no exception | 747.968221 | 1179.905191 | 38.581478 |
| sparql-university | PASS, reward1, no exception | 1435.033790 | 1290.375291 | 39.859469 |
| llm-inference-batching-scheduler | PASS, reward1, no exception | 5594.018054 | 1255.496426 | 38.759508 |
| configure-git-webserver | PASS, reward1, no exception | 806.554860 | 1221.149253 | 37.536499 |
| build-cython-ext | PASS, reward1, no exception | 4510.555671 | 1255.235324 | 39.256213 |
| extract-elf | PASS, reward1, no exception | 1726.456777 | 1256.287084 | 38.699185 |
| openssl-selfsigned-cert | PASS, reward1, no exception | 716.271013 | 1249.344152 | 42.298848 |
| overfull-hbox | PASS, reward1, no exception | 1228.113368 | 1269.525396 | 37.860267 |
| mteb-retrieve | FAIL, reward0, no exception | 1873.467848 | 1292.115767 | 38.570673 |

The first task takes32min34s of original task wall. The prior thinkingON R895 task passed
in71min17s. These are different generated agent workloads, one attempt per
build; the wall difference is descriptive and does not prove a causal or
statistical precision/quality/speed benefit. The phase rates above measure
that task's variable shared-core work, not a fixed PP2048/TG128 benchmark.
Its native MTP counters report41847drafted/29533accepted and54888reasoning
tokens; draft counts are not generated output token counts.
The second task passes in35min31s,with25411MTPdrafts/19298accepted and26805
reasoning tokens. Both per-task rates remain descriptive variable-work rates.
The third task passes in29min22s,with21651MTPdrafts/15683accepted and19659
reasoning tokens. This native PASS preserves the original verifier outcome;
the different wall time is not an isolated engine-performance measurement.
Nginx now passes in8min4s,with8730MTPdrafts/6592accepted and7313reasoning
tokens. The preceding R895thinkingON attempt failed its native verifier
(seven of eight checks passed). This is one observed fail-to-pass change;
it does not establish a general or statistical quality improvement.
Headless passes in2h36min18s,with117013MTPdrafts/81376accepted and118504
reasoning tokens. The previous R895thinkingON task passed in1h00min20s.
Different generated agent work and one attempt per build prevent an isolated
engine-speed or precision-cause claim. This task PASS does not erase its
recorded reasoning/answer repetitions or the whole-run empty completions.
Mailman passes in2h32min,with175179MTPdrafts/115348accepted and209797reasoning
tokens. The previous R895thinkingON task passed in1h23min13s,with137166
reasoning tokens. Different generated work/single attempts do not isolate
engine speed or establish a numerical cause for the wall-time difference.
Sqlite-with-gcov passes in12min28s,with6946MTPdrafts/4881accepted and4865
reasoning tokens. Its native verdict and variable-work phase rates remain
distinct from a fixed-input performance comparison.
Sparql-university passes in23min55s,with34368MTPdrafts/25447accepted and39899
reasoning tokens. Its phase rates describe this original agent workload and
are not substituted for a fixed PP2048/TG128 kernel comparison.
`llm-inference-batching-scheduler` passes in1h33min14s,with130888MTPdrafts/
92672accepted and140330reasoning tokens. Its PASS does not erase the two
LENGTH-in-reasoning increments recorded during its original attempt.
`configure-git-webserver` passes in13min27s,with12360MTPdrafts/8793accepted
and11362reasoning tokens. Its phase rates remain descriptive variable-work
observations rather than fixed-input kernel measurements.
`build-cython-ext` passes in1h15min11s,with58083MTPdrafts/41770accepted
and53384reasoning tokens. The timed passive read below preceded this native
verdict;neither its fingerprints nor these variable-work rates establish an
isolated performance or numerical-cause claim.
`extract-elf` passes in28min46s,with35510MTPdrafts/25277accepted and37548
reasoning tokens. Its earlier timed passive read remains a partial observation;
the native verifier independently supplies the later PASS. Variable-work phase
rates do not establish a fixed-input kernel speedup.
`openssl-selfsigned-cert` passes in11min56s,with18726MTPdrafts/14216accepted
and16729reasoning tokens. Its native verifier outcome is independent of the
descriptive variable-work phase rates.
`overfull-hbox` passes in20min28s,with22597MTPdrafts/16101accepted and26401
reasoning tokens. These descriptive phase rates do not establish a fixed-input
kernel speedup.
`mteb-retrieve` fails in31min13s,with15793MTPdrafts/11294accepted and14133
reasoning tokens. Its data comparison fails without a native exception,
server request failure, output-validation error or task timeout. Neither a
precision cause nor an MTP cause is established. The original failed assertion
and reward0 are preserved; the benchmark is not patched or replayed.

## Comparison with the previous thinking-ON server

The final CPU reader independently replays all19actual native receipts and
complete trajectories for both R895 and R908. Model assets, server arguments,
original benchmark/Harbor sources, selected tasks and admission probes match;
the saved server differs. The previously qualified reader and fingerprint
methods are unchanged. CPU comparison exits0, local peak54.25C<98C.

| Native outcome or diagnostic | R895 narrowed parent | R908 original F32 |
|---|---:|---:|
| Completed tasks | 19 | 19 |
| PASS / FAIL | 18 / 1 | 18 / 1 |
| Native exceptions | 0 | 0 |
| Scored server requests completed / failed | 477 / 0 | 457 / 0 |
| Output-validation errors | 0 | 0 |
| Reasoning tokens | 1215253 | 952887 |
| Token-repeat episodes: reasoning / answer | 20 / 0 | 3 / 1 |
| Empty-open increments | 16 | 4 |
| Reasoning-only STOP increments | 15 | 3 |
| LENGTH-in-reasoning increments | 22 | 6 |
| Tasks with an exact three-cycle roundtrip period | 1 | 0 |

The score is unchanged. Nginx changes FAIL to PASS; mteb-retrieve changes PASS
to FAIL. Fewer recorded anomaly events are descriptive observations from one
attempt per task, with different generated work; they do not prove a causal,
statistical or general quality improvement. Zero exact periods under this
method does not exclude semantic loops. Positive token-repeat and empty-output
counters remain present.

Of17tasks that pass in both runs, eight are faster and nine slower in native
task wall; the median current/reference wall ratio is1.065986. The total
native task wall is50287.254470s versus52894.305680s, including the different
failed tasks. These are not fixed-input engine-speed comparisons. All19paired
walls and native verdicts are retained in `original-F32-quality-comparison.csv`.
The current scored-task weighted shared-core rates are PP1260.559592 and
TG38.178811tok/s. They describe variable agent work, not a fixed PP2048/TG128
benchmark. MTP totals are885782drafts/625489accepted; drafts are not generated
output token counts.

## Evidence and retirement

Workload CLI, independent review, collector, summary and final comparison exit0.
The review verifies evidence and operation; it does not turn reward0 into PASS.
All795inventory hashes verify. Both strong-closure scans and both independent
external scans find no owned processes/groups or KFD clients. Owned containers
are absent, model metadata is unchanged and the registry tail binds this
release and strong closure. FD/port locks were owner-waived (`leases=[]`,
`ports=[]`); no lock acquisition/release or port-probe claim is made.

Strong SHA256:
`060d2238c52fb8fe6301d42bc0191da080aeeb66111b382a5acdf39d97d09fd3`.
Release SHA256:
`3016d272de3cd05be3fd1128dc3916eeef8e4f79eb6677bdc733c3001eaf3a0b`.
External-check SHA256:
`ee982b226cdceebb3d2ba980e6e2c4b400f00b9b760cf513fdb4c69386e24941`.
No owned workload, waiter, reservation or future grant remains. The final tiled
candidate stays excluded; no default performance or all-task quality promotion
is inferred. This is one completed original Mini, not general model correctness.

## Positive anomalies remain visible

The final scored-task totals are in the comparison above. The timed observations
below remain historical; their global counters can include unscored admission
probes and are not substituted for the per-task deltas.

At23:03:11UTC,the saved whole-run snapshot recorded three reasoning-repeat
episodes,one answer-repeat episode,six LENGTH-in-reasoning increments,four
empty-open increments and zero executor failures. The final original task was already active;
these global counters are not attributed solely to the preceding task. Earlier timed
observations below remain historical and unchanged.

At13:14:07UTC,the saved partial whole-run snapshot records two accepted-token repetition
episodes in reasoning, zero in the answer, three LENGTH-in-reasoning counter increments,
two empty-open counter increments and zero executor failed requests. These counts
include the admitted run's observations; they are distinct from the native
task verdict. They do not prove a semantic loop or a numerical cause. PASS
does not erase them. No additional attempt, task patch or active-run change
is made in response.
The LENGTH-in-reasoning counter rises from1to3during cobol-modernization;
the empty-open count rises0to2. COBOL later passes in81min5s,with117571MTP
drafts/85735accepted and127682reasoning tokens. Its PASS does not erase these
observations. The earlier12:23snapshot has103completed requests and zero
executor failures. Its latest observed completion has STOP,a closed reasoning section and a
nonempty answer;it is not assumed to identify the earlier empty-open event.
Metadata-only observations:`active-cobol-length-observation.json` and
`active-cobol-empty-open-observation.json`. No private response/token/job IDs
export or numerical/protocol-cause claim.

The later12:47:52UTCread reuses the qualified R893/R895native-trajectory
observer with only the frozen plan SHA changed. Actual masked CPU read0,
local peak75.625C<98C;keeper/server/original runner identities and the same
task boundary verify. Its31agent turns contain30distinct exact roundtrips,
one nonconsecutive repeated roundtrip,no exact periodic sequence at the
method's minimum three cycles,and zero empty terminal wait calls. This partial
fingerprint observation does not exclude semantic loops or prove useful work.
Tool-output markers include one traceback occurrence and three missing-file
occurrences;these are not counts of native task exceptions. Partial task
deltas retain33completed requests,zero failed/cancelled/output-validation
errors,and two empty-open increments. The original native verdict remains
pending at that observation;the later PASS is retained in the table. No command
is sent to the model/task and no source/settings change.
Evidence:`active-cobol-native-read-binding.json`and its referenced source-bound
observation/thermal record. Private contents stay on the target.

At13:46:52UTC,headless-terminal is still active with8native PASS. Whole-run
counters retain147completed requests,zero failed requests,three reasoning
repetition episodes,four LENGTH-in-reasoning increments and two empty-open
increments. These are later observations,not replacements for the earlier
COBOL snapshot. The13:48:11UTCqualified passive read finds21agent turns with
21distinct complete roundtrips and47distinct tool calls;no exact periodic
sequence at three complete cycles or empty terminal wait is observed. The
task's22retired requests include one reasoning-repeat episode and no forced
repeat stop,failed/cancelled request or output-validation error. Tool-output
markers include one traceback and one missing-file occurrence,not native
exception counts. Its native verdict is pending. Semantic loops and numerical
causes are not established. Same-task identity/source checks pass;local CPU
peaks50.75C<98C. Evidence:`active-headless-anomaly-observation.json`and
`active-headless-native-read-binding.json`. No task/model command or mutation.

At14:22:02UTC,the first answer-token repetition episode is observed. The
whole-run snapshot retains169completed requests,zero failures,three reasoning
episodes,four LENGTH-in-reasoning and two empty-open increments,with8native
PASS and headless still active. A14:22:31UTCqualified passive read finds43
distinct complete agent roundtrips and78distinct tool calls,no exact period
at three cycles and no empty terminal waits. Task deltas include44completed
requests,zero failed/cancelled/output-validation errors,one reasoning and one
answer-repeat episode,zero repeat stops and zero empty completions. Three
assertion and five traceback text occurrences are not native task exceptions.
Native result is absent at that observation;no semantic-loop or numerical
cause is established. Local CPU49.25C<98C;same task/keeper/server/source checks
pass. Evidence:`active-headless-answer-repeat-observation.json`and
`active-headless-answer-repeat-read-binding.json`. Original run stays unchanged.

At14:53:45UTC,headless is still active with8native PASS,182completed requests
and zero failed requests. Empty-open rises2to3;three reasoning/one answer
repeat episodes and four LENGTH-in-reasoning increments remain. This counter
observation is distinct from task exceptions and does not by itself identify
the response or its cause. Metadata:`active-headless-empty-open-observation.json`.
No original-task,model,source or configuration change.

At17:46:23UTC,a qualified passive read of active mailman finds42distinct
complete agent roundtrips and157tool calls/154distinct,with a maximum call
count of two. No exact periodic sequence at three complete cycles or empty
terminal wait is observed. Task deltas retain43completed requests and193423
reasoning tokens,zero failed/cancelled/output-validation errors,zero detected
token repetitions or repeat stops,and zero empty completions. Nine missing-file
text occurrences are not native task exceptions;other audited text-marker
categories are zero. The native result is absent at that observation. Exact
fingerprints do not exclude semantic loops,prove useful work or establish a
numerical cause. Different generated work prevents an isolated speed comparison.
Same-task/keeper/server/source checks pass;local CPU peaks49.625C<98C.
Evidence:`active-mailman-native-read-binding.json`and its referenced source-bound
observation/thermal result. No model/task command or active-run mutation.
The later native mailman PASS is retained in the table;the timed passive read
remains a partial observation and is not substituted for its verifier.

At19:28:30UTC,the active batching-scheduler task has no native verdict;
the whole-run snapshot retains12PASS,308completed requests,zero failures
and ready true. LENGTH-in-reasoning rises4to5;three reasoning/one answer-repeat
episodes and four empty-open increments remain. A19:28:31UTCqualified passive
read finds7distinct complete agent roundtrips and12distinct tool calls,no exact
three-cycle period or empty terminal wait. Task deltas retain8completed
requests/59863reasoning tokens,zero failed/cancelled/output-validation errors,
detected token repetitions or empty completions. One missing-file text marker
is not a native task exception;other audited text-marker categories are zero.
The result file is absent at that observation. These findings do not exclude
semantic loops,prove useful work or establish a numerical cause. Same-task/
keeper/server/source checks pass;local CPU peaks52.125C<98C. Evidence:
`active-batching-scheduler-length-observation.json`and
`active-batching-scheduler-native-read-binding.json`. No model/task command or
active source/settings mutation.

At19:41:00UTC,the active task still has no native verdict;the whole-run
snapshot retains12PASS,312completed requests,zero failures and ready true.
LENGTH-in-reasoning rises5to6;three reasoning/one answer-repeat episodes and
four empty-open increments remain. This later counter observation is distinct
from the preceding timed native-trajectory read and establishes no semantic
loop or numerical cause. Evidence:
`active-batching-scheduler-length-six-observation.json`. Original run unchanged.

At21:17:42UTC,the unchanged qualified passive observer reads active
`build-cython-ext`:25distinct complete agent roundtrips and73distinct tool
calls,no exact periodic sequence at three complete cycles and no empty terminal
wait. Task deltas retain26completed requests/44254reasoning tokens,zero
failed/cancelled/output-validation errors,token-repeat episodes or empty
completions. Two traceback text occurrences are not native task exceptions.
Its native result is absent at that observation. These exact fingerprints do
not exclude semantic loops,prove useful work or establish a numerical cause.
Same-task/keeper/server/source checks pass;local CPU peaks51.125C<98C.
Evidence:`active-build-cython-native-read-binding.json`and its referenced
source-bound observation/thermal result. No model/task command or active-run
mutation. The original19-task coverage and final review remain incomplete.

At22:27:52UTC,the same qualified passive observer reads active `extract-elf`:
19distinct complete agent roundtrips and36distinct tool calls,no exact period
at three complete cycles and no empty terminal waits. Task deltas retain20
completed requests/37390reasoning tokens,zero failed/cancelled/validation
errors,token-repeat episodes or empty completions. One traceback and two
missing-file text occurrences are not native task exceptions. The native
result is absent;these partial fingerprints do not exclude semantic loops,
prove useful work or establish a numerical cause. Same-task/keeper/server/
source checks pass;local CPU peaks50.125C<98C. Evidence:
`active-extract-elf-native-read-binding.json`and its source-bound observation/
thermal result. No model/task command,benchmark change or extra GPU work.

At23:30:36UTC,the unchanged qualified observer reads active `mteb-retrieve`:
16distinct complete agent roundtrips,42tool calls/39distinct,max count2;
no exact period at three complete cycles or empty terminal wait. Task deltas
retain16completed requests/14133reasoning tokens,zero failed/cancelled/
output-validation errors,token-repeat episodes or empty completions. Four
traceback text occurrences are not native task exceptions. The native result
is absent;these partial fingerprints do not exclude semantic loops,prove
useful work or establish a numerical cause. Exact task/keeper/server/source
checks pass;local CPU peaks51.125C<98C. Evidence:
`active-mteb-native-read-binding.json`and its source-bound observation/thermal
result. The original task and model remain unchanged;no additional GPU work.

The owner's DGX Spark update is separately checked against retained source:
the CUDA weight owner rejects a nonzero FP8-prefill budget or the HC F16-to-Q8
phase mask,and derived BF16 weight views require exact representability.
This is read-only source-policy evidence,not a new Spark quality measurement,
a complete absence proof for every lossy path,or qualification of this Strix
Halo build. Peer sources and the then-active Mini remain unchanged. Source hashes
and limits:`spark-original-weight-policy-read-only.json`.

The final CPU comparison has now replayed both complete19-task collections.
Its prior controls, including refusal of an incomplete scope, remain retained.
Reporter SHA256 is704d988af460753bece0a28a092d3c99e4804d73657bc2c4e6b3afd18ec5dc3b.
It exports counts/hashes only, with no private text, physical or generated token
IDs, or logical job IDs. The actual current native receipts supply this build's
18/19result; the previous score and passing reader controls are not substitutes.

Local evidence: `evidence/halo-q2-mini-thinking-mtp-original-f32-20261109-r908/`
contains `native-progress-01.json` through `native-progress-18.json`,
the final `final-verification.json`, `original-F32-quality-comparison.json` and
CSV, `quality-report-controls.json`, the exact frozen plan and historical live
observations. Scope: CPU100C, owner-waived FD/ports; local CPU comparison54.25C.
Owned closure/release/external checks are complete. An auxiliary local metadata
inspection's SyntaxError1 and its corrected0 are retained separately; no model
or benchmark replay occurs. No lock, all-task quality promotion or future grant
is claimed.
