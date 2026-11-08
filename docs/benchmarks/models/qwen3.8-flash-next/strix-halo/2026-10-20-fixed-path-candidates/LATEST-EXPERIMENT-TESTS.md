<!-- SPDX-License-Identifier: MIT -->
# Latest Qwen kernel experiments: actual tests and open gates

## Current checkpoint, 2026-11-08

This table supersedes the pending/running descriptions in the older dated
snapshots below. Existing numerical objects,decisions and hash-bound historical
reports are preserved. A small operator gain is retained separately from its
actual model-delivery result; no minimum gain threshold is introduced.

| Existing work | Actual completed evidence | Current disposition / remaining work |
|---|---|---|
| Indexer word,R838–R843 | Full GPU arrays/graphs/images and complete128-context model ABBA,768samples | Keep private. Sole changed256K PP mean+0.0087468%,pair signs+0.0969962%/-0.0793978%. Native remains;no unchanged rerun planned. R838 operator gain remains retained. |
| Paired HC-down,R857 | Full numerical/images and12balanced operator pairs | Closed negative:+9.456984%latency,0/12faster. Retain native;no full-model test for the unchanged candidate. |
| Private ordinary-AR Q8 weight hints,R861/R870 | Operator gates and all128model context cells positive in both orders | Retain the small AR gain for normal delivery. It is not a prefill gain or the result of the later normal-build comparison. |
| Normal Q8 build,R886 | Actual38/38CTest,three clients,39images and7662hashes | Build qualified. Failed R874 remains failed;build success alone is not a model speedup. |
| Normal AR/MTP routes,R887 | Actual192AR hint calls,positive MTP drafts with0hint calls,complete loaded-image proof | Runtime gate complete. No throughput claim from these diagnostic profiles. |
| Normal delivery,R888 | All768frontiers,512measured/256warmup,109hashes and external retirement pass | AR positive at all128contexts in both orders,+0.187530%..+0.412705%. Retain it. PP2K-0.225565%in both pairs;PP cause/broad promotion remain open. Full table/CSV published. |
| SSM weight-stream,R878–R894 | Source/capsule/reviewer and14CPU kit unit cases;48transport/56Mini-retirement/4canonical refusals,actual R888 replay | Kit retained;actual HIP/GPU/timing open,no automatic build admission. Owner's later thinking-ON Mini takes priority;eventual SSM plan must refresh against its actual final predecessor. |
| Original Mini,R871 | All19tasks,13PASS/five verifier failures/one timeout,797hashes | Closed and retained. The five no-exception failures are native verifier assertions;their primary engine/model cause is not established. |
| Initial local Mini attempt,R890 | Receipt reader fails1 before SSH/freeze/stage;no model/task started | Preserved,not retried under the same identity. Canonical-walk reader is corrected and actual109-artifact replay passes. |
| Requested original Mini,R891 | Retired1/19: first task native AgentTimeoutError/reward0;308hashes and external retirement pass | Original orchestration/review remain failed. Strict C1 cancellation classification qualified separately; fresh R893 prepares only18unattempted tasks, unchanged server/harness/settings and no task1 retry. |
| Original Mini continuation,R893 | Fully collected18/18:10PASS,five reward0/no exception,three exceptions;760hashes/review/external retirement pass. MTEB PASS1156.690126s. Four reward0s are uv HTTP503 before pytest;ELF has one failed test among two | Combined distinct coverage19/19,10PASS/five reward0s/4exceptions,over two scopes. First native timeout/failed operational review preserved,no task1 retry. Full native JSON/CSV/times and verifier distinctions published. Source1024-message capacity/primary recurrence cause remain open;no harness/parser patch. |
| Requested thinking-ON Mini,R895 | Actual admission14:31:17UTC/plan4436fba3. First task native PASS4277.194827s,versus OFF AgentTimeout10872.239108s;strict same-scored-setup check and frozen native/counter audit0. ON1/19complete/1PASS,task2active | One observed fail-to-pass,not final suite/causal quality or kernel-speed proof. Earlier reasoning repetitions retained. Same saved server/model/MTP;no restart/frozen-input edit. Full collection/review/retirement/comparison open;bootstrap-confounded rows remain separate. |
| Original precision boundary | Spark commit5c58c51bd disables/rejects extra Q8-to-FP8 quantization. Retained R886 HIP source/compile recipe/strong inventory still bind F32-to-F16 router/shared-gate and SSM alpha/beta preparation | Separate backend paths. No new tensor/device/quality test or failure cause proved. Thinking ON/OFF keeps the same preparation and cannot close the existing original-F32 gate. |
| Private original-F32 stack control,R896 | Exact loader transform;230 normal/230 ASan/UBSan checks. Actual dispatcher13751cases each;failures retained. C17 numerical client object compiles;105oracle cases and file helpers pass normal/sanitized tests. New half-exact-activation coverage gap demonstrated by negative unit1,then corrected normal/sanitized0;wrong F16-input transform now rejected. All21API imports remain unchanged. Predictor-inclusive budget+139.614258MiB | Host/source preparation only,no private device execution or client link. Current versioned recipe binds corrected oracle/object;old records retained. Two CTest targets wired but local tools absent;direct tests not CTest. Batched/grouped-MTP/full-array/FP64/basis/canary/graph gates prepared;actual build/inputs/images/numerics/peak/quality/performance open. Live Mini unchanged;thinking first. |
| R891 actual-input sampling audit | 24 real Chat/Responses/core-copy cases,normal+ASan/UBSan;6 official CPU-policy cases;4 comparator refusals | Reconfirms the known R792 conditional defaults difference on R886 inputs,not a new loop diagnosis. Original client None temperature is conditionally omitted;final wire/effective controls remain unobserved. No production/default/harness/device change. |

R843's separate machine-readable decision already closes the admission choice:
`NO_REPRODUCIBLE_MODEL_GAIN_256K_KEEP_WORD_PRIVATE_RETAIN_OPERATOR_POSITIVE`.
Its old completed report still says decision pending because that immutable
publication's hash is part of the saved decision. Read the later decision here,
not that historical sentence as a missing model test. Likewise,the old HC
report's next-Q8-build note is superseded by actual R861/R870/R886/R887 and the
running R888 scope. No previously completed test is queued again by this index.

The checked source/decision/table hashes and independent HC timing arithmetic
are in
`evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/existing-experiment-gates-audit.json`.
R888 and R891 are retired. R891 completed1/19; R893 prepares the remaining18.
R892 refreshes the SSM receipt/identity gates, but complete original Mini
coverage and a fresh predecessor refresh/live-checked freeze remain required. Larger
prefill/ordinary-AR targets and quality checks remain open;this status audit
introduces no kernel,model request,precision change or GPU ownership.

The [R888 host-input audit](Q8-NORMAL-DELIVERY-HOST-AUDIT-R888.md) now checks all
actual changed archive members and independent function extents. The executor
source has one cooperative-decode observation-line change;2,386of2,387 common
adapter function bodies are exact,the remaining body is model-opening binding.
The per-dispatch observer is larger but remains bounded. Static inspection
does not explain the2.7064495ms PP2K delta:the PP guard and promotion remain
open,with no correctness-check removal or additional GPU window.

[R891 live Mini audit](MINI-NOTHINK-MTP-R891.md) separates repeated agent/tool
roundtrips from per-response token loops and zero-usage fallback steps. Five
CPU controls and two saved historical trajectory replays pass. Current native
action/feedback repetition is observed despite zero recorded core errors;
its engine/model/MTP/cache cause is not established. No task or harness patch,
retry,early stop or additional GPU window is introduced by this inspection.
Three additional CPU controls locate its exact observed boundary;prompt usage
grows12,406to114,991tokens with no equal/decreasing step. The reported115,409
cached prefix plus122new tokens agrees with the115,531frontier below256K;
this is bookkeeping evidence,not physical KV correctness. A separate later
host-build follow-up records the historical adapter recipe's missing explicit
optimization argument;no compiler-mode speedup,cause,candidate or new scope is
claimed. Actual SSM device qualification remains the prepared next family.

## 2026-11-07 — R867 original Mini active;R868matched Q8 link prepared locally

Fresh owner-requested no-thinking/embedded-MTP Mini is admitted with the
qualified HTTP context-error fix;all39 numerical images stay unchanged.
Original19tasks/C1/oneattempt run without task/harness/sampling changes.
Actual MTP and zero reasoning counters are verified;no task verdict is inferred
from admission. [Current run and frozen settings](MINI-NOTHINK-MTP-R867.md).

R868exports the symmetric leaf-only Q8 composition over the corrected R790
parent and preserves that HTTP object.15actual imported-owner test executions
and48method refusals pass locally,without GPU/model/remote build. This is a
prepared capsule,not31actual CTests or model qualification. Fresh build,runtime
witness and the canonical matched256Kcurve follow complete Mini retirement.
[Evidence and exact remaining gates](Q8-WEIGHT-HINT-MODEL-ROUTE-R864.md).

## 2026-11-07 — R864actual model hint launch;R865host symmetry correction

Two original-Q2 8K/TG4 diagnostic profiles pass:192CU versus192hinted kernels,
144/48shape calls,48eager-before-first-replay and144after;all other GPU counts/
grids and physical inputs agree.55hashes,external retirement and identical
saved CPU trace replay pass. No profiler timing becomes model throughput.
Before benchmarking,the original outer wrapper's host-owner bypass is found.
R865moves comparison to the numerical enqueue so both arms traverse the real
selected C17owner;30normal/sanitized host executions pass. Fresh model link,
repaired-route witness and unprofiled256Kcurve remain open;defaults unchanged.
[Actual evidence,original local failures and repair](Q8-WEIGHT-HINT-MODEL-ROUTE-R864.md).

## 2026-11-07 — R863 shared Q8 model link and31actual CTests pass

Actual imported-object link of bench/server/captured clients passes with all39
selected images unchanged plus the exact hinted image. No numerical/executor
recompile,model request,newPP/TG or default change. R862real C17 normal/sanitizer
controls pass;the original ptrace-limited LSan failure and unchanged-executable
recovery remain preserved. All870R863hashes and external retirement verify.
Runtime route/graph evidence and canonical context sweep remain open;these
R757-based screen clients do not deploy later HTTP fixes or replace the current
server.[Exact link/ABI/key evidence and remaining scope](Q8-WEIGHT-HINT-MODEL-LINK-R863.md).

## 2026-11-07 — R861 Q8 weight hints qualify; both reached shapes improve

Actual R858 numerical compilation and R860 reused-object link pass complete
machine/IR/loaded-image checks and15 CTests. R861 passes103full output pairs,
76FP64 witnesses,168timed-array checks,graphs and exact saved CPU replay.
K2560/M16384 latency190.164766→189.735030us(-0.225981%);M13312
155.436618→154.522060us(-0.588380%). Every12/12 measured pair improves in
both balanced orders. Retain both small gains for semantic common-core
ordinary-AR integration and canonical model comparison;R757/MTP unchanged.
Original R858/R859 build/auditor failures remain nonzero;32R861hashes and two
external retirement scans verify. [Actual result and remaining gates](Q8-WEIGHT-HINT-OPERATOR-R861.md).

## 2026-11-07 — R857 paired HC qualifies numerically, regresses latency

Actual R854 HIP build/six CTests and complete native/candidate machine audit
pass. R856 links and passes the real-reader CTest; its post-build compiler-class
checker failure remains failed, with corrected saved-artifact review and no
rebuild. R857 passes120complete pairs,216FP64 witnesses, guards, changed graphs
and loaded-image custody. All33hashes and external retirement/full CPU replay
verify. Operator0.726871524to0.795611647ms (+9.456984%latency),0/12improving
pairs and both orders slower. Native retained; no model benchmark or default
change. Q8 cache hints remain the next already-prepared hypothesis.
[Actual scope, original failures, all samples and remaining work](HC-DOWN-PANEL-PAIR-OPERATOR-R857.md).

## 2026-11-07 — R848 original Mini completed and independently retired

Original nothink/embedded-MTP Mini completes19/19 tasks:12PASS,5native reward0
results and2context-budget exceptions. All790 collected artifact hashes verify;
independent evidence review and two external retirement scans pass. Release is
09:02:42UTC. No task/harness/sampling/server patch or retry occurs. Reasoning
tokens remain0;252257MTPdrafts and233668accepts are recorded across tasks.

Overfull-hbox fails the native allowed-synonym check (`natures` to `traits`);
mteb-retrieve submits HumanEval instead of the expected MTEB line. These are
original verifier failures, not established kernel/KV/MTP causes. Exact task
times and application PP/TG are retained separately from canonical benchmarks.
[Complete results, anomalies and retirement receipts](MINI-NOTHINK-MTP-R848.md).
HC/Q8 candidates remain private and unqualified on device; this Mini result
does not promote them or grant another GPU window.

## 2026-11-07 — R848 extract-elf verifier FAIL; OpenSSL PASS

Extract-elf ends in1710.314272s,reward0,no exception. Its script exists and
reaches the native output comparison;reported coverage0% is below75% required.
Six native files hash-verify. Full126turn trajectory recounts100identical
consecutive turns,all with linked observations and tolerated JSON-prefix
warnings;119turns mention that warning. The agent then submits a flat raw-file
JS interpretation,which is not executed by this review. Root cause in LIE is
unproven. OpenSSL passes in131.984872s. At08:48:30UTC task18is live:
17/19terminal,12PASS,3reward0,2context exceptions. No new GPU scope or patch.
[Original results,full recount and remaining scope](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 live extract-elf repeats; original JSON warning observed

At08:30:19UTC live runner16 has54consecutive identical agent turns out of75.
The same filesystem search returns to the prompt without new output; all54
turns have nonempty observations. Native output records tolerated extra text
before JSON, while the command is parsed/executed. No task verdict, native
tool-ID, cache, kernel, MTP or sampling cause is inferred. No live patch/retry,
new inference or GPU scope. Bounded snapshot and compact source/hash receipt
retained. [Exact live scope and evidence](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 three more PASS; Cython task/API times separated

Scheduler, git webserver and Cython pass in1060.362298/262.357497/2026.813321s.
Three Cython originals hash-verify; its 40 recorded API calls occupy258.274767s
of1959.107640s in the native agent phase. The computed remainder is unassigned
outside those measured successful calls, not a GPU-idle or harness-defect claim.
Requested command waits total1546.7s; they are not actual command wall times.
The read-only timing-source/artifact review exits0, with no task/model execution
or harness change. At08:18:30UTC task16extract-elf is live:15/19terminal,
11PASS,2reward0,2context exceptions. No new GPU scope or speed claim.
[Exact timing scopes and remaining work](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 SQLite PASS; SPARQL expected-country mismatch

SQLite passes in 321.186248 s. SPARQL ends in 345.245374 s, reward0, no exception:
file/query execution pass; the expected-country comparison fails. The recorded
query filters the aggregated country to EU codes, omitting expected US/CH.
Six original artifacts and a corrected read-only review verify; the original
local reader failure/source/exit are retained. No exact repeated adjacent turns
occur in 14 agent turns; this is not a blanket semantic-loop or engine-quality
verdict. All 581 dependency warnings remain original; no query/harness/server
patch or retry. At 07:21:43 UTC task13 is live: 12/19 terminal, 8 PASS,
2 reward0, 2 context exceptions.
[Native failure,counters,remaining scope](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 mailman terminal: second native context exception

Mailman ends after3632.146483s with reward{},BadRequestError/context_budget_exceeded.
Three original artifacts hash-verify; full trajectory independently recounts
288identical consecutive turns, all with nonempty combined batch output.
The actual SDK400payload matches the first task exactly; the local525639a18
HTTP correction covers that response but is not deployed in the frozen Mini.
No client-recovery, loop-cause or task-quality success is claimed. At07:08:58UTC
task11sqlite-with-gcov is live:10/19terminal,7PASS,one reward0,two exceptions.
No new GPU/build scope;HC qualification follows release.
[Native result, counters and remaining uncertainty](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 mailman repeats with recorded batch output

Bounded native read at06:38:00UTC verifies live runner10 and152identical
consecutive message/complete-command turns. Each two-command batch has a
nonempty combined terminal observation. The pinned original Harbor source
generates trajectory call IDs after execution and intentionally combines batch
output; absent individual ID links are not missing-output evidence. Local
independent recount confirms the saved first task's230exact repeated turns.
No native tool-ID, cache, kernel, MTP or sampling root cause is established.
The original suite stays unchanged,9/19terminal;HC actual build still follows
full release. [Observed metrics, source interpretation and evidence](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R848 headless verifier FAIL; original suite continues

At06:06:16UTC nine tasks are terminal: seven PASS, one headless reward0 and the
first context exception. Headless passes six of seven internal checks; its
background HTTP server connection is refused. The generated method uses the
prompt timeout for wait_sec; early readiness return is a supported hypothesis,
not a proven upstream/kernel cause. Exact native files and CPU AST-only review
are retained; no task/harness/solution patch or retry. Task10 is active under
the same keeper/server. [Original failure, scope and evidence](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R853 Q8 full-machine gate and original tensor costs checked

Actual selected CU function1032bytes/175packets/36used and40reservedVGPR is
rechecked,61audit faults and11cost-record faults refused. Original36SSM/12QKV
groups reconcile192actual saved calls. The isolated recipe now requires a pinned
control and full-machine audit;actual HIP/CMake/CTest and candidate GPU numerics/
timing remain unrun. Weight/time ratios are logical proxies,not DRAM or ceilings.
No selected kernel,Mini or MTP change. HC actual build remains first after Mini.
[Detailed remaining gates and evidence](Q8-WEIGHT-HINT-MACHINE-GATE-R853.md).

## 2026-11-07 — R848 first original task: context exception; local HTTP fix checked

Two of19tasks are terminal: first original reward{}, BadRequestError after7411.0307s;
second fix-ocaml-gc PASS/reward1 after1545.588259s;task3 is active.
Full first-task native trajectory retains230identical consecutive
message/tool turns. The actual SDK context error is generic and bypasses the
installed client's context recovery. The local C17 serializer now exposes the
recognized context code/message;16normal/sanitized actual serializations and
unchanged saved client predicates pass. No harness patch or live server change,
full recovery/quality claim, new benchmark or kernel promotion.
[Native result, evidence and remaining verification](MINI-NOTHINK-MTP-R848.md).

## 2026-11-07 — R852 weight hints: selected-CU control wiring and reader pass

Seven reversible client edits preserve the original operand/oracle/graph/timing
body. Actual composed dispatch sections compile/run normal+ASan/UBSan/LSan1;
24 source/role controls refuse. Five reader tests and33 adversaries pass with
explicit artificial CPU operands/modules. New scope rejects the stale WGP
control. Actual HIP build/link, CTest, GPU arrays/images and timing remain open;
no normal default or Mini change. [Detailed checklist](Q8-WEIGHT-HINT-SELECTED-CONTROL-R852.md).

## 2026-11-07 — R851 private weight hints: local CPU/codegen checks only

Eight real C17/C++20 normal/sanitized transport binaries, two actual shared
entry recorders, reversible native composition and local gfx1151 load-only
sentinels pass. Original LLVM/frontend failures are retained. Full HIP build,
GPU arrays, graph/image custody and timing remain open; no model/default gain.
[Exact scope and remaining checklist](Q8-WEIGHT-HINT-PREPARATION-R851.md).
The owner-requested [original Mini R848](MINI-NOTHINK-MTP-R848.md) remains the
sole live .157 scope, no-thinking and embedded MTP verified. Its saved build
and original harness remain unchanged; the partial task result is above.

## 2026-11-07 — R838 actual indexer arrays/graphs/images pass;256K component positive

One saved GPU command and independent full-array review exit0:39operand
records/78full/672timed array comparisons,three changed-input replays and all
three actual loaded images verify.56timing pairs retained across8K/32K/128K/
256K. Complete score+mark latency deltas:+0.8261%,+0.5801%,+0.1441%,-0.6511%.
Only256Kis lower latency in both order strata,10/12pairs favorable. Keep that
small component positive for a separate C17/model gate;no global default or
model PP/AR claim.34hashes and two external retirement scans pass.
[All timings,current checklist](INDEXER-WORD-OPERATOR-R838.md).

## 2026-11-07 — R837 actual complete indexer client/7CTest/full-image audit pass

Exact three numerical objects imported,zero numerical rebuild,22actual host/
fixture/test compile records,seven actual CTests and independent complete-image/
function replay pass.655hashes and two external retirement scans verify.
R834/R835CXX-platform/O3-recorder failures preserved;R836O3+ASan/UBSan/LSan
passes. Saved client is ready for full GPU arrays/graphs/loaded images and
balanced four-depth score+mark timing;no speed claim or model default change.
[Actual result and remaining checklist](INDEXER-WORD-CLIENT-LINK-R837.md).

## 2026-11-06 — R833 common scorer/two-mark qualifier host wiring passes

Four actual CPU binaries normal+ASan/UBSan/LSan1,14commands,source-bound
unchanged host entries and C17owner pass. Graph checker rejects1109mutations
per mode;reviewer rejects577transcript defects. Complete-array four-depth GPU
composition and exact imported-object link recipe prepared;actual ROCm link,
GPU arrays/loaded images/timing remain open. R757 still selected,no speed
claim. [Detailed current checklist](INDEXER-WORD-LAUNCH-AND-GRAPH-R833.md).

## 2026-11-06 — R830 actual2HIP/7CTest;R832 complete offline static audit passes

Original objcopy/descriptor-policy failures preserved. Exact compiled objects
reused;native sentinel machine bytes exact,full ABI/numerical controls checked,
45VGPR/32SGPR/17456LDS/no scratch unchanged. Candidate static atomicOR2to0,
barriers13unchanged,code+256bytes;no dynamic speed claim.109hashes/external
retirement pass. Full GPU arrays/graphs/score+mark timing remain open.
[Actual build,current checklist and field-spec reference](INDEXER-WORD-ACTUAL-BUILD-R832.md).

## 2026-11-06 — R822 actual full2K..256K Q8 test complete;AR regresses

All768samples/512measured frontiers,full outputs,CU0/228routes,148hashes,
remote review/exact CPU replay and two external scans pass. AR26.626241to
26.590717(-0.133417%),both orders negative;0/128contexts positive in both.
PP guard-0.019400%. NativeR757 retained,no fitted selector or repeated model
test;component positives remain recorded. [Complete128-row table](Q8-COMPATIBLE-MODEL256K-R822.md).

## 2026-11-06 — R828/R829 complete private indexer build-method controls

Eight CPU methods pass:complete80-field ABI mutations,448/438protected descriptor
bits,source-bound native sentinel and strict byte/source/count/flag/CTest receipt
intake. Original fixture failure1 retained. Actual HIP build,seven CTests,
device numerics,graphs and score-plus-mark timing remain unexecuted. No new
GPU scope or normal default. [Checklist](INDEXER-WORD-BUILD-METHOD-R829.md).

## 2026-11-06 — R827 actual C17/source-bound enqueue normal and sanitizer pass

41accepted/32refused bindings per mode,4wrong entry bodies rejected with exit7,
5malformed reuse controls with exit1. Exact R826 HIP numerical source retained;
no local CTest,HIP compile or device/model qualification claimed. Existing
R822 benchmark continues unchanged. [Report](INDEXER-WORD-ENTRY-CONTRACT-R827.md).

## 2026-11-06 — R824–R826 private indexer word-publication CPU block

C17normal+ASan/UBSan/LSan1 andC++20header pass;full native ELF-extent ISA audited. Integer helper preserves stable ties and full mask tails;three reversible private source edits. R824 optional-reader/R825 padding-fixture failures preserved. Actual HIP compile/arrays/graphs/full-operator timings remain unexecuted. [Report](INDEXER-WORD-MARK-PREPARATION-R826.md).


## 2026-11-06 — R823 CPU selected-context audit; R822 GPU benchmark continues

All128 current R757 chunks/57names/213756calls and complete signed context deltas verify. Logical source budgets are distinguished from DRAM traffic. The stale R780 pending-normal summary is corrected to actual R785 mixed PP;no earlier positive or original failure is erased. R822 remains the only active GPU scope. [Report](SELECTED-PREFILL-CONTEXT-COSTS-R823.md).


## 2026-11-06 — R822 model diagnostics pass; 2K..256K test in progress

Both original-model8K/TG4 diagnostic reviews pass with228actual selective-CU launches;full warmups/fourABBA pending. No new unprofiled rate or normal selection yet. [Details](Q8-COMPATIBLE-MODEL256K-R822.md).


## 2026-11-06 — R819 real ABI failure,R821 compatible links/13CTest pass

R819 passes12CTest but the old batch object cannot resolve its original Moe
signature. R820 adds default-false compatibility overloads,old-signature consumer
link/refusal tests and an exact old strong-symbol superset gate. R821 actually
compiles/links all six clients;13CTest and independent source/header/ABI/member/
full40-image checks pass.7735hashes/two external scans pass;CPU/GPU65.75/40C.
No numerical GPU compilation or model/speed claim. R757/MTP selection remains.
[Complete evidence,failure preservation and remaining model gate](Q8-COMPATIBLE-MODEL-BUILD-R821.md).

## 2026-11-06 — R817 model gate catches unused variant;R818 source repair

Actual control diagnostic0,candidate captured-client1;zero CU launches and
missing loaded CU image. Three CU-admitted host roles execute native because
their caller chains omit the ordinary-AR flag. No warmup/ABBA or speed result.
50hashes,two external scans/strong/release pass. Local private source/header
repair forwards all six caller boundaries. Nine unit tests and five actual
normal plus five sanitized source-expression programs validate success and
intentional refusal,including reproduction of all six old lost flags. The
leaves are mocked;complete new model compilation/GPU selection remain open.
[Actual failed scope](Q8-SELECTIVE-MODEL-R817.md),[repair and exact next gates](Q8-ORDINARY-CALLER-PROPAGATION-R818.md).

## 2026-11-06 — R816 actual paired model link and10/10CTest pass

Control/candidate bench,server and captured clients all link. Four C17,one
host-only HIP and four full executor/adapter compiles;zero numerical GPU
rebuilds. All40complete expected images per client,actual key/address/refusal
checks,normal/sanitizer owner and original graph/matrix tests pass independent
review.7644hashes/two external scans pass,remote CPU/GPU66.375/40C.
No model inference or new PP/TG yet;normalR757/MTP selection unchanged.
Next model witness must cover eager andcapture(TG4),then matched corpus-walk
warmup/ABBA rates. [Build/closure and exact pending gates](Q8-SELECTIVE-MODEL-BUILD-R816.md).

## 2026-11-06 — R815 shared-C17 Q8 context and selective caller controls pass

Actual saved model catalogs reach all three original-Q8 roles for the four
favorable R806 cells. Real C17 normal/ASan/UBSan/LSan checks,4800policy and
256observer cases per readiness process,nested/thread/fault scopes and the
unchanged5120-run graph-order oracle per mode pass. Five reversible caller
composition methods pass. Peak75.375C<98C;no per-op HIP capture query.
No CTest/HIP build/new GPU/model measurement or promotion yet. Next exact
numerical object/key linkage,then actual route and matched model comparison.
[Full source/host evidence and checklist](Q8-SELECTIVE-CORE-CONTEXT-R815.md).

## 2026-11-06 — R814 actual SSM GPU test: parity passes,no isolated speed gain

Complete22array pairs/44FP64 witnesses/three changed-input graphs/48timed
array checks and exact loaded images pass;31hashes,external retirement and
complete local CPU replay agree. Native4.596427ms,candidate4.600020ms(+0.0782%).
All three native-first pairs favor candidate,all three candidate-first pairs
favor native. Preserve all samples;no context cutoff,minimum gain veto,model
speed claim or promotion. R813host link reused exact numerical objects and
passed one new CTest/1021hashes. Next close actual caller/format/route eligibility
and shared-C17/capture-context binding for the four positive R806 Q8 cells.
[Exact timings,limits and closure](SSM-EPILOGUE-VECTOR-OPERATOR-R814.md).

## 2026-11-06 — R812 SSM HIP/static gates pass; actual GPU comparison remains

Two private HIP objects,four actual CTests and independent full image/function/
ABI/descriptor audit pass. Extraction control matches native;candidate code
19936to10316bytes,VGPR211/LDS48KiB/no-spill retained,SGPR23to24. Static exp/rcp
packets128to32do not mean less dynamic math. All734hashes and two external
retirement scans pass. Complete qualifier source retains numerical/timing/
graph helpers and passes four local checker methods;it still needs linking,
actual full GPU outputs/FP64/graphs/loaded images and matched operator timing.
[Results and explicit checklist](SSM-EPILOGUE-VECTOR-PREPARATION-R811.md).

## 2026-11-06 — SSM vector epilogue R811 prepared; no new GPU timing

Selected native SSM image/ISA/source binding passes for the actual
149.622449ms/chunk2048 leaf. One private reversible loop-unroll change preserves
the matrix,convolution and numerical formats. Real C17/C++20 enqueue normal
and ASan/UBSan/LSan checks,source-composition tests and438forbidden descriptor
bit controls pass. Actual HIP,complete GPU arrays/graphs/images and timing
are still open;R810 is the latest released runtime,normalR757 unchanged.
[Complete checklist,prices and retained failures](SSM-EPILOGUE-VECTOR-PREPARATION-R811.md).

## 2026-11-06 — Q2 feature64 GPU R810 passes correctness,regresses both loads

Saved R809 qualifier executes without a rebuild. All33complete array pairs
(1,903,382,658bytes per arm),1056encoded FP64 witnesses,three changed-input
graph replays,twelve borrowed arguments per arm,per-arm geometry and exact
complete loaded images pass. Remote review/client/driver0,37artifact hashes,
independent complete local CPU replay and two external retirement scans agree.

Complete consumer timings:balanced512expert load2.927596to2.997253ms
(+2.379329%latency);skewed512expert load2.938072to3.015013ms(+2.618753%).
Every measured pair loses:0/6faster in each load,both orders slower. All16
samples,including declared warmups,remain. Keep nativeBM128;no production
selection or normal-model PP/TG test for this losing variant. Reduced LDS
alone did not improve either measured envelope;actual hardware cause remains
unisolated. No new precision narrowing or model-quality claim.

Next source target is the current dense-F16 SSM prefill leaf,149.622449ms/chunk
in the existing R802 trace. Preserve the four small positive R806 Q8 cells.
The old BM256/512expert/model negatives are already recorded;do not repeat
that unchanged alternative as a new hypothesis.
[Complete result,all samples and closure](Q2-FEATURE64-OPERATOR-R810.md).

## 2026-11-06 — Q2 feature64 actual build/static/client gates complete

R808 compiles both private HIP objects and passes8actual CPU CTests,including
ASan/UBSan/LSan. The unlinked BM128 extraction sentinel has exact native
instruction bytes,descriptor and metadata apart from its validated address/name.
R809 reuses those objects,builds only3host objects and links the qualifier with
native and BM64 images only. Independent review,1008collected hashes and two
external retirement scans pass. Additional local saved-image audit verifies
all numerical/execution descriptor controls,with413refusal controls.

Measured static resources change VGPR96to103,SGPR38to40,LDS18560to12416,
no scratch/spills;instruction bytes15056to15496. Less LDS is not a speed claim.
The original numerical expressions and native control remain;no model/default
change or GPU numerical/timing result. R807 unused-field warning failure and
R808 host CMake grouping failure remain preserved. Next:one saved-client GPU
array/FP64/graph/loaded-image/operator scope,without numerical recompilation.
[Build evidence and open device gates](Q2-FEATURE64-PREPARATION-R803.md).

## 2026-11-06 — Q8 R806 device qualification complete; selective gains retained

GPU client/review/driver0;90reference pairs,204408FP64rows,594full output pairs,
21graphs/27changed-input replays and actual loaded native/CU images pass. All
29hashes,independent local CPU replay and external retirement agree.168timing
rows remain:large cells regress up to4.1835%graph latency,while graph M512/K2560
improves0.8492%,graph M2560/K640 improves0.1714%,and M128/K2560 improves0.0627%
eager/0.0737%graph. All four gains have favorable means in both order strata.
They are retained despite their small size;spread/current-model gates remain.
No global CU or model promotion. Next larger prepared family is Q2 feature64
prefill;Q8 selective shared-C17/capture-context/model gates remain explicit.
[All twelve cells,raw timing scope and evidence](Q8-GENERIC-CU-OPERATOR-PREPARATION-R795.md).


## 2026-11-06 — Q8 R805 actual HIP build and 16 CTests pass

Strict-standard generation is corrected without changing guard/kernel/native
control bytes. Both private HIP objects,13build commands,16/16actual CTests,
full native/WGP/CU instruction/descriptor/resource comparison and independent
build review pass. The linked qualifier contains native and CU images only.
All243hashes and external retirement verify;CPUpeak68.875C<100C. Model remains
unchanged. This closes build/static/host gates,not GPU arrays,loaded modules,
graphs or speed. NormalR757 stays selected;next is fresh R806 operator scope
using this saved binary,no unchanged rebuild.
[Actual build evidence and remaining gates](Q8-GENERIC-CU-BUILD-METHOD-R801.md).


## 2026-11-06 — Q8 real build refusal retained; strict-standard retry prepared

R801 fresh freeze/live admission pass and actual CMake configure exits0. Its
strict compiler guard refuses the extra `-std=gnu++20` before HIP compilation.
All122artifacts and independent external retirement verify;build remains exit1.
R805 sets private HIP extensions OFF,without changing numeric sources,native
object or guard. Complete new capsule and three CPU checks pass,including48
transport refusals and conditional actual-command replay. No new GPU numerical
result or performance claim. Fresh freeze/admission/build/qualification remains.
[Build method,exact failure and retry boundary](Q8-GENERIC-CU-BUILD-METHOD-R801.md).


## 2026-11-06 — final original Mini R792: 11/19 PASS, retired

All 19 tasks complete: 11 original passes, three exceptions and five reward0
outcomes without exception. Thinking OFF, embedded MTP ON, original Harbor
unchanged. Strong/release/external retirement and 795 collected hashes verify.
Task loops, malformed-output and constraint failures are preserved. Cache-on
application aggregates 836.739 PP / 50.145 TG tok/s are separate from canonical
performance tests. No next GPU scope has started.
[Complete table, times, exceptions and closure](MINI-NOTHINK-MTP-R792.md).


## 2026-11-06 — Mini task18 terminal; API preset difference reproduced on CPU

At15:05:40UTC Mini advances to last taskmteb-retrieve:18/19terminal,10passes.
Overfull-hbox reward0/no exception,5399.841410s:original verifier3pass/1fail
for a forbidden synonym substitution. Final111agentturns expose81real JSON
errors,reproduced offline,and65consecutive identical responses,followed by
eventual completion. Full suite/release pending;existing monitor54013live.

Eight actual CPU cases using the retained LIE parser and official Gufo preset
show different omitted/null defaults in6cases;the2fully explicit matched
cases agree. No effective native Mini HTTP sampling or causal explanation is
claimed. Explicit random-policy controls are respected in the CPU path. No
production/harness/kernel/default change. Final batch4.290s,peak70.375C;
six local preparation failures retained,not counted as model tests.
[Actual scope,table,grader diagnosis and evidence](MINI-NOTHINK-MTP-R792.md).

## 2026-11-06 — original Mini terminal collection monitor started

Local tool54013/PID2772621/start19893568 is actually running,observing the
same original keeper/server/runner18 from14:26:17UTC. Its single-purpose CPU
sequence waits for real release/absent original identities,then invokes the
existing independently gated collector and original-result summary. Source
pins/thermal guard retained;no workload restart or new GPU/build scope. The
six-hour local observation limit is not a Mini deadline. Actual collection
and final score remain pending. [Monitor and scope](MINI-NOTHINK-MTP-R792.md).

## 2026-11-06 — Mini native recording lag explained, original test unchanged

At14:16:03UTC the same Mini keeper/server/task18runner remain live:17/19
terminal,10passes,45report-only repetition episodes. The14:09native snapshot
has18distinct saved turns/47calls through13:23:52,followed in the trial log
by28missing-JSON warnings and three length-limit messages. Frozen agent
source appends parser-error turns in memory but continues before its normal
disk dump. Thus the saved trajectory is an incomplete active-history snapshot;
generation did not stop merely because that file stopped changing.
Installed parser source is separately read/identified,no patch. No raw invalid
response reconstruction or model/MTP/cache/kernel causal claim. Original Mini
continues;actual Q8build/device work still waits for its verified release.
[Source identities,actual analysis and final collection requirement](MINI-NOTHINK-MTP-R792.md).

## 2026-11-06 — Mini R792 continues; R804 independent Q2 reader prepared

At14:01:27UTC Mini remains17/19terminal,10passes,overfull-hbox active. Same
original keeper/server;thinking off,MTP on. Repetition counter21,20new during
task18;normal-stop repeated answer also retained. No cause or final verdict.
No additional .157stage/build/GPU work. [Mini evidence](MINI-NOTHINK-MTP-R792.md).

R804 exact per-arm geometry checks pass63new and76inherited CPU refusals;
four test programs exit0. Full-array/FP64/argument/timing helpers remain exact,
including rejection of same-total-thread wrong shapes. Missing-array evidence
cannot qualify the GPU reader. Existing cached NumPy resolves an explicitly
retained import failure without installation. Batch1.216s,peak61.875C;no local
CMake/CTest,HIP/device/performance result. [Actual checks and remaining gates](Q2-FEATURE64-PREPARATION-R803.md).

## 2026-11-06 — original Mini:17terminal tasks and new repetition evidence

At13:33:56UTC,17/19original tasks have terminal receipts,10pass. Build-cython
andopenssl pass;extract-elf reward0/no exception. Overfull-hbox is active,
followed bymteb-retrieve. Same original keeper/server;no restart or GPU overlap.
Task18before/active snapshots show two new report-only token-repetition
episodes:job960period29/557repetitions reaches16384length cap;job961period30/
483repetitions remains active. No task verdict or MTP/cache/template/kernel
cause is inferred. All settings and original harness remain unchanged.
[Actual timings,scope and evidence](MINI-NOTHINK-MTP-R792.md).
This is verified waiting/quality observation,not a new optimization speed result.

## 2026-11-06 — R803 private four-wave Q2 source and CPU checks

Private BM64/block128 Q2-down instance preserves original encoding,rounding and
ordered WMMA. Source LDS18560to12416bytes;full-descriptor activation requests
double,so no speedup or occupancy claim. Normal/sanitized C17 tests cover29
refusals,51200weight-address pairs and122880output owners each. Three source
composition methods and actual C++20 host-client compilation pass. No HIP
compile,device arrays or timing;native product/selector remains unchanged.
Four CPU preparation failures retained;final batch2.226s,peak63.625C.
[Source tradeoff,actual checks and remaining gates](Q2-FEATURE64-PREPARATION-R803.md).

Mini at12:58:23UTC:14/19terminal tasks,8passes. LLM batching scheduler passes;
configure-git-webserver reward0/no exception. Build-cython-ext is active.
Same keeper/server;no restart or overlapping GPU/build window.

## 2026-11-06 — R802 current-control prefill source reconciliation

Actual local replay of the closed R785 control CSV matches all128chunks,
57names,213756calls,complete geometry/count/duration and signed interval maps.
The exact control is R757; original R785 full-review/driver failure1 remains
preserved separately from its successful case and corrected CPU reviews.
The old live priority pointer referred to R406/R407; it now points to this
source-bound intake. Historical R629/R669/R759 records remain unchanged.
Top four families cover87.3220%; no new throughput, GPU run or kernel change.
Local analysis exit0,peak63.25C. [Complete table and scope](SELECTED-PREFILL-SOURCE-R802.md).

Original Mini at12:31:10UTC:12/19terminal tasks,7passes. Mailman and SQLite
pass; sparql-university reward0/no exception. Task13,
llm-inference-batching-scheduler,is active. Same keeper/server;no restart.

## 2026-11-06 — R801 owned Q8 build method prepared

Exact 18 lifecycle helpers reused; separate artifact reviewer and Mini-to-build
transition gate prepared. Five final CPU test programs pass:48scope/transport,
17command/log,19synthetic closure and11archive refusals, real own-group retirement and
standalone failure exits on missing build/closure evidence. No actual positive
HIP-build review or new admission is claimed. Peak70C<98C.
[Scope, actual controls and remaining execution](Q8-GENERIC-CU-BUILD-METHOD-R801.md).

Mini keeper/server/runner10live12:05:44UTC:9/19terminal tasks,5passes.
Regex-log passes;headless-terminal verifier timeout;mailman active. No restart.

## 2026-11-06 — R800 bounded Q8 build capsule verified locally

Final 78-file capsule passes actual unpack/readback, five CPU driver methods and
nine altered-input refusals. Four real host C++ objects and two C17 objects
compile; ten native C17 imports resolve. Instrumented objects are not sanitizer
runtime execution. Driver prepares two private numerical compiles and native/CU
link, excluding the WGP sentinel. No actual CMake/HIP/link/device/timing result;
no selected-control rebuild or promotion. Initial mistaken host-ELF scan exit1
is preserved and corrected; no weakening of the device parser. Peak77.5C<98C.
[Package, actual checks and next gates](Q8-GENERIC-CU-BUILD-PREPARATION-R800.md).

Mini remains live at11:38:09UTC,runner8:7/19terminal tasks,4passes.
Cobol-modernization reward0/no exception;regex-log active. No restart or overlap.

## 2026-11-06 — R799 extraction-neutrality audit prepared

Four CPU programs and the source-composition check pass. Native function and
descriptor reader, full metadata comparison, original object/image binding
and two-role compiler guards reject retained mutations. The exact native
control is not rebuilt; WGP sentinel and CU numerical compiles remain planned.
The component recipe now requires their static audit before importing the
native/CU objects; sentinel stays outside the executable source list.
No new GPU scope, model promotion or speed claim. Local peak 76.875 C <98 C.
The initial missing-argument exit2 is retained; corrected batches exit0.
[Actual checks and remaining gates](Q8-EXTRACTION-NEUTRALITY-R799.md).

## 2026-11-06 — original Mini R792: six terminal tasks, four passes

Read-only observation at 11:00:51 UTC verifies the original keeper/server and
runner 7 live. `pypi-server`, `nginx-request-logging`, `git-leak-recovery` and
`fix-git` pass. `break-filter-js-from-html` times out; `fix-ocaml-gc` reports
`BadRequestError: context_budget_exceeded`. Task 7, `cobol-modernization`, is
active. Thinking remains off, embedded MTP is active and reasoning tokens are
zero. The suite has not finished; no restart or harness change was made.
[Per-task times, evidence and limits](MINI-NOTHINK-MTP-R792.md).

## 2026-11-06 — R798 metadata wrapper host regression fixed

Actual original wrapper plus typed mock loader reproduces a metadata-only
capture attempt with inherited valid inputs:old-client exit-6is preserved.
The shared wrapper now calls real main once and returns its metadata result
without capture. Four actual C++20compile/link/execution cases pass across
default/failed-capture policies and normal/ASan/UBSan/LSan modes. Existing
image-role/file/lifetime/workload-exit checks stay active. ELF inspection
finds no real HSA/HIP libraries or HIPfatbin;these are host mock tests,not
device/module/numerical qualification. Final CPUpeak84.25C<98C. Four focused
CTests are defined;local CMake/CTest absent,not claimed executed.

No kernel,selected model,benchmark prompt/harness or live binary changes.
Mini R792still has1/19terminal receipt (first task reward0/timeout) and the
same live keeper/server/runner02fix-ocaml-gc at10:26:32UTC.
[Reproduction,fix and remaining scope](CAPTURE-METADATA-PREFLIGHT-R798.md).

## 2026-11-06 — R797 original native compiler command recovered

The original R372vector object equals the selected R757archive member exactly.
DWARF/compiler revision and original Ninja-v7 hash84ab2eeedae0c2a7match its
reconstructed command. Normal and sanitized CPU hash audits agree, refusing
four command changes each. Private requested16defines/12options match;15bad
build-metadata and28bad generated candidate commands are refused. The new
pre-compilation guard is a candidate object dependency in source, not yet an
executed CMake/Ninja/HIP result. One initial unit-mutator failure is retained.
No GPU scope, numerical compile, model/default change or performance result.

Original Mini R792still owns .157. At09:49:08UTC its first task has290agent
turns, including178consecutive identical normalized message/tool turns; at
09:53:13UTC the same keeper/server remain live with0/19terminal task receipts.
ThinkingOFF/MTPON;reasoning0/executor failures0/token-loop episodes1. No
restart, changed Mini settings or causal attribution from these observations.
[Original command, tests and remaining device gates](Q8-NATIVE-COMPILE-CUSTODY-R797.md).

## 2026-11-06 — R796 independent generic-Q8 reader preparation complete

Actual C17 normal/ASan/UBSan/LSan readers accept the complete CPU-generated
594pair archive,204408FP64rows and504timed pairs. Strict gzip framing and
7128header/18888output mutations per mode,42transcript mutants and nine
corrupted archives are checked. All21graphs/54nodes/33edges, eight arguments
and168AB/BA timing rows are validated; slower cells stay visible. Four actual
compilations and38retained top-level test commands pass. These are CPU reader
fixtures, not candidate GPU arrays, graphs, timing or model rates. Focused
CTests are registered but local CMake/CTest are unavailable, not claimed run.

R757 configured native vector command recovered; original executed flag
custody remains open because R757 reuses its native object. Actual HIP/link/
loaded-image/operator qualification and any normal-model selector change wait.
R757 remains selected; recovered R785 full-curve PP-0.026484% is not promoted.
Original Mini R792 alone owns .157: same keeper/server verified live09:20:37UTC,
0/19terminal receipts, thinkingOFF/MTPON. Semantic repetition and one reported
token-loop episode remain;zero executor faults is not a no-loop verdict.
[Complete evidence and remaining gates](Q8-GENERIC-CU-INDEPENDENT-REVIEW-R796.md).

## 2026-11-06 — R785 actual normal launches verified; full warmups continue

Both256K diagnostic profiles/model/case reviews exit0. Closed-review audit
checks actual1524target calls per arm,new normal372early/1152late functions,
whole loaded images,all128chunks and unchanged unrelated geometry/decode.
Instrumented target+0.959906s/other kernels+4.720733s are preserved;not PP/TG.
Control full warmup closes model/review0,863.562s;candidate warmup active.
Full unprofiled ABBA and normal artifact admission remain pending.

CPU publication preparation passes:historical128context/768sample arithmetic,
15invalid inputs/nine sign pairs,five premature publication refusals and an
independent integer-time verifier. Closed-case reader replays actual R780
cases and rejects nine rehashed last-frontier/role faults. The CPU-only finish
observer (tool94686) waits on original GPUdriver92293,then runs seven pinned
collection/replay/reconciliation/publication stages after successful closure.
No new GPU scope,normal promotion or current model rate is implied.

Decode intake also confirms corrected HC-up subwave R726 already passed
numerics but lost11.410540% operator latency,0/12faster pairs. Historical
R716/R717/R721 documents now link that actual final result;no duplicate test.
[Active normal model scope](ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785.md).

## 2026-11-06 — R785 automatic-normal full256K qualification running

Selected R757 versus source-built R784, distinct saved executables and no
private attention selector. Same canonical C1AR/noMTP PP2048/chunk2048/TG128,
128physical2K..256K frontiers, cache/reset/input/output protocol; two traces,
two full warmups and ABBA. Preparation/174scope-command/sixstage/eighttrace/
19fresh-state defect controls pass;22lifecycle helpers preserved. Both masked
preflights0,admitted04:15:05UTC supervisor278480/start133965570;independent
read-only descendant GPUclient278506/start133967526 verified. Test active,
no final modelt/s or promotion. Same bounded keeper owns retirement/release;
no second GPU window. [Frozen scope](ATTENTION-UNIFORM-KEYS-NORMAL-MODEL256K-R785.md).

## 2026-11-06 — R784 normal attention build and frontend parity qualified

Actual public CMake/HIP build passes;18/18 CTests including ASan/UBSan/LSan
and real compiler-handle interception pass. Bench/server/captured links share
39exact images:38 unrelated R757images unchanged,qualified uniform early/late
functions and descriptor resources exact. Executor,C17owner and every other
archive member stay byte-identical. Frozen review/driver exit0,7509hashes,
independent collected-data CPUaudit and two external retirement scans pass.

R783 standalone key-test missed qwen_dense.c and remains failed;16hostCTests
and actual numerical compilation passed before that error. Its7226hashes and
retirement pass. R784 adds the real dependency only to that standalone test;
no stub,production source/algorithm/precision/tolerance change. R782's earlier
include failure is also retained. Build qualification is closed;actual normal
model dispatch/performance still pending. No new PP/TG,no default selection,
no GPU/model forward in these masked scopes. NormalR757/MTPpause stay.
[Full result and exact remaining gate](ATTENTION-UNIFORM-KEYS-NORMAL-BUILD-R784.md).

## 2026-11-06 — R782 target normal build: include failure retained, correction isolated

Actual canonical source/CMake configure0;HIP compile1,missing scalar.hpp.
No CTests,normal numeric object or frontend links complete. Add only the
canonical sibling-header include directory;actual compile-database replay
resolves the headers and preserves the exact qualified body SHA. Not a new
HIP compile or speed result. All7075hashes/external retirement pass;fresh
corrected scope needed. R78114host programs remain passed in their CPU scope.
[Exact failure,correction and release](ATTENTION-UNIFORM-KEYS-NORMAL-BUILD-R782.md).

## 2026-11-06 — R781 normal-source integration: actual host tests pass

Existing shared C17 owner/ABI/caller stay unchanged;normal recipe selects the
exact qualified generated uniform-key body with a SHA guard. All14normal/
ASan/UBSan/LSan host programs pass,including actual normal entry and handle
address/null/error checks. The first sandbox LSan ptrace abort is retained;
unchanged repeat passes outside sandbox,peak65.25C<98C,GPUmasked.
Actual target CMake/CTest/HIP,three links,artifact audit and automatic-default
qualification remain;no new remote build/model scope or normal selection.
[Exact checks and remaining gates](ATTENTION-UNIFORM-KEYS-NORMAL-PREPARATION-R781.md).

## 2026-11-06 — R780 full256K model comparison closed and positive

All8commands/preflights/reviews,147hashes,exact CPUreplay,independent
publication and two external retirement scans pass. All768full output
streams agree with the fixed reference;all128contexts and signed samples stay.
PP1391.030to1397.515tok/s,+0.466166%,AB+0.877881%/BA+0.054633%.
AR26.61774to26.62234 is unchanged-dispatch guard,not a decode-kernel gain.
Existing active early/late PP envelopes also improve in both orders. Retain
the small positive for automatic normal delivery;normalR757remains selected.
2K/8K losses and unfavorable diagnostic profiles remain visible. No fitted
cutoff,gain floor,precision change or MTPoptimization. Broader target open.
[All128contexts](ATTENTION-UNIFORM-KEYS-MODEL256K-R780.md),
[existing-envelope decision](ATTENTION-UNIFORM-KEYS-MODEL256K-R780-POST-REVIEW.md).

Earlier checkpoint entries below retain their original status at publication.

## 2026-11-06 — R779 integration tested; R780 model comparison started

R780candidate-b now also passes model and independent case review0;seven of
eight commands are complete at02:37:31UTC. Final control-b is active. The
whole-curve throughput comparison and final closure remain pending.

[Current decode intake](CURRENT-DECODE-COSTS-R780.md) reuses both closed
diagnostic profiles:all36names accounted,Q8/small-dense50.5566%,HC19.0188%.
Nine accounting-defect controls pass. These are instrumented one-step costs,
not a new modelt/s measurement or a new GPU window;the CSV cap refusal remains.

The latest integration has **19/19 actual CTests**, normal and sanitizer entry
tests, three linked clients and a successful independent saved-artifact audit.
The original frozen review still records exit 1 (`KeyError('commands')`);
the separate successful audit uses the existing `commands.json`, verifies all
820 artifacts and changes no binary or original failed receipt.

The actual R780 original-model test was admitted at 01:17:29 UTC. Its saved
01:18:39 UTC observation confirms both preflights exit 0, a live supervisor
and its GPU client in the first 256K control profile. Full C1 AR/noMTP
corpus-walk, PP2048/chunk2048/TG128, all 128 frontiers 2K–256K: profiles,
full warmups, then four ABBA walks. **New model PP/TG and final review are
pending.** R777 below is already GPU-tested at operator level; R758 remains
the latest completed model curve. No new kernel axis before this model gate.

[Executed tests, retained failure and exact R780 scope](ATTENTION-UNIFORM-KEYS-MODEL-R780.md).

R780 update: both 256K model profiles and their independent case reviews now
exit 0. Actual target selection is verified: 1,524 calls/arm, 372 early and
1,152 late; other prefill/decode counts and geometry remain exact. The
candidate's instrumented target sum is 0.957 seconds higher and other kernels
4.655 seconds higher; preserve these unfavorable diagnostics. Full warmups
and unprofiled ABBA remain pending. CPU-only publication controls pass without
reading those active measurements. Instrumented intervals are not PP/TG.

The complete control warmup now passes model and independent review exit 0:
all 128 frontiers through 256K and all 128 full output streams match the fixed
reference. Candidate warmup is active; the four measured ABBA walks and final
throughput result remain pending. Warmup rates are excluded by the frozen plan.

Both complete warmups now pass: 256 full output streams (32,768 IDs) agree
with the fixed reference. OFF/ON selectors, target images and storage metadata
also verify. The first measured `control-a` is active; all four ABBA walks and
the final PP/TG result remain pending.

First measured `control-a` now completes 2K–256K with model/review exit 0;
`candidate-a` is active. A tested CPU-only observer is waiting for the existing
GPU driver, then handles collection, exact replay and independently checked
publication. It performs no new inference or promotion. Final ABBA pending.

The first measured A-pair is now complete and passes model/case review 0 in
both arms. Read-only inspection verifies all 256 full output streams against
the fixed reference, OFF/ON commands, target images and storage metadata.
One SSH connection timeout (255) is preserved; the same read-only inspection
then succeeds without restarting inference. `candidate-b` is active. The
reverse-order pair and final throughput qualification remain pending.

Static follow-up on the exact model-resident images: used VGPR decreases
219→210 early and 215→210 late. Actual descriptor VGPR request codes change
27→26 early and stay 26→26 late; all late resource words, LDS and scratch
remain equal. Late accounts for 79.5979% of parent target profile time.
This does not measure occupancy or explain timing causally. The inspection
uses installed LLVM ABI constants on CPU only; the GPU workload is unchanged.

## 2026-11-06 — R777: attention integer state actually GPU-tested

R774normal/sanitized real C17/C++20 entry tests and R77610/10CTests pass.
R777executes29full GPU pairs/176615424bit-exact values,nine changed-input
graph replays and96event/wall samples. All37hashes,exact saved full-array CPU
replay and two external retirement scans pass. R775missing include-path build
failure remains failed;R776fixes only CMake,the numerical source stays exact.

| Context | Saved-real mask,latency change | Identical mask,latency change |
|---|---:|---:|
|8K|-0.128445%|+0.297384%|
|32K|+0.161946%|+0.481077%|
|128K|-0.567565%|+0.593717%|
|256K|-0.291585%|-0.282441%|

Negative means faster. The128K real and256K identical cells improve in both
orders;8K real/256K real have opposing order signs. Every loss and warmup stays.
[All cells,orders,tests and scope](ATTENTION-UNIFORM-KEYS-R777.md),
[all96samples](ATTENTION-UNIFORM-KEYS-R777-SAMPLES.csv).

Retain the small positives for the shared-core original-model gate. No fitted
context threshold,normal default change or new model t/s claim. Next work is
the existing C17 ordinary-prefill integration and original-Q2 corpus-walk C1AR
PP2048/chunk2048/TG128 through256K,before another kernel axis. NormalR757 stays
selected;R758 remains the latest model throughput;MTPoptimization stays paused.

## 2026-11-06 — Latest SSM candidate now GPU-tested: R773

| Experiment | Tests actually executed | Measured result | Decision |
|---|---|---|---|
| SSM K32 stage R770–R773 | Normal/sanitized C17/C++20;8/8 CTests/HIP/full ISA/ABI;22 full GPU array pairs,44 FP64 witnesses,three changed graphs,48 timed arrays;31 hashes/exact saved CPU replay/two scans | 4.572073300 to5.503149139 ms/call,latency+20.364412%;all6pairs slower | Private OFF |
| HC F32 coefficient addressing R769 | 10/10 CTests;96 full GPU pairs,737856 FP64 values,three graphs;30 hashes/replay/retirement | 1.702920576 to1.718016823 ms/call,+0.886492%latency | Private OFF |
| HC unroll4 R764 | 10 CTests;120 full GPU pairs,216 FP64 witnesses,three graphs;33 hashes/replay/retirement | 0.718534867 to0.727771859 ms/call,+1.285531%latency | Private OFF |
| Normal Q8 CU delivery R758 | Actual original-Q2 corpus-walk2K..256K,C1 AR PP2048/chunk2048/TG128,full ABBA/review/148 hashes/replay/retirement | Aggregate AR+0.204746%;PPguard+0.020592%with opposite order signs | Normal R757 selected;R718 control retained |

These are executed tests. The first three rows measure complete operators in
milliseconds;they supply no new model tok/s. Since each candidate is slower,
no unchanged full-model rerun or default change follows. MTP stays paused.

[All SSM correctness checks and every timing pair](SSM-STAGE32-COMPONENT-R773.md),
[SSM timing CSV](SSM-STAGE32-COMPONENT-R773.csv).
R771's failed whole-function count assumption is preserved;R772 checks the
actual repeated loop plus peeled final panel and passes all eight CTests.
The numerical function is unchanged between those attempts.

Latest actual model throughput remains [R758,all128contexts](Q8-CU-NORMAL-MODEL256K-R758.md):

| Context | PP tok/s | AR tok/s |
|---|---:|---:|
| 2K |1710.443|27.80659|
| 8K |1571.764|27.80374|
| 128K |1386.654|26.65322|
| 256K |1286.687|25.45300|

## 2026-11-06 — Latest HC experiment actually tested on GPU: R769

| Experiment | Executed checks | Actual measurement | Decision |
|---|---|---|---|
| R765/R766/R768 F32 coefficient addressing, GPU R769 |10/10 CTests, exact current control and linked image;96 full GPU output pairs,737,856 FP64 witness values,three changed-input graphs;30/30 hashes and exact saved CPU replay|1.702920576 to1.718016823ms/call: latency+0.886492%;all6pairs slower|Private OFF;no unchanged model rerun|
| HC unroll4 R764 |120 full GPU pairs,216 FP64 witnesses,guards/graphs and saved CPU replay|Latency+1.285531%|Private OFF|
| Normal Q8 R758 |Original-model C1 AR PP2048/chunk2048/TG128,full2K..256K ABBA;8commands,148hashes,exact replay|AR26.570994 to26.625397tok/s(+0.204746%);PP1396.401189 to1396.688741(+0.020592%,opposing order signs)|Normal R757 selected locally|

R769 is an executed GPU correctness/timing test, not only source preparation.
It supplies no new model t/s. The R767 host include-order failure is retained;
R768 corrects only the fixture include order and links the same R766 numerical
object without recompiling it. Original F32 values and precision remain.
[All R769 checks and eight timing pairs](HC-NEXT-WEIGHTS-COMPONENT-R769.md).

The latest actual model t/s remain the full [R758 curve](Q8-CU-NORMAL-MODEL256K-R758.md).
All new windows are closed, released and externally checked. MTP stays paused.
Entries below describe the state at their publication time.

## 2026-11-05 — Latest experiments now have actual GPU/model results

| Experiment | Actually executed | Measured result | Disposition |
|---|---|---|---|
| R757/R758 automatic normal Q8 CU |26CTests,8original-model commands,full2K..256K ABBA,148hashes,exact CPUreplay|AR26.570994to26.625397tok/s(+0.204746%);PP1396.401189to1396.688741(+0.020592%)|NormalR757 selected locally;R718 retained|
| R760/R761 HC unroll4, built R762/R763 and tested R764 |10CTests,HIP/full-function audit,120GPU array pairs,216FP64 witnesses,33hashes,exact saved CPUreplay|0.718534867to0.727771859ms/call(+1.285531% latency);2/12pairs faster,both orders slower|PrivateOFF;no model throughput claim|
| R759 attribution |All57current names/213756calls per trace,exact signed ledger|No new speed measurement|Analysis only|

R758 whole-curve AR orders are+0.116921%/+0.292556%. PP orders are
-0.182139%/+0.223729%;the initial negative PP pair is retained,not hidden.
All128ARcontext means improve. Selection is an internal artifact choice after
actual normal-path qualification,not deployment or a new serving/quality test.
[Complete model curve and all768samples](Q8-CU-NORMAL-MODEL256K-R758.md).
[Separate normal artifact receipt](Q8-CU-NORMAL-MODEL256K-R758-ADMISSION.md).

R762's missing reader temporary directory and R763's disassembly-header pathname
comparison failure are retained. All10R763CTests pass;the independent saved CPU
audit proves exact instructions/metadata/images after one header-path correction.
R764's GPU workload and frozen numerical review exit0;the collector's stale reader
filename is corrected only for saved CPUreplay,without another GPUlaunch.
[Full HC numerical tests and every timing pair](HC-DOWN-UNROLL4-COMPONENT-R764.md).

Both model and HC windows are strongly closed,released and externally checked.
No owned GPUjob remains. MTP stays paused;the overall2300PP/37AR objective and
broader roadmap remain open. Entries below are historical at their stated time.


## 2026-11-05 — R761 complete HC fixture/reader construction tested on CPU

Actual C17/C++20 normal and ASan/UBSan/LSan graph/allocation tests pass; the
real reader consumes120CPU array pairs and216FP64 witnesses, with36array faults
and98graph/protocol refusals.31composition refusals and48static-metadata controls
pass. Both arms now use a declared256-byte-aligned payload envelope, retaining
all guards; a consistent misaligned graph is explicitly refused. Initial guarded
checks and an AST indentation failure are retained. This is still not a HIP
compile or an actual GPU correctness/timing result. No second GPU job.
[Exact coverage and remaining gates](HC-DOWN-UNROLL4-QUALIFIER-R761.md).

R758 has completed its two profiles, two warmups and first AB pair at the
22:25:16UTC observation. Candidate-b is active. The first pair has aggregate
AR26.5967to26.6278tok/s(+0.116921%) andPP1397.842to1395.296(-0.182139%). Both
signs are retained; reverse order/final review remain. No promotion or causal
claim follows from this partial pair.
[Partial control table and source receipt](Q8-CU-NORMAL-MODEL256K-R758-PLAN.md).

## 2026-11-05 — R759 current costs and R760 actually tested private preparation

All57 current prefill names and213756calls per arm are accounted for with zero
unknown duration. Exact integer/signed ledgers and seven deliberate accounting
faults pass; no new GPU workload. The BK160 proposal would add6.6667% logical
operand requests in the existing loader, so it is not implemented.
[Complete current costs and source budgets](CURRENT-PREFILL-COSTS-R759.md).

R760 instead changes only the HC-down K16 loop's compiler hint2to4, using the
sole original body. Actual C17/C++20 normal and ASan/UBSan/LSan entry tests pass:
four enqueues/164pre-enqueue refusals per mode, source reversal/five corruptions
and640ordered K16 updates. HIP compilation, full GPU outputs and timing remain
open. This is host preparation, not another measured speedup.
[Exact tests and remaining gates](HC-DOWN-UNROLL4-PREPARATION-R760.md).
R758 remains active; both profiles and both complete warmups pass, measured
ABBA is in progress at21:50:27UTC. R718 stays selected, MTP stays paused.

## 2026-11-05 — R758 actual normal-model comparison admitted

The new normal artifact is now being measured against selected R718, with the
same original Q2 C1AR PP2048/chunk2048/TG128 full 2K..256K corpus-walk protocol.
Both actual masked preflights and both 256K profile/case reviews pass:
control native48/CU0 versus candidate native0/CU48. All 128 prefill chunks and
other decode geometry agree; signed interval closure residuals are zero. The
same supervisor is live in measured ABBA after both warmups pass. Four ABBA walks,
final review/replay and external retirement remain. No new PP/TG result yet.
[Exact scope and live checkpoint](Q8-CU-NORMAL-MODEL256K-R758-PLAN.md).

## 2026-11-05 — R757 normal integration: actual 26/26 CTests and three links PASS

The public normal CU module compiles, all 26 CTests execute and pass with none
skipped, and bench/server/captured link the same provider. This includes the
actual linked HIP key, normal/sanitizer lifetime and matrix checks, automatic
policy and base/replay/grouped/native caller composition. The complete qualified
CU function/metadata and all 38 original numerical images remain exact.
Independent review exits 0; all 7,364 collection hashes and two external scans
pass. CPU peak 68 C; GPU-masked, no model inference.

R752–R756 failures remain visible in the
[full integration test record](Q8-CU-NORMAL-TESTS.md), including the source-signature
errors that these tests found and the exact corrections. The selected artifact
remains R718. The original-model benchmark of this new normal artifact is still
pending; it has no new PP/TG result. R746 below remains the latest model test,
and SSM R750 is a separately measured GPU negative. MTP optimization stays paused.

## 2026-11-05 — R751 normal Q8 CU delivery source and actual C17 tests

Normal provider source now calls one automatic C17 owner explicitly,without a
runtime switch or linker wrapper. Existing ordinary/non-MTP session and shape
gates remain;unsupported requests retain native behavior. Once/error/borrowed
arguments pass16actual C17 process runs with eight threads,normal+sanitizers;
full matrix/observer tests pass in both modes. Distinct CU observed route added.
Two caller edits reverse exactly over hash-bound R718 source;four corruptions
rejected. Local CPU79.875C/98C,GPUmasked,no remote work. Canonical CMake/HIP/key
composition,three normal client links and normal256K model gate remain open.
R718 selected,R746positive retained,R750SSMnegativeOFF,MTPpaused.

[R751 explicit checklist](Q8-CU-NORMAL-PREPARATION-R751.md).

## 2026-11-05 — R748/R749 build and R750 actual SSM GPU test complete

The complete SSM CU-mode operator is exact on22full-array pairs/44FP64
witnesses/guards/threegraphs, but slower4.621908to4.806569ms/call(+3.995355%),
zero faster pairs out ofsix;both orders lose. Candidate stays OFF. R749 actual
HIP build/six CTests/independent image audit/257hashes pass;native archives
unchanged. R748 include-order compile failure is retained. R750 GPUfixture
exits0;frozen review exits1 for log/image path layout. Separate saved CPU
replay uses temporary aliases and the unchanged numerical readers,checks all31
hashes before/after and passes. Original failed review/receipts remain failed.
No GPU rerun or model PP/TG claim. External retirement passes;no GPUjob remains.
Q8 R746 small decode gain remains retained;automatic normal delivery is next.

[Full SSM GPU record and all timing pairs](SSM-CU-MODE-COMPONENT-R750.md).

## R746 complete: actual Q8 CU-mode model test through256K

All eight original-model commands,all reviews,147hashes,exact saved CPU replay,
integer-time publication and two external retirement scans pass. Ordinary AR
26.600333 to26.650369tok/s (+0.188101%);whole-curve
AB/BA +0.304078%/+0.072384%. All128ARcontext means
improve. PP1398.553010 to1398.481065 (-0.005144%) is an unchanged-dispatch
guard with mixed order signs. All768samples/local losses remain;no gain floor
or fitted context selector. Retain the small benefit for normal shared-core
delivery;normalR718 remains selected,MTPoptimization paused.

| Context | Native PP tok/s | CU PP tok/s | Native AR tok/s | CU AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1711.567 | 1712.727 | 27.7744 | 27.8299 |
| 8K | 1575.997 | 1575.547 | 27.7765 | 27.8271 |
| 32K | 1496.873 | 1498.378 | 27.5728 | 27.6249 |
| 128K | 1390.133 | 1390.735 | 26.6228 | 26.6727 |
| 256K | 1286.432 | 1289.379 | 25.4268 | 25.4758 |
| Aggregate | 1398.553 | 1398.481 | 26.6003 | 26.6504 |

[All128contexts,all768samples,orders and signed profile ledger](Q8-CU-MODE-MODEL256K-R746.md).
Protocol:C1 corpus-walk-core,PP2048/chunk2048/TG128,noMTP,all2K..256K
physical frontiers;cache/snapshot protocol unchanged. Same private R744 binary
OFF/ON;the normal-artifact reference remains R720. No owned GPU job remains
at the recorded external scans. No future grant.

## R747 SSM preparation: CPU/static gates only

Actual source/host/sanitizer and separate-image qualifier tests pass. Native
implicit ABI is inspected;three new reader methods reject33 corrupt metadata
envelopes. Both composers and CPU tests pass from the isolated112-input export.
The first export's missing C++ input was caught locally and corrected;failure
retained. That historical preparation is superseded by the actual R749 build and R750 GPU result above. SSM CU mode is slower and stays OFF.
[Actual preparation tests and remaining gates](SSM-CU-MODE-PREPARATION-R747.md).

Earlier experiment entries below retain their original scopes. R746 above
supersedes their historical 'latest result' and pending long-context statements.

## R745-r2 complete: latest Q8 tested on the original model

Eight commands, two masked preflights, every per-case/final review, 147 hashes,
exact saved CPU replay and two external retirement scans pass. Same R744
binary OFF/ON, C1 corpus-walk, PP2048/chunk2048/TG128, no MTP; cache/snapshot
policy and all 24 complete output streams match the selected reference.

| Context | Native PP tok/s | CU PP tok/s | Native AR tok/s | CU AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1713.917 | 1715.584 | 27.7572 | 27.7820 |
| 4K | 1609.880 | 1608.285 | 27.7572 | 27.7803 |
| 6K | 1583.228 | 1583.251 | 27.7772 | 27.7986 |
| 8K | 1578.103 | 1579.814 | 27.7825 | 27.7960 |
| Aggregate | 1619.488 | 1619.912 | 27.7685 | 27.7892 |

AR +0.074536%; whole-curve AB/BA +0.138678%/+0.010531%. Retain the small
positive. Two individual AR order cells lose and remain visible. PP guard
+0.026170%, with opposing order signs; prefill dispatch is unchanged.
Actual profiles prove native48/CU0 versus native0/CU48 ordinary-AR calls;
other counts/geometries match. Normal R718 remains selected. Long-context
qualification and automatic normal delivery remain open; MTP stays paused.

[Full test, every sample/order and signed profile ledger](Q8-CU-MODE-MODEL8K-R745.md).
R735 below is the latest completed private 256K comparison, not the latest
model test of any context. R745-r1 was withdrawn before stage; local method,
runtime and replay-format failures are retained separately from passed GPU work.

## R743 complete: Q8 CU-mode positive; shared model link tested

| Q8 shape, K2560 | Native us/call | CU candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| M16384 | 191.692372 | 190.092302 | -0.834707% | 12/12 |
| M13312 | 156.555447 | 155.484401 | -0.684132% | 12/12 |

R742one native-body CU-mode compile/eight CTests/702hashes passes.
R743full GPU103pairs/76FP64/guards/graphs/loaded images,31hashes andexact saved
CPU replay pass. Latency191.692to190.092us(-0.834707%) and156.555to155.484us
(-0.684132%);all24pairs andboth orders improve. Retain the small positive.
R744shared C17bench/server/captured link passes13CTest cases and861hashes;
all38selected images plus the exact qualified CU image agree. No numerical
recompile ororiginal archive replacement. The R745 result above now closes
the previously pending 2K..8K model PP2048/TG128 gate. Long-context/default
checks remain; normal R718 unchanged, MTP optimization paused.

[Complete actual tests andall28pairs](Q8-CU-MODE-COMPONENT-R743.md).
The following R741 negative is another geometry axis andstays excluded.

## R741 complete: latest corrected Q8 is actually GPU-tested and timed

The correction compiles and passes the full GPU exact-output/FP64/guard/graph/
loaded-module gate:103 full pairs,76 FP64 witnesses,168 timed arrays. All30
hashes,exact saved CPU replay and two external retirement scans pass. Both
real shapes are slower in every measured pair;privateOFF,normalR718 unchanged.

| Q8 shape, K2560 | Native us/call | Candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| M16384 | 191.774312 | 202.968283 | +5.837054% | 0/12 |
| M13312 | 156.784922 | 166.709988 | +6.330370% | 0/12 |

[Complete actual test and all28 timing pairs](Q8-SUBWAVE-PAIRS-COMPONENT-R741.md).
These are operator timings, not model PP/TG. R735 was the latest model test at
that checkpoint; R745 above is newer. No unchanged model retry follows R741's loss.
R740 compile/link/five CTests pass;its frozen review-path failure remains1,
with separate682hash artifact audit passed. R739's numeric failure remains
failed and is superseded only by the corrected R741 image/test.

## R739 actual Q8 GPU test fails; compiler diagnosis and source correction complete

The first complete M16384 comparison fails:4320/16384 values differ. Scope
stops with zero qualified cases/graphs/timings. The full failed record and
both loaded modules are retained. Strict C17 replay reproduces every native
row with the intended F32 tree and every candidate row with its emitted
reassociated tree;normal/sanitizer outputs agree. The private source now
materializes both final partials separately. At that R739 checkpoint,corrected HIP/GPU tests were still pending.
The later corrected R741 test above now completes those checks. No precision/algorithm change,
relaxed gate,performance claim or normal selection;R718 remains selected.
[Actual failure,all-row diagnosis and remaining checks](Q8-SUBWAVE-PAIRS-COMPONENT-R739.md).

R738's exact-object qualifier link,five CTests,615hashes and external closure
pass. R739's failed workload/driver exit1 and release remain failed;two external
retirement scans pass. R735 remains the latest completed model PP/TG test.

## Earlier R736/R737 checkpoint: host/HIP/static tests before actual GPU execution

The two-row/one-wave Q8 mapping remains private and unregistered. Actual
C17/C++20 compilation,640 C17 coordinates,5120 covered weight positions,
two exact symbolic reduction trees,8192 bit-exact synthetic FP32 reductions,
42 invalid-view/phase refusals and the actual enqueue-body recorder pass.
The source composer refuses eight changed anchors and one changed rounding
helper. ASan/UBSan/LSan pass on the exact compiled binaries outside sandbox
ptrace;the original LSan ptrace failure is retained. These are host fixtures,
not GPU operator correctness, original-weight inference or performance tests.

| Required gate | Status |
|---|---|
| C17/C++20 host/source/entry tests and sanitizers | Executed,pass |
| HIP compilation and actual ISA/resources/ABI | R737 executed;five CTests and independent artifact audit pass;original reviewer exit1 retained |
| GPU full outputs,FP64 oracle,changed-input graphs and loaded-image proof | R739 first case fails;corrected R741 complete pass |
| Per-shape operator AB/BA timings | R741 complete:both shapes slower,all24pairs negative |
| Shared-core original-model PP2048/TG128 comparison | Not run for this slower Q8 candidate;R735 latest model comparison |

[R736 test details and reproducible logs](Q8-SUBWAVE-PAIRS-PREPARATION-R736.md).
[R737 actual compilation and machine-code audit](Q8-SUBWAVE-PAIRS-BUILD-R737.md):
native36VGPR/2560LDS/one barrier versus private91VGPR/zeroLDS/zero barriers;
both zero scratch/spills. This is not a speed result. The remote window's
review-format failure remains distinct from the successful post-release audit.
Latest completed model throughput remains R735 below;normalR718 is unchanged.

## R735 complete — original-model test, exact replay and release pass

**All eight original-model commands,final review,147 artifact hashes,exact saved
CPU replay and independent integer-time publication verification pass.** The
complete-chunk candidate regresses prefill in both orders and stays private OFF.
Normal R718 remains selected;MTP optimization stays paused.

| Context | Matched control PP tok/s | Candidate PP tok/s | PP change |
|---|---:|---:|---:|
| 2K | 1711.013 | 1713.499 | +0.145337% |
| 8K | 1576.371 | 1572.810 | -0.225926% |
| 32K | 1495.530 | 1496.292 | +0.050985% |
| 128K | 1390.435 | 1388.632 | -0.129703% |
| 256K | 1287.740 | 1286.967 | -0.060061% |
| All128 frontiers | 1398.563 | 1397.040 | -0.108879% |

Whole-curve PP AB/BA:-0.164325%/-0.053372%.
AR 26.5923 to26.5963tok/s has unchanged
GPU dispatch and opposing order signs;it is a guard,not a decode improvement.
Both existing early and late variant envelopes also lose PP in both orders.
Every768 sample,128-context mean,AB/BA stratum and1524target interval pair
remains published. No context-fitted selector or minimum gain floor.

| Experiment | Test actually executed | Result | Decision |
|---|---|---|---|
| [R726 HC-up](HC-UP-SUBWAVE-COMPONENT-R726.md) | GPU:263full pairs,FP64,graphs,1344timed arrays | Numerics pass;latency+11.410540% | OFF,no unchanged model retry |
| [R730 complete-chunk operator](ATTENTION-CHUNK2048-R730.md) | GPU:29full pairs/176615424exact values,nine graphs,96timings | Numerics pass;timing mixed | All cells retained;model follow-up R735 complete |
| [R733 shared C17 caller](ATTENTION-CHUNK2048-MODEL-PREPARATION-R733.md) | Actual18host/sanitizer/handle CTests;GPU masked | Tests0;original review1 retained;independent797hash audit passes | Build evidence,not a speed result |
| [R735 full original model](ATTENTION-CHUNK2048-MODEL256K-R735.md) | Two256K profiles,two full warmups,four measured ABBA walks;review/replay/publication/two external scans | PP-0.108879%,negative in both orders;all768output streams match reference | Private OFF;normalR718 unchanged |

[All128 contexts](ATTENTION-CHUNK2048-MODEL256K-R735.md),[all768 samples](ATTENTION-CHUNK2048-MODEL256K-R735-SAMPLES.csv),
[all orders](ATTENTION-CHUNK2048-MODEL256K-R735-ORDERS.csv),[all target intervals](ATTENTION-CHUNK2048-MODEL256K-R735-PROFILE-CALLS.csv),
[existing-envelope decision](ATTENTION-CHUNK2048-MODEL256K-R735-POST-REVIEW.md).

C1 ordinary AR,PP2048/chunk2048/TG128,noMTP,capacity262273/Yarn2,
RAM0/liveOFF/SSD0,unchanged restore/temporary-snapshot policy,2K..256K.
The control here is the selected numerical path inside the same private R733
executable. This does not replace [R720's automatic normal-build curve](ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md).

R731link/R732package/R733review-format/R734local-launch failures and transient
observation errors remain. No failed attempt is relabeled as a successful GPU
test. No second GPU job or unchanged model retry occurred. Strong/release and
two external retirement scans pass;no owned GPU job remains from this scope.

The instrumented pair also retains negative counterevidence:target
+1021.886514ms,other kernels+4762.202297ms,prefill span+5802.323223ms,
with exact signed closure. No hardware resource cause is inferred from it.

## R729/R730 complete: actual GPU test of the latest attention candidate

R729 imports the exact R728 numerical objects and builds only the host/C17
qualifier:seven CTests,normal/ASan/UBSan/LSan,643build hashes and two external
scans pass. R730 then actually runs29 GPU cases:176615424bit-exact values,
nine changed-input graph replays,96timings,37artifact hashes,independent full
saved-array CPU replay and two external scans pass. All original23cases/FP64
witnesses and96timings remain;the six added full-chunk graph cases use three
FP64 witness rows each. This is GPU operator qualification,not model throughput.

| Context | Mask | Parent ms | Candidate ms | Latency change |
|---:|---|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.342055 | 10.339294 | -0.026694% |
| 8192 | identical | 6.007956 | 6.010676 | +0.045271% |
| 32768 | retained-actual-ordinal0 | 14.084378 | 14.094178 | +0.069579% |
| 32768 | identical | 6.023986 | 6.005546 | -0.306108% |
| 131072 | retained-actual-ordinal0 | 17.240588 | 17.256657 | +0.093204% |
| 131072 | identical | 6.273199 | 6.258909 | -0.227792% |
| 262144 | retained-actual-ordinal0 | 16.520806 | 16.486607 | -0.207010% |
| 262144 | identical | 6.458415 | 6.379037 | -1.229063% |

Both256K masks improve in both order strata;the128K retained-real mask loses
in both. Every sample/order/loss remains. No fitted context cutoff or static-
packet speed inference. The subsequent R735full-model gate is complete and negative in both existing
variant envelopes;candidate stays private OFF,normalR718 selected,MTPpaused.
[Complete checks,AB/BA strata and closure](ATTENTION-CHUNK2048-R730.md),
[all96event/wall samples](ATTENTION-CHUNK2048-R730-SAMPLES.csv).

## R727/R728: earlier CPU/static checkpoint, superseded by R730

[R727](CURRENT-PHASE-COSTS-R727.md) re-attributes all selected R720 phase costs
without a new hardware run. [R728](ATTENTION-CHUNK2048-PREPARATION-R728.md)
implements complete2048-row attention parameter specialization. Actual HIP
compile,three CTests and local source-entry/sanitizer checks pass. The original
build's hidden-argument audit fails;that failure stays retained. Independent
post-release full-byte/ABI audit verifies the compiled object and selected
parent. At this earlier checkpoint actual GPU numerical/graph/operator/model tests were open;
no new performance number or normal-default change is claimed. Latest completed
GPU operator result at that checkpoint was R726;latest full model curve remains R720.

## R726 complete: actual HC-up GPU correctness and operator performance

All263 complete output pairs match bit for bit. Full-row FP64,39operand sets,
three changed-input graphs/238arguments,1344timed arrays,actual loaded images,
29hashes,unchanged saved CPU replay and two external scans pass. No precision
conversion or oracle relaxation. This is a synthetic complete-operator test,
not original-model throughput or task quality.

| Measured operator | Native | Candidate | Latency change | Decision |
|---|---:|---:|---:|---|
| HC-up + mix + injection,mean per call | 33.643192us | 37.482062us | +11.410540% | Excluded |
| Native-first order | 33.650710us | 37.423209us | +11.210758% | Slower |
| Candidate-first order | 33.635675us | 37.540915us | +11.610412% | Slower |

Zero of12measured pairs improve;all14pairs including two declared warmups
remain. [Full result and failure/correction history](HC-UP-SUBWAVE-COMPONENT-R726.md),
[every timing sample](HC-UP-SUBWAVE-COMPONENT-R726-SAMPLES.csv).
R721/R723 stay failed numerical attempts. R722 only improves host failure
retention. R724/R725 are GPU-masked builds with failed original static gates;
R725's actual artifact subsequently passes a schedule-aware byte/chain audit.
R726 then independently passes the full unchanged GPU oracle before timing.
NormalR718 remains selected;the full original-model result is R720 below.
No new Terminal Bench or MTP test is claimed.

## R720 complete: actual normal automatic attention through256K

**All8 original-model commands pass.** Both complete256K profiles,both full
warmups and four measured ABBA walks pass with their independent reviews.
All148 artifact hashes,exact saved CPU replay,two external retirement scans
and independent integer-time publication verification pass. The candidate is
normal automatic R718,not an environment-selected diagnostic. **R718 becomes
the selected local qualification build**;R654 remains retained as control.
No deployment,HTTP-serving or new task-quality test is claimed.

| Context | R654 PP tok/s | R718 PP tok/s | PP change | R654 AR tok/s | R718 AR tok/s |
|---|---:|---:|---:|---:|---:|
| 2K | 1710.912 | 1706.694 | -0.246526% | 27.7353 | 27.7780 |
| 8K | 1572.217 | 1574.263 | +0.130133% | 27.7574 | 27.7858 |
| 32K | 1468.887 | 1494.453 | +1.740507% | 27.5470 | 27.5834 |
| 128K | 1366.236 | 1386.294 | +1.468084% | 26.6028 | 26.6260 |
| 256K | 1287.334 | 1288.075 | +0.057500% | 25.4162 | 25.4316 |
| All128 frontiers | 1391.688 | 1396.900 | +0.374513% | 26.5805 | 26.6061 |

Canonical original-Q2 C1 ordinaryAR/noMTP,PP2048/chunk2048/TG128,
128physical frontiers2K..256K,capacity262273/Yarn2,RAM0/liveOFF/SSD0 and
unchanged core restore/snapshot timing. Every768sample,local loss and order
remains. Whole-curve PP orders are+0.710280%/
+0.039025%;AR+0.150617%/
+0.041946%. The negative2K PP cell and
9both-negative PP context pairs stay visible;no fitted cutoff or gain floor.
AR dispatch is unchanged;its observed delta is a guard,not an isolated AR gain.
The diagnostic target/other-kernel sums worsen despite the unprofiled positive;
the signed ledger closes and is retained without a hardware-cause claim.

[Complete128-context result](ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md),
[all768samples](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-SAMPLES.csv),
[every order](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-ORDERS.csv),
[all1524profiled target pairs](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-PROFILE-CALLS.csv),
[subsequent artifact admission](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-ADMISSION.md).
The earlier6/8checkpoint is superseded by these terminal receipts.

## R721 complete failure: HC-up has no qualified GPU speed result

The first actual HC-up GPU fixture exits1 at `Complete output bits differ`
before any complete case or timing. Candidate remains excluded. All21failure
artifacts and two external retirement scans verify;there is no remaining job.
The old fixture checks before archiving and the success wrapper skips capture,
so no full failed output arrays or loaded-image qualification exist for R721.
The next diagnostic must preserve those data without relaxing the exact oracle.
R720 and normal R718 are independent of this private HC-up candidate.
[Actual R721 failure and release](HC-UP-SUBWAVE-COMPONENT-R721.md).

| Experiment | Actual completed evidence | Remaining/status |
|---|---|---|
| R720 normal automatic original model | Eight commands/review,148hashes,all128contexts/768samples,actual early/late launches and complete selected images,exact CPU replay/publication/two scans pass | Normal R718 selected;MTP optimization paused;2300PP/37AR target remains open |
| R719 normal-artifact first attempt | Control model completes,post-main expected-role capture exits1;30hashes/external release pass | Failure retained;corrected R720 passes with unchanged binaries/numerics |
| R718 normal source/build | 19focused CPU/sanitizer CTests,three public frontend builds,38images each with37native images unchanged;1246hashes/review/release | Actual normal GPU/model follow-up now completed by R720 |
| R716/R717 HC-up preparation | Four CPU/sanitizer entry/schedule tests,16intercepted calls/54bad bindings per mode,compiled fixture,15reader/seven full-reviewer CPU tests | These CPU/static passes did not establish GPU parity;actual R721 fails |
| R721 HC-up actual GPU | Masked preflight passes;first numerical command exits1;21hashes/two external scans verify retirement | Zero qualified cases/timings;preserve failed arrays and exact modules before diagnosis |
| R715 private compact-tag model | Eight original-model commands/review,147hashes,full256K,replay/publication/two scans pass;PP+0.181577% | Earlier same-binary diagnostic comparison;normal delivery is independently completed by R720 |
| R713 compact-tag complete operator | All23full arrays/101117952bit-exact elements,graphs/images,96samples,36hashes/replay/retirement pass | Component result is separate from subsequent R715/R720model throughput |

[Original R715 complete model result](ATTENTION-QK-TAGGED-MODEL256K-R715.md),
[R713 GPU operator](ATTENTION-QK-TAGGED-R713.md),
[R716 source/ISA preparation](HC-UP-SUBWAVE-PREPARATION-R716.md),
[R717 fixture/reviewer preparation](HC-UP-SUBWAVE-QUALIFIER-R717.md).
No new Terminal Bench test is included. Older selected-build statements below
are historical evidence snapshots,not the current artifact selection.

## Earlier accepted complete original-model curve: R623

**R623 full 2K–256K comparison is complete.** All eight model commands, 148
artifact hashes, exact saved CPU replay and two external scans pass. All 128
context means and all 768 unprofiled samples are published; no sample is dropped.

| Phase | Control tok/s | Candidate tok/s | Change | Order a | Order b |
|---|---:|---:|---:|---:|---:|
| PP | 1380.089880 | 1388.938060 | +0.641131% | +0.098363% | +1.184540% |
| AR | 26.579199 | 26.585912 | +0.025254% | -0.052979% | +0.103479% |

All 128 PP means improve; 101 improve in both pairs. Control-b is slower than
control-a (1373.489 vs1386.755 PP), while the two candidate curves are
1388.119/1389.758. The complete instrumented pair instead has target+52.994ms,
kernel+4717.351ms and span+4730.125ms. Both forms of counterevidence remain;
this does not establish the size or resource cause of a kernel-specific gain.
AR dispatch is unchanged; its measured delta is a guard, not a decode gain.

[Every 256K context and sample](SSM-LDS-COLOUR-MODEL256K-R623.md).
R621 component and R622 short-model results remain below. R624 is analysis.
R625 now has the actual R626 HC-buffer GPU result: full numerical pass but
+4.505816% slower in all12pairs,so that variant stays private OFF. The small prefill positive is accepted for normal shared-core delivery;
R627 source/build integration and R628normal GPUacceptance are complete;
normal R627is selected,MTPpaused.

## Experiment history

Snapshot 2026-10-30. R612,R615-r2 and R616 have complete closure/replay;
R618 has an actual failed GPU fixture and independently verified release.
R619 fixes its completion ordering and passes actual GPU observation qualification.
R620 adds a private LDS address permutation with CPU/static gates;R621 is its
actual GPU test. R621's fixture exits0,frozen reviewer exits1;corrected saved-
data CPU recovery qualifies the same output,with that original failure retained.
R622 then tests that exact numerical module through the shared C17 model caller:
two profiles,two warmups,four actual unprofiled8K corpus-walks and exact replay.
R623 is the completed full256K follow-up;its full measured curve is published
without replacing R622 with extrapolated values.
"CPU/static" does not mean a GPU experiment was run. PP/AR rates below come
only from unprofiled original-model corpus-walks. Operator milliseconds measure
the complete isolated GPU operator and cannot be read as model tok/s.

| Item | Actual GPU test | Performance result | Status |
|---|---|---|---|
| R608 current-buffer128x128 tile | Full arrays/FP64/tails/history/changed graphs pass | 4.833446 to8.710265 ms, +80.208% latency | Slower, private OFF |
| R610 original F32 coefficient reuse | Full arrays/FP64/tails/history/changed coefficients and activations/loaded image pass | 4.801884 to4.776092 ms, -0.537135% latency;5/6 pairs improve | Small component benefit retained |
| R611 same candidate, original model2K–8K | Two diagnostic profiles, two warmups, four ABBA walks all exit0 | PP1604.473649 to1604.533526 (+0.003732%);AR27.734148 to27.732671 (-0.005326%) | Opposite order signs; broad model gain not established |
| R612 same candidate, original model2K–256K | All8 commands/review/replay pass;148 hashes/two external scans pass | PP1385.430794 to1384.561526 (-0.062744%);AR26.563698 to26.615366 (+0.194508%) | Complete;PP loses in both orders,candidate private |
| R613 argument/operand intake | No GPU run; no new kernel introduced | No performance claim | Eight CPU decoder negatives and full-object static audit pass |
| R614 F16 activation buffer addressing | Actual GPU qualification completed by R615-r2 | See R615-r2 below | Numerical pass,timing negative;private OFF |
| R615-r2 complete qualifier for R614 | Full arrays/FP64/history/tails/changed graphs/module pass;34hashes/exact CPUreplay/two external scans pass | 4.837063 to4.897524ms,+1.249947%latency;0/6pairs improve | Complete;privateOFF,no unchanged model retry |
| R616 selected-buffer256-token reuse | Actual full arrays/FP64/history/tails/changed graphs/full ABI/module pass;34hashes/exact replay/two scans pass | 4.852518 to5.219832ms,+7.569564%latency;0/6pairs improve | Complete;privateOFF,no unchanged model retry |
| R617 selected-buffer stage observation | No GPU run | No timing/performance claim | Seven CPU/sanitizer tests pass;two intrusive instruments refused;four-marker calibration/numerical GPU gates open |
| R618 actual four-marker stage fixture | GPU command exit1 after ten logged matching numerical cases and three changed graph replays;17 CPU/sanitizer tests pass | No valid perturbation, interval or model-throughput result | Stops at `Rejected schedule wrote stage samples`;incomplete qualification,29 local hashes and two external retirement scans verified |
| R619 corrected four-marker stage fixture | 19 CPU/sanitizer tests;22 full GPU array pairs/44 FP64/3 changed graphs/48 timed array comparisons;38 hashes/exact replay/two external scans pass | Native 4.876595ms, instrumented 4.922123ms: +0.933600% observation cost; calibration error at most0.225368% | Diagnostic qualified;no optimization speedup or model PP/TG claim;R584 unchanged |
| R620 K32-dependent LDS address layout | Preparation:5 CPU/sanitizer tests,25 native bodies/metadata exact,736 source-model access profiles checked;actual GPU follow-up R621 | Preparation has no measured timing or bank-conflict result | Complete preparation;see R621 actual result |
| R621 actual LDS address-layout comparison | GPU fixture0/frozen reviewer1(schema omission);corrected CPU recovery of the same34hash-verified artifacts passes22full-array/44FP64/3changed-graph checks;11CPU/sanitizer tests pass | 4.823040 to4.743649ms,-1.646083%latency;6/6pairs and both order strata improve | Small component gain;actual model follow-up R622 below;original frozen failure preserved |
| R622 same layout,original-model2K–8K | 20CPU/sanitizer caller tests;two profiles/two warmups/four ABBA walks/review/148hashes/exact replay/two scans pass;144actual target calls | PP1605.361 to1612.198tok/s(+0.425908%),8/8observed PP pairs improve;AR-0.065419% has opposite order signs,unchanged GPU dispatch | Small prefill positive retained for full256K curve;R584selected,MTPpaused;instrumented profile counterevidence retained |
| R623 same binary,full2K–256K follow-up | All8commands/review/148hashes/exact CPUreplay/two external scans pass;all128contexts/768samples published | PP1380.090to1388.938(+0.641131%);AR+0.025254% unchanged dispatch;128PPmeans/101both pairs positive | GPUscope closed;control drift/profile counterevidence retained;normal prefill integration pending |
| R624 fixed-path CPU intake | No new GPU run;both closed R622traces rehashed and fully classified;complete HC function/metadata/callsite audit passes after retained checker correction | Existing profiled HC304.626ms+dense304.339ms per2048chunk;no new speed measurement | Raw-buffer HC operand-address axis proposed only;R623 was then the sole live GPU scope |
| R625 HC-down operand-buffer preparation | Seven CPU/sanitizer/composition tests and full native-control/resource audit pass;actual GPU follow-up is R626 | Static packets598to577,usedVGPR138to126;reserved248 unchanged,SGPR17to25;static counts are not timing results | R626 closes numerical GPU qualification with slower timing;candidate OFF,no unchanged model retry;R584selected |
| R626 actual HC-buffer GPU comparison | Full120array pairs/216FP64/3changed graphs/loaded module/33hashes/exact CPUreplay/two scans pass | Complete operator0.727548to0.760330ms,+4.505816%latency,0/12faster pairs | Numerical pass,timing negative;privateOFF,no unchanged model retry |
| R627 canonical normal SSM delivery | No GPU/model run at preparation;80CPU/sanitizer tests and actual normal/control/diagnostic builds pass;qualified GPUtext/full metadata and all native numerics exact | Actual normal-model follow-up R628 | Source/build integrated;normal GPUqualification/selection completed by R628 |
| R628 actual normal automatic delivery | All8modelcommands/review/148hashes/exact CPUreplay/two scans;26frontiers/24full outputs/actual normal selection pass | PP1605.189to1610.795(+0.349248%);all8PPpairs positive;AR+0.045947%unchanged dispatch/opposite order signs | Normal R627selected;R584control/fallback retained;no new normal256Krun |
| R629 selected-stage intake | CPU reuse of closed R628 traces;no new GPU launch | Original-Q2 down149.388ms/2048chunk,11.704%of selected traced prefill | Attribution only |
| R630 private original-code transport | Six CPU/sanitizer tests/static/native preservation;GPU follow-up R631 | Native already loads b128;no widening gain claimed | Preparation only |
| R631 actual Q2 address component | 66complete pairs/2112FP64/six graphs/62hashes/exact replay/two scans pass | Global32 latency-0.157/-0.398%,opposing orders;buffer128+0.599/+0.672% | Global32model follow-up R635;buffer128OFF |
| R632 shared-core model preparation | Three CPU/sanitizer/provider CTests,shared bench/server/captured,all36selected images exact | Added candidate numerical text/data/metadata exact;CUID/hash/debug image differences explicit | Actual model gate R635 |
| R633 stage failure | Streaming inventory refused before admission;zero GPU/model/owned jobs | No timing result | Failure preserved;receiver streaming checks added |
| R634 case-review failure | Both profiles and full control warmup model0;case review1;66hashes/external closure pass | Wrong bench-event contract;ABBA not started | Frozen failure retained;offline diagnosis validates correct data |
| R635 actual original-model global32 | Eight commands/review/147hashes/exact CPUreplay/two scans;all outputs/required loaded images/other geometry pass | PP+0.044945%,both orders positive;2K+0.249154%,6K/8Ksmall losses retained;unchanged AR guard+0.118491% | Small positive retained for full256K;normal R627/MTPpause unchanged |

[R624 actual cost/resource intake](FIXED-PATH-INTAKE-R624.md) identifies existing
specialization rather than adding unused kernels. Its reused timings and source
hypothesis are distinct from R623's subsequently completed model qualification.

[R623 completed scope, admission and release receipts](SSM-LDS-COLOUR-MODEL256K-R623.md).

[R622 full original-model report and every sample](SSM-LDS-COLOUR-MODEL8K-R622.md).
Canonical C1AR/noMTP,PP2048/chunk2048/TG128,cacheoff:

| Context | Control PP tok/s | Candidate PP tok/s | Control AR tok/s | Candidate AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1698.960 | 1705.821 | 27.75561 | 27.73013 |
| 4K | 1596.663 | 1600.240 | 27.75649 | 27.74630 |
| 6K | 1568.963 | 1576.960 | 27.75976 | 27.74408 |
| 8K | 1563.998 | 1572.774 | 27.76252 | 27.74123 |

The shared C17 model policy is reused by the previous coefficient comparison;
bench/server share its archive and fatbin. Actual target-profile saving is only
0.101679ms across four chunks,while full profiled span increases13.560989ms.
This does not reproduce R621's isolated gain magnitude or establish a resource
cause. The signed kernel/gap/overlap/span ledger and unprofiled order pairs are
both retained;profile timings are not substituted for throughput.

[R621's actual GPU report and every event sample](SSM-LDS-COLOUR-COMPONENT-R621.md)
separate the real fixture from the reviewer's parser error. The corrected CPU
replay checks the original raw arrays,module,graph and coefficients without
changing a numerical oracle or rerunning GPU work. R621 measures component
milliseconds,not model tok/s;R622 above supplies the actual shared-core
original-model corpus-walk. R623closes the full256Kcomparison;R628closes normal
delivery after R627source/build integration,normalR627selected,MTPpaused.

[R620 implementation and actual static/CPU tests](SSM-LDS-COLOUR-PREPARATION-R620.md)
are distinct from R619's executed diagnostic. No modeled service-round change
is presented as a measured speedup or GPU qualification.

[R619's report and every timing/interval sample](SSM-BUFFER-STAGE-COMPONENT-R619.md)
qualify the actual current-buffer observation. An owned nonblocking-stream
completion fence fixes the reset/read race outside all measured events. The
old owner fails a deferred-reset CPU regression; real wrong writes and
completion failures remain rejected. Per-wave remaining-loop and epilogue
round medians are 154.654–155.536us and21.441–22.723us. They overlap across
waves and cannot be summed into whole-operator time or pure WMMA latency.

[R618's failure report](SSM-BUFFER-STAGE-COMPONENT-R618.md) links the actual
fixture stderr, partial output, CPU test log and closure verification. Its
independent numerical/clock reviewer and full-array CPU replay did not run.
Ten matching logged cases do not turn an incomplete fixture into a pass.
R617 remains a preparation record;its GPU follow-up is R618,not an implicit
successful benchmark. R584 remains selected and MTP remains paused.

R611 unprofiled rates, C1 AR/noMTP, PP2048/chunk2048/TG128, cache off:

| Context | Control PP tok/s | Candidate PP tok/s | Control AR tok/s | Candidate AR tok/s |
|---|---:|---:|---:|---:|
| 2K | 1699.227 | 1700.283 | 27.70525 | 27.72283 |
| 4K | 1591.483 | 1591.916 | 27.73490 | 27.71787 |
| 6K | 1568.528 | 1569.775 | 27.75897 | 27.75673 |
| 8K | 1565.825 | 1563.498 | 27.73752 | 27.73330 |

R611 has148 verified collected hashes, exact saved CPU replay and two external
retirement scans. All outputs/reference IDs and actual candidate dispatch
checks pass. This is not a task-quality claim. All samples/order counterevidence
are in [R611's full report](SSM-TAP-CACHE-MODEL8K-R611.md) and its linked CSV.
[R610 component report](SSM-Q8-TAP-CACHE-COMPONENT-R610.md) retains the complete
operator evidence. [R614 CPU/static preparation](SSM-INPUT-BUFFER-PREPARATION-R614.md)
explicitly lists its open GPU gates.

R612's driver23745 is complete. [All128 context means and all768 samples](SSM-TAP-CACHE-MODEL256K-R612.md)
are published.25 PP context means improve,10 in both pairs;all128 AR means rise,
with unchanged AR dispatch. No causal AR claim or default promotion follows.
Control PP at2K/128K/256K is1695.914/1375.627/1279.250;the old800collapse does not
recur. Keep every earlier small positive and current counterexample.

R614 now has the [actual R615-r2 GPU result](SSM-INPUT-BUFFER-COMPONENT-R615-R2.md).
The initial R615 attempt failed TCP connection before remote execution and is
retained separately. R2 uses the same immutable object/binary and passes all
numerical gates,then loses all6 timing pairs. No model/default follows. No own
GPUjob remains after verified release;R584selected,MTPpaused.

[R616 complete GPU report](SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md) adds the actual current-buffer token-reuse
comparison. All original array/timing oracles remain;the specific variant is
slower in every measured pair. The original global-parent negatives were not
used as a permanent algorithm veto. No selected-default change follows.

## R839 — shared indexer word model integration, CPU evidence only

C17/context policy and actual shared model expressions pass28normal/sanitized
CPU tests in45commands;13composition negative controls pass. The direct
shared-four-query/native-versus-word host entry has no qualification launch
interceptor. Scope is exactly the final512 queries ending at256K. Thirty
target CTests/full HIP+model compile/loaded route/model performance remain
pending. No new GPU/model test or normal promotion;R838 remains the latest
actual GPU operator result. See[report](INDEXER-WORD-MODEL-INTEGRATION-R839.md).

## R840 — actual shared model build,not a throughput result

Thirty actual target CTests and independent review pass;the common C17/model
path links into bench/server/diagnostic clients. The scorer's machine function
and descriptor controls match selected four-query arithmetic;all61executor ABI
symbols and each client's complete40-image inventory verify.7539hashes and
two external retirement scans pass. No model/GPU forward or new PP/TG.
Actual route diagnostics and matched model curve remain pending;normalR757
unchanged. See[report](INDEXER-WORD-MODEL-BUILD-R840.md).

## R841 — qualified next profile oracle,CPU replay only

Actual retained8K/TG4 and256K/TG1 device traces parse successfully;25mutations
are rejected. The oracle requires12word calls exactly at the final512-query
subcall of256K,with all other work/geometry unchanged and full delta closure.
Candidate rows are CPU fixtures,not new GPU launches. Four actual profiles
remain unstarted;R840 stays the latest release. See[report](INDEXER-WORD-MODEL-TRACE-ORACLE-R841.md).

## R842 — actual original-model indexer launch and fallback qualified

Four original model profiles and independent review pass. Exactly12word masks
execute only in the final512 queries of256K;8K OFF/ON and native AR fallback,
all other dispatch counts/geometries,eight complete loaded-image snapshots and
full saved-trace CPU replay verify. All87hashes and two external retirement
scans pass. Strong`74a4d0aba5f3a284e1784fd7aee682d2e6ffe8c739a64965b43d236ef099a5a0`;release`f46adcc18ea3150a526dc95b41ae9682098d3d941b0d8354039016e6373a8aa5`.
No model throughput gain or default change;R757 retained,MTP paused. Next is
the separate canonical unprofiled warmup+ABBA PP2048/TG128 curve through256K.
See[report](INDEXER-WORD-MODEL-ROUTE-R842.md).

## R843 — canonical unprofiled comparison admitted, results pending

Plan `a2bf7380cdcde4dd6606dd54d3adb55171e16316b7c59f1d4c0b132109160711` admitted at `2026-11-07T01:18:24.012948+00:00`, supervisor 724666/start141546978. Both masked preflights pass. Six full walks comprise two process warmups and four ABBA measures, all128 contexts, PP2048/chunk2048/TG128, same binary/physical IDs/cache/reset policy, noMTP/profiler. The same keeper is verified live; first warmup active, no release or measured comparison yet. CPU method85negatives and four actual completion-controller cases pass. Automatic successful completion collection/replay is armed; no retry, normal promotion or future grant. Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-WORD-MODEL256K-PREPARATION-R843.md`.

## R844 — current fixed-stage CPU attribution and distinct HC reuse hypothesis

Closed R842 actual-control traces reconcile all128prefill chunks/213756calls/57names;no unknown duration. Three reached full-function ISA/metadata audits and13negative controls pass. UsedVGPR138/211/256 forHC-down/SSM/HC-up-mix are static facts,not occupancy or a bandwidth ceiling. A distinct sameBK256/BN32 paired-feature HC-down proposal saves83,886,080logical source-request bytes per call on paper;it is unimplemented and unmeasured. Current aliases are reconciled to the verified live R843 and actual R842 release,with all former values and selected/performance evidence preserved. R843 benchmark inputs remain byte-identical. Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-FIXED-STAGES-AND-HC-REUSE-R844.md`.

## R845 — private paired-panel HC source and actual CPU qualification

Paired-feature HC-down now has a concrete native-body composition,real borrowed4pointer entry,C17span/grid owner and full original-array/graph/timing qualifier recipe. Final19actual CPUcommands/four C17-C++20 normal+ASan/UBSan/LSan binaries pass;all655360output coordinates,24source negatives,59graph+164entry refusals per mode,and the real reader120array pairs/216FP64/36array defects/105protocol controls verify. Peak91.625C<98C. HIP compilation/resources/GPUarrays/timing/model selection remain pending;normalR757 unchanged. R843 same keeper verified live with two warmups/control-a exit0;frozen inputs/controller unchanged. No new remote scope,default promotion or future grant. Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PANEL-PAIR-PREPARATION-R845.md`.

## R846 — exact HC machine audit and masked-build source ready

Actual native complete3652B/598packet function verifies;metadata/explicit high-water138VGPR differs from descriptor-reserved248,with no occupancy claim. Original144-reservation CPUexpectation fails1 and is retained;corrected55audit negatives and99compile/CTest/replay contract negatives pass. One-HIP/17total-unit build driver,six declared target CTests and552member/801971Bsource capsule are prepared and fully hashed,not executed remotely. Native numerical/model defaults unchanged. R843 same keeper is live with both warmups/control-a/candidate-a exit0;no restart/new remote scope/future grant. Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PANEL-BUILD-PREPARATION-R846.md`.

## R843 — canonical unprofiled indexer curve completed

Six full walks complete: 256 warmup frontiers and 512 measured ABBA frontiers.
All 128 contexts, all 768 samples and both paired PP deltas are retained.
The eligible256K prefill point does not improve in both paired comparisons. AR and other context cells are unchanged-path guards.
Local saved-walk replay, all 109 collected hashes and two external
retirement scans pass. Normal R757 remains selected pending the context-specific
admission decision; MTP optimization remains paused. Report: docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/INDEXER-WORD-MODEL256K-R843.md.


## 2026-11-07 — R843 decision and R849 complete reached-kernel audit

R843's sole changed256K cell has PPmean+0.0087468%, adjacent pairs+0.0969962%/-0.0793978%.
Retain the positive mean and R838 complete-operator positive, but keep the word
route private; no reproducible normal-model gain or fitted context cutoff is
claimed. Other-context PP and all ordinary AR entries are unchanged-path guards.
All768 samples and128 context rows remain;109hashes, exact saved replay and
external retirement passed. Normal R757 stays selected; no minimum gain floor.
Separate decision: `evidence/q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k/decision.json`.

R849 CPU-only audit binds71 reached own functions across40 compiled images,
covering99.96726% PP and99.93700% AR4 saved device duration. Full function bytes,
metadata/descriptor and geometry replay pass; two missing runtime buffer kernels
remain explicitly unbound. Catalog1253entries/1058unique names; actual traces
reach73 names. No compiler-declared scratch/spills among71 own entries;70wave32
and one actualwave64. Explicit argument count median8, full kernarg median288
includes hidden ABI fields. Dominant ordinary AR Q8 CU entry is already24B/3pointers,
8.710ms per saved forward. No new throughput, bandwidth or occupancy result.
First two analyzer failures retained; corrected full replay and9negatives pass.
Report: `docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/REACHED-KERNEL-DEPTH-R849.md`.

R848 original no-thinking/MTP Mini remains the sole admitted .157 scope, unchanged.
R847 masked build never staged/admitted and needs fresh predecessor-bound scope
after Mini closure. No new GPU work, optimization default, cleanup or future grant.


## 2026-11-07 — R850 saved changed-call Q8 closure

CPU-only replay of both R822 profiles matches all5901 normalized AR dispatches
and488 generic-Q8 pairs, on one target queue per step. The228 actually changed
CU calls add9054ns;260unchanged generic calls add62159ns;other AR kernels
subtract68348ns. Total kernel delta2865ns, gap62352ns and span65217ns close
with zero residual. Ten altered-order/shape/queue/route/interval cases fail.
A JSON integer-key comparison error remains as original exit1; the exact
serialization-domain correction and independent integer CSV review pass.

The earlier R806 positives and R822 unprofiled AR-0.133417% result remain.
No whole-model or physical cache/clock/host cause is inferred from two profiles;
no retrospectively fitted graph-only selector or unchanged retry is introduced.
R849's dominant8.710ms Q8 CU input is a different unchanged path.
Report: `docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q8-CHANGED-CALL-CLOSURE-R850.md`.
Mini R848 remains sole .157 owner; no build, GPU/model request, default change,
foreign action or future grant from this audit. Goal and HC actual-build/device
qualification remain open.
