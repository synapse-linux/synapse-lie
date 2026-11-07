<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, no thinking and embedded MTP: R848

## Running, 2026-11-07

Latest verified status, **05:42:22 UTC**: six of19 tasks are terminal;
`break-filter-js-from-html` ends with `BadRequestError`, reward `{}`.
The other five completed tasks are PASS, reward1.0, and task7 is active under
the original keeper/server, with no release yet.
The original suite continues; this is a partial result.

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
The original suite can take hours; an observation timeout is not task failure,
termination or authority to restart. Final task results and PP/TG remain pending.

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
