<!-- SPDX-License-Identifier: MIT -->
# Original no-thinking and embedded-MTP Mini R891

Status: active. No task verdict or complete quality result is available in this
publication. The partial observation below is not the final task duration or
a canonical throughput benchmark.

Latest bounded observation:2026-11-08T03:36:14UTC. The first task remains
active with214 native agent steps,191consecutive repeated action/feedback
lists and182identical complete roundtrips. Earlier snapshots below remain
dated evidence;none is a task verdict.

## Frozen execution

- Run: `halo-q2-mini-nothink-mtp-20261108-r891`, admitted
  2026-11-08T02:38:47.049555UTC on `.157`.
- Plan SHA256:
  `305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26`.
- Original Mini/Harbor/Terminus-2, 19 original Core-19 tasks, C1, one attempt
  each, original prompts, sampling, verifiers and timeouts. Continue through
  native task failures. No task, harness or model-setting patch during the run.
- Saved R886 server SHA256:
  `b1bf65620194edb9a984c5e70aab42eb944a8ad7ddd7a77f18d34484cdf26b04`.
- `--thinking off --mtp`; embedded predictor, context262144/Yarn2,
  prefill chunk2048, output limit16384, automatic RAM KV and live cache ON.
- CPU100C, original agent timeout10800s, whole scope218700s. Standing
  owner-waived FD/port policy remains explicit; no acquired-lock claim.
- Original owned task/container/process closure, independent review,
  strong/release/external checks and local collection remain automatic.

Keeper1705220/start150669674 and server1705225/start150669693 are verified live
in both observations below. R890's earlier receipt-reader failure occurred
locally before SSH/stage; it never started a task or model request.

## Live first-task repetition, 2026-11-08T03:21:50UTC

The original first task, `break-filter-js-from-html`, is still running.
Bounded read-only inspection of its native trajectory shows:

| Observation | Value |
|---|---:|
| Native agent steps | 159 |
| Agent steps with observations | 159 |
| Steps with zero accounted prompt and completion tokens | 0 |
| Consecutive identical ordered command lists | 136 |
| Consecutive identical ordered observation-content lists | 136 |
| Consecutive identical message + commands + observations | 127 |
| Empty terminal wait commands | 0 |
| Recorded scheduler failures / output-validation errors | 0 / 0 |
| Recorded empty completions | 0 |
| Recorded per-request token-repetition episodes | 0 |
| Reasoning tokens | 0 |

This establishes repeated agent/tool exchanges beyond the within-response token
detector's scope. It explains why zero core error counters do not establish
normal task progress. It does not identify a model, cache, MTP, template,
numerical-kernel or harness cause. Identical visible output does not prove
that all hidden task state is unchanged. No task verdict is inferred.

The repeated native calls fall into the closed `cat` and `python` command
categories. Counts and SHA256 fingerprints are exported; command text, agent
responses and token-ID values are not. Two assertion/traceback text markers
and one missing-file marker occur across the entire partial trajectory; these
are not counts of distinct harness exceptions or a final verifier outcome.

At this observation, core counters record160 completed requests while the
saved trajectory contains159 agent steps. These are consecutive live reads,
not an atomic snapshot; the audit does not classify the one-request difference
as lost work. The native trajectory interval is02:39:57.830242 to03:21:38.133631UTC.

The earlier03:19:34UTC snapshot already showed151 agent steps,128 consecutive
identical command lists and119 identical consecutive agent messages. The
second snapshot adds observation-content and complete-roundtrip comparisons.
Both observations preserve the exact native-file hashes and live identities.

## Repetition boundary and growing history, 03:36:14UTC

The repeated action/feedback sequence starts at zero-based agent index23,
02:46:52.190605UTC,with12,406accounted prompt tokens. It reaches the saved
snapshot's final agent step213:191consecutive exchanges spanning2,954.610434s
between native timestamps. The completely identical message/action/feedback
sequence starts at index32,02:49:10.116557UTC,and continues182turns. These
spans describe native step timestamps,not isolated device or model latency.

Within the191-exchange sequence,the accounted prompt grows strictly at every
transition:12,406to114,991tokens,190increases,no equal or decreasing count.
The latest recorded answer accounts for418tokens. A subsequently reported
prefill frontier has115,409cached/context tokens and122new tokens:

```text
114991 previous prompt + 418 previous answer = 115409 reported cached prefix
115409 reported context + 122 new tokens = 115531 reported observed tokens
115531 < 262144 configured context capacity
```

These counts contradict an explanation based only on a fixed prompt length or
context overflow at the observed start. They do not prove physical token-ID
identity,correct recurrent/KV contents or correct use of all earlier messages.
The trajectory and management telemetry are consecutive live reads,not one
atomic per-request trace. No cache/MTP/kernel root cause is inferred.

The automatic RAM cache reports a12,189,292,407byte budget at this observation,
with three retained entries;it is not a fixed4GB setting. Snapshot/cache-policy
and timing totals remain application observations,not the canonical PP2048
benchmark. The first repeated sequence already begins around12K,well before
the current reported115Kfrontier and256Kcapacity.

Three additional asymmetric CPU controls verify the longest-run boundary,
preceding step,growing usage,changed feedback under unchanged actions,privacy
and rejection of invalid/empty usage or reversed timestamps. They pass;the
source/observation binding replay also exits0,CPU peaks51.875/51.625C.
The qualified original count reader is reused without altering its admission,
identity,read-size,timeout or no-restart behavior.

`inspect-repetition-boundary.py`,
`active-repetition-boundary-20261108T033614518349Z.json`,
`qualify-boundary.py` and `repetition-boundary-qualification.json` retain this
read-only observation and all source hashes. Shared analysis and controls are
`tools/qualification/mini_trajectory_boundary.py` and its test file.

## Separate host-build follow-up, not a loop diagnosis

The actual R886 adapter compile command contains no explicit `-O` argument;
it preserves a historical qualification recipe. The executor's recorded
command contains`-O2`,and the new Q8 numerical unit uses its qualified`-O3`
recipe. The public product build driver explicitly requests`Release`.
The missing explicit adapter setting is a follow-up to inspect,not proof of
the compiler driver's effective mode or of a measured host bottleneck.

A controlled host-only optimization comparison may be useful after the active
Mini and already prepared SSM work. It must preserve assertions,feature macros,
floating-point contract,all numerical objects and the matched benchmark. No
such candidate is built/admitted here. The same historical host profile was
retained in R888's comparison;this finding does not identify the PP2K delta or
explain the repeated agent exchanges. Actual command/receipt hashes are bound
in `repetition-boundary-qualification.json`.

## Audit qualification and limits

Five local CPU unit cases cover unequal messages/actions, zero-usage steps,
batched commands versus turns, changing feedback under identical actions,
malformed/empty data rejection and exclusion of private test strings from
the exported records. They pass with CPU peak51.375C; the final binding replay
passes with peak51.875C. No GPU or model request is started by the audit.

The reader also replays exact hash-bound historical R871 native trajectories:
the first task has13 agent steps and no zero-usage steps; the timed-out
`fix-ocaml-gc` has1,193 agent steps,895with zero accounted usage. Those895
steps are not relabelled as895 neural malformed responses. This replay is
historical evidence, not an R891 result or a matched quality comparison.

Evidence under `evidence/halo-q2-mini-nothink-mtp-20261108-r891/`:

- `inspect-active-task.py`: bounded read-only observer; no task/restart path.
- `active-task-audit-20261108T031934455264Z.json` and
  `active-task-audit-20261108T032151062210Z.json`: exact partial observations.
- `mini-trajectory-audit-initial.py`: preserved first counter implementation.
- `qualify-live-audit.py`, `live-audit-qualification.json` and thermal records:
  source/observation custody, five CPU controls and actual saved-trace replay.

The shared count-only implementation is
`tools/qualification/mini_trajectory_audit.py`; it does not change Harbor or
the live server. Per-request token repetition and repeated cross-turn actions
remain separate observations. Zero recorded errors is never an all-clear for
the latter.

## Remaining work

- [x] Verify actual thinking-OFF/MTP-ON execution and exact live identities.
- [x] Inspect the first native trajectory and distinguish action repetition
  from within-response token repetition and empty/zero-usage turns.
- [x] Locate the observed repetition boundary and check growing prompt/frontier
  accounting without claiming correct physical KV state.
- [ ] Collect all19 original task verdicts, wall times, warnings and exceptions.
- [ ] Investigate the repetition cause using complete native evidence; no
  kernel/MTP/cache cause or unproductive-loop root cause is established yet.
- [ ] Complete original collection/hash/review/strong closure/release/external
  verification before another `.157` optimization window.

No task is stopped, retried or modified by this inspection. No quality
promotion, additional speed measurement or future device grant is created.
