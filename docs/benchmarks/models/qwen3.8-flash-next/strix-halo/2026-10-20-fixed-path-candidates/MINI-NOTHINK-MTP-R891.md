<!-- SPDX-License-Identifier: MIT -->
# Original no-thinking and embedded-MTP Mini R891

Status: active. No task verdict or complete quality result is available in this
publication. The partial observation below is not the final task duration or
a canonical throughput benchmark.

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
- [ ] Collect all19 original task verdicts, wall times, warnings and exceptions.
- [ ] Investigate the repetition cause using complete native evidence; no
  kernel/MTP/cache cause or unproductive-loop root cause is established yet.
- [ ] Complete original collection/hash/review/strong closure/release/external
  verification before another `.157` optimization window.

No task is stopped, retried or modified by this inspection. No quality
promotion, additional speed measurement or future device grant is created.
