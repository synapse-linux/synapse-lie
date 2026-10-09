<!-- SPDX-License-Identifier: MIT -->
# Core-19 failure analysis

## Reasoning-enabled Q2: interrupted first task

The October9 `581c6d8b` run passes the selected original-Q2 HTTP reasoning,
tools and metrics controls, then stalls after its first terminal action batch.
It is deliberately stopped for diagnosis with zero graded tasks. This is not a
timeout result or a 0/19 score. All owned processes are closed and leases released.
The [interruption receipt](validation/core19-reasoning-interruption-2026-10-09.json)
preserves the complete collected evidence, actual failures and closure.

The server accounts for53,567 generated tokens,53,323 reasoning tokens and four
semantic validation errors, including the initial control probe. Only one agent
step reaches the saved trajectory. The installed Harbor client raises on a
`length` finish, discards the separate thought from the truncated continuation,
and recursively retries. Failed replies do not become saved agent steps.
The whole-agent deadline bounds this repeated work. An EOS inside an unclosed
thought produces a distinct semantic error; reaching the length cap alone does
not. The old logs cannot identify all four validation failures because those
raw responses were not retained.

The admitted profile is greedy. The independently pinned Gufo `f783fedb`
model preset for Qwen with thinking is temperature1, top_p0.95, top_k20 when
the client does not override them. That difference is established in source;
its causal effect is not yet measured. The successful historical Gufo19/19 run
uses UD-Q4 and unknown effective sampling overrides, so it is not a matched Q2
comparison. The native template already passes11,028 upstream oracle cases.
The short prompt also fits the RAM checkpoint budget with no eviction; cache
saturation cannot explain this stall, while numerical restore parity remains open.

Next: retain raw SSE and exact requests for a bounded deterministic first-turn
replay, compare first/repeated second-prompt execution, then greedy versus the
pinned model preset at equal output budgets. The original first assistant JSON
was normalized by ATIF, so even a successful deterministic replay must be labeled
a reconstruction, not a recovered original HTTP body. No task or grader changes
are part of this diagnostic. Full Core-19 resumes after the cause is addressed.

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
