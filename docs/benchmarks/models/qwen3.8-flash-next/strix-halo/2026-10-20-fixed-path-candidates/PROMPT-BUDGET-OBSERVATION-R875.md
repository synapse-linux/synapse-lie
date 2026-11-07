<!-- SPDX-License-Identifier: MIT -->
# R875: shared prompt-budget observation, CPU block

The new C17 observation retains the prompt-preparation token requirement and
output budget for the latest retired job, including refused requests. It is
implemented and passes focused CPU checks. **No new server/model run or
performance result is established.** Original Mini R871 continues unchanged.

## Closed source and CPU work

- [x] Add independent ABI1 `lie_prompt_budget_info` and shared
  `lie_core_prompt_budget_snapshot`; keep existing public request, completion,
  executor and state layouts unchanged. Private core/job storage is rebuilt
  coherently. Invalid output version/size leaves the caller's data unchanged.
- [x] Record the provider requirement before its existing context refusal.
  A BUFFER_SMALL requirement can exceed allocation; unprepared token-ID access
  remains invalid. A provider error has an unavailable count, not a fabricated
  zero. No truncation, automatic-output or explicit-budget decision changes.
- [x] Preserve caller zero for automatic output separately from the captured
  core cap, including the later unchanged clamp to remaining context. The first
  executed fixture caught an incorrect diagnostic value here; the correction
  changes the observation only. Its original SIGABRT/-6 and wrapper250 remain.
- [x] Publish one bounded latest-retirement record under the existing core gate.
  Expose the same data through an isolated HTTP JSON projector and
  `/actuator/llm.prompt_budget`. Match its job_id before joining a separately
  sampled completion. Budget fit is not an inference/retirement success gate.
  No prompt, token ID, error text, model forward or new thread is introduced.
- [x] Compile all43 current core-target C17 units in normal and sanitized
  configurations. Run eight actual executables: new budget and JSON fixtures,
  original scheduler and context regressions, each normal and ASan/UBSan with
  LeakSanitizer requested. All106 commands exit0; stderr files are empty.
  Each configuration covers seven budget cases, four budget ABI refusals,
  four JSON cases and three JSON ABI/null refusals. The real HTTP caller also
  compiles. Peak local CPU70C, below the98C local guard; GPU visibility masked.
- [x] Bind24 retained CPU helper archives. All private core sources and the
  synthetic executor are rebuilt; the old private core archive is not linked.
  Helper dependencies are not all sanitizer-instrumented. Fixtures perform no
  neural inference and do not establish actual Qwen tokenizer/model behavior.
- [x] Preserve four failed manual build/link recipes, then the failed metadata
  assertion, separately from the passing attempt6. Their statuses are not
  rewritten. The retained compile database contains only libuv entries and is
  not treated as a recovered core recipe. Required CMake feature definitions,
  literal CPU dependencies and installed system link flags are explicit in the
  successful direct-compiler recipe. No dependency is installed.
- [x] Recheck the frozen R874 inventory against the prior source commit:
  all five changed core/header files retain their old bytes in that capsule,
  and the new header is absent. R874's armed follow-up and R871's saved server
  are unchanged; neither includes this observation block.

## Remaining qualification

- [ ] Execute the two registered real CTests and link a coherent server after
  an available target scope. Local CMake/CTest is unavailable; the eight direct
  compiler executions above are reported separately, not called CTest.
- [ ] Observe actual original-Qwen refusals with the new artifact, preserving
  the native Mini/Harbor/task/sampling configuration. Current R871 exposes no
  rejected prompt requirement, so these fixtures cannot fill that missing fact.
- [ ] Explain the physical-token/output-budget discrepancy before choosing a
  behavioral fix. No silent context truncation, estimate-based capacity change,
  requantization or primary-cause claim follows from this diagnostic alone.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r875-prompt-budget-observation/`.
`CPU-qualification.json` is the compact source/command/runtime digest record;
the236201-byte full attempt6 command record, object files and executables stay
local. Failed recipes/source snapshots and exact statuses are retained. This
source block does not promote the Q8 hint, alter the current Mini or satisfy
the larger prefill/ordinary-decode objective.
