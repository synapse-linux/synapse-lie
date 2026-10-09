<!-- SPDX-License-Identifier: MIT -->
# Optional Harbor recovery compatibility

**Historical diagnostic bundle.** The owner requires the reference Core-19
benchmark to use original Terminal Bench Mini and original Harbor, without
this patch or a custom agent profile. The current restart excludes this bundle;
LIE must provide compatibility on the server side. Retained patched-client
experiments are separate evidence, not reference benchmark results.

This patch targets the retained **Harbor 0.20.0 / LiteLLM 1.103.2** client.
It is outside the LIE build/runtime: server, core and bench gain **no Python
dependency**. No installed package, task, grader or historical score is changed.

Each main-chat response is counted once, including truncation, with usage,
cost, reasoning, answer, available request identity and monotonic duration.
Final Harbor metadata retains `llm_attempts`. Failed/cancelled calls report
unknown usage rather than inventing zero server work. Typed Responses reasoning
items are preserved; summaries are not substituted for full reasoning.

Length and thought-only responses use iterative recovery. The optional patched
profile defaults to three logical calls, 49,152 received output tokens and a
1,800-second deadline per query. No partial JSON/XML commands are executed.
`llm_call_kwargs.lie_recovery` configures `max_attempts`, `max_output_tokens` and
`timeout_seconds`; these client controls never go to LIE. Token bounds are
checked between/after nonstreaming calls: one response may cross the bound,
but it is accounted and refused before command execution. The deadline covers
the entire query. The original outer generic-error retry decorator is removed;
LiteLLM's internal transport retries remain external. This is a distinct
benchmark profile, not a silent replacement of the historical run.

Reasoning replay retains Harbor's explicit `interleaved_thinking` setting.
Attempt evidence preserves both channels regardless. Context summarization and
subagent accounting retain upstream behavior and need separate qualification.

## Separate diagnostic environment

The [manifest](manifest.json) pins all input/output hashes; package version
alone is insufficient. Verify input hashes in a separate copy of Harbor, then
from the directory containing its `harbor/` package:

```sh
patch --dry-run --fuzz=0 -p1 < /path/to/harbor-0.20.0.patch
patch --fuzz=0 -p1 < /path/to/harbor-0.20.0.patch
```

Verify output hashes, including new `harbor/llms/recovery.py`. There is no
import-time hook or installer. A GPU run requires its own admission/profile.

The pinned benchmark prepends its `compat/harbor_prompt` startup hook, which
imports Terminus before an entry script runs. Inserting the private copy into
`sys.path` inside that script is too late: already imported installed modules
remain active. Use [launch.py](launch.py) to set `PYTHONPATH` before starting a
fresh interpreter. It preserves the benchmark's hook and verifies the actual
origins and hashes of all patched modules before invoking Harbor:

```sh
python3 compat/harbor-recovery/launch.py \
  --python /path/to/existing-venv/bin/python \
  --shadow /path/to/private-harbor-copy \
  --entry /path/to/existing-venv/bin/harbor --verify-only
```

Replace `--verify-only` with `-- run --config /path/to/job.json --yes` only in
an admitted task window. Task/grader sources and installed packages stay
unchanged. A prepared patch on disk is not proof that the running client uses it.

For a frozen Mini window, stage [window_entry.py](window_entry.py) as its private
`bin/harbor`, with the existing Harbor virtualenv's Python shebang. Stage
`launch.py` as `harbor-launch.py` and the patch manifest as
`harbor-patch-manifest.json` beside the window manifest. Its `inputs` binds both
files by byte size and SHA-256; `harbor_patch_manifest` must match the staged
patch manifest. The window also supplies `harbor_python`, `harbor_shadow_root`
and `harbor_executable`. Put this private `bin` first in the runner's `PATH`.
`harbor --lie-verify-private` checks the loaded modules before model startup;
all other arguments pass to the original Harbor executable. Preparation and
admission must verify the wrapper's own hash, just like other window inputs.

An external sequential runner can import `result(job_path, expected_task)`
from [trial_result.py](trial_result.py). It accepts the exact bare Mini name or
`terminal-bench/` plus that name, retaining the original identity and receipt
hash. A missing/unfinished/wrong/duplicate receipt raises an error; only reward
1 without an exception passes. An absent verifier result never becomes reward 0
or a pass. The caller must stop before another task on either error or non-pass.

[terminus-schema-profile.json](terminus-schema-profile.json) is an optional
fragment for the agent's `llm_call_kwargs`, not a whole benchmark configuration.
It constrains analysis, plan, commands and completion fields.
`require_response_format=true` forwards the explicit schema even if the model
catalog lacks capability information and disables LiteLLM's parameter dropping;
provider refusal remains an error.
Verify actual outgoing HTTP before claiming installed schema coverage.
This fragment changes neither sampling nor reasoning budget. An explicit LIE
`reasoning_budget` is a separate generation intervention needing quality tests.

## Offline checks and provenance

In the LIE worktree with retained evidence:

```sh
python3 compat/harbor-recovery/prepare.py
python3 compat/harbor-recovery/test_patch.py
python3 -B compat/harbor-recovery/test_trial_result.py
```

Preparation refuses changed source hashes and writes local copies only. Twelve
synthetic controls execute patched methods: usage/history, attempt/output/time
bounds, cancellation, transport error, schema forwarding and complete/incomplete
Responses reasoning. They do not import installed Harbor dependencies or run
network, terminal or model jobs. Six additional controls now use a private copy
of the installed Harbor 0.20.0 and LiteLLM 1.103.2 against an owned ephemeral
loopback HTTP fixture. They cover real constructors/decorators/serialization,
schema and reasoning-budget forwarding, length/empty recovery, exact usage,
attempt limits, deadline cancellation and the actual Terminus JSON parser.
External connections are denied; original package hashes remain unchanged.
These are CPU transport controls, not model or complete-task qualification.
The full Responses SDK/history path remains a separate gate.

The actual Mini startup hook is now included in launcher verification. The old
entry reproduces installed-module loading and leaks `lie_recovery` and
`require_response_format` onto HTTP. The corrected entry verifies all four
private module origins and passes the six transport controls with that hook
active. Twelve CPU receipt controls cover both task-name forms, verdicts,
exceptions and rejection paths. The
[failure and repair receipt](../../docs/development/validation/optimized-core19-launcher-2026-10-09.json)
retains the stopped GPU window separately from these CPU checks. The corrected
launcher has not yet completed an original-model task.

The [window-entry receipt](../../docs/development/validation/core19-window-entry-2026-10-09.json)
also verifies the actual `PATH` entry with the pinned runner's
`command_environment`, its original startup hook and the real Harbor executable.
CPU controls check module origins, Harbor version, the exact schema/budget8192
request, refusal of a changed launcher and the staged trial gate. No model,
terminal task or container is started by these controls.

Harbor's [v0.20.0 Apache-2.0 license](https://github.com/laude-institute/harbor/blob/v0.20.0/LICENSE)
is retained as [harbor-LICENSE](harbor-LICENSE). Upstream patch context/removed
lines retain that license. Synapse additions, helper and tests are MIT;
modified files carry a change notice. Upstream code is not relabeled as MIT.
