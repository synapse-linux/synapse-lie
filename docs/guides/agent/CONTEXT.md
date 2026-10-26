<!-- SPDX-License-Identifier: MIT -->
# Project instructions and context

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Project guidance and context budgets

The C owner reads `AGENTS.md` from filesystem ancestors through the workspace,
the launch directory within that workspace and remembered file-tool scopes.
More specific paths are ordered after their ancestors. Documents must be regular
UTF-8 files without NUL or symlink traversal. Limits are 32 KiB per document,
64 documents and 256 KiB of source text; an invalid or unreadable document fails
explicitly instead of being silently truncated. Directory walks and remembered
scopes each have a limit of 64. Changes observed while reading a document are
refused.

Before a generation request, a versioned `context.instructions` event preserves
the ordered documents, source text, per-file hashes and snapshot fingerprint.
An unchanged snapshot reuses its fingerprint. Project text cannot authorize
commands or patches. Native proposals retain the instructions fingerprint that
was visible when they were generated. Before dispatch, the owner rereads the
guidance and discovers scopes for `read_file`, `list_files` and `apply_patch`.
A changed fingerprint or newly discovered instruction file completes the
prepared proposal with `project_instructions_changed` and
`execution_started=false`, then supplies refreshed guidance for model review.
An invalid scoped path produces `instruction_scope_unavailable`. No tool is run
by that rejection. A globally invalid instruction document stops the run before
dispatch so it can be corrected. External editors are outside cooperative
workspace locking; this check is an observation, not filesystem isolation.

The context planner uses this explicit heuristic:

```text
prompt estimate = ceil(encoded request UTF-8 JSON bytes / 3)
                  + 64 * message count + 128 * tool count + 256
request reservation = prompt estimate + max output tokens
```

This is not exact tokenization or a proven upper bound. `context.budget` reports
`prompt_tokens_exact=null`; `--context` defaults to 8192 and must match a qualified
model profile. `--max-total-tokens` defaults to 262144 estimated reservations per
run and accepts at most 16777216. Admitted requests retain their reservations
even after error or cancellation. The direct core still owns its exact prepared
request admission. Observed usage is separately labelled as a provider report,
core observation or synthetic fixture observation.

A context or run-budget refusal yields exit 3, `run.finished.status=needs_context`
and persistent state `waiting_context`, without submitting that request. Original
messages remain in the journal, with references to large captured results in
session artifacts. Model-specific exact preflight tokenization remains to implement; real-model
context fit and compaction quality remain to qualify.

## Compact older conversation history

In a persistent session, `/compact` summarizes older history without executing
tools or requesting an ordinary agent answer. In foreground mode, use the full
session ID and its provider profile:

```sh
lie-agent run --session SESSION_ID --compact \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
```

`--compact` requires an existing session and no new prompt. Pending proposals
or uncertain effects must be completed/reconciled first; compaction cannot
dispatch them, even when tool authorization flags are present. Use `/continue`
or a separate foreground run explicitly after compaction. Creating a session
with `--auto-compact` persists opt-in automatic compaction when history exceeds
the declared context or projected-history byte limit. Without that option,
an over-budget request waits for an explicit decision.

The compactor keeps two recent complete bundles, preserves raw system/developer
messages and current user intent, and summarizes only an older complete prefix.
An assistant call and every correlated tool result form one indivisible bundle.
Current scoped project instructions are included verbatim outside compression.
Original messages/results remain in the journal; the summary is labelled data
and cannot authorize tools. A versioned projection links source/summary hashes,
covered sequence/count, model and prior projection. Source streaming can exceed
the old raw-history byte ceiling without loading the full source at once.

Summary requests use the same backend, monotonic operation counter and per-run
request/reservation budgets. Each request has at most 1024 output tokens, or the
lower configured output limit, and each retained summary is at most 32 KiB.
The model receives bounded UTF-8 source fragments and the preceding rolling
summary, with no tool catalog. A valid stop-finished text response and adapter
retirement are required. Summary text is not printed as the agent's answer.
JSONL budget, usage and retirement events distinguish `purpose=compaction`
from `purpose=agent`; `run.finished.model_requests` counts both.

Only the completed prefix projection commits. Cancellation, malformed summaries,
budget exhaustion or a transaction failure preserve the prior projection and
all originals. A new owner checks source hashes and the committed audit; missing
or damaged source/projection data is an explicit error. A lost partial summary
may require model computation again, never repetition of an external tool.
Compaction can still refuse when mandatory instructions/current intent/recent
bundles do not fit, no older complete prefix exists or the run budgets run out.
There is no silent truncation or guaranteed token saving. Real-model summary
quality, factual retention, cost and usefulness remain release qualifications.
