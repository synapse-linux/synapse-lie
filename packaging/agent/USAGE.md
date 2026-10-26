<!-- SPDX-License-Identifier: MIT -->
# lie-agent development archive

Use the absolute bin/lie-agent path from the extracted version directory, or
add that bin directory to PATH explicitly. Its adjacent lie-agent-child is
required for managed tools and optional runners. No shell hook or daemon is
installed. The manual is share/man/man1/lie-agent.1. Read [installation and
rollback](INSTALL.md) and [notices](NOTICES.md) before activation.

## Persistent sessions

Run lie-agent in a project to display that project's active and historical
sessions. Choose a live session to attach, or resume a stopped one. Git
worktrees have separate identities. Outside Git, the launch folder identifies
the workspace. Closing the terminal detaches; the owner continues in tmux.
Return to the same folder and run lie-agent again to find it.

```sh
lie-agent new --name review \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
lie-agent sessions --jsonl
lie-agent attach SESSION_ID
lie-agent stop SESSION_ID
lie-agent resume SESSION_ID --detach
```

Set LIE_AGENT_TMUX to an existing tmux>=3.2 executable if it is not on PATH.
The current CPU/PTY qualification uses 3.8. Only one client has input control;
additional clients observe. attach --take-control transfers control explicitly.
Terminal attachment and active work are separate states. Retained native close
can keep an owner alive after stop; verify retirement before replacement.

## Foreground tools and explicit profiles

```sh
lie-agent run --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model --prompt 'Inspect the parser' --jsonl
```

Native reading tools need no write grant. --allow-write and --allow-command
authorize their corresponding effects for that invocation. Project instructions,
tool descriptions and plugins do not grant permission. The model can propose
actions; C validates arguments, policy and durable effect state before dispatch.
Foreground continuation uses --session SESSION_ID and the manual backend/model
options again; a discovered selection instead restores its saved destination.
Set --state-dir to a private absolute directory to isolate state explicitly.
Use --api-key-env NAME for a named credential; do not put secrets in examples.

Choose REMOTE or NATIVE at compilation with -DLIE_AGENT_BACKEND=REMOTE|NATIVE.
The standalone archive is REMOTE-only. A NATIVE build requires the shared core
and a tool-capable provider; pass --model-path /absolute/model.gguf to that binary.
--build-info and share/lie-agent/build.json identify the variant. There is no
runtime --backend or LIE_AGENT_BACKEND environment override. Session continuation
requires a matching variant. Neither build substitutes synthetic model output.

The optional extensions archive provides share/lie-agent/extensions/runner.mjs,
compiled/sdk declarations and compiled/examples reference plugins. Node 22.23.0
is external. Edit share/lie-agent/examples/plugins.example.json into a private
profile with canonical absolute version-directory paths, then pass --plugins
/absolute/profile.json explicitly. These are trusted plugins. The runtime does
not download a compiler, dependency or module during a turn.

Edit mcp.example.json to match an explicitly configured MCP server and exported
tools. --mcp loads that profile, and mcp-catalog --mcp FILE inspects its catalog
without model inference. Server hints grant no additional effect permissions.
The separate codemode archive includes its pinned host/runtime composition.
Follow [codemode setup](CODEMODE.md) to create a private profile after extraction,
then pass --codemode explicitly. Nested C/TypeScript/MCP calls keep their own
policy and durable effect identities.

## Context limits

The context planner uses explicitly labelled estimates. Optional plugin
before_request hooks also have a 256 KiB frame budget. When the input cannot
fit, the session returns needs_context while keeping the runner available.
--auto-compact opts into bounded prefix compaction; original messages/results
remain in the journal. Summary requests consume the same --max-turns and
--max-total-tokens budget as ordinary requests. A larger history can therefore
require an explicitly larger run budget. Compaction does not grant permissions
or resolve uncertain effects.

## Observation and recovery

--observe opts a new session/run into authenticated loopback SSE on an ephemeral
port. observer SESSION_ID returns event/snapshot URLs and a private header-file
path. Supply that file using curl --header @FILE. The credential rotates with
the owner; neither model API keys nor the observation token enter the journal.
Expired or previous-owner cursors require a fresh snapshot. A slow observer
does not hold model events or cancel the run.

effects SESSION_ID inspects interrupted operations. reconcile SESSION_ID
--report FILE records an explicit operator resolution; it does not replay the
operation. Uncertain effects must be reconciled before new work. Never assume
an HTTP disconnect or restored backup means an external action did not happen.

Exit codes are 0 completion, 1 failure, 2 invalid input, 3 a required
approval/reconciliation/context/storage decision, 4 pending persistent
retirement and 130 cancellation. JSONL is locale-neutral; CLI text is US English.
Real-model behavior, physical environments, full optional runtimes and published
version upgrade/rollback remain first-release qualifications.
