<!-- SPDX-License-Identifier: MIT -->
# lie-agent

lie-agent is a C17 terminal coding agent with native LIE or HTTP inference,
project sessions in tmux, explicit tool permissions and durable recovery.
The first private alpha is integrated into `develop` at `05f380c9f`.
Choose REMOTE or NATIVE during compilation; `--build-info` identifies the variant.
The [model catalog](MODELS.md) separates native provider support, remote compatibility
and tested agent profiles.
Read the [alpha support matrix](LIE-AGENT-ALPHA1.md) before choosing a package:
qualification covers the recorded runtime and model, and distribution remains pending.

## Start a project session

With a compatible installed **REMOTE** build, tmux>=3.2 and a configured tool-capable endpoint:

```sh
cd /absolute/project
lie-agent new --name review \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model
```

Supply the complete Chat Completions URL and a model actually served there.
`LIE_AGENT_ENDPOINT` and `LIE_AGENT_MODEL` can provide defaults. API credentials
come from `LIE_API_KEY` or the variable named by `--api-key-env`.

Close the terminal or detach with `Ctrl-b d` to leave the session running.
Return to the project and run `lie-agent` to see current and historical
sessions. `stop` and `/exit` request shutdown; `resume` reconstructs a stopped
conversation without replaying interrupted effects.

## Find the task

| Task | Guide |
| --- | --- |
| Build, stage components and run CPU fixtures | [Build and packaging](agent/BUILD.md) |
| Attach, resume, stop, remove sessions and inspect storage | [Sessions](agent/SESSIONS.md) |
| Choose HTTP/direct inference, discover LIE and observe SSE | [Inference and observation](agent/INFERENCE.md) |
| Read/patch files, allow commands and settle interrupted effects | [Tools and recovery](agent/TOOLS-AND-RECOVERY.md) |
| Load project instructions, manage budgets and compact history | [Context](agent/CONTEXT.md) |
| Configure trusted TypeScript, MCP and CodeMode | [Extensions](agent/EXTENSIONS.md) |
| Select qualified archives and check support limits | [0.1.0-alpha.1](LIE-AGENT-ALPHA1.md) |

The [technical reference](../reference/AGENT.md) specifies the versioned
contracts. The [implementation plan](../development/SYNAPSE-LIE-AGENT-PLAN.md)
separates first-alpha work from later features. Development test narratives
and failures live in the [validation history](../development/agent/VALIDATION.md).

<details>
<summary>Links to sections from the former single-page guide</summary>

<a id="build-and-verify"></a>
[Build and verify](agent/BUILD.md#build-and-verify)

<a id="development-archives-and-isolated-install"></a>
[Development archives and isolated install](agent/BUILD.md#development-archives-and-isolated-install)

<a id="persistent-interactive-sessions"></a>
[Persistent interactive sessions](agent/SESSIONS.md#persistent-interactive-sessions)

<a id="remove-sessions-and-configure-retention"></a>
[Remove sessions and configure retention](agent/SESSIONS.md#remove-sessions-and-configure-retention)

<a id="workspace-storage-quota"></a>
[Workspace storage quota](agent/SESSIONS.md#workspace-storage-quota)

<a id="state-and-results"></a>
[State and results](agent/SESSIONS.md#state-and-results)

<a id="foreground-http-usage"></a>
[Foreground HTTP usage](agent/INFERENCE.md#foreground-http-usage)

<a id="direct-lie-usage"></a>
[Direct LIE usage](agent/INFERENCE.md#direct-lie-usage)

<a id="finite-lie-discovery"></a>
[Finite LIE discovery](agent/INFERENCE.md#finite-lie-discovery)

<a id="authenticated-local-sse-observation"></a>
[Authenticated local SSE observation](agent/INFERENCE.md#authenticated-local-sse-observation)

<a id="native-tools-and-permissions"></a>
[Native tools and permissions](agent/TOOLS-AND-RECOVERY.md#native-tools-and-permissions)

<a id="large-tool-results-and-artifacts"></a>
[Large tool results and artifacts](agent/TOOLS-AND-RECOVERY.md#large-tool-results-and-artifacts)

<a id="reconcile-an-interrupted-effect"></a>
[Reconcile an interrupted effect](agent/TOOLS-AND-RECOVERY.md#reconcile-an-interrupted-effect)

<a id="project-guidance-and-context-budgets"></a>
[Project guidance and context budgets](agent/CONTEXT.md#project-guidance-and-context-budgets)

<a id="compact-older-conversation-history"></a>
[Compact older conversation history](agent/CONTEXT.md#compact-older-conversation-history)

<a id="trusted-typescript-plugins-development"></a>
[Trusted TypeScript plugins (development)](agent/EXTENSIONS.md#trusted-typescript-plugins-development)

<a id="mcp-client-development"></a>
[MCP client (development)](agent/EXTENSIONS.md#mcp-client-development)

<a id="select-mcp-resources-and-prompts"></a>
[Select MCP resources and prompts](agent/EXTENSIONS.md#select-mcp-resources-and-prompts)

<a id="optional-upstream-sdk-qualification"></a>
[Optional upstream SDK qualification](../development/agent/VALIDATION.md#optional-upstream-sdk-qualification)

<a id="finite-cpu-resource-qualification"></a>
[Finite CPU resource qualification](../development/agent/VALIDATION.md#finite-cpu-resource-qualification)

<a id="target-qualification-history"></a>
[target-qualification-history](../development/agent/VALIDATION.md#target-qualification-history)

<a id="alpha1-candidate-acceptance"></a>
[Alpha1 candidate acceptance](../development/agent/VALIDATION.md#alpha1-candidate-acceptance)

</details>
