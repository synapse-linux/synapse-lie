<!-- SPDX-License-Identifier: MIT -->
# Agent contracts

The authoritative agent core is C17. Native and HTTP backends share a C
function table; tool policy, durable effects, resource accounting and process
retirement remain owned by LIE. The first native slice uses an explicit
opt-in transitional Gufo C++/HIP adapter.

These are alpha development contracts. The journal is schema 3, workspace
index and quota schema 1, backend ABI 1 and JSONL schema 1. They do not imply
compatibility with a previously published release.

| Contract | Contents |
| --- | --- |
| [Backend ABI and ownership](agent/BACKENDS.md) | Function table, event loans, capability declarations and retirement. |
| [CodeMode policy and lifecycle](agent/CODEMODE.md) | Gateway/root policy, nested results, quotas and worker retirement. |
| [TypeScript runner and C policy](agent/EXTENSIONS.md) | Protocol, typed callbacks, writer leases and child-effect dispatch. |
| [MCP catalog, policy and context](agent/MCP.md) | Catalog freshness, credentials, resources/prompts and cache semantics. |
| [MCP transports and interoperability](agent/MCP-TRANSPORTS.md) | Stdio, Streamable HTTP, notification streams and SDK qualification. |
| [Server publication and discovery](agent/DISCOVERY.md) | mDNS directory, metadata probes and saved endpoint selection. |
| [Durable state and effects](agent/STATE.md) | Commit frontiers, nested effects, callback groups and reconciliation. |
| [JSONL and local SSE contracts](agent/EVENTS.md) | Versioned events, durable cursors, snapshots and bounded observers. |
| [Context and artifact contracts](agent/CONTEXT.md) | Instruction snapshots, budgets, compaction projections and result objects. |
| [Session control, removal and quota](agent/SESSIONS.md) | IPC identities, input ownership, retention and workspace accounting. |

[User guide](../guides/LIE-AGENT.md) ·
[Support matrix](../guides/LIE-AGENT-ALPHA1.md) ·
[Validation index](../development/validation/README.md)

<details>
<summary>Links to sections from the former contract page</summary>

<a id="backend-abi-1"></a>
[Backend ABI 1](agent/BACKENDS.md#backend-abi-1)

<a id="session-owned-codemode-provider"></a>
[Session-owned codemode provider](agent/CODEMODE.md#session-owned-codemode-provider)

<a id="installed-codemode-component-and-private-profiles"></a>
[Installed codemode component and private profiles](agent/CODEMODE.md#installed-codemode-component-and-private-profiles)

<a id="trusted-plugin-runner-component"></a>
[Trusted plugin runner component](agent/EXTENSIONS.md#trusted-plugin-runner-component)

<a id="owned-job-tree-and-writer-lease"></a>
[Owned job tree and writer lease](agent/EXTENSIONS.md#owned-job-tree-and-writer-lease)

<a id="development-product-plugin-profile"></a>
[Development product plugin profile](agent/EXTENSIONS.md#development-product-plugin-profile)

<a id="callback-data-and-lifecycle-profile"></a>
[Callback data and lifecycle profile](agent/EXTENSIONS.md#callback-data-and-lifecycle-profile)

<a id="product-sdk-dispatch"></a>
[Product SDK dispatch](agent/EXTENSIONS.md#product-sdk-dispatch)

<a id="c-schema-profile"></a>
[C schema profile](agent/EXTENSIONS.md#c-schema-profile)

<a id="mcp-product-registry-and-policy"></a>
[MCP product registry and policy](agent/MCP.md#mcp-product-registry-and-policy)

<a id="mcp-credential-rejection-and-recovery"></a>
[MCP credential rejection and recovery](agent/MCP.md#mcp-credential-rejection-and-recovery)

<a id="mcp-live-catalogs-and-freshness"></a>
[MCP live catalogs and freshness](agent/MCP.md#mcp-live-catalogs-and-freshness)

<a id="discovery-freshness-and-capability-changes"></a>
[Discovery freshness and capability changes](agent/MCP.md#discovery-freshness-and-capability-changes)

<a id="mcp-resource-and-prompt-context"></a>
[MCP resource and prompt context](agent/MCP.md#mcp-resource-and-prompt-context)

<a id="resource-result-cache"></a>
[Resource result cache](agent/MCP.md#resource-result-cache)

<a id="mcp-stdio-client-component"></a>
[MCP stdio client component](agent/MCP-TRANSPORTS.md#mcp-stdio-client-component)

<a id="mcp-streamable-http-client-component"></a>
[MCP Streamable HTTP client component](agent/MCP-TRANSPORTS.md#mcp-streamable-http-client-component)

<a id="mcp-notification-stream-component"></a>
[MCP notification stream component](agent/MCP-TRANSPORTS.md#mcp-notification-stream-component)

<a id="upstream-mcp-sdk-interoperability-qualification"></a>
[Upstream MCP SDK interoperability qualification](agent/MCP-TRANSPORTS.md#upstream-mcp-sdk-interoperability-qualification)

<a id="server-publication-boundary"></a>
[Server publication boundary](agent/DISCOVERY.md#server-publication-boundary)

<a id="finite-discovery-directory-and-metadata-probe"></a>
[Finite discovery directory and metadata probe](agent/DISCOVERY.md#finite-discovery-directory-and-metadata-probe)

<a id="selected-discovery-connection"></a>
[Selected discovery connection](agent/DISCOVERY.md#selected-discovery-connection)

<a id="durable-frontiers"></a>
[Durable frontiers](agent/STATE.md#durable-frontiers)

<a id="nested-effect-journal-schema-3"></a>
[Nested effect journal schema 3](agent/STATE.md#nested-effect-journal-schema-3)

<a id="callback-group-journal-schema-3"></a>
[Callback group journal schema 3](agent/STATE.md#callback-group-journal-schema-3)

<a id="operator-reconciliation"></a>
[Operator reconciliation](agent/STATE.md#operator-reconciliation)

<a id="jsonl-schema-1"></a>
[JSONL schema 1](agent/EVENTS.md#jsonl-schema-1)

<a id="local-observation-schema-1"></a>
[Local observation schema 1](agent/EVENTS.md#local-observation-schema-1)

<a id="context-contract-version-1"></a>
[Context contract version 1](agent/CONTEXT.md#context-contract-version-1)

<a id="context-projection-version-1"></a>
[Context projection version 1](agent/CONTEXT.md#context-projection-version-1)

<a id="artifact-contract-version-1"></a>
[Artifact contract version 1](agent/CONTEXT.md#artifact-contract-version-1)

<a id="session-removal-and-retention-schema-1"></a>
[Session removal and retention schema 1](agent/SESSIONS.md#session-removal-and-retention-schema-1)

<a id="session-control-protocol-1"></a>
[Session control protocol 1](agent/SESSIONS.md#session-control-protocol-1)

<a id="terminal-input-policy-2"></a>
[Terminal input policy 2](agent/SESSIONS.md#terminal-input-policy-2)

<a id="workspace-quota-admission-1"></a>
[Workspace quota admission 1](agent/SESSIONS.md#workspace-quota-admission-1)

<a id="native-results-consumed-by-codemode"></a>
[Native results consumed by codemode](agent/CODEMODE.md#native-results-consumed-by-codemode)

<a id="target-cpu-and-task-measurement-history"></a>
[target-cpu-and-task-measurement-history](../development/agent/VALIDATION.md#target-cpu-and-task-measurement-history)

</details>
