<!-- SPDX-License-Identifier: MIT -->
# Development documentation

Implementation planning and validation, separate from user benchmarks.

[Canonical roadmap and restart record](ROADMAP.md) ·
[Backend roadmap](../BACKEND.md) · [Coordination](../COORDINATION.md) ·
[Progress](../PROGRESS.md) · [Reactive inference](../INFERENCE-REACTIVE.md)

- [lie-agent current qualification and historical audit index](validation/README.md).
- [lie-agent dated implementation history](agent/HISTORY.md).
- [lie-agent connections: C function table, native/server inference, mDNS discovery and reactive SSE/gRPC events](SYNAPSE-LIE-AGENT-INFERENCE.md).
- [lie-agent implementation plan: first deployable alpha, persistent tmux sessions, MCP client and release gates](SYNAPSE-LIE-AGENT-PLAN.md).
- [LIE optional mDNS publisher, public readiness and finite agent discovery](../MDNS-DISCOVERY.md).
- [lie-agent trusted TypeScript SDK and runner component: build, protocol and qualification](../../agent-extensions/README.md).
- [lie-agent pinned codemode/QuickJS worker component and C-runner qualification](../../agent-codemode/README.md).
- [lie-agent declared MCP schema/credential contract audit and concrete remaining faults](validation/agent-mcp-contract-audit-2026-10-24.json).
- [lie-agent C MCP live catalogs, freshness and product qualification](../reference/AGENT.md#mcp-live-catalogs-and-freshness).
- [lie-agent actual upstream MCP SDK interoperability matrix and dependency pins](../reference/AGENT.md#upstream-mcp-sdk-interoperability-qualification).

- [Reactive completion plan: source gaps, ordered slices and acceptance gates](../INFERENCE-REACTIVE.md#completion-plan--source-audit-of-develop-october-9-2026).

- [MTP development: usage, shared-core contract and remaining gates](MTP.md).
- [VISION development: usage, shared-core contract and remaining gates](VISION.md).
- [Environment and baseline admission](BASELINE.md).
- [Complete prompt retention under cache pressure](CACHE-PROMPT-RETENTION.md).
- [Shared reactive C core — first extraction](CORE-EXTRACTION.md).
- [C17 dense sampler — ownership, build controls and qualification](C17-SAMPLING.md).
- [DS4 directional steering — bank, policy, provider operators and pending GPU gates](STEERING.md).
- [Shared core semantic event contract](../reference/EVENTS.md).
- [C17 engine and HTTP refactoring roadmap](REFACTORING-ROADMAP-2026-10-14.md)
  and [dated source and branch audit](REFACTORING-AUDIT-2026-10-14.md).
- [Read-only DS4 coverage comparison](DS4-COVERAGE.md).
- [Long-context prefill: measurements and optimization boundaries](PREFILL-ANALYSIS.md).
- [Benchmark closure and the 1M context gate](TEST-COVERAGE-LONG-CONTEXT.md).
- [Gemma 4 routed-expert conversion recipe](GEMMA4-ROUTED-QUANT.md).
- [Qwen3.6 routed-expert conversion recipe and Hugging Face staging files](QWEN36-ANTIREZ-QUANT.md).
- [Offline recipe tests and retained model publication metadata](../../data/model-recipes/README.md).

## Validation protocols

- [Long-context recall and continuation through 1M](protocols/LONG-CONTEXT-RECALL-GPU-PROTOCOL.md).
- [CORE-GPU-PROTOCOL](protocols/CORE-GPU-PROTOCOL.md).
- [KVC-GPU-PROTOCOL](protocols/KVC-GPU-PROTOCOL.md).
- [PERFORMANCE-PROTOCOL](protocols/PERFORMANCE-PROTOCOL.md).
- [SSD-GPU-PROTOCOL](protocols/SSD-GPU-PROTOCOL.md).
- [SSD-HTTP-PROTOCOL](protocols/SSD-HTTP-PROTOCOL.md).
- [STATE-GPU-PROTOCOL](protocols/STATE-GPU-PROTOCOL.md).
