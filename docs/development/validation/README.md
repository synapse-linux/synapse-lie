<!-- SPDX-License-Identifier: MIT -->
# lie-agent qualification records

## Current source validation

The [build-backend audit](agent-build-backend-2026-10-26.json) covers the new
compile-time REMOTE/NATIVE variants:40 REMOTE and48 native-composition CPU tests,
normally and with ASan/UBSan, plus final focused checks. Actual binary symbols
verify adapter separation even when REMOTE is configured beside core targets.
These tests use synthetic executors/HTTP peers and establish no new GPU or
original-model acceptance. New variant archives require target requalification.

## Previous alpha acceptance

The [integration audit](agent-alpha1-integration-audit-2026-10-25.json)
identifies the source8 runtime, actual ELF/archive hashes, eight strict
original-weight tasks, independent C17/journal replay, package consumers,
PTY cases and bounded G01–G09 acceptance. It was frozen before the owner
authorized merge `05f380c9f`; its pending-merge fields are historical. The
merged tree matches the reviewed composition exactly.

Use the [support matrix](../../guides/LIE-AGENT-ALPHA1.md) for present status
and the [implementation plan](../SYNAPSE-LIE-AGENT-PLAN.md) for remaining work.
LA12 has a passed isolated pilot; distribution and operational installation
remain pending. LA13–LA16 are later work.

## Historical records

| Area | Record | Meaning |
| --- | --- | --- |
| Original feature candidate | [Source20 acceptance](agent-alpha1-candidate-audit-2026-10-25.json) | Earlier artifacts; separate from source8 integration archives. |
| Core sessions | [tmux minimum](agent-tmux-minimum-audit-2026-10-25.json) | Actual 3.2 compatibility and retained fixture failures. |
| Plugins and MCP | [MCP contract](agent-mcp-contract-audit-2026-10-24.json), [upstream](agent-mcp-upstream-audit-2026-10-25.json) | Schema, credentials and actual SDK transport interoperability. |
| CodeMode | [Implementation](agent-codemode-implementation-audit-2026-10-24.json), [package](agent-codemode-package-audit-2026-10-25.json) | C-owned nested effects, retirement and optional payload. |
| Discovery/SSE | [Implementation](agent-discovery-observation-audit-2026-10-25.json), [target followup](agent-target161-approved-followup-audit-2026-10-25.json) | CPU contracts followed by physical LAN pilot and withdrawal. |
| Finite resources | [Resource qualification](agent-resource-qualification-audit-2026-10-25.json) | Bounded CPU campaign, not indefinite production endurance. |
| Installation | [Package](agent-package-audit-2026-10-25.json), [updated components](agent-resource-package-audit-2026-10-25.json) | Historical isolated consumers, no published-version downgrade guarantee. |
| Target progression | [CPU](agent-target161-current-cpu-audit-2026-10-25.json), [native build](agent-target161-native-build-audit-2026-10-25.json), [source18](agent-target161-source18-acceptance-audit-2026-10-25.json) | Each source/configuration retains its own failures and successful scope. |
| Task measurement | [Driver](agent-usefulness-driver-audit-2026-10-25.json) | Defines strict effect/patch/test oracles and timing boundaries. |

Raw local command receipts and failed trials remain under ignored `evidence/`.
Do not add overlapping case counts or treat old snapshots as reruns on current
source. [Validation narratives](../agent/VALIDATION.md) preserve the removed
chronological material; the [dated history](../agent/HISTORY.md) retains the
original progress entries.
