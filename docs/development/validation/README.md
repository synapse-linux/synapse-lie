<!-- SPDX-License-Identifier: MIT -->
# lie-agent qualification records

## Current source validation

The [variant target audit](agent-variants-target-2026-10-26.json) identifies the
current two compiled artifacts and controlled acceptance:8 final-source successes,
7 retained strict single-patch successes,9 successful patches,33 requests and
87,967 observed prompt/completion tokens. The owner approved final correctness
and cost; the original HTTP strict failure remains unchanged. Independent replay
verifies actual source, journal/hash lineage, compiler/tests and completed runs.
Both real-model tmux detach/continue/reattach pilots pass. All owned GPU phases
are retired, canonical leases released and the user service restored.

The same audit distinguishes73/89 distinct target normal passes across retained
runs/corrections, a full89-case Clang ASan/UBSan baseline and focused final4/6/6
checks. Six promoted variant archives pass exact-archive CPU consumers. Private
installation is explicitly owner-authorized and passes current variant checks,
terminal loss and two owned-SSH close/reattach cycles with same-folder selection.
The private Docker terminal helper has9 ticket/ownership tests; C executables
and portable archives are unchanged. Test sessions/tickets are cleaned.

The [build-backend audit](agent-build-backend-2026-10-26.json) retains the earlier
40 REMOTE and48 native-composition normal/sanitizer CPU tests, final focused
checks and actual symbol separation. It makes no original-model claim of its own;
the new target audit above supplies that acceptance for the exact current ELFs.

## Previous alpha acceptance

The [integration audit](agent-alpha1-integration-audit-2026-10-25.json)
identifies the source8 runtime, actual ELF/archive hashes, eight strict
original-weight tasks, independent C17/journal replay, package consumers,
PTY cases and bounded G01–G09 acceptance. It was frozen before the owner
authorized merge `05f380c9f`; its pending-merge fields are historical. The
merged tree matches the reviewed composition exactly.

Use the [support matrix](../../guides/LIE-AGENT-ALPHA1.md) for present status
and the [implementation plan](../SYNAPSE-LIE-AGENT-PLAN.md) for remaining work.
LA12 has passed current isolated pilots and final archive consumers; operational
installation passes under explicit owner authorization; public source/tag/package
distribution remains separate and pending. LA13
has started as an isolated31-case C17 transport probe in
`feature/agent-remote-control`; it is excluded from alpha. LA14–LA16 remain later work.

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
| Task measurement | [Driver](agent-usefulness-driver-audit-2026-10-25.json) | Historical single-patch oracle and timing boundaries; the variant audit records the approved final-source/cost criterion. |

Raw local command receipts and failed trials remain under ignored `evidence/`.
Do not add overlapping case counts or treat old snapshots as reruns on current
source. [Validation narratives](../agent/VALIDATION.md) preserve the removed
chronological material; the [dated history](../agent/HISTORY.md) retains the
original progress entries.
