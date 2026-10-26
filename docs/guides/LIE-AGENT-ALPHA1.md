<!-- SPDX-License-Identifier: MIT -->
# lie-agent 0.1.0-alpha.1 — support and release status

The current source selects `REMOTE` or `NATIVE` at compile time using
`LIE_AGENT_BACKEND`; see [build composition](agent/BUILD.md). The runtime-switching
archives and original-model results below describe the **previous qualified
candidate**. Their hashes are retained unchanged. They do not qualify newly built
variant archives; target/model acceptance must be repeated for those artifacts.

The qualified private alpha is integrated into develop at
`05f380c9f977be71f487d98fd023518c4b183b38`. Distribution and installation
intended for use remain pending; the isolated target pilot has passed. The C17 agent includes native/HTTP inference, persistent
tmux sessions with project selection, durable effects/recovery, trusted TypeScript
plugins, MCP client, codemode, finite mDNS discovery and bounded SSE observation.
The native adapter uses the opt-in transitional Gufo C++/HIP provider.

The [candidate audit](../development/validation/agent-alpha1-integration-audit-2026-10-25.json)
records G01–G09 acceptance, source/ELF/archive identities and actual task metrics.
Eight strict original-weight cases pass: two C17 tasks × two strategies × native/HTTP.
Independent replay verifies exact patches, compiler/test exits, journals and usage.
These fixtures establish neither a broad coding ranking nor a general performance gain.

The runtime qualified before the merge is source8, tree `f7236a64e53f2211b2ff40c9bf22a4534fbe2c51`, prepared
from feature `18c6cd290761b4fa5d1edb407cfe02f4578f74a8` and develop
`98c3a6f409f7f4a01d1b70cd8df07802fb20f181`. Optional `root_tools=codemode` is enforced
by C while preserving complete nested contracts and existing authorizations.
The merged tree is `fecd94e9d27ff0ca09f1939b902d27da68ae7a80`; it differs
from the qualified runtime only in five acceptance documentation files. Later
documentation reorganization changes no runtime/package inputs. Earlier
source20 archives and failed integration trials remain separate evidence.

| Support | Qualified scope |
| --- | --- |
| Platform | Linux x86_64; immutable Fedora43/ROCm runtime image recorded below |
| Direct inference | gfx1150; recorded original Qwen3.8-Flash-Next UD-Q4_K_XL profile; context8192, chunk2048, maxoutput1024, noMTP/noVision |
| HTTP inference | Same original model through the recorded LIE server; no arbitrary provider/model promise |
| Optional runtimes | Node22.23.0; tmux3.2 target and3.8 CPU fixtures; pinned mDNS SDK ABI1 and Avahi |
| Terminal persistence | Owned terminal/SSH closure and same-owner attach, TERM=linux PTYs; unrelated activities kept running |
| Recovery | Crash/SQLite/schema/concurrency, real private tmpfs ENOSPC; actual prior development-binary update/rollback |

The full archive needs ICU77 and the other external dependencies in its metadata.
The unmodified Pop!_OS host on .161 cannot load it; compatibility is qualified
inside image `sha256:89c6f9da64694da226948bca7b50d5e4e38caab9e138cb5cbe8678b7778cbe7e`.
No external runtime, model, credential or user state is bundled. Physical VT,
last-global-SSH logout, persistent-media power loss and published-version downgrade
are outside this acceptance. Exact token preflight and real-model compaction
quality remain future qualifications.

| Component | Bytes | SHA256 |
| --- | ---: | --- |
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-base.tar.gz | 13762152 | `9c46b7daf359cc2fced7a04b63b9790042e8fb6e02e92162712c9712591cba91` |
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-codemode.tar.gz | 699694 | `05732c46d4a5a74e3d2dfb1df8090abb61c1c9eab23a85dde8697d9f2de026ce` |
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-extensions.tar.gz | 8030 | `a3c466fc1b561f4cb06730984e9973fdb6a105bd4dcf3a979899d061e5abb42c` |

The three archives and their SHA256 sidecars are prepared under
`evidence/agent-release-20261024/release-0.1.0-alpha.1-integration/`. Each base archive embeds
its exact qualification record. Offline local reproduction matches the archives
already consumed by the target byte for byte; both executable hashes are unchanged.
[Installation and rollback](../../packaging/agent/INSTALL.md) describe private
versioned prefixes, dependency checks and state backup. Existing sessions retain
absolute runtime/profile paths. Stop and verify owners before switching versions;
recovery never automatically replays uncertain commands.

gRPC control, watch discovery, numerical checkpoints/session branches and later
ecosystem integrations remain LA13–LA16. lie-agent as an MCP server is excluded.

Observed totals for the two fixtures in each row:

| Backend | Strategy | Requests | Prompt + completion tokens | Wall seconds |
| --- | --- | ---: | ---: | ---: |
| native | individual | 10 | 24002 | 209.724 |
| native | codemode | 6 | 16870 | 232.411 |
| http | individual | 10 | 23810 | 162.331 |
| http | codemode | 6 | 17896 | 242.892 |

CodeMode uses fewer requests/tokens but higher observed wall time in this run.
These are process/stream observations, not isolated model-compute or transport timings.

[User guide](LIE-AGENT.md) · [Installation and rollback](../../packaging/agent/INSTALL.md) · [Audit index](../development/validation/README.md)
