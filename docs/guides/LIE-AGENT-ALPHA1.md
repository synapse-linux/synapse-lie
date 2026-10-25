<!-- SPDX-License-Identifier: MIT -->
# lie-agent 0.1.0-alpha.1 candidate

The private candidate is qualified; integration, publication and system installation
are separate transitions. The C17 agent includes native/HTTP inference, persistent
tmux sessions with project selection, durable effects/recovery, trusted TypeScript
plugins, MCP client, codemode, finite mDNS discovery and bounded SSE observation.
The native adapter uses the opt-in transitional Gufo C++/HIP provider.

The [candidate audit](../development/validation/agent-alpha1-candidate-audit-2026-10-25.json)
records G01–G09 acceptance, source/ELF/archive identities and actual task metrics.
Eight strict original-weight cases pass: two C17 tasks × two strategies × native/HTTP.
Independent replay verifies exact patches, compiler/test exits, journals and usage.
These fixtures establish neither a broad coding ranking nor a general performance gain.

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
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-base.tar.gz | 13757755 | `3dc0b9a698353b70662dd5a6d3dac269e50c104e51b0e108abfff8283ec64d59` |
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-codemode.tar.gz | 699468 | `598c52a7f60bc5de372bbd1b29bd1071a6abc2b7dbf1245e01e261ce86b08aba` |
| lie-agent-0.1.0-alpha.1-Linux-x86_64-lie-agent-extensions.tar.gz | 8025 | `cc4bb5294906ea9502faac0b57163d8fe770faadfbf0346d03e22e666ff9b1a5` |

The three archives and their SHA256 sidecars are prepared under
`evidence/agent-release-20261024/release-0.1.0-alpha.1/`. Each base archive embeds
its exact qualification record. Offline local reproduction matches the archives
already consumed by the target byte for byte; both executable hashes are unchanged.
[Installation and rollback](../../packaging/agent/INSTALL.md) describe private
versioned prefixes, dependency checks and state backup. Existing sessions retain
absolute runtime/profile paths. Stop and verify owners before switching versions;
recovery never automatically replays uncertain commands.

gRPC control, watch discovery, numerical checkpoints/session branches and later
ecosystem integrations remain LA13–LA16. lie-agent as an MCP server is excluded.
