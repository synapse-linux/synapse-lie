<!-- SPDX-License-Identifier: MIT -->
# lie-agent 0.1.0-alpha.1 — support and release status

The current private alpha has two compile-time compositions, `REMOTE` and
`NATIVE`; see [build composition](agent/BUILD.md). Runtime source `20c48f921`
completes controlled original-model acceptance on the .161 target. Six component
archives are assembled and pass exact-archive consumers. Their executable bytes
are the same as those used for model qualification. The private installation passes operational postflight. Public source/tag/package
publication remains a separate pending transition.

The C17 agent includes persistent tmux project sessions, durable effects and
recovery, trusted TypeScript plugins, MCP client, CodeMode, finite mDNS discovery
and bounded local SSE. NATIVE uses the opt-in transitional Gufo C++/HIP provider;
REMOTE has no linked inference core/provider. MCP/discovery/SSE networking does
not select or change the inference backend. Saved sessions refuse cross-build
continuation.

## Current acceptance

The [variant audit](../development/validation/agent-variants-target-2026-10-26.json)
records eight final-source successes: two C17 tasks × individual/CodeMode ×
native/HTTP. The owner approved final correctness and observed cost. Every final
file matches exactly, compiler/test exits are zero, and each agent run completes.
Seven also pass the original single-patch criterion. The remaining HTTP case
uses two successful patches; the original strict failure is retained unchanged.
Independent replay checks all patch hashes/UTF-8 lengths, journal lineage,
immutable files and results without rerunning a model or external effect.

Total observed cost is9 successful patches,33 model requests and87,967
prompt/completion tokens. These two fixtures establish no broad coding ranking
or general speed gain.

| Backend | Strategy | Successful patches | Requests | Prompt + completion tokens |
| --- | --- | ---: | ---: | ---: |
| http | individual | 3 | 11 | 29331 |
| http | codemode | 2 | 6 | 16953 |
| native | individual | 2 | 10 | 24360 |
| native | codemode | 2 | 6 | 17323 |

| Support | Qualified scope |
| --- | --- |
| Platform | Linux x86_64, immutable Fedora43/ROCm image recorded below |
| NATIVE | gfx1150, original Qwen3.8-Flash-Next UD-Q4_K_XL, context8192, chunk2048, maxoutput1024, C1, noMTP/noVision |
| REMOTE | Same original model through the recorded LIE HTTP server; no arbitrary provider/model promise |
| Optional runtimes | External Node22.23.0, tmux3.2 target, pinned mDNS SDK ABI1/Avahi; notices retained |
| Current terminal pilots | Both variants: real-model generation across PTY detach, zero clients, same-owner reattach and explicit retirement; TERM=linux |
| Retained contracts | Crash/reconciliation, upstream MCP interoperability, finite resource/ENOSPC and physical mDNS pilot retain their previous bounded qualification |

CPU acceptance covers73 distinct REMOTE and89 distinct NATIVE cases across
retained runs and fixture corrections, a complete89-case Clang ASan/UBSan
native-composition baseline, and focused final-delta checks4/6/6. Counts overlap;
this is not a newly claimed single full normal-suite run. All owned GPU phases
and temporary consumers are retired, canonical leases are free and the user
`llama-router.service` is restored. Model files were read-only and stat witnesses
are unchanged; no new model hash, conversion or provider rebuild was performed.

The NATIVE archive requires ICU77 and other external dependencies. The unmodified
Pop!_OS host cannot load it; acceptance uses image
`sha256:89c6f9da64694da226948bca7b50d5e4e38caab9e138cb5cbe8678b7778cbe7e`.
Physical VT, last-global-SSH logout, media power loss and published-version
downgrade remain excluded. Exact token preflight and real-model compaction
quality remain unqualified.

## Private artifacts and installation

Filenames use `lie-agent-0.1.0-alpha.1-Linux-x86_64-VARIANT-lie-agent-COMPONENT.tar.gz`.
Each base archive embeds its own qualification record; external runtimes,
model files, credentials and user state are not bundled in these archives.

| Variant / component | Bytes | SHA256 |
| --- | ---: | --- |
| REMOTE / base | 287863 | `da0965916e1551560b88f6c79de2b3534733ede803d67c0050f69914bb72f374` |
| REMOTE / codemode | 699691 | `19f406133587a2418585b899e88630b2e64fd459c100ec1401fb7c44fb5462fa` |
| REMOTE / extensions | 8003 | `de62919f1f915158b7b753a35b43085813bd749b55c71046a2e24a7acace1125` |
| NATIVE / base | 13732166 | `9a8c43b9e80bc90689437484164385a5ef92a81066215a3b129374c0dd78af47` |
| NATIVE / codemode | 699694 | `e616afec8b92676d3f4698dc2cc2747bdb8fc2b84f00fd0b7e890775bf567ff2` |
| NATIVE / extensions | 8006 | `885ea266f061b43e9b7e3b9e90dbaedb33de94924c4eeef7536e2c24b5a1ef8f` |

Offline reassembly using the target zlib1.3 reproduces all six archives byte for
byte. The initial host zlib-ng compression difference is retained separately;
uncompressed tar content already matched.

The final archives are retained locally under
`evidence/agent-variants-20261026/release-capsule/release-variants-alpha1-r2/`.
The owner-authorized private installation is active on the qualified target.
Its original463-file review is retained; four generated profile files and one
private terminal helper bring the installed inventory to468 entries and
189,842,628 regular bytes. The portable archives and C executables are unchanged.
Three fixed launchers expose REMOTE (`lie-agent`, `lie-agent-remote`) and NATIVE
(`lie-agent-native`), with separate state directories and profiles. Both dedicated
containers are idle; installation starts no model and changes no inference service.

From the configured project on that target:

```sh
~/.local/bin/lie-agent --build-info
~/.local/bin/lie-agent-native --build-info
~/.local/bin/lie-agent
```

Set `LIE_AGENT_ENDPOINT`/`LIE_AGENT_MODEL` for REMOTE or supply the model arguments
for NATIVE when creating a session. The private wrapper is limited to its reviewed
project tree; the standalone C program retains its general workspace support.
The wrapper supplies variant-specific state under
`~/.local/state/synapse/lie-agent/{remote,native}`.

Operational postflight verifies variant identity, dependencies and profiles.
Closing an owned terminal or SSH client now retires only that Docker terminal
client; the durable tmux owner keeps its PID/nonce. Reopening from the same folder
shows the session selector and reattaches to that owner. Nine ownership/ticket
tests and the actual target PTY/SSH pilots pass. Idle installation tests send no
model request; original-model persistence is established by the earlier exact-ELF
pilots. Initial launcher/fixture failures remain in the audit. Test sessions and
pending terminal tickets are removed. Host-wrapper SIGKILL and host power loss
are outside this terminal-cleanup qualification.

[Installation and rollback](../../packaging/agent/INSTALL.md) describes versioned
prefixes, dependency checks and state backup. Profiles retain absolute runtime
paths; stop and verify owners before changing versions. Recovery never
automatically replays uncertain effects.

## History and next stages

The [October25 integration audit](../development/validation/agent-alpha1-integration-audit-2026-10-25.json)
retains the earlier runtime-switching candidate, all three old archive hashes
and its eight strict task results. Earlier failures are preserved separately;
they do not qualify the new variant binaries. The [audit index](../development/validation/README.md)
separates each source/configuration.

LA13 has resumed in `feature/agent-remote-control`: an isolated C17 read-only
HTTP/2/protobuf-c capability probe passes31 normal and31 Clang ASan/UBSan cases.
It is excluded from alpha packages. TLS/authentication, reactor lifetime,
remote operations/session identity and cancellation/retirement remain before
product integration. Continuous discovery, checkpoints/session branches and
ecosystem work remain LA14–LA16. lie-agent as an MCP server remains excluded.

[User guide](LIE-AGENT.md) · [Roadmap](../development/SYNAPSE-LIE-AGENT-PLAN.md)
