<!-- SPDX-License-Identifier: MIT -->
# Isolated lie-agent installation and recovery

Ordinary CPack archives are unqualified candidates. A qualified 0.1.0-alpha.1
archive carries share/lie-agent/qualification.json and release_qualified=true
in its build metadata. The Linux architecture, build flags and dependency versions are in
share/lie-agent/build.json. Shared libraries remain external. The base archive
contains bin/lie-agent, its required adjacent bin/lie-agent-child, the manual,
examples and licenses. The separate extensions archive contains the trusted
runner, typed SDK and compiled reference plugins; it requires pinned Node 22.23.0.
The separate codemode archive adds exact pinned Pi/QuickJS-WASI payloads and
notices. Read [codemode setup](CODEMODE.md) to create a new private profile
after extraction. No payload contains a cache-specific root or generated user profile.

## Build and stage without changing the host

```sh
cmake -S . -B build/agent-package -G Ninja \
  -DLIE_AGENT_ONLY=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/agent-package --target lie-agent lie-agent-child
cmake --install build/agent-package --prefix /absolute/private/stage \
  --component lie-agent-base
cpack --config build/agent-package/CPackConfig.cmake -B /absolute/private/archives
```

For the optional extension component, configure LIE_AGENT_PACKAGE_EXTENSIONS=ON,
LIE_AGENT_NODE_BINARY=/absolute/node22.23.0 and
LIE_AGENT_TYPESCRIPT_COMPILER=/absolute/typescript5.9.3/lib/tsc.js. Build target
lie-agent-extensions before installing component lie-agent-extensions or running
cpack. Nothing downloads or installs a dependency. The standalone build has no
native provider or mDNS dependency by default. Full shared-core builds use the
same component installs but require their own provider/SDK qualification.
Their metadata separates native_core from gufo_runtime. Core archives retain
source notices with a hash inventory; embedded-provider archives additionally
verify and retain the original pinned upstream license bundle. No engine
source or system runtime library is copied by the archive.

For mDNS archives, provide LIE_AGENT_MDNS_LICENSE=/absolute/SDK/LICENSE when the
qualified SDK's standard installed license path is unavailable. Its text must
match source pin40b26675136eaea382c990edda7616b7bea33a63. Ordinary builds can omit
this packaging input, but archive staging refuses a missing or changed notice.

For codemode, configure LIE_AGENT_PACKAGE_CODEMODE=ON and an existing
LIE_AGENT_CODEMODE_RUNTIME_MANIFEST qualification file. Python is a build-only
tool for offline staging. Build target lie-agent-codemode before installing that
component or running CPack. Incomplete payload/notice inputs refuse staging;
missing build-completion markers refuse install. The component needs external
Node at runtime and downloads nothing.

## Activate a versioned directory

Verify the archive's SHA256 sidecar before extraction. Inspect the archive and
extract it into a fresh private version directory. Keep bin/lie-agent and
bin/lie-agent-child together. Do not extract over a running version directory.
Run the new absolute bin/lie-agent --version and inspect build.json and shared
library dependencies before selecting it in PATH. Activation is an explicit
PATH choice or an atomic symlink replacement owned by the user; the archive
does not add shell hooks, start a service or modify system configuration.

Interactive persistence requires tmux>=3.2, with 3.2 qualified on the target and 3.8 in
CPU/PTY fixtures. LIE_AGENT_TMUX can select an already available executable.
The explicit foreground run command works without tmux. Configure an endpoint
and model explicitly. Profiles/examples are inert and contain no credentials;
edit canonical absolute paths before passing --plugins or --mcp. Install the
extensions archive into the same version prefix if needed. Node is external.

## Update and roll back

1. Inspect sessions from every project using this state root. Stop each owned
   session through lie-agent stop and confirm retirement. An accepted stop or
   a disconnected terminal does not prove model/child retirement. Do not
   replace files beneath a live owner or bypass retained-close retry.
2. While all owners and managed children are stopped, copy the complete private
   state root, preserving ownership and modes. Include the project index,
   quota database, session journals, artifacts and recovery metadata. Defaults
   are XDG_STATE_HOME/synapse/lie-agent or HOME/.local/state/synapse/lie-agent;
   --state-dir overrides them. Keep backups private and out of the package.
3. Extract the candidate into a new version directory. Preserve the old
   directory and saved absolute plugin/runtime profile paths. Run the new
   binary against a copy of the state first, then activate it explicitly.
   Reattach only to a verified live owner; use resume for stopped sessions.
4. To roll back, stop and verify the candidate's owners before selecting the
   previous directory. A binary switch does not downgrade storage. Current
   journals use schema 3, workspace index 1 and quota 1. Draft 1/2 journal migration
   is writer-only; older binaries can refuse the newer schema. If incompatible,
   restore the complete offline backup into a fresh state directory and
   select it explicitly. Preserve post-upgrade state for reconciliation.

A restored backup can omit external effects that happened after it. Inspect
and reconcile those effects before new dispatch; never replay commands from
an old backup automatically. Do not merge database files or restore over live
owners. The rollback qualification uses a distinct earlier development binary and the
current state formats; it does not promise migration from a previously published
release. Physical persistent-media power-loss testing is outside this alpha.

## Qualified runtime and release assembly

The full native/HTTP/mDNS composition is qualified on Linux x86_64, gfx1150,
with the recorded immutable Fedora43/ROCm runtime image. Its image identity is
sha256:89c6f9da64694da226948bca7b50d5e4e38caab9e138cb5cbe8678b7778cbe7e.
External runtime libraries include ICU77, ROCm10/HIP23 and the pinned mDNS
SDK ABI1 (source40b26675136eaea382c990edda7616b7bea33a63), Avahi, json-c,
SQLite, curl, OpenSSL, llhttp, YAML, zstd and the C/C++ runtime. Exact versions
are retained in build.json and the qualification record. Node22.23.0 and tmux
are external executables. Optional runtimes and models are not bundled.
The unmodified Pop!_OS target cannot load this full archive because ICU77 is
absent; do not infer host compatibility from its successful image tests.
No aarch64, other GPU, arbitrary model or arbitrary runtime ABI is qualified.

An offline release assembler accepts the three exact candidate archives and
a completed G01-G09 qualification record, verifies their hashes and both ELF
identities, and adds that record to the base archive. It changes metadata only;
executable bytes and optional component archives remain identical. It refuses
incomplete gates, changed input, component overwrite and an existing output.
This is a private artifact preparation step, without installation or publication:

```sh
python3 tools/agent-release-assemble.py --archives /private/candidates \
  --qualification /private/qualification.json --output /private/new-release
```

Inspect release.json, the embedded qualification scope and every SHA256 sidecar.
The record is local evidence, not a publisher signature or authorization to
install. A qualified private pilot and a published release are distinct states.
