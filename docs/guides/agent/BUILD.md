<!-- SPDX-License-Identifier: MIT -->
# Build, package and verify

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Build and verify

Dependencies are a C17 compiler, CMake, pkg-config, json-c >=0.16, SQLite >=3.35,
libcurl >=7.85 and OpenSSL Crypto. Git and ripgrep provide their native tools.
Python drives CPU fixtures when tests are enabled.
The Linux build also creates lie-agent-child beside lie-agent. Keep both
executables together when staging or installing; managed jobs require this
first-party helper. It retains the session lease until its owned tree retires.

```sh
cmake -S . -B build/agent -G Ninja -DLIE_AGENT_ONLY=ON -DLIE_AGENT_BACKEND=REMOTE -DCMAKE_BUILD_TYPE=Debug
cmake --build build/agent
ctest --test-dir build/agent --output-on-failure
```

Select the inference adapter **at configure time** with
`-DLIE_AGENT_BACKEND=REMOTE` (default) or `-DLIE_AGENT_BACKEND=NATIVE`.
Use a separate build directory and version prefix for each variant. REMOTE links
only the HTTP inference adapter, even when built beside the engine. NATIVE
requires `LIE_BUILD_AGENT=ON` and links the shared core plus the selected provider;
`LIE_AGENT_ONLY=ON` is REMOTE-only. There is no runtime `--backend` switch or
`LIE_AGENT_BACKEND` environment override. `lie-agent --build-info` and installed
`share/lie-agent/build.json` identify the compiled variant. New archive names
include `REMOTE` or `NATIVE` to keep the products distinct.

Use `-DLIE_AGENT_SANITIZERS=ON` in a separate build directory for ASan/UBSan.
The CPU fixtures cover storage/abrupt exit, artifacts and storage faults,
project guidance and context budgets, compaction/recovery, operator reconciliation,
HTTP parsing/event loans, native tools/processes and the complete agent loop.
Configure an actual tmux executable to include the optional session fixtures:

```sh
cmake -S . -B build/agent -DLIE_AGENT_TMUX_TEST_BINARY=/absolute/path/to/tmux
cmake --build build/agent
ctest --test-dir build/agent --output-on-failure
```

`agent-tmux` uses real PTYs and a private tmux server. `agent-tmux-environment`
also covers a personal tmux server, nested attachment, PTY resize, redirected
input, missing/incompatible tmux and recovery after loss of the managed server.
`agent-reconcile-tmux` also covers operator reports through IPC and terminal
commands, stale nonces, busy/unverified owners and approval scope after recovery.
`agent-context-tmux` verifies a live owner waiting for a context-budget decision,
with no model request sent. `agent-compact-tmux` verifies terminal compaction,
same-owner continuity and restart without effect replay. `agent-artifact-tmux`
checks live inspection, missing-object recovery and orphan cleanup. Three lifecycle
fixtures check deletion/recovery, retention and protected live/dead tmux terminals.
An input fixture adds concurrent first-client election and managed navigation.
A quota allocator unit fixture checks durable cross-process reservations and
SQLite ceilings. Three product storage fixtures cover common writes, incomplete
creation cleanup, admission refusal/recovery, explicit draft adoption and tmux.
With the pinned Node/TypeScript, upstream MCP, codemode and finite SDK discovery qualifications below
enabled, the seventy-four-test agent suite passes
normally and with ASan/UBSan, using tmux 3.8 built locally from official source.
The 25 existing tmux-dependent shared-core fixtures are additionally qualified
on actual upstream tmux 3.2, normally and with Clang ASan/UBSan/leaks. The
[minimum-version audit](../../development/validation/agent-tmux-minimum-audit-2026-10-25.json)
maps each passing case to its receipt, retaining earlier fixture failures.
The owner-loss fixture checks the numeric signal in tmux 3.2's native death
message because that version lacks the newer pane_dead_signal format; newer
tmux retains the structured check. Owned terminal/SSH closure and TERM=linux PTYs are qualified; physical VT
and last-global-SSH logout are outside the owner-confirmed acceptance scope.
No package installation is needed for that test-binary composition. All
HTTP fixtures use
private ephemeral loopback ports and perform no model inference. Restricted
environments must permit local sockets to run them.

The optional shared-core composition also builds `lie_agent_native` and the
direct adapter/host fixtures:

```sh
cmake -S . -B build/agent-native-cpu -G Ninja \
  -DLIE_BUILD_AGENT=ON -DLIE_AGENT_BACKEND=NATIVE -DLIE_SYSTEM_LIBUV=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/agent-native-cpu --target lie-agent test-agent-native test-agent-native-cli
ctest --test-dir build/agent-native-cpu -R '^agent-(native-|compact-native$|artifact-native$)' --output-on-failure
```

This composition uses the repository's normal C core dependencies, including
ICU, libuv, llhttp, libyaml and image libraries. All GPU providers remain disabled
with the default options. Add both `LIE_SANITIZERS=ON` and
`LIE_AGENT_SANITIZERS=ON` in a separate Clang build to instrument the shared core
and agent. The direct fixture runs synthetic text/reasoning/tool turns, refuses
malformed output, waits for actual job retirement after cancellation and checks
retained model-close failure/retry. It also runs read_file through the common
journal/tool loop and reuses the same owner for a follow-up message. Its events
explicitly report `backend=native-fixture` and `native_inference=false`.

The direct adapter borrows the core from a session-owned host. The host keeps
one model across runs and handles its separate shutdown/retirement. The CLI
links the provider selected by the existing LIE composition. A build without a
model provider refuses native mode explicitly; it never substitutes a fixture.
`test-agent-native-cli` links the same launcher/owner sources to a separate,
test-only executor. With tmux, pinned Node/TypeScript, upstream MCP, codemode and finite SDK discovery
qualification configured, the shared-core composition has ninety-one
passing agent tests, including foreground shutdown, held prefill through terminal
closure, native owner reuse, lease contention across workspaces and explicit
retry after a retained model close. Both normal and ASan/UBSan builds pass.
The additional direct compaction fixture uses the same core/host/request path,
checks job/model retirement and reconstructs a committed projection in a new host.
The native artifact fixture reads a large result through the same tool loop,
retrieves a registered range and retires the host before reconstructing history.
GPU provider builds and real-model behavior are not established by those tests.

## Development archives and isolated install

The base component now installs both executables, a provisional English manual,
standalone usage/recovery notes, an inert MCP example, build/dependency metadata
and the first-party/Ryu notices. It writes no configuration, session or credential
into the installed tree and starts no service.

```sh
cmake -S . -B build/agent-package -G Ninja \
  -DLIE_AGENT_ONLY=ON -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/agent-package --target lie-agent lie-agent-child
cmake --install build/agent-package --prefix /absolute/private/stage \
  --component lie-agent-base
cpack --config build/agent-package/CPackConfig.cmake -B /absolute/private/archives
```

CPack produces a TGZ component archive and a SHA256 sidecar. Its paths are
relative to a chosen version prefix. It does not bundle shared libraries or
provision tmux, Git, ripgrep, Node, models or GPU providers. Metadata describes
the actual composition; it explicitly leaves release qualification false.

For a separate first-party extensions archive, configure
`-DLIE_AGENT_PACKAGE_EXTENSIONS=ON`,
`-DLIE_AGENT_NODE_BINARY=/absolute/node-22.23.0` and
`-DLIE_AGENT_TYPESCRIPT_COMPILER=/absolute/typescript-5.9.3/lib/tsc.js`.
Build `lie-agent-extensions` before installing that component or running CPack.
It contains the runner, typed SDK and strictly compiled reference plugins.
The compiler and Node are external; compilation downloads nothing. Edit the
installed inert profile into private canonical absolute paths before use.
For codemode, add `-DLIE_AGENT_PACKAGE_CODEMODE=ON` and
`-DLIE_AGENT_CODEMODE_RUNTIME_MANIFEST=/absolute/verified-runtime-sources.json`.
Build `lie-agent-codemode` before installing that component or running CPack.
It copies unchanged qualified Pi/QuickJS-WASI payloads and reviewed notices;
Python is a build-only tool for that offline stage. No cache root is stored in
the component. After extraction, use pinned Node with the installed
`share/lie-agent/codemode/configure.mjs /canonical/new-private-directory`.
It verifies the installed bytes and creates private profile/manifest files;
it never overwrites an existing directory. Pass the printed profile to
`--codemode`. See the [package instructions](../../../packaging/agent/CODEMODE.md).

`agent-package` checks CPack checksums, actual component extraction, DESTDIR,
installed tool dispatch, missing helper/runtime, tmux and journal continuation
between installed directories. Additional Release/ASan witnesses execute the
compiled plugin and replace/return to a retained older development binary with
the same journal schema. The complete three-component witnesses also execute
actual QuickJS with C/TypeScript children and recover a saved tmux profile
between installed prefixes without effect replay. Altered runtime or missing
Node refuses before inference; partial component staging refuses installation.
They do not establish published-version migration or
downgrade, system package integration, real-model inference or deployment.
Follow the [offline backup and version-directory procedure](../../../packaging/agent/INSTALL.md)
before updates. A binary switch never downgrades a migrated database.
