<!-- SPDX-License-Identifier: MIT -->
# Optional codemode component

The lie-agent-codemode archive supplies the C-owned protocol host, exact
Pi codemode 1.4.0 and QuickJS-WASI 3.6.2 payloads, file inventories and upstream
notices. It requires the base component and externally provisioned Node 22.23.0.
No Node executable, model or inference provider is included. The existing C
agent owns policy, effects and retirement; the package does not run the Pi agent.

Build with LIE_AGENT_PACKAGE_CODEMODE=ON and
LIE_AGENT_CODEMODE_RUNTIME_MANIFEST=/absolute/verified-runtime-sources.json.
The latter is produced by the existing runtime qualification tool against
already available payloads. Build target lie-agent-codemode before installing
its component or running CPack. Staging rechecks every payload and notice hash,
copies unchanged bytes and downloads/installs no dependency. An incomplete
notice inventory refuses staging.

Extract the base and codemode archives into the same immutable version prefix.
Use the selected existing Node to create a new private configuration directory:

```sh
/absolute/node-22.23.0/bin/node \
  /absolute/version-prefix/share/lie-agent/codemode/configure.mjs \
  /absolute/new-private-codemode-profile
```

The utility verifies the installed payload bytes and Node version before
creating anything. It creates mode-0700 directory and mode-0600 runtime.json
and codemode.json files; an existing directory refuses without overwriting it.
It prints the resulting profile paths. Pass codemode.json explicitly:

```sh
lie-agent run --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model --codemode /absolute/new-private-codemode-profile/codemode.json \
  --prompt 'Inspect the source using codemode'
```

The generated profile exposes all root tools. To select codemode as the sole
model-facing tool, add `"root_tools": "codemode"` to the private `codemode.json`
before starting a new invocation. Nested SDK calls keep the native, plugin and
MCP catalog and require their existing C authorizations.
The gateway description includes their full schemas and descriptions; native
results keep their direct JSON fields without a generic `ok/value` wrapper.

All package paths in the private profile are canonical absolute paths to that
version. The distributed archive contains only relative payload roots and no
cache paths or generated user profile. Moving the version directory requires
creating a fresh profile explicitly. Existing profiles and running owners do
not silently retarget. Keep the old version while saved profiles reference it;
follow INSTALL.md before updating or rolling back.

The runner uses fresh QuickJS workers with a 32 MiB VM heap, up to 60 seconds,
64 attempted child calls and bounded source/output. Node/WASM overhead is
additional. Every native/TypeScript/MCP child still requires its own C policy.
Local stores last for one execution; durable script replay is disabled.
Neither script completion nor transport EOF proves worker/model retirement.
The trusted Node host and configured tools are not an OS sandbox.
