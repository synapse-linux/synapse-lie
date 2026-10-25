<!-- SPDX-License-Identifier: MIT -->
# C-owned codemode host

This optional component runs model-written JavaScript through the standalone
`@earendil-works/pi-codemode` 1.4.0 and `quickjs-wasi` 3.6.2 packages. It uses
actual unmodified QuickJS/WASM workers, not the Pi agent loop. Node is pinned
to 22.23.0. The runtime, archive integrity values and payload-inventory hashes
are in runtime.json and package-lock.json.

The C registry exposes codemode only with an explicit runtime profile. Both
foreground runs and persistent tmux owners use the common effect journal and
SDK dispatcher. C owns tool validation, authorization, effect state and process
retirement. LA09 has CPU qualification. The [alpha1 candidate](../docs/guides/LIE-AGENT-ALPHA1.md)
adds installed-archive, finite resource and controlled original-weight task
acceptance; no general coding, cost or speed ranking is established.

## Existing runtime qualification

The verification tool downloads official npm archives into memory, checks their
integrity and compares every file with an already available package directory.
It extracts nothing, runs no package script and installs nothing. The qualified
composition contains 66 Pi codemode files and 25 QuickJS-WASI files. Original
payloads and their notices remain untouched.

```sh
python3 tools/agent-codemode-qualification.py \
  --codemode-root /absolute/existing/pi-codemode \
  --quickjs-root /absolute/existing/quickjs-wasi \
  --output /absolute/private/codemode-runtime-sources.json

cmake -S . -B build/agent \
  -DLIE_AGENT_NODE_TEST_BINARY=/absolute/node-22.23.0 \
  -DLIE_AGENT_CODEMODE_RUNTIME_MANIFEST=/absolute/private/codemode-runtime-sources.json
cmake --build build/agent --target test-agent-runner
ctest --test-dir build/agent -R '^agent-codemode-runner$' --output-on-failure
```

Use a distinct sanitizer build with LIE_AGENT_SANITIZERS=ON and Clang for the
C framing/lifetime path. Node and QuickJS are unmodified upstream runtimes,
not sanitizer-instrumented C inference code. No model is loaded by these tests.

The npm archives identify the code by exact byte pins. They do not report a
gitHead; do not substitute the current upstream main branch as their revision.
Both package manifests declare MIT. The
[reviewed notice collection](../third_party/agent-codemode-notices/README.md)
recovers Pi's missing monorepo license and retains the bundled WASM/add-on
constituents' own terms. Original source references and license hashes are
recorded separately from the npm payload pins; the WASM build is not reproduced
or attested. This component vendors no runtime implementation into the source tree.

## Offline development package

`LIE_AGENT_PACKAGE_CODEMODE=ON` enables an optional CMake/CPack component, with
`LIE_AGENT_CODEMODE_RUNTIME_MANIFEST` naming the verified existing qualification
file. Build `lie-agent-codemode` before install/CPack. The offline stager checks
all 91 original payload files and every notice hash, then copies unchanged bytes.
It runs no npm script, installs no dependency and contains no absolute cache roots.
Missing/incomplete staging refuses component installation.

After extracting the base/codemode archives, run the installed configure.mjs
with existing Node 22.23.0 and a new canonical absolute configuration directory.
It verifies the installed payloads before creating private runtime/profile files.
It refuses overwrite and symlink paths. The generated five-field profile can
be passed directly to --codemode. Existing sessions retain the selected version's
absolute paths; moving/upgrading the prefix requires an explicit new profile.
See the [standalone package instructions](../packaging/agent/CODEMODE.md).
The alpha1 record identifies external Node/target software and controlled
real-model acceptance. Longer endurance and broader model-quality studies remain separate.

## Protocol and lifetime

The host uses protocol 1 on the C supervisor's fd 3, separate from diagnostics.
The product profile requires these five fields, with canonical absolute
paths to already available files:

```json
{
  "schema": 1,
  "node": "/absolute/node-22.23.0/bin/node",
  "host": "/absolute/synapse-lie/agent-codemode/host.mjs",
  "runtime_manifest": "/absolute/private/codemode-runtime-sources.json",
  "timeout_ms": 10000
}
```

The optional `"root_tools": "codemode"` field selects codemode as the sole
model-facing tool. Its JavaScript can call the full native, plugin and MCP
catalog through the same C authorization and effect graph. Direct root calls
outside this selection are refused before preparation or execution. Omitting
the field, or selecting `"root_tools": "all"`, exposes the mixed catalog. The
profile hash includes this selection; changing it requires a new invocation.
The sole gateway description preserves every nested tool's full argument schema
and description, including native result fields. Nested calls return each tool's
own JSON; the outer codemode `ok/value` envelope does not wrap native results.
This explicit catalog still contributes to the normal context budget.

Read file contents before constructing a content-dependent patch. A read inside
the generated program happens at execution time: either return its result to
the model first or derive the edit from the actual content in JavaScript. Check
that `old_text` occurs exactly once before calling `apply_patch`; if the structure
is unexpected, return the read result without attempting a guessed patch. The
C precondition and unique-match checks remain authoritative.

Pass its absolute path with `lie-agent new --codemode /absolute/codemode.json`
or `lie-agent run --codemode /absolute/codemode.json`, together with the selected
backend/model options. A saved session retains the profile path. The component
oracle also accepts the two-field schema/runtime_manifest profile; the C product
refuses that reduced shape. The C timeout must be an integer from 1000 to
65000 ms; it leaves 500 ms below the call deadline for worker retirement and
caps VM execution at 60000 ms.

hello verifies the fixed payload inventories before import, checks dependency
resolution and preloads the compiled WASM module. It reports actual versions,
limits and the profile, host, pins and qualification-manifest hashes. C includes
these hashes in registration identity and checks them before dispatch. Paths and payloads are trusted host
configuration; scripts cannot select a module or executable.
Before each execution the host verifies the payload bytes again and refuses a
changed profile or qualification manifest. It retains the already admitted module/WASM;
an owner does not silently switch runtime roots between executions.

execute takes code, tools and timeout_ms. The C caller must construct the tool
projection and validate each nested operation. Names/descriptions are data;
the wrapper's read classification grants no authority to its children. Each
child passes C registration/schema checks, project instructions, hooks and
post-hook policy, then receives a durable parent/child operation identity.
Native, configured TypeScript and configured MCP tools share that dispatcher.
The wrapper itself is excluded from its tool projection and C refuses worker
reentry. The model sees tools and
ALL_TOOLS inside QuickJS. Its calls cross the existing correlated C bridge.
Arguments and results are JSON data, with bounded depth/nodes and safe integers.
Sibling requests serialize in transmission order, including Promise.all calls.

Limits are 32 MiB of QuickJS heap, at most 60 seconds, 64 attempted tool calls,
32 KiB of source and 64 KiB of retained result data. The heap limit excludes
Node/WASM overhead. Large values/output are explicitly marked truncated or
omitted; they are not silently reported as complete. Script store/load is local
to one execution. Durable stores and deterministic script replay are not enabled.

Each execution gets a fresh worker. The host reserves its single slot before
worker creation and releases it only on actual exit, using the upstream
acquireWorker/onWorkerStarted contracts. It preloads WASM before execution so
an asynchronous loader cannot launch a worker after early result observation.
The host waits for worker exit and every transmitted C call before returning
its result. Queued, unsent calls observe cancellation and do not dispatch.
shutdown acknowledges only after retirement; the C supervisor still requires
actual process-tree exit before releasing its lease.

Timeout, script error and VM memory exhaustion can return a structured failure
and permit a new execution after retirement. A protocol error poisons the C
runner and requires explicit replacement. Host/transport loss must become an
uncertain product operation when it crosses the dispatch frontier. The C product
retains that state even when JavaScript catches a failed child or returns a
conflicting outcome flag. A known native command cancellation can retain its
observed exit while the interrupted wrapper remains uncertain. No script or
tool is restarted or replayed automatically. An attach preserves the owner;
resume after owner shutdown loads history without executing the old script.

QuickJS receives injected tool functions, not Node filesystem/process/network
APIs. The Node host and configured tool implementations are trusted code. This
is not an OS sandbox for plugins or shell commands.

## Evidence and remaining work

agent-codemode-runner exercises actual VM output, sequential/parallel tool calls,
refusal, C reentry guards, unavailable Node APIs/imports, execution-local store,
CPU/microtask deadlines, memory failure, call/output limits, unsafe numbers,
unawaited calls, worker reuse, pre-send cancellation, parent timeout, changed
inventories and changed payload bytes. It checks actual owned-process exit
codes and worker-exit-before-result accounting. The callback is an independent
C oracle; it performs no project file effects and does not replace product
policy/journal qualification. Separate agent-codemode-cli, agent-codemode-native
and agent-codemode-tmux fixtures execute mixed native/compiled-TypeScript/MCP
children through the actual C registry and journal. They cover opt-in loading,
invalid/changed profiles, post-hook authorization, invalid child arguments,
uncertain remote effects, cancellation, same-owner detach/reattach, fresh VM
recovery after script error and restart without replay. Native inference is
synthetic and explicitly labelled. These fixtures alone establish no model usefulness. The alpha1 record separately
qualifies G04 interoperability, finite resources, real tasks and installed archives.

Owner-loss cases now kill the actual C owner while QuickJS is waiting for an
owned native command with a separate-session descendant. Foreground HTTP and
synthetic native tests freeze both supervisors and the Node host, verify fd 4
against the writer lock, then retire the command branch first. Recovery remains
refused while the independently stopped codemode host retains its lease. Actual
supervisor exits and vanished child processes prove retirement before recovery.

The tmux case closes a real PTY before killing the owner. Session-leader death
can send HUP/CONT to orphaned groups, so it records actual SIGHUP/SIGKILL exits
and checks that successful resume follows retirement of every old process.
The new owner has a new nonce; both dispatched operations become uncertain.
An explicit child report and acceptance of the wrapper's uncertainty permit a
fresh read without running the original command again. These cases qualify
process-loss recovery, not power loss or real-model inference.
