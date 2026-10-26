<!-- SPDX-License-Identifier: MIT -->
# CodeMode policy and lifecycle

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## Session-owned codemode provider

[codemode.h](../../../src/agent/codemode.h) defines the C owner, admission,
registration, execution and retirement interface. The explicit --codemode profile
requires schema/node/host/runtime_manifest/timeout_ms and permits the optional
root_tools string: all (default) or codemode. The latter advertises and accepts
only codemode at the model root; nested native, plugin and MCP calls retain the
complete registry and its authorization checks. The gateway description includes
the complete nested schemas/descriptions as metadata, counted in the context
budget; native results retain their direct JSON fields. This selection is covered by
the profile's contract hash. Schema is integer 1,
timeout is integer 1000..65000 ms, and configuration files use bounded regular
canonical absolute paths. See the [runtime guide](../../../agent-codemode/README.md)
for runtime pins and profile syntax. C hashes the profile, host, adjacent
runtime.json and qualification manifest and incorporates their generation into
the shared registry identity. The hello reply must agree with those hashes,
versions and limits. Changed metadata refuses pre-dispatch use until an explicit
new invocation reopens the provider. The Node host separately rechecks payload
inventories before every execution.

The registered codemode tool accepts exactly {code:string}, at most 32768 UTF-8
bytes. Its read wrapper classification does not authorize any child effect.
The C tool projection includes at most 1024 names, bounded descriptions and a
128 KiB encoded metadata budget, excluding codemode itself. Names are never
silently removed to fit. Each child uses the existing SDK dispatcher and durable
effect edges, including registration/schema checks, scoped instructions, hooks,
post-hook authorization and common budgets. VM calls serialize; nested worker
reentry is refused. No script-supplied result can clear C-owned uncertainty or
override a refusal.

One Node host belongs to the session; every script gets a fresh QuickJS worker.
The result contract requires typed retirement flags and matching positive
cumulative worker start/exit counts. The wrapper waits for transmitted C calls
and actual worker exit. A missing/invalid result after dispatch marks the
wrapper uncertain and retires the owned process tree; it does not restart the
operation. codemode.retirement records actual PID/exit/cleanup/termination data.
A cancelled native child can have an observed exit_code 143 while the wrapper
whose result was lost remains outcome_unknown. The journal retains both facts.
Known script errors permit a fresh execution after retirement. A stopped owner's
resume does not automatically execute the old script; attach preserves its
existing process. The 32 MiB limit covers QuickJS heap, with additional Node/WASM
overhead still subject to release cost qualification.

CPU product fixtures use actual pinned Pi/QuickJS, compiled TypeScript and owned
MCP/model endpoints. They qualify common registry/journal paths in HTTP,
synthetic native and real tmux compositions, not original-weight inference or
the complete first-release target/fault/cost gates.

### Installed codemode component and private profiles

The optional lie-agent-codemode component stages unchanged qualified payloads,
the first-party host/configuration utility and the reviewed upstream notices.
The build-only Python stager accepts canonical regular inputs, validates the
original two archive/file-inventory pins and every payload byte before output,
and refuses an incomplete or mismatched notice inventory. Its limits are
512 files per package, 16 MiB per payload file and 64 MiB total runtime bytes.
The installed payloads.json stores relative node_modules roots; source cache
roots and generated user profiles are absent from the distributed component.
Installation requires the owned build-completion marker; a failed/unfinished
stage cannot silently become an installable component.

The explicit Node configure.mjs utility checks the pinned Node version and
installed payloads before creating a new private directory. Paths must be
canonical and absolute; an existing directory or symlink refuses. It creates
mode 0700 directory and exclusively created mode 0600 runtime.json/codemode.json
files, each at most 64 KiB. File and directory fsync precede success output.
Failure cleanup unlinks only recorded file inodes; no existing profile is
overwritten. No payload module is imported by this configuration operation.

The generated profile retains the existing five-field C contract and fixes
actual canonical installed roots. Moving an installation does not retarget a
saved session; create a new profile explicitly. Product fixtures execute actual
QuickJS from the extracted prefix with C/compiled-TypeScript children, reject
altered payloads or missing Node before model requests, and stop/resume through
tmux between prefixes without replay. The source notice inventory records its
toolchain inference separately; these proofs do not reproduce/attest upstream
WASM builds or qualify the target's complete external runtime inventory.

Owner-loss product cases compare the Node/command/supervisor fd 4 identities
with the session writer lock and kill the actual C owner. In foreground HTTP
and synthetic native paths, frozen supervisors allow separate command and
codemode-host retirement barriers: recovery stays refused after the command
branch exits while the Node host remains stopped. The final supervisor does
not release the last lease until the host and its QuickJS worker threads exit.

The tmux case closes its PTY first and preserves the actual terminal/root and
child exit signals. Orphaned process groups may receive HUP/CONT, so this case
observes natural cleanup instead of assuming stopped groups remain stopped.
A racing resume may succeed only after every old process has exited. It
creates a new owner nonce, recovers both dispatched operations as unknown and
sends no model/tool request. Reconciliation proceeds child before parent; an
accepted unknown wrapper keeps its explicit uncertainty flag. Only a new user
request executes the subsequent read. The original command counter stays one.

## Native results consumed by codemode

Native tool results expose their fields directly to await tools.NAME(...).
read_file returns path, content and sha256; apply_patch returns path, sha256
and bytes. Neither successful result adds an ok flag. Native failures expose
error and may include outcome/dispatch information from the common C scope.
run_command returns output, encoding, exit_code, truncated, timed_out and
cancelled; a returned result alone does not establish a successful command.
Check the actual exit code and timeout/cancellation flags. Plugin and MCP
result contracts remain distinct; their results are not converted to a
universal success wrapper.

The C system instruction asks the model to preserve unrelated source and
behavior and avoid unsolicited guards/refactoring in a focused correction.
This instruction guides generated changes; it is not a semantic sandbox or a
proof that every generated patch follows the requested scope. The expected
patch and independent compiler/test oracle remain separate qualification.
