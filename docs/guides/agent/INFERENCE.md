<!-- SPDX-License-Identifier: MIT -->
# Inference, discovery and observation

[lie-agent guide](../LIE-AGENT.md) · [Alpha support and artifacts](../LIE-AGENT-ALPHA1.md)

## Choose the build

Compile separate REMOTE and NATIVE binaries as described in [Build](BUILD.md).
The backend cannot change during a run or through an environment variable.
`lie-agent --build-info` reports the selected variant. Persisted schema-1 profiles
retain `backend=http` or `backend=native` for compatibility; this records identity,
not a runtime selector. Foreground continuation and persistent resume refuse a
profile from the other variant before replacing its configuration or starting work.
Use the matching binary to continue that session. Inspection and stopping an
existing owner remain available.

## Foreground HTTP usage

This section uses a **REMOTE** build.

Supply the complete Chat Completions URL and a provider/model profile with tool
support. Credentials come from `LIE_API_KEY`, or the variable named by
`--api-key-env`; their values are not command arguments or journal contents.

```sh
build/agent/src/agent/lie-agent run \
  --workspace /absolute/project \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --model configured-model \
  --prompt 'Inspect the parser and propose a correction' \
  --jsonl
```

`LIE_AGENT_ENDPOINT` and `LIE_AGENT_MODEL` provide defaults. `--max-turns` bounds
all model requests, including summaries, and `--max-tokens` bounds output per request. `--context` declares
the model's context capacity; `--max-total-tokens` limits estimated prompt/output
reservations per run. History also has a byte ceiling. The planner refuses an
over-budget request before backend admission; explicit and opt-in automatic
compaction can reduce older history.
Endpoint compatibility alone does not qualify model-specific
reasoning/template behavior.

## Direct LIE usage

Use a **NATIVE** build that links a tool-capable model provider, and provide an absolute
model path. Both persistent sessions and the explicit foreground command use
the same C backend function table:

```sh
lie-agent new --model configured-model \
  --model-path /absolute/models/model.gguf --context 8192 --chunk 2048
lie-agent run --model configured-model \
  --model-path /absolute/models/model.gguf --context 8192 --chunk 2048 \
  --prompt 'Inspect the parser' --jsonl
```

`LIE_AGENT_MODEL_PATH` supplies the native model path default. The native host
loads lazily when work starts, on the existing core owner thread. The selector
and an idle resumed session do not load a model. Native mode does not require
an HTTP endpoint or API key. The model stays resident between messages and
while tmux is detached. Context/chunk/output limits are checked before loading;
the core applies model-specific admission after loading.

One private per-user lease serializes native owners among lie-agent processes,
including other workspaces and state roots. It does not coordinate unrelated
inference servers, other users or repository GPU qualification leases. The
existing host/device coordination requirements still apply to development GPU
runs. Synthetic tests use a separate state-root-scoped lease and no device.

`stop` cancels/retire jobs and then closes the model. A failed close that retains
resources leaves the owner and lease alive, reports `retirement_blocked`, and
keeps its control endpoint responsive. Repeating `stop` explicitly authorizes
one retirement retry; stale process nonces cannot authorize it. The original
close error remains in the journal even when retry succeeds. Foreground native
mode also stays alive if shutdown blocks: send SIGINT or SIGTERM again to
authorize one retry. Neither path destroys a core before STOPPED or claims that
job completion unloaded the model. The terminal `native.retirement` journal
event includes `model_retired`, lease state and the eventual process exit code;
foreground JSONL emits it with `run=null` after the logical run events.

## Finite LIE discovery

Build with `-DLIE_AGENT_MDNS=ON` and an already available libsynapse-mdns
`0.1.0-alpha.1` or later SDK exposing API/ABI 1 through pkg-config. A build
without that feature refuses discovery explicitly; manual HTTP endpoints remain
usable. The agent neither starts nor configures Avahi.

```sh
lie-agent discover --window-ms 1000 --jsonl
lie-agent discover --window-ms 1000 --peer PEER_ID_PREFIX --probe-timeout-ms 2000 --jsonl
```

The first command observes `_synapse-lie._tcp` records with `api=1` and
`protocol=http`, without HTTP requests or session/state files. The second
explicitly selects an unambiguous peer ID prefix of at least 12 hex digits from
the current scan. It probes `/health/ready` and `/v1/models` with one shared
network deadline, without credentials, proxies or redirects. Use its returned
Chat Completions URL with `new --endpoint URL --model MODEL`, or select the
observed peer directly for a new HTTP session:

```sh
lie-agent new --peer PEER_ID_PREFIX --model MODEL
lie-agent run --peer PEER_ID_PREFIX --model MODEL --prompt "Inspect this project" --jsonl
lie-agent new --peer PEER_ID_PREFIX --model MODEL --api-key-env LIE_API_KEY
```

The launcher makes a fresh finite scan and requires verified readiness and an
exact match for MODEL in the valid catalog. It does not select the first model,
fall back to another peer or infer server identity. Metadata routes must be
available without credentials for this discovery path. A partial scan can
select an observed peer; its receipt retains `scan_partial`.

Peer selection overrides the endpoint environment default; an explicit
`--endpoint`, native model or existing `--session` cannot be combined with it.
With no subcommand, `--peer` applies only when choosing New in the project
selector. Selecting an existing row with that flag refuses retargeting.

For a discovered peer, the default sends no API key, including an ambient
`LIE_API_KEY`. Explicit `--api-key-env NAME` binds that named environment
reference to the chosen endpoint. The value stays outside the journal. The
discovered connection bypasses proxy environment settings and redirects.

The endpoint, model and credential binding are persisted before the first model
request, with a `discovery.selected` journal receipt in the same transaction.
Attach, tmux resume and foreground `run --session ID` use that saved numeric
endpoint without another scan or metadata probe. Observation loss does not
change a live connection. A new destination requires a new session; invalid or
inconsistent saved selection data refuses before a model request.

Observation, connection, identity, readiness and model serving have separate
meanings. An `UP` response or an empty valid model catalog does not qualify
inference. The directory retains at most 128 records and processes at most 512
observations per pass. Complete raw TXT has 16 KiB/256-entry consumer bounds;
unknown TXT values are not copied into output. IPv4/IPv6 and link-local interface
scopes remain distinct. `partial` reports known failures/bounds, not complete
LAN visibility; `stale` means unobserved in the latest pass, not unreachable.
The CLI starts a fresh directory per invocation. The SDK poll window excludes
client setup, and this standalone command runs outside inference.

CPU tests link the actual SDK and check its side-effect-free ABI entry point.
Separate directory/CLI fixtures supply controlled observations and private
ephemeral HTTP peers. They cover invalid data, unavailable/wrong ABI, bounds,
stale records, missing IDs, deadlines and HTTP/header/body refusals. Ordinary
tests contact neither Avahi nor the LAN. The [server publisher](../../MDNS-DISCOVERY.md)
now integrates with the current listeners/shutdown and exposes public readiness.
Its optional full-build flag is `-DLIE_MDNS=ON`; publication additionally needs
explicit `--host :: --advertise-api`. Normal/sanitizer fixtures qualify its
fault handling and the C probe against the owned IPv6 server. Selection fixtures
cover a real HTTP tool loop, explicit credentials, foreground and tmux recovery,
and the project selector. Physical LAN/withdrawal remains release work.

## Authenticated local SSE observation

Enable observation explicitly when creating a session or starting a foreground
run. It is disabled by default. The port is ephemeral unless
`--observer-port 1..65535` is supplied alongside `--observe`; zero also selects
an ephemeral port. Observation binds only to `127.0.0.1`.

```sh
lie-agent new --name observed --observe \
  --endpoint http://127.0.0.1:8080/v1/chat/completions --model configured-model
lie-agent observer SESSION_ID --jsonl
```

`observer` verifies the live session owner through private IPC and returns
`events_url`, `snapshot_url`, `headers_file`, its epoch and bounded-queue counters.
Use the returned URLs and authorization file with a local HTTP client. For
example, replace the path and port below with those returned by `observer`:

```sh
curl --no-buffer --header @/absolute/path/from/headers_file \
  http://127.0.0.1:SELECTED_PORT/v1/session/events
```

The mode-0600 file supplies an independent Bearer credential. The CLI returns
its path, never the token value. Treat the file as private. Normal shutdown
removes it; owner replacement generates a new credential and epoch. Restart
also attempts bounded cleanup of matching stale files. A crash can leave a
stale file until cleanup, and the token from it cannot authorize the new owner.
Model API keys are independent of this credential.

Without `Last-Event-ID`, SSE starts with `agent.snapshot`, a committed session
state and cursor. Later records use `agent.event`; the data includes the
durable journal sequence and event type. Reconnect with the last cursor in
`Last-Event-ID`. An expired, future or previous-owner cursor returns HTTP409
with `resync_required`; retrieve a fresh snapshot instead. This bounded replay
window starts at the current journal frontier when the observer opens.
Heartbeat comments occur after 15 seconds without output and do not advance
the cursor. SSE is an observation projection, not an acknowledgement that a
model or tool has retired.

Replay retains at most 8 MiB of serialized frames and 4096 records. A client
that falls behind must resynchronize; a stalled client is disconnected after
5 seconds without output progress. At most eight clients are admitted.
Large event data is explicitly omitted from the projection and can be read
from `/v1/session/event/SEQUENCE?offset=0&limit=4096` using the same authorization.
The response carries base64-encoded raw JSON bytes and the next offset.

`run --observe` provides the same service while its foreground owner remains
alive, including retained native shutdown. Persistent tmux owners continue
serving after the terminal closes. Resume restores the saved observation
configuration and creates a new epoch. The local service offers read-only
GET routes for events, snapshot and event ranges. Session control continues
through the CLI and private IPC.

Component and product fixtures cover authorization and malformed requests,
snapshot/replay boundaries, uncommitted writes, oversized data, queue bounds,
heartbeats, slow/incomplete clients, disconnects and epoch replacement. Real
foreground/tmux owners and a synthetic direct core are exercised normally and
with ASan/UBSan/leak checks. These tests establish no real-model performance,
physical LAN or deployment result.
