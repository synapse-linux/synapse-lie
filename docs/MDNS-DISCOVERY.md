<!-- SPDX-License-Identifier: MIT -->
# LIE API publication and finite discovery

The server and agent consume the public API/ABI 1 of the independent
`libsynapse-mdns` SDK. The source pin is
`40b26675136eaea382c990edda7616b7bea33a63`. Avahi owns mDNS; LIE does not start
or configure a daemon. Server publication and agent browsing are independently
optional build features.

## Build and opt-in publication

For a full protocol build, `-DLIE_MDNS=ON` enables publication in the server.
`-DLIE_BUILD_AGENT=ON -DLIE_AGENT_MDNS=ON` additionally enables the agent and its
finite consumer. Each feature uses the already available SDK through pkg-config.
Neither build configuration installs dependencies. The default server build
has no mDNS dependency and reports an explicit error if publication is requested.

```sh
synapse-lie-server --host :: --port 19879 --advertise-api
synapse-lie-server --host :: --port 19879 --advertise-api --service-instance LIE-Office
```

The default loopback listener publishes nothing. Explicit `--host ::` binds a
dual-stack wildcard API listener. The management listener keeps its own
configuration, loopback by default, and is never published. API and management
ports must differ for a wildcard bind; port zero is refused. Publication does
not supply TLS, API authorization or identity.

Both listeners must enter listen state before publication is attempted. An
incompatible SDK major is refused before socket creation when publication is
requested; ordinary startup does not require the optional publisher. Failure
to acquire or initialize the publisher fails that opted-in startup and closes
both listeners. Shutdown withdraws the SDK group before closing libuv handles.
The wrapper owns its timer through the asynchronous close callback.

SDK polling is nonblocking every 100 ms. Initial SDK startup has a 2000 ms wait
before model creation. Pending/colliding groups retain the exact instance name;
SDK recovery does not silently rename it. SDK iteration/state failure withdraws
the publication and stops its timer, while the API can continue. The inactive
wrapper remains owned until shutdown. Bounded reason/retry changes are logged;
control characters in SDK reasons cannot inject terminal lines.

## DNS-SD and readiness

- Type: `_synapse-lie._tcp`.
- Instance: `LIE-API-<sanitized-hostname>`, or an explicit UTF-8 label of
  1..63 bytes without ASCII control characters.
- Port: the listening API port.
- TXT: exactly `api=1` and `protocol=http`; no management address,
  credential, model state, trust or readiness claim.

The public `GET /health/ready` returns HTTP 200 with `{"status":"UP"}` only
when the shared core is ready and the server is not stopping; otherwise it
returns 503 with `{"status":"OUT_OF_SERVICE"}`. Other methods return 405 and
queries return 400. This route is separate from the management Actuator.
`GET /v1/models` remains a metadata catalog. An Avahi group commit or valid
empty catalog does not prove model serving or identity.

The [agent discovery command](guides/LIE-AGENT.md#finite-lie-discovery) performs
a bounded scan and can explicitly probe a selected peer without sending
credentials. New sessions can select it directly with
`lie-agent new --peer PEER_ID_PREFIX --model MODEL`; the launcher requires
readiness and an exact catalog match. Foreground runs support the same flags.
The saved endpoint is reused without discovery during attach/resume.
Credentials require an explicit named environment binding for discovered
connections; no ambient key is associated automatically.

## Provenance and qualification

The first-party publisher, listener changes and fixture are adapted from
`feature/mdns-publisher@b748950f32d79792c28eb912b9a186691d4a73f4`.
This adaptation makes the SDK optional, keeps upstream types inside the C
adapter, owns asynchronous timer destruction, validates SDK diagnostics and
adds startup/runtime fault cases. No SDK implementation is copied into LIE.

`mdns-publisher-lifecycle` substitutes only the SDK boundary and rewrites
wildcard test binds to `::1`. All normal tests use private ephemeral loopback
ports. They cover ordering, metadata, collisions/recovery, withdrawals, timer
and worker-start faults, and an actual C agent metadata probe against the
owned IPv6 server. Synthetic model readiness is explicitly a CPU fixture.
Normal and ASan/UBSan/leak-check compositions pass. Separate real product
binaries verify disabled builds, wrong-major DSO rejection and IPv6 no-model
HTTP startup without creating an Avahi client.

The sanitizer run exposed a 48-byte response-store leak on worker poll startup
failure. The server now destroys that store on this path. Initial failures and
the correction are preserved in local `evidence/agent-release-20261024/`.
These tests do not qualify physical Avahi/LAN interoperability, remote
withdrawal, real-model inference or deployment.

The subsequent [physical target pilot](development/validation/agent-target161-approved-followup-audit-2026-10-25.json)
qualifies finite LAN discovery and withdrawal on `.161`. The production server
uses the privately built shared SDK at the same pin, existing Avahi0.8 DSOs
and unmodified official0.8 headers. The actual C agent sees the publication on
Wi-Fi interface4; an external Wi-Fi observer resolves both IPv4 and IPv6
link-local records, exact API port and the two TXT values. A no-model probe
observes503 and an empty valid catalog. Pausing only the owned server produces
a bounded100ms probe timeout. After normal server shutdown, fresh C-client and
external scans find the announcement absent. No credentials are sent.

Six focused normal and six Clang ASan/UBSan/leak tests pass with these target
headers/libraries. Normal builds use the shared SDK; sanitizer tests link the
same SDK source as an instrumented static archive to avoid duplicate sanitizer
runtimes. Multi-generation stale eviction remains a C-fixture result, separate
from the real withdrawal/fresh-scan observation. Initial header, linker-cache
and pilot expectation failures remain in the evidence capsule. This finite
pilot closes G06; it does not qualify inference, identity, arbitrary networks
or deployment.
