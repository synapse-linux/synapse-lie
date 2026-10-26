<!-- SPDX-License-Identifier: MIT -->
# Server publication and discovery

[Agent contract index](../AGENT.md) · [User guide](../../guides/LIE-AGENT.md)

## Server publication boundary

The [server publication contract](../../MDNS-DISCOVERY.md) uses an optional
LIE-owned opaque publisher. SDK types stay in `mdns_publisher.c`. Both listeners
must be listening before SDK acquisition. Shutdown and worker startup failure
withdraw before generic libuv closure; the wrapper survives until its timer's
close callback. A runtime SDK failure deactivates publication without freeing
the server's retained wrapper or fabricating an API failure. The API readiness
route reads the shared core state separately from publication. The agent's
metadata probe can consume it without transferring inference credentials.

## Finite discovery directory and metadata probe

[discovery.h](../../../src/agent/discovery.h) owns the observation/provider contract;
upstream types stay inside [discovery_mdns.c](../../../src/agent/discovery_mdns.c).
The optional composition links libsynapse-mdns API/ABI 1 and refuses a runtime
major mismatch before browse. A disabled composition reports not_configured
rather than empty success. Neither starts or configures Avahi.

Borrowed callbacks become bounded owned copies. Text must be complete UTF-8
without NUL/control bytes. The service type, nonzero port, positive interface,
numeric address and complete TXT contract are checked. api=1 and protocol=http
must each occur exactly once. Unknown opaque entries are discarded; malformed,
truncated or over-limit TXT and multicast/unspecified endpoints are refused.
Limits are 16384 raw TXT bytes/256 entries, 512 observations and 128 directory
records. A full directory evicts only its oldest unobserved record. It stops
admission when all retained records were seen in that pass.

IDs hash the ASCII-folded DNS instance/domain, normalized address, interface,
family and port; they identify observations, not authenticated servers. Results
sort by ID. Hostnames are display data; probe URLs use numeric addresses and
numeric IPv6 link-local scopes. Snapshot schema 1 carries generation, poll
window, local timestamps, availability, partial/reason and bounded counters.
resolver_failures saturates at 512 with an explicit saturation flag. Peer
seen/stale describes the latest pass; identity_verified is false, while
connected/ready are unknown. Failed/partial scans preserve validated old data
and never alter application connections. There is no durable cross-process
directory, continuous watch, removal notification or TTL claim. SDK client
setup precedes its finite poll window.

Explicit 12..64 lowercase hexadecimal peer prefixes must resolve uniquely.
The metadata probe sends only GET /health/ready and GET /v1/models, sharing a
1..10000 ms network deadline. It sends no authorization/cookie, uses no proxy,
follows no redirect and never uses response-supplied URLs. Each response is
limited to 16 KiB headers/64 KiB body and the common strict JSON parser.
Readiness accepts HTTP200/UP or HTTP503/OUT_OF_SERVICE; otherwise it is unknown.
The catalog subset accepts at most 128 bounded nonempty model IDs. That is
metadata validation, not full protocol/inference or identity qualification.
Errors expose fixed reasons and HTTP/complete flags instead of raw bodies.

agent-discovery uses independent borrowed C vectors; agent-discovery-sdk-abi
calls the actual linked SDK's side-effect-free version entry point. The CLI
fixture uses the same launcher with a test-only link wrapper and owned HTTP
peers. The production binary has no fixture selector. SDK-disabled real
binaries are checked separately. The [guide](../../guides/agent/INFERENCE.md#finite-lie-discovery)
states the available commands and remaining physical LAN qualification.

## Selected discovery connection

`la_discovery_choose` performs a fresh bounded scan and metadata probe. It
requires an explicit model, readiness true and an exact valid catalog match.
It copies a `la_discovery_choice`: 64-digit observation ID, canonical numeric
HTTP endpoint, model, wall-clock observation/probe times, partial flag and
credential-authorized flag. It never promotes metadata into identity or
inference qualification. The requested model remains explicit.

The saved selection object has exactly eleven fields: schema=1, source=mdns,
peer_id, endpoint, model, observed_ms, probed_ms, scan_partial, credential_mode,
identity_verified=false and inference_qualified=false. credential_mode is
none or named_environment. Endpoint parsing admits only canonical numeric
IPv4/IPv6 URLs for /v1/chat/completions, nonzero ports and required numeric
link-local interface scopes. It rejects DNS names, credentials in URLs,
queries/fragments, unsupported schemas and embedded NULs. The saved profile's
endpoint/model/credential reference must match that choice.

The CLI associates no ambient key with a discovered peer. An explicit
--api-key-env reference is stored in the ordinary profile; empty means no key.
The HTTP run path enforces this choice even if a caller supplies an API key.
The owner rejects a nonempty credential IPC update when no reference was
bound. MCP credentials remain independently configured.

Profile and discovery.selected receipt commit in one transaction before
dispatch. Fresh selection applies only to new foreground or persistent
sessions, including New inside the project selector. Existing sessions cannot
be retargeted with --peer; foreground resume restores the saved connection and
refuses conflicting explicit overrides. Attach/resume neither browses nor
probes. A lost announcement does not close a healthy connection. The selected
HTTP adapter bypasses proxies, follows no redirects and uses fresh,
nonreusable HTTP/1.1 connections. An HTTP failure chooses no replacement peer.

agent-discovery-selection covers the saved-schema and numeric URL parser.
agent-discovery-connect and agent-discovery-connect-tmux use the actual C CLI,
controlled SDK observations, an owned ephemeral HTTP provider and real tmux.
The fixture verifies the common native-tool loop, named/absent credentials,
durable recovery, corrupted profiles, selector behavior and refusal of
unbound credential updates. This is CPU product evidence, with no Avahi/LAN
interoperability or real-model inference claim.
