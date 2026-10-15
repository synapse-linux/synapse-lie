<!-- SPDX-License-Identifier: MIT -->

# HTTP request event ownership

The C17 core owns jobs, event tickets and output credit. `lie_records` owns
retained history; a live foreground connection is its sole event consumer when
attached. `src/http/event_delivery.c` is the HTTP consumer boundary for both
Chat and Responses, with the same operations for one or several choices. Its
event loan stores the event and borrowed-ticket bit; request-owned job/record
references and transport close/background/write policy are passed explicitly.
Inline transport adapters avoid another call in the per-event path.
`src/http/response.c` owns the copied text, reasoning and completed tool-call
accumulation for both one-choice and multiple-choice consumers. The pumps
retain only their distinct Chat/Responses wire cursors and event scheduling;
they release a borrowed ticket only after its payload has been copied or its
pending write completes.
The same output owner now applies each borrowed event's copy rule. It retains
text for Responses, buffered one-choice output and multiple-choice output;
ordinary one-choice Chat streaming can write a text delta without retaining a
second copy. Progress and provisional tool deltas do not enter the completed
output. The route pumps still decide wire format and when to return credit.
`src/http/openai_choices.c` owns multiple-choice event assembly and scheduling
on the same libuv thread; it calls the shared event-loan operations and asks
the transport to write or close. The poll callback and choice-poll index stay
in `request_transport.c`, which registers those libuv handles. No second
listener or core job owner exists.
`src/http/openai_single.c` owns the one-choice event pump and final Chat/Responses
assembly. Both pumps receive a stack-only `lie_http_pump_view` from
`request_transport.c`: it borrows request state, model ID and live pointers to
the transport flags. `request_event.h` provides one inline event-loan rule for
the pumps and transport. Neither pump includes the private connection layout;
`connection_transport.c` keeps connection writes and closure. Their terminal failures use
one request-state decision for foreground cancellation; the transport handles
tool-validation accounting and the pre-header HTTP error. Each pump retains its own Chat or
Responses SSE terminal formatting after headers have been sent.
`src/http/openai_admission.c` owns Chat/Responses parsing and steering
validation from a borrowed, stack-only body/model/history/worker view.
`src/http/openai_admission_bridge.c` owns history lookup, HTTP error mapping
and the stored-record transaction around submission. The transport builds a
stack-only `lie_http_admission_view` in `server_views.c`; the bridge reads
body, model, worker, counter and request state from that borrowed view. It
uses opaque server and connection handles for retained-record and HTTP error
operations and does not include the private connection layout.
`src/http/request_headers.*` owns bounded, fragmented DS4 origin/session header
assembly on each connection. `server_views.c` exposes only the validated fixed
cache context and digest status to the admission bridge. The bridge applies
that context once to the shared core input before stored/background/multi-choice
submission; the core owns its complete copy. No raw session identifier enters
protocol history or the numerical provider. HTTP trailers cannot replace it.

`src/http/request_admission.c` prepares the request-owned state and core input,
checks the generation policy, and submits one job or several choices through
the shared core. It needs only the request state and core worker, not a socket
or libuv handle.
`src/http/openai_request_options.c` owns the common copied request options
used by live admission and stored records; stored output projection stays in
`openai_stored_wire.c`.
`src/http/stored_admission.c` owns record linkage to the server and connection,
invokes job attachment and rolls back the record. The transport constructs one
stack-only `lie_http_stored_admission_view` after request preparation and lends
the server, foreground connection, retained-record list, request state and
worker to this transaction. Stored admission no longer includes the private
server layout; the transport still owns all borrowed objects and the list.
`src/http/stored_job_attach.c` owns the job/choices attach transaction from a
borrowed record and owner slots. Failed attachment cancels and releases the
admitted work before stored admission rolls back the record.
`src/http/stored_record_prepare.c` owns record insertion, options construction
and memory charging from borrowed request data. It returns the record and
options to stored admission or releases them before reporting failure.
`src/http/connection_transport.c` owns connection libuv handles, response buffers and the timing of
writes. `src/http/response.c` owns shared status/header/error projection and
final response assembly from data-only arguments. `connection_transport.c` performs the
transport handoff, optional live-wire decoration and write.
It also owns the first SSE write and its HTTP 200 publication for one-choice
Chat/Responses, multiple-choice Chat and retained replay. Their event payloads
remain with the respective OpenAI projectors. The existing `nosniff` header
on one-choice output, absent on the other two paths, remains unchanged.
`src/http/server_views.c` constructs borrowed OpenAI route/model views
from the connection, while `src/http/openai.c` retains route selection.
`request_transport.c` submits the selected Chat or Responses request and
registers the libuv poll callbacks. `request_lifecycle.c` owns the
request-state transition and the observer reference acquired for stored replay
or cancellation. It acquires that reference before requesting cancellation
and releases it when a foreground record refuses cancellation; the transport
then starts the wait pump. The stored route selects the endpoint and maps HTTP
errors.
Replay also deep-copies the stored wire options before adding observer fields;
neither a second observer nor the stored owner shares mutable decoration.
Copy failure releases the acquired record reference before returning without
changing request state.
For live JSON/SSE output, `server_views.c` borrows the connection, job
and retained record fields into a stack-only wire view. `src/http/openai_wire.c` formats
that view without owning transport state or including the connection layout.
`src/http/stored_lifecycle.c` owns the retained record's event poll,
lookup, background timeout, expiry and shutdown retirement on the same libuv
loop. `server.c` supplies the timer's monotonic timestamp and initiates
shutdown; it does not decide when to cancel or dispose a retained record.
The lifecycle borrows the record store, retained-list head, loop, model ID and
timeout from the transport for one operation through `stored_transport.h`.
The route-facing `stored_lifecycle.h` exposes no libuv type. The lifecycle no longer includes the
private server/connection layout. The transport scans its connection list and
pumps replay observers when the lifecycle reports a record event; this creates
no additional record or job reference.
It also builds the oldest-first visible Chat completion list from its owned
record chain. The record store expires completed entries once before this walk;
each pinned record then supplies its visibility directly. The OpenAI route
only applies wire pagination and writes it.
After the connection handles close, the same module detaches the foreground
and either starts background polling, cancels a job that cannot start, or
disposes it during server shutdown.
Stored lifecycle lends a stack-only
record/JSON/model view to the stored OpenAI wire projector for each response.
The live wire bridge likewise lends a stack-only view to the live JSON/SSE
projector. The transport retains ownership of the job, options, reasoning and
mutable logprob cursor during that call.
The stored steering route lends a stack-only view of its request body, method,
steering capability and retained job references to `openai_steering.c`.
That module no longer includes the private connection/server layout. The
route and record store still own those references; the view never retains
them or creates a second job owner.
`openai_stored_metadata.c` validates the stored Chat metadata update body and
returns an owned JSON metadata reference. The route applies it through the
stored lifecycle owner and retains only HTTP status and response projection.
The stored OpenAI router borrows URL, method, body and server policy through
one stack view constructed by `server_views.c`. It does not include the
private server/connection layout. Record deletion is delegated to the stored
lifecycle owner; the transport still owns response writes and replay handles.
`src/http/openai_replay.c` owns the replay event cursor and Responses SSE
projection. Its state is embedded in the observing connection; the transport
still owns writes and closure. Replay reads the journal and never acquires the
original job's event ticket or returns its output credit.

| Transition | Owner | Rule |
| --- | --- | --- |
| Request admission | OpenAI admission, request admission and core | Parse and validate once, prepare request state and policy, then submit to the shared core. The route maps errors before transport polls start. |
| Retained record transaction | Stored admission | Prepare and charge the optional record before core submission; attach the admitted job after submission. On refusal, remove the record from the store and release the connection reference. If attachment fails, cancel and release the admitted job before rollback. |
| Event acquisition | HTTP event delivery | `next` borrows at most one nonterminal ticket. A retained first choice goes through `lie_record_next`; other choices use the job stream. The loan does not retain a job or record reference. |
| Buffered or written output | HTTP transport | A streamed event keeps its ticket until the libuv write completes. A buffered event releases its ticket after the bytes are copied. |
| First SSE response | HTTP transport | Consume the first owned event payload, construct the existing route-specific header, record HTTP 200 once and queue one libuv write. A failed allocation closes before publication. |
| Output accumulation | HTTP response state | One state per request or choice owns copied text, reasoning and completed tool-call JSON. Both live pumps use the same bounded append and JSON ownership rules; transport retains SSE formatting and libuv writes. |
| Output event application | HTTP response state | One event-kind rule copies reasoning, completed tool calls and text only when the route needs it for terminal projection. The route retains event order and output-credit release. |
| Credit return | HTTP event delivery | Release returns the ticket once and requests the consumed token count. A closing foreground requests no more credit; an attached background record may continue. |
| Terminal event | Core job and record | `TURN_END` carries final job information but no borrowed ticket. The transport formats the terminal JSON or SSE response. |
| Terminal failure | Request lifecycle and HTTP transport | The request-state decision cancels outstanding choices. The transport counts an observed invalid tool output once and sends the same 502 error before headers for one or several choices. After SSE headers, the selected wire projector emits the terminal error. |
| Disconnect | HTTP transport and event delivery | The transport marks closing. Event delivery cancels foreground work and releases an unwritten ticket; a pending write releases its ticket in its completion callback. |
| Stored record retirement | Stored lifecycle | Remove it from the server list, close its event poll when present, then release retained choices, record and JSON after the close callback. |
| Background timeout and expiry | Stored lifecycle | On the server timer, cancel an unowned unfinished job after the configured inference timeout. Dispose a completed record only after the record store no longer returns it. Shutdown retires records with no foreground connection. |
| Foreground detach | Stored lifecycle | Clear the retained record's foreground pointer after the connection handles close. Continue an unfinished record via its event poll; cancel if polling cannot start. During shutdown, dispose it instead. |
| Stored replay or cancel wait | Request lifecycle, OpenAI replay projector and HTTP transport | The lifecycle acquires the observer connection's record reference before enabling replay or cancellation polling. A refused cancellation releases this reference and leaves the foreground record readable. The projector advances only its journal cursor and sequence. The transport writes each chunk or closes the observer; the original consumer retains output credit. |
| Final retirement | HTTP request lifecycle and transport | After all libuv handles close and no write or ticket loan remains, `request_lifecycle.c` detaches the foreground stored request and releases its record/job/choices references, wire options and request/choice output. `connection_transport.c` then removes and frees the connection and its HTTP body. |

The HTTP protocol modules use borrowed views without a new job scheduler,
per-token callback layer or per-request heap object. Only `server.c`,
`connection_transport.c`, `server_views.c`, `request_transport.c` and the
diagnostic-only `debug_witness.c` include the
private server layout. They own bootstrap/shutdown, connection parsing and
writes, view construction, libuv polling and opt-in witness capture respectively.
The shared
request state owns admission, event credit, cancellation and final retirement.
This closes delivery D's HTTP ownership boundary. Further reduction of the
transport layout is phase 1/2 work, and CPU fixtures establish protocol and
lifetime behavior rather than model quality or GPU performance.

The connection embeds a `lie_http_request_state` that holds the job, record,
event loan, replay cursor, wire options and single/multiple-choice output.
The separate transport fields hold the parser, TCP/write handles, body and
choice polls. `lie_http_retire_request()` accepts only the request state and
runs exactly once after the last handle closes. This adds no allocation or
dynamic dispatch to the token path. Request preparation and core submission
operate on that state directly. The admission bridge borrows a narrow view
from `server_views.c`; both live output pumps borrow their view from the
transport. History resolution, stored-record linkage and HTTP error projection
still use opaque server/connection operations. Replay, retained-record
lifecycle and transport remain the broader phase 1/2 work.

The local 1/2 checkpoint extracts detailed preparation, completion, loop and
diagnostic projection into `telemetry_detail.c`, retaining snapshot, publication
and JSON field order. `telemetry.c` still owns metric registration and the
overall Actuator projection; no second metric state or collection loop exists.
The `http-write-lifetime` CPU fixture uses real private-loopback libuv writes
and core event loans to observe pending callbacks, close, write refusal and
replay-options isolation. The choice poll callback is private to
`request_transport.c`; the OpenAI choice header exposes no libuv type. OpenAI
routes still use llhttp's method constants, without owning a parser.

The current acceptance mapping reuses the retained HTTP checkpoint and adds
the missing simultaneous-observer check. It does not require a new lifecycle
manager or a Cartesian repetition of every feature in every transport mode.

| Lifecycle boundary | Existing or added acceptance |
| --- | --- |
| Pending write, credit and final free | `http-write-lifetime`: real uv_write callback outstanding, loan retained across close, duplicate close, synchronous failure and rejected second write. |
| Chat/Responses buffered and streamed output | `semantic-http-contract`: valid/invalid tool output, one semantic terminal, Chat DONE order and no later data; `http-responses-synthetic`: contiguous Responses sequence and retained replay. |
| Multiple choices | `openai-generation-state-http`: three buffered choices, stored choices, three streamed finishes plus one usage/DONE; `semantic-http-contract`: streamed multi-choice tool failure; `stored-admission-http`: record/choices attachment and rollback. Responses exposes one choice; it has no `n`-choice mode. |
| Foreground and background disconnect | `openai-generation-state-http`: foreground disconnect cancels and retires once, then a fresh request succeeds; abandoned background stream continues under the retained consumer's credit. |
| Replay observers | `http-responses-synthetic`: two observers of one live background response use distinct cursors, one disconnects, the other reaches one terminal, metadata/output remain intact, later replay has the same final sequence. `http-write-lifetime` also checks nested option-copy isolation. |
| Cancellation and shutdown | `openai-generation-state-http`: idempotent background cancellation and foreground-cancel refusal without record loss; `http-synthetic`: slow/drop/deadline cases and shutdown with live work. `http-protocol-routes` preserves model-close failure as process exit1. |
| Terminal after owner retirement | `core-semantic-events` and shared source: `core_retire.c` publishes retired metadata after resource cleanup; `core_events.c` waits for that metadata before its single TURN_END. Matched-client witnesses also require retired metadata and complete physical IDs. |

The [client checkpoint](validation/refactor-client-parity-2026-10-15.json)
records source hashes, actual normal/sanitizer exits and reused evidence.
These are CPU synthetic lifecycle and normalization results. Original-model
client/feature qualification, delivery-end performance and develop integration
remain in the canonical roadmap.
