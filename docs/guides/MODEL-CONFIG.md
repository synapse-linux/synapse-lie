<!-- SPDX-License-Identifier: MIT -->
# Explicit model profiles

The HTTP server and `synapse-lie-bench --suite core` use the same C17 profile
loader. A profile is loaded only with `--config-dir DIR`; the normal server
startup without `--model` remains management-only. The default corpus-walk and
other legacy benchmark suites do not yet consume these profiles.

`DIR/config.yaml` selects a file in `DIR/profiles/`:

```yaml
version: 1
profiles:
  directory: profiles
  default: example
```

`DIR/profiles/example.yaml` can define the shared core settings:

```yaml
version: 1
id: example
model:
  path: model.gguf
  context: 8192
prefill:
  chunk_tokens: 2048
  capacity_tokens: 4096
serving:
  max_active: 1
generation:
  max_output_tokens: 128
  reasoning_effort: medium
  preserve_thinking: true
```

For Qwen chats, `generation.preserve_thinking` defaults to true. Set it to
false to omit assistant reasoning frames from turns before the latest user
message. Chat and Responses can override this setting per request. The
reasoning effort and token budget are resolved independently.

Both frontends accept `generation.reasoning_effort` in YAML and
`--reasoning-effort` at startup. Valid values are `none`, `minimal`,
`low`, `medium`, `high` and `xhigh`. The first turns thinking off and the
others turn it on. If the profile specifies `generation.thinking`, the
two fields must agree. A CLI preset overrides the profile. A Chat request's
`reasoning_effort` overrides the startup preset in both HTTP and
`synapse-lie-bench --suite core --chat-file`. In `--config-check` the
numeric effort is 0 through 5 in the order listed above. An effort of 0
can also represent the model default. Check `thinking_mode` to see whether
thinking is explicitly disabled.

For a thinking chat, the server and `synapse-lie-bench --suite core` accept
`--thinking on --reasoning-effort medium --reasoning-budget 8192`.
The effort selects the model's thinking instruction. The budget sets a
separate limit on reasoning tokens per reply and leaves the remaining output
budget available for the answer. Use `--reasoning-budget 0` to clear an
inherited reasoning limit. The request can override the profile.

Set `generation.reasoning_answer_reserve: 512` or pass
`--reasoning-answer-reserve 512` to the server or core bench. LIE first
tokenizes the prompt and resolves the request's output limit. If thinking
is still open near that limit, it emits the model's complete closing
sequence with up to 512 output slots left. A smaller inherited reasoning
budget closes earlier. A request that supplies its own `reasoning_budget`,
including zero, overrides both inherited settings. If the entire suffix
and one answer slot cannot fit, the ordinary output limit applies.
The default reserve is zero.

Set `generation.require_reasoning_answer: true` or pass
`--require-reasoning-answer` to enable the Qwen C17 sampler's plain-text
answer policy. It defaults to false. For a thinking chat with no declared
tools and the text response format, the sampler allows a natural stop only
after the model's reasoning close marker and a byte other than ASCII whitespace.
Streaming and non-streaming requests use the same sequence policy. The client
can still cancel the request, specify a stop string or exhaust its token budget.
JSON/schema and tool requests keep their own grammars. The option accepts
both prose and JSON text and does not validate the meaning of the response.

Set `generation.require_reasoning_object: true` or pass
`--require-reasoning-object` for a text client that expects an embedded JSON
object. It defaults to false and takes precedence over `require_reasoning_answer`
when both are enabled. After the reasoning close marker, the first opening brace
starts the object. The sampler validates its JSON syntax and withholds natural
stop until the matching closing brace. It permits introductory and trailing
text. A literal opening brace in introductory text therefore starts the object
too. Tool calls and explicitly requested response formats use their own rules.
Client cancellation, stop strings and output-token limits can end the response
early. Use a schema when the client needs specific fields.

For an experimental plain-text client that expects an object response, set
`generation.close_repeated_reasoning_object: true` or pass
`--close-repeated-reasoning-object` on the server or core bench. This includes
the object-answer guard. During reasoning, the core checks complete JSON
objects at the start of a line. A second adjacent object with the same
top-level field names and types can trigger the model's reasoning-close
sequence. Values, nested structure and field order can differ. The core then
generates a fresh answer. The option defaults to false.

The detector accepts up to 16 fields with 64-byte names, 16 KiB per object
and 256 intervening whitespace bytes. Malformed or oversized objects clear the
candidate. The core requests one token per step while looking for the end of
an adjacent object. A match must fall on the last committed token and leave
room for the full close sequence and an answer. The next step can still be
limited by an explicit reasoning budget. Task-specific accuracy and throughput
require an original-weight trial.

The model path is resolved relative to the configuration directory, then from
configured role-specific roots. Recursive basename search is bounded and
rejects ambiguous matches. `--profile NAME` selects a different file and
requires `--config-dir`. Explicit command-line values override the profile;
the same rule applies to model/MTP/vision paths. The configuration object owns
its resolved strings until process exit.

Use `--config-check` with `--config-dir` to print the normalized core options
without opening the model or using the GPU. This check still verifies that
profile-owned artifact paths refer to regular files. The server and core bench
print the same fields, including paths, context, chunk, active jobs, cache,
prefill capacity and generation policy. For a core benchmark, `--tg` overrides
the profile's output-token default only when supplied explicitly; the bench's
default request budget does not replace the shared generation ceiling. On the
server use `--max-output-tokens` to override that ceiling.
For physical input IDs, the bench remains a raw-token client; HTTP chat adds
its own template and wire semantics.

`kv_cache.policy` accepts zero for `min_tokens`, `cold_max_tokens`,
`continued_interval_tokens`, `boundary_trim_tokens` and
`boundary_align_tokens`, following the existing core policy. In particular,
zero disables continued capture and boundary alignment respectively. The
profile retains its existing upper bound of 1,048,576 for these thresholds;
CLI bounds are unchanged. `--config-check` prints each threshold and the
`text_prefix`/`capture_finish` flags so frontend overrides are inspectable.

Profile loading and a successful check establish configuration parity only.
Original-weight correctness, model-family capability and performance still
require their separate qualification and GPU coordination gates.

RAM prefix retention defaults to `kv_cache.ram_mb: auto`. The shared core grows
the lazy budget with the complete observed state/context and bounds it by
available host/cgroup memory. Use `ram_mb: 0` or `--kv-cache-ram-mb 0` to disable
snapshots explicitly; resident sessions have their independent switch. Numeric
MiB remains an explicit override. The server and shared-core bench use the
same parser and policy. See [state admission](../reference/STATE.md#automatic-ram-budget-october21).
