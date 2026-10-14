<!-- SPDX-License-Identifier: MIT -->

# Bench and server feature paths

This matrix records source reachability on the current shared C17 core. A
synthetic check proves a contract, not original-weight parity or task quality.
For a model comparison, use the same physical input IDs, core options, build,
model and sampling policy. Raw-ID bench input and HTTP Chat input have different
prompt construction unless their physical IDs are independently matched.

| Feature | Shared owner and core entry | Core bench exposure | HTTP exposure | Current evidence and open acceptance |
| --- | --- | --- | --- | --- |
| Prefill/decode and completion | `lie_core_create_prefill`, `lie_core_submit_steering`, job events and output credit | `--suite core` uses the same core; raw text, physical IDs or `--chat-file` | Chat/Responses convert parsed messages to `lie_core_request` in `request_admission.c` | Synthetic HTTP/bench contracts exist. Matched original-weight physical IDs, output IDs, finish reason and retirement across the two clients remain unverified. Direct `lie-executor-bench` is a provider diagnostic. |
| Multiple choices and concurrency | `lie_core_submit_choices_steering` for one request; `lie_core` admits independent jobs under `max_active` | `--chat-file` with `n=2..8` uses choices; `--users` with raw input creates independent jobs | Chat `n` uses choices; concurrent HTTP connections create independent jobs | `native-http-multi-contract` and the bench contract cover synthetic cases. Do not compare an `n`-choice request with C2 independent users as equivalent. Original-weight scheduling and retirement parity remain open. |
| KV/cache and SSD restore | Core cache policy, `lie_core_cache_step`, state and store ownership | `--kv-cache-*`, `--kv-disk-*` and `--prefill-probe live|ram|ssd` exercise the core; `--suite state` calls the provider directly | Server startup cache/SSD options and request cache policy reach the core | `core-ssd-reactive`, `core-kvc-ssd-reactive` and HTTP fixture contracts cover parts of the lifecycle. Provider state-bench success alone does not qualify HTTP restoration. Match cold/hot IDs, state identity, cached counts and retirement with original weights. |
| MTP | Model capability admission and core burst/output-credit path | `--model-mtp`, `--mtp-draft-tokens` in the core suite | Same startup controls; Chat/Responses use the admitted core | `mtp-model-neutral-reactive`, `mtp-http-contract` and `openai-generation-state-mtp-http` are synthetic. Support depends on the selected model provider and predictor. Match accepted/target IDs, state rollback, cancellation and output credit before parity is claimed. |
| Vision | Core input bounds, image identity and model capability admission | Core suite accepts `--model-vision` with `--image-file` and prompt text, or image data URLs in `--chat-file` through the server Chat parser | Chat/Responses accept image input and use the same core | Synthetic bench and HTTP vision contracts cover both entries. Bench records each decoded image hash and placement; reports reject image-mismatched comparisons. Matched original-weight image positions, physical IDs and output IDs remain unverified; an image header fixture is not encoder/model qualification. |
| Loop detection and reasoning | `lie_core_set_loop_policy`, generation policy and core completion state | `--loop-*`; `--chat-file` carries reasoning fields | Server `--loop-*`; Chat/Responses request and policy fields | Both clients use the common parser/policy and `lie_chat_core_request` for Chat. `core-token-loop-lifecycle`, `token-loop-stop-http` and reasoning fixtures cover synthetic behavior. Compare the same Chat input, output IDs, stop decision and reasoning/usage before original-model parity. |
| State capture and restore | Core owns cache capture/restore; provider owns the model-specific state codec | `--prefill-probe ram|ssd` uses the core; `--suite state` directly tests the provider | HTTP requests reach core-managed cache; there is no equivalent public endpoint for arbitrary provider-state files | `state-ssd-store` and core cache fixtures cover contracts. Keep provider state-bench labelled as a codec diagnostic. A matched multi-request HTTP/core-bench restore witness remains open. |

The normal bench and server both resolve startup settings through
`lie_core_options_check` and the optional model profile. The bench records its
input kind; the server owns JSON/SSE and socket lifetimes. This table describes
which path exists and what its present evidence covers. It does not promote an
unsupported provider mode or turn a direct numerical suite into shared-core
evidence.
