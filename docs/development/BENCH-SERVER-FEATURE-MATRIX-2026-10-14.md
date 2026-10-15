<!-- SPDX-License-Identifier: MIT -->

# Bench and server feature paths

The native C17 Qwen text tokenizer now has original-model saved-OFF/native-ON
bench/server witnesses for literal/tool history, forced reasoning close and
MTP. Physical/output IDs, finish/counters and retirement match. New ICU/native
chat builds select it by default; the diagnostic OFF control is retained.
This text qualification does not migrate vision Prepare or private Model/Session
tokenization. See the [checkpoint](validation/refactor-tokenizer-owner-2026-10-15.json).

This matrix records source reachability on the current shared C17 core. A
synthetic check proves a contract, not original-weight parity or task quality.
For a model comparison, use the same physical input IDs, core options, build,
model and sampling policy. Raw-ID bench input and HTTP Chat input have different
prompt construction unless their physical IDs are independently matched.

| Feature | Shared owner and core entry | Core bench exposure | HTTP exposure | Current evidence and open acceptance |
| --- | --- | --- | --- | --- |
| Prefill/decode and completion | `lie_core_create_prefill`, `lie_core_submit_steering`, job events and output credit | `--suite core` uses the same core; raw text, physical IDs or `--chat-file` | Chat/Responses convert parsed messages to `lie_core_request` in `request_admission.c` | `model-config-frontend-parity` compares complete physical/output IDs, finish, prefill/cache counts and retirement for matched synthetic Chat. Bounded original Qwen/GLM text IDs and retirement now match as recorded below; broader requests and serialized state remain open. Direct `lie-executor-bench` is a provider diagnostic. |
| Multiple choices and concurrency | `lie_core_submit_choices_steering` for one request; `lie_core` admits independent jobs under `max_active` | `--chat-file` with `n=2..8` uses choices; `--users` with raw input creates independent jobs | Chat `n` uses choices; concurrent HTTP connections create independent jobs; Responses exposes one choice | `model-config-frontend-parity` matches both synthetic choices' IDs, finish and retired counters. Existing native/HTTP checks cover concurrency and streamed choice terminals separately. An `n`-choice request is not C2 independent users. Bounded original Qwen n=2 IDs/retirement now match; independent-user scheduling and broader state remain open. |
| KV/cache and SSD restore | Core cache policy, `lie_core_cache_step`, state and store ownership | `--kv-cache-*`, `--kv-disk-*` and `--prefill-probe live|ram|ssd` exercise the core; `--suite state` calls the provider directly | Server startup cache/SSD options and request cache policy reach the core | `core-ssd-reactive`, `core-kvc-ssd-reactive` and HTTP fixture contracts cover parts of the lifecycle. Provider state-bench success alone does not qualify HTTP restoration. Match cold/hot IDs, state identity, cached counts and retirement with original weights. |
| MTP | Model capability admission and core burst/output-credit path | `--model-mtp`, `--mtp-draft-tokens` in the core suite | Same startup controls; Chat/Responses use the admitted core | `mtp-model-neutral-reactive`, `mtp-http-contract` and `openai-generation-state-mtp-http` are synthetic. The current core MTP fixture also checks independent C2 cancellation during a burst, retained peer bytes, preserved prior IDs and exactly-once retirement; it is not original-model C2 acceptance. Support depends on the selected model provider and predictor. Match accepted/target IDs, state rollback, cancellation and output credit before parity is claimed. |
| Vision | Core input bounds, image identity and model capability admission | Core suite accepts `--model-vision` with `--image-file` and prompt text, or image data URLs in `--chat-file` through the server Chat parser | Chat/Responses accept image input and use the same core | `model-config-frontend-parity` matches physical/output IDs and retirement for the synthetic image mapping; existing bench contracts check image hashes/placement and report mismatch refusal. The current vision ownership check also covers truncation close-error propagation and actual GLM vision/MTP+vision refusal before session creation. This does not qualify an original encoder, image state or model output; those remain 5.3. |
| Loop detection and reasoning | `lie_core_set_loop_policy`, generation policy and core completion state | `--loop-*`; `--chat-file` carries reasoning fields | Server `--loop-*`; Chat/Responses request and policy fields | `model-config-frontend-parity` matches physical/output IDs and retirement with active synthetic reasoning and a Unicode tool-result history. Core/HTTP loop and reasoning fixtures retain stop/budget coverage. Broader original-model reasoning budgets, loop stops and usage remain open; the bounded GLM Low text case is recorded below. |
| State capture and restore | Core owns cache capture/restore; provider owns the model-specific state codec | `--prefill-probe ram|ssd` uses the core; `--suite state` directly tests the provider | HTTP requests reach core-managed cache; there is no equivalent public endpoint for arbitrary provider-state files | `state-ssd-store` and core cache fixtures cover contracts. Keep provider state-bench labelled as a codec diagnostic. A matched multi-request HTTP/core-bench restore witness remains open. |

The normal bench and server both resolve startup settings through
`lie_core_options_check` and the optional model profile. The bench records its
input kind; the server owns JSON/SSE and socket lifetimes. This table describes
which path exists and what its present evidence covers. It does not promote an
unsupported provider mode or turn a direct numerical suite into shared-core
evidence.

The [client checkpoint](validation/refactor-client-parity-2026-10-15.json)
binds the synthetic matched cases and reused HTTP lifetime checks. Profile
resolution includes zero cache thresholds and only an explicit bench `--tg`
overrides the shared generation ceiling. Parser, preparation, executor and
sampling algorithms are unchanged.

The [original-client receipt](validation/refactor-original-client-parity-2026-10-15.json)
adds bounded original-weight Qwen C1/n=2 and GLM C1 parity on source `fbc363b3`:
18 physical prompt tokens, context 4096/chunk 2048, AR/cache 0 and budget 16.
Complete prompt/output IDs, finish, prefill/cache counters and retired metadata
match. Actual outputs are 1 token per Qwen choice and 2 for GLM, including 1
reasoning token. The combined r1's incorrect GLM thinking-OFF request remains
failed; the corrected GLM-only Low request passed in r2. This evidence does
not cover independent C2 users, serialized state, MTP, vision, long context
or task quality, and supplies no performance comparison.

Current provider support is narrower than the common ABI. These source
capabilities alone do not establish broader original-model qualification:

| Feature | Qwen Strix Halo adapter | Owned GLM provider | Remaining acceptance |
| --- | --- | --- | --- |
| Text and scheduling | AR, choices and independent jobs enter the common core. | Greedy text at C1; `lie_backend_open_batch` explicitly refuses width other than 1. | Bounded original Qwen C1/n=2 and GLM C1 IDs/finish/retirement now match. Broader requests/state and independent C2 remain open. The older GLM phase-E raw-ID/Chat witness still cannot prove parity. |
| Cache and serialized state | Family state codec and core RAM/SSD cache exist. | `capabilities.c` explicitly refuses prefix state and state read/write; state format is `none`. | Current Qwen cold/hot and RAM/SSD matched-client witnesses in 5.1; retain explicit GLM refusals instead of claiming restore support. |
| MTP | Explicit compatible predictor, build support and shared credit/rollback path. | Optional `LIE_GLM53_MTP` plus batched target, embedded same-file predictor and C1 only; prefix state unsupported. | Qualify each selected predictor/build under 5.2; an AR receipt does not cover MTP. |
| Vision | Explicit compatible projector and build support; common image admission. | Explicit `LIE_UNSUPPORTED`, including MTP+vision, with no fallback. | Qwen original-image positions/state/retirement in 5.3; current synthetic mapping is insufficient. |
| Tools and reasoning | Shared parsing, tool constraints and model-declared reasoning/forced-close entry points. | One user message and Low/default reasoning only, no forced budget or assistant/tool history. Plain text constraints only; tools/constrained generation and forced-close explicitly unsupported. | Preserve refusal and metadata through both clients; qualify broader supported original-model paths without importing Qwen-only behavior into GLM. The Low-mode C1 witness does not qualify tools or forced-close. |

## Current original feature witnesses — October 15, 2026

The [source-bound current suite](validation/refactor-original-features-2026-10-15.json)
qualifies Qwen RAM1140-token cold/hot requests, independent C2 (not choices),
Qwen MTP and image-scoped state through both clients. GLM embedded MTP also
matches both clients and the saved pre-split control, including a27-draft/
23-acceptance rejection case. Complete physical/output IDs, finish, counters
and retired witnesses agree at the recorded geometries. Separate original
held-loan peer completion/cancellation checks pass for Qwen AR and MTP.
Different224 red/blue images expand to the same86 IDs, but only the same image
restores its cached state. These are functional same-provider witnesses;
the [remaining feature receipt](validation/refactor-ssd-joint-2026-10-15.json)
now adds same-executable SSD restart through both clients at1140 tokens with
RAM off, zero prefill and exact output IDs. Joint MTP+vision also passes at99
physical tokens/32 outputs,25 drafted/23 accepted, with red/blue isolation.
SSD identities include the full executable, so cross-binary reuse is
unsupported and remains6.2/7.1; no identity check was weakened. Large-
context, stochastic RNG, independent numerical/vision quality and throughput
claims are not inferred. GLM's unsupported C2/state/vision cases stay refused.
