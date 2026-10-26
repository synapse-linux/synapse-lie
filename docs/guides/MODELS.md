<!-- SPDX-License-Identifier: MIT -->
# Models and compatibility

Runtime support belongs to the selected engine provider. Conversion recipes,
raw inference checks and coding-agent qualification have different scopes.

| Model | Engine status | lie-agent status |
| --- | --- | --- |
| Qwen3.8-Flash-Next UD-Q4_K_XL | Original-weight functional and benchmark records on gfx1151/gfx1150. Keep all four shards together. | The previous alpha has eight controlled task cases on gfx1150. New compile-time variants require target acceptance. |
| Qwen3.8-Flash-Next Antirez Q2/IQ2 | Integrated execution; retained AR and MTP development profiles have their own qualification. | No matching coding-task qualification. |
| GLM53, recorded Q2 profile | Optional `LIE_GLM53_RUNTIME` provider is integrated in the shared core, server and benchmark. Bounded original-weight C1 and Low-chat witnesses pass. | The current provider refuses tools and multi-message history; it is not a coding-agent profile. |
| Qwen3.6-35B-A3B | Offline routed IQ2/Q2/Q8 conversion recipe and retained publication staging metadata. Native runtime compatibility is not qualified. | A REMOTE server determines its own support; the recipe does not qualify NATIVE inference. |
| Gemma 4 26B-A4B-it | Offline routed-expert conversion recipe. The current adapter has no Gemma model executor. | No NATIVE Gemma support. A REMOTE server determines its own support. |

A REMOTE agent uses a configured tool-capable Chat Completions endpoint, with
the model identifier actually served there. It has no model-family allowlist;
API compatibility alone does not qualify every model, template or provider.
A NATIVE agent uses the provider linked during compilation, which must support
tools and conversation history for coding sessions. Raw-token inference support
alone is insufficient.

The previous alpha's Qwen UD-Q4 configuration is a test profile, not the complete
list of engine-supported models. Its runtime/archive identities are retained in
the [alpha record](LIE-AGENT-ALPHA1.md); the new [build variants](agent/BUILD.md)
must be accepted separately on the target.

See [GLM integration and refused operations](../GLM53-CORE-INTEGRATION.md),
[conversion recipes and provenance](../../data/model-recipes/README.md), and
[MTP development qualification](../development/MTP-GUFO-COMPATIBILITY-2026-10-18.md).
