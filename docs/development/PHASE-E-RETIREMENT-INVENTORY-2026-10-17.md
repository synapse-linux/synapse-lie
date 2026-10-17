<!-- SPDX-License-Identifier: MIT -->
# Phase E: remaining Qwen provider ownership

This inventory describes the selected optimized Qwen source variant built from
Gufo pin `f783fedb9bea2ec7de941f6da4e02f4a4596b29e` on 2026-10-17.
It is a source audit, not original-weight or performance qualification. The
generated provider is transitional: C17 policy helpers do not by themselves
remove the provider object that calls them.

| Live owner / entry | Selected callers and retained state | Required LIE owner and retirement gate |
| --- | --- | --- |
| `gufo.cpp` model root | `qfn::Model::LieLoad`, `LieCreateSession`, model close, GGUF metadata and predictor reader; adapter retains `shared_ptr<Model>` | C17 model root must own reader, tokenizer, weights, executor and checked partial construction/close. Remove the adapter's upstream model pointer only after load failure, cancellation and close-retry parity. |
| `engine.hpp` `Model` | GGUF and MTP readers, weights, tokenizer, n-gram, device model, executor, vision encoder and batch policy | Transfer each live resource to the existing C17 catalog/resource owners. Keep numerical HIP leaves behind a narrow borrowed interface. Verify original tensor routes, MTP and vision before unlinking `Model`. |
| `engine.hpp` `Session` | Upstream model and device-session pointers, C17 token/logit storage, draft controller and image prompt; `Sync`, `Evaluate`, `DecodeStep`, `DecodeBatch`, `EvaluateBatch`, snapshot and restore | C17 session root must own validity, cancellation, sampling/draft history and resource retirement. `Sync`/`Evaluate` control and host storage have moved; decode/MTP/batch orchestration, snapshot device payload and final device session have not. Preserve completed-peer outcomes and partial-mutation invalidation in batches. |
| `kernels/rocm/executor.cpp` `Executor`, `Session`, `DeviceModel` | Graphs, scratch, device buffers, stream, vision injection, forward/rollback and snapshot paths | Bind existing C17 graph, scratch, resource, transfer and launch owners to the final model/session roots. Retire a device handle only after queued work and dependent embeddings/graphs complete; preserve failed close for retry. |
| `kernels/rocm/batch.cpp` | `ForwardBatch`, `MtpForwardBatch`, row scratch, route and head selection | Transfer batch policy and loan lifetime to C17 while retaining numerical HIP leaves. Compare isolated and batched output/state, cancellation, rollback and per-peer errors. |
| `vision/prompt.hpp` `Prompt` | Upstream vectors own tokens and image grids. C17 request scope now owns resized RGB8 and cache identities; `DeviceInput` borrows an immutable image view through the transitional `Prompt`. | Transfer token/grid lifetime to the C17 request owner and change device/session consumers to borrowed views. Keep the image encoder as a transitional HIP leaf until image inference is qualified. |
| `gufo.cpp` request and sampling bridge | Provider methods still supply some token text, tokenizer access, model metadata, decode and batch result types | Replace upstream types at the C ABI boundary after exact text/tool/special-token and sampling/RNG/history parity. Keep unsupported modes explicit. |

The next implementation should start at the `Prompt` storage boundary. The
current C17 prompt plan counts and validates positions; the C17 scope owns
image identities and the final RGB8 allocations. The C++ bridge lends an
immutable view to numerical encoding without copying RGB8. Token and grid
buffers remain upstream. Qualify text-only, one/multiple images, stable prefix
changes, malformed images and failed allocation/close before removing their
old fields. Then use the same ownership pattern for `Model` and `Session`.

The current prompt-storage consumers make this a single ownership migration,
not a field rename:

| Stored value | Producer and live consumer | Required transfer |
| --- | --- | --- |
| Physical token vector | `PrepareRenderedEncoded` appends encoded text and image-pad IDs; the adapter copies IDs into its C ABI output; the standalone provider CLI moves/copies the vector into `TextPreparedPrompt`. | One C17 growable token owner must accept both text spans and repeated image IDs, expose a stable immutable view after completion, and keep the adapter's existing output length/ID behavior. The CLI needs an explicit compatibility copy until its own vector contract is retired. |
| Image grid and RoPE vector | `PrepareRenderedEncoded` appends both `PreparedImage.grid` and `RopeLayout.images`; `DeviceInput::Inject` builds slice descriptors from the former and `DeviceInput::Restore` plus snapshot/restore use the latter. | Make the C17 request layout the authoritative ordered grid source. Borrow it in injection and position restore. Preserve the snapshot's compact grid payload and exact prefix/tail semantics; remove both upstream copies only after all consumers use the owner. |
| Resized RGB8 payload | C17 decoding writes into two C17 staging slots. The selected allocation transfers to the C17 request scope; `DeviceInput::Inject` lends its immutable view to `Encoder::Encode` on demand. | Preserve this no-copy lifetime through device encode and prompt move/close. Original-model Vision and failure-path qualification remain required before considering this route retired. |
| Image cache identities | `lie_qwen_vision_prompt_scope` now owns the ordered prefix hashes and full hash; `Prompt`, device reuse, snapshot and adapter borrow them. | Keep this owner until its dependent device and session work has retired. Empty text-only requests retain the current empty identity. |

The existing `PromptScope` is intentionally not presented as full Prompt
retirement. The remaining transfer must update token and grid producers and
every consumer together, with text-only, one/two-image, cancellation,
allocation-failure and move/close evidence. A source edit recipe alone cannot
prove original-image inference or performance.

Phase E remains open until the selected paths no longer retain upstream
`Model`/`Session` ownership, the provider source/product dependency is removed
for those paths, and the phase-end original-model, failure and historical
performance checks pass. Intermediate build measurements are not comparison
baselines; the recorded historical build is the performance reference.
