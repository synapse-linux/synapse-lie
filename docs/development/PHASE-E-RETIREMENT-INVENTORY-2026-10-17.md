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
| `vision/prompt.hpp` `Prompt` | Upstream vectors own tokens, image grids, pixel payload, per-image prefix hash and cache hash. `prompt.cpp` already calls C17 template, tokenizer, decode, resize, placement and hash policies. `DeviceInput` and `engine.cpp` still consume the upstream object. | Give one C17 request owner token/grid/identity metadata and pixel lifetime, then change device and session consumers to borrowed views. Avoid copying large RGB buffers at the boundary. Keep the image encoder as a transitional HIP leaf until image inference is qualified. |
| `gufo.cpp` request and sampling bridge | Provider methods still supply some token text, tokenizer access, model metadata, decode and batch result types | Replace upstream types at the C ABI boundary after exact text/tool/special-token and sampling/RNG/history parity. Keep unsupported modes explicit. |

The next implementation should start at the `Prompt` storage boundary. The
current C17 prompt plan counts and validates positions but does not own the
resulting token, grid, identity or pixel buffers. A C17 owner should make
those four lifetimes explicit without an extra pixel copy. The C++ bridge
may borrow an immutable view for numerical encoding; it must not maintain a
second authoritative copy. Qualify text-only, one/multiple images, stable
prefix changes, malformed images and failed allocation/close before removing
the old fields. Then use the same ownership pattern for `Model` and `Session`.

Phase E remains open until the selected paths no longer retain upstream
`Model`/`Session` ownership, the provider source/product dependency is removed
for those paths, and the phase-end original-model, failure and historical
performance checks pass. Intermediate build measurements are not comparison
baselines; the recorded historical build is the performance reference.
