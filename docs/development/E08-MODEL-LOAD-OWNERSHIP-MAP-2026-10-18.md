<!-- SPDX-License-Identifier: MIT -->
# E08.1a reached model-load ownership map

This is a source audit of the current selected Qwen and GLM products. It is
not an original-weight, GPU, failure-injection or performance qualification.
The selected Qwen provider inspected here is the E07.V3 materialization at
`.deps/gufo-state-access-ref-e07-v3-qwen-selected-20261017`; its `engine.cpp`
SHA256 is `f3511f0a658b640b0d59914cbba4a56679d0d2fe4c067ad93a4d31adf4111cb9`.
Changes to that provider must go through the pinned exact-edit composition,
not through the materialized file.

| Reached boundary | Current owner and transfer | Partial-construction or close exit |
| --- | --- | --- |
| Shared Qwen public model handle | `adapters/gufo.cpp` constructs `Runtime` with a C17 `lie_model_root`; the public handle, sequences and Vision prompts hold separate root loans. Selected construction publishes the handle and marks the root failed before calling `Model::LieLoad`. | An error after publication leaves the poisoned handle for checked close. `lie_model_root_release` retains the last loan on close failure, so the caller can retry. A sequence or prompt loan delays model retirement. |
| Qwen host admission and file identity | `open_model` validates options, GGUF/template, RoPE, optional steering, C17 output binding and tokenizer before device validation. `lie_model_files` witnesses/pins the target and optional predictor/projector readers, then seals the admitted set. | Before handle publication, local RAII owners retire on return. After publication, failed pin/seal leaves the root poisoned; close is required. File pins are released from `Runtime` destruction after the model slot. |
| Selected Qwen numerical model | `Runtime::PrepareModelHolder` adopts the `shared_ptr<Model>` holder into a C17 `lie_resource_slot`. `Model::LieLoad` uses `lie_qwen_model_construct` for ordered options, reader, weights, geometry, Vision, tokenizer, n-gram, predictor, context, device, executor and finish stages. The provider still executes each stage and owns numerical objects. | `LieLoad` creates the retained model before stages. Partial device/executor construction is adopted into resource slots even when the numerical constructor fails or throws. `Model::LieClose` runs a checked release plan in Vision, executor, device, n-gram, predictor weights, weights and reader order. Its destructor aborts on unclosed resources. |
| Qwen public close | `lie_model_close` releases the handle's root loan. `close_runtime_model` first retires borrowed preparation, then releases the selected model slot; it marks the root failed on close error. | A failed last-loan close leaves the public handle and resources available for retry. The provider `Model` object and its release plan still exist; E08 cannot claim their retirement. |
| GLM public model and catalog | `src/models/glm53/executor.c` allocates the C17 handle, publishes it failed, then opens the C17 GGUF catalog, tokenizer and tensor binder in order. `lie_glm53_model_admit` transfers the catalog pointer from `admission_catalog` to `weights->catalog` only after all tensor roles bind. It then resolves matrix and state plans. | On a failed load, `lie_model_close` is called and the original error is retained unless cleanup also fails. A failed cleanup leaves the handle for retry. The catalog transfer prevents two owners of one mapping. |
| GLM public close | `lie_model_close` refuses a foreign thread or live sequence, marks the handle failed, closes a still-untransferred admission catalog, then the bound model/catalog and tokenizer. | Each checked catalog/model close returns with the live pointer on failure; the caller can retry. This path is C17 already, but its retry and device-fault behavior still need E08.2 verification. GLM device/session resources are acquired later in `session_open.c`, outside model-load ownership. |

The common C17 root and resource-slot primitives are already present. The
remaining E08.1b decision boundary is the selected Qwen outer load path:
host admission and publication are still in `adapters/gufo.cpp`, while the
provider `Model` executes staged construction and release. GLM needs no
second C++ model wrapper; do not manufacture one for symmetry. Preserve the
existing error order and the provider's numerical calls when moving the
remaining reached ownership decisions. E08.2 must separately test retry,
failed close, partial device construction and session-loan behavior; E08.V
must link bench and server before a provider `Model` retirement claim.

Existing focused fixtures include `test_model_root`, `test_model_files`,
`test_qwen_model_construction`, `test_qwen_construction`,
`test_qwen_root_retirement`, `glm53_executor_contract` and
`glm53_session_lifetime`. This inventory did not rerun them or interpret
their synthetic paths as original-model evidence.
