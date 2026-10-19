<!-- SPDX-License-Identifier: MIT -->
# Phase E: remaining Qwen provider ownership

This inventory describes the selected optimized Qwen source variant built from
Gufo pin `f783fedb9bea2ec7de941f6da4e02f4a4596b29e` on 2026-10-17.
It is a source audit, not original-weight or performance qualification. The
generated provider is transitional: C17 policy helpers do not by themselves
remove the provider object that calls them.

| Live owner / entry | Selected callers and retained state | Required LIE owner and retirement gate |
| --- | --- | --- |
| `gufo.cpp` model root | `qfn::Model::LieLoad`, `LieCreateSession`, model close, GGUF metadata and predictor reader. The selected adapter now keeps a borrowed `Model*`; a C17 resource slot owns its `shared_ptr<Model>` holder before load begins. C17 also owns published-handle loans, last-close retry and the inference-failure latch. Format-only retains its previous holder. | Retire the upstream `Model` object and replace its remaining forward methods with narrow numerical leaves. Prove original-model load failure, cancellation and close-retry parity before unlinking it. |
| `engine.hpp` `Model` | C17 GGUF and MTP reader handles with borrowed C++ views; C17 weight catalogs and tensor metadata behind borrowed C++ `ModelWeights`/`MtpWeights` wrappers; borrowed complete C17 tokenizer methods (no selected C++ tokenizer allocation); borrowed n-gram/device-model/executor views, Vision encoder and C17 physical MTP batch controller. Standalone provider callers still construct the native tokenizer. C17 resource slots own selected weight-wrapper, n-gram, executor, device-model and Vision close/destroy lifetimes. | Retire the outer Model/Session and move remaining forward orchestration behind owned interfaces. The catalog implementation and mapped GGUF readers had already moved; the weight-wrapper change was a lifetime boundary, not a second weight-data transfer. Keep numerical HIP leaves behind narrow borrowed interfaces. Verify original tensor routes, MTP and Vision before unlinking `Model`. |
| `engine.hpp` `Session` | The selected LIE adapter holds a C17 model-root loan and borrows `Session*` from a C17 slot-owned holder adopted before construction. The optimized Session borrows a typed `Model*`; standalone Gufo sessions retain a `shared_ptr<Model>` pin. The native device-session view is borrowed from another C17 resource slot. C17 owns token/logit storage and draft-length/acceptance state; `Sync`, `Evaluate`, `DecodeStep`, `DecodeBatch`, `EvaluateBatch`, snapshot and restore remain provider methods. | C17 session root must still own validity, cancellation and remaining sampling/draft history. `Sync`/`Evaluate` control, single-request decode-cycle sequencing, `PrepareDecode` policy, speculative `FinishDecode` verification/rollback/logit-copy/commit order, batch admission/ordered results, MTP round order and per-session draft policy are C17. The immutable snapshot bytes and the native `rocm::Session` close/destroy lifetime are C17-owned; numerical verification/sampler leaves, device operations, active-request/forward orchestration and the outer provider `Session` have not moved. Preserve completed-peer outcomes and partial-mutation invalidation. |
| `kernels/rocm/executor.cpp` `Executor`, `Session`, `DeviceModel` | Graphs, scratch, device buffers, stream, vision injection, forward/rollback and snapshot paths | Bind existing C17 graph, scratch, resource, transfer and launch owners to the final model/session roots. Retire a device handle only after queued work and dependent embeddings/graphs complete; preserve failed close for retry. |
| `kernels/rocm/batch.cpp` | `ForwardBatch`, `MtpForwardBatch`, row scratch, route and head selection | C17 decides isolated batch admission, ordered active-peer selection, frozen decode forward row inclusion/offsets, retry/invalidation, common MTP width and per-session acceptance history. It fixes the common model only after live cancellation passes. The selected decode batch's MTP head/body round order and post-head cancellation check also belong to C17; provider callbacks supply live facts and proposal/device leaves. Device item binding, forward execution and loan lifetime remain to transfer. Compare isolated and batched output/state, cancellation, rollback and per-peer errors. |
| `vision/prompt.hpp` `Prompt` | C17 now sequences the selected adapter's rendered-prompt tokenization, image decode, grid placement, identities and stable prefix in `lie_qwen_vision_prepare_rendered`. The adapter lends its original encoded image inputs without a parallel C++ byte copy. The resulting optimized `Prompt` borrows C17-owned physical tokens, grids, RGB8 and identities; the old provider `PreparedImage` vector is absent. Standalone/format-only preparation remains in the provider. The C17 Vision input owner retains the committed session grid layout. Native and compact snapshot grid decoding use C17; the compact GPU snapshot still owns device payload and restore order in C++. | Retire the provider `Prompt` wrapper and device session root only after original-image inference and fault/lifetime parity. Keep the numerical HIP leaf until image inference is qualified. |
| `gufo.cpp` request and sampling bridge | Provider methods still supply some token text, tokenizer access, model metadata, decode and batch result types | Replace upstream types at the C ABI boundary after exact text/tool/special-token and sampling/RNG/history parity. Keep unsupported modes explicit. |

The prompt storage transfer described below was already present in the selected
variant. The native device-session lifetime is now held in `lie_resource_slot`:
the selected `Session` has only a typed borrowed `rocm::Session` view for its
unchanged numerical calls. The C17 slot runs checked close before destruction,
retains the object on close failure for retry, rejects wrong-thread/reentrant
release and receives a partially published device session if construction
throws. This does not retire the outer provider `Session`. Its selected LIE
model pin has since moved to the C17 root loan; standalone Gufo sessions still
pin with `std::shared_ptr<Model>`. Direct device-session borrows remain in forward,
batch, snapshot, rollback and Vision operations. The exact
current source is the generated selected provider from its source-bound build
receipt, not an unselected pristine Gufo class.

The selected `Model` also adopts a partially published `rocm::DeviceModel`
into a separate C17 resource slot, including upload failure and exception
paths. The model's existing release order still closes Vision and Executor
before that device allocation; an unsuccessful device close retains the exact
object for retry. C++ reads a typed borrowed view in Executor construction,
MTP capability and resident-byte reporting. This transfers one resource
lifetime, not the outer `Model`, weight upload algorithm or numerical owner.
The executor now has its own C17 slot as well. A published partial executor is
retained after construction failure or exception; pending PLE work and graph,
stream or scratch close failure remain attached to the same object for retry.
Its C++ numerical methods still execute unchanged through a borrowed view.

The selected `Model` now opens trunk and optional predictor GGUF files into
`lie_gguf_reader` handles and closes those handles in its checked release
step. The private `GgufReader` facades borrow metadata and tensor views; they
do not own the mapping. A failed open can leave a partial C17 handle for
retryable close. The provider still stores and runs the outer C++ `Model`, and
its other standalone readers retain their existing ownership rules. The
weight catalogs and tensor metadata are implemented in C17 too. Two
`lie_resource_slot` instances now own destruction of the selected
`ModelWeights` and `MtpWeights` wrappers; their existing destructors close the
C17 catalogs. The `Model` keeps borrowed typed pointers and releases both
slots after GPU consumers and before the mapped GGUF readers. The format-only
provider variant retains its original wrapper ownership. The model
loan, outer Model retirement, Vision preparation and original-model checks
remain. The selected optimized Vision encoder holder is now adopted by its
own C17 resource slot before sidecar open. That slot performs checked close
and holder destruction, including for a partially published encoder. The
Vision numerical implementation remains in the provider.

The n-gram table now has a C17 resource-slot owner. The table's existing C17
row reader and the Executor borrow the same table pointer. The slot adopts a
partially opened table even when `LieOpen` fails or throws, and the checked
release plan closes Executor before the n-gram slot and reader mappings. A
failed row close retains the table for retry. This does not move the n-gram
algorithm, the outer Model or the session lifetime into C17.

The current prompt-storage consumers make this a single ownership migration,
not a field rename:

| Stored value | Producer and live consumer | Required transfer |
| --- | --- | --- |
| Physical token vector | `lie_qwen_vision_prepare_rendered` appends encoded text and image-pad IDs to the C17 scope on the selected LIE path. Optimized `Prompt` borrows a span; the adapter copies IDs into its C ABI output; the standalone provider CLI makes an explicit compatibility copy into `TextPreparedPrompt`. | Preserve exact IDs, context and stable-prefix behavior, including prompt move/close. Retire the CLI copy only with its own vector contract. Format-only retains the prior representation. |
| Image grid and RoPE vector | C17 request scope owns the authoritative ordered grids. Optimized `Prompt` borrows a view; `DeviceInput::Inject` uses it directly. C17 Vision input retains the last successfully restored session layout. Native and compact snapshot grid codecs use C17; the compact snapshot grid value is embedded in the C++ GPU snapshot. | Move final device/session root ownership to C17. Preserve grid payloads and exact prefix/tail semantics. |
| Resized RGB8 payload | C17 decoding writes into two C17 staging slots. The selected allocation transfers to the C17 request scope; `DeviceInput::Inject` now asks the scope for an immutable view only when `Encoder::Encode` needs it. `Prompt` keeps no parallel image-view vector. | Preserve this no-copy lifetime through device encode and prompt move/close. Original-model Vision and failure-path qualification remain required before considering this route retired. |
| Image cache identities | `lie_qwen_vision_prompt_scope` now owns the ordered prefix hashes and full hash; `Prompt`, device reuse, snapshot and adapter borrow them. | Keep this owner until its dependent device and session work has retired. Empty text-only requests retain the current empty identity. |

The existing C17 preparation, `PromptScope` and Vision input layout are intentionally not
presented as full Prompt/Session retirement. The selected adapter now passes
its already acquired C17 model-root loan into optimized Session construction:
that Session keeps a raw borrowed `Model*` instead of a second `shared_ptr`.
The adapter closes and destroys the Session before releasing its root loan.
Standalone Gufo callers keep their `shared_ptr<Model>` pin. This does not
transfer the outer Model or Session object into C17. The remaining device
snapshot and root transfer must preserve text-only, one/two-image, cancellation,
allocation-failure and move/close evidence. A source edit recipe alone cannot
prove original-image inference or performance.

Phase E remains open until the selected paths no longer retain upstream
`Model`/`Session` ownership, the provider source/product dependency is removed
for those paths, and the phase-end original-model, failure and historical
performance checks pass. Intermediate build measurements are not comparison
baselines; the recorded historical build is the performance reference.
The [r155 active-boundary audit](PHASE-E-ACTIVE-BOUNDARIES-2026-10-17.md)
maps the remaining methods and their concrete retirement order after the
selected Vision preparation transfer.
