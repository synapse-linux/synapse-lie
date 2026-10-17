<!-- SPDX-License-Identifier: MIT -->
# Phase E resource roots, October 17

This is the current source audit for roadmap items 0.1, 6.2 and 6.3. It
records the owner of a live resource and the operation that ends its loan.
It is not GPU, model or performance qualification. The prior 68-path pending
inventory is historical: 14 files retain its old hash, 50 have changed in
accepted or subsequent work and four old paths are absent on this branch.
The old hashes must not be used as a current clean-tree assertion.

| Resource | Acquisition and current owner | Release or transfer | Remaining E work |
| --- | --- | --- | --- |
| Prepared prefill ticket | `lie_core_prefill_step` calls the provider `preparation.submit` and stores the returned ticket on the `lie_job`; the core counts outstanding preparation. | `lie_core_preparation_release` ends its timing cohort, calls the provider release, clears the job ticket and requests progress. `lie_core_finish_job` invokes it during cancellation/retirement. The provider may retain independently owned I/O after ticket release. | Audit provider I/O completion and failure after ticket detach; qualify cancellation with a real backend. |
| HTTP event/output loan | `lie_http_loan_next` borrows an event from the job or record; `lie_http_request_next_output` copies text/calls before release. | `lie_http_loan_release` acknowledges and optionally grants output credit. Cancellation leaves a loan with an in-flight libuv write until its completion callback releases it. | Preserve the pending-write lifetime when replacing transport details; exercise real disconnect and delayed write completion. |
| RAM prefix state | `lie_prefix_cache_capture_scope` captures state; `lie_prefix_cache_insert` retains a reference owned by the cache. Match/find return borrowed state. | Eviction and `lie_prefix_cache_clear` destroy cache references. `lie_core_cache_step` owns and destroys a temporary capture for SSD staging. | Prove family codec and model/session retirement order under actual Qwen/GLM states. |
| SSD read ticket and result | `lie_core_owner_restore_cache` submits a read and stores its ticket on the job. The store owns worker I/O; `lie_store_take` transfers the result to `lie_core_ssd_collect`. | Job retirement cancels the ticket. `lie_store_result_release` destroys transferred state/metadata. Core owner shutdown closes the store before clearing RAM cache and closing the model. | Audit cancellation racing a completed result; retain state on restore failure and qualify original-model fault paths. |
| Sequence and captured state | Core admission publishes an opaque sequence. Cache capture/restore borrow it; the provider owns numerical state and device buffers. The shared C17 `lie_model_root` now counts each published Qwen model, sequence and vision-prompt handle. | `lie_core_sequence_retire` keeps failed closes in `retiring_sequences`, retaining the job and token/text buffers; `lie_core_retire_owner` retries before model close. The last C17 root loan invokes checked provider model close and retains the handle/count on failure. | Replace Qwen provider Model/Session roots and prove failed device close/retry on hardware. The root loan count is lifecycle policy, not numerical-state ownership. |
| Matrix plans and GPU scratch | `lie_matrix_runtime_open` owns runtime/cache context; `lie_matrix_runtime_execute` owns exact-shape plan nodes. `lie_gpu_scratch_open/take` owns arena records and borrowed GPU addresses. | Checked runtime/scratch closes retain failed children and ancestry for retry; the remaining `lie_matrix_runtime_release_legacy` route permits destructor cleanup. | Remove the legacy route only after the new model root owns recoverable close. Prove device fault behavior and no retained allocation loss. |
| Vision prompt/images | Core prompt preparation receives an opaque `lie_vision_prompt`; the provider currently owns a `gufo::vision::Prompt` with tokens, resized pixels and identity. The selected PNG/JPEG pixel decode, EXIF orientation and RGB8 orientation bodies now reside in C17; a callback writes into the provider's current image buffer. | Core transfers the handle into sequence admission or calls `lie_core_close_vision_prompt`; attachment borrows it and provider close destroys it. | Move remaining Vision Prepare, URL/file retrieval and prompt state to C17 while preserving rendered/tokenized order, image positions and cache identity; qualify with original model. |

The priority root is Model/Session: the selected Qwen `engine.hpp` still
defines `Model`, `Session` and `SessionSnapshot`, while `engine.cpp` retains
decode/batch, snapshot and layer-forward orchestration. The C17 session host
already owns Reset/Sync/Evaluate/feed, but moving individual wrappers does
not retire those provider objects. Keep the current checked-close handles
until their replacement is complete. GLM has its own C17 session/resource
records and still needs the same common root contract and reached launch
witness. The final 0b.1, 5a.2, 6.1, 6.2, 6.3, 7.1 and 7.2 gates stay open.

October 17 root-loan transfer: `adapters/gufo.cpp` no longer uses the
`shared_ptr<Runtime>` count as the decision to close a model. Each published
model, sequence and vision prompt obtains an explicit C17 loan; only the last
release runs checked provider close. A failed close retains the loan and
published handle for retry. Exact construction/retirement fixtures and a
standalone owner/reentry test pass normally and under ASan/UBSan, and both
optimized and format-only bench/server products link. The provider `Model`,
`Session`, snapshot and forward objects still exist, so 6.2 remains open.

October 17 Vision Prepare boundary update: the text route calls C17
`lie_qwen_chat_render_spans`, and the selected vision route now calls the
image-aware C17 renderer. It produces the complete template bytes, ordered
`<|image_pad|>` offsets and the stable-prefix byte boundary. The selected
provider consumes those values through `PrepareRenderedEncoded`; its retained
`PrepareEncoded` path still calls Gufo's template for CPU comparison. The
provider still owns image/token interleaving, expanded image tokens, RoPE
grids and its `Prompt` object, which executor and device input borrow.
Remaining 6.3 work is to move the bounded interleaving and prompt-state
construction to a C17 owner, bridge that state to the existing numerical
consumer without another image-pixel copy, and qualify original-model image
behavior. Only then can the provider Vision Prepare owner be retired. This
source transfer changes no numerical algorithm or qualification status.

October 17 selected Vision encoder lifetime: the optimized model adopts an
empty encoder holder into a C17 resource slot before the optional sidecar open.
The provider borrows the holder during load and requests. On model retirement,
the slot calls the encoder's checked close and destroys its holder only after
success. A partial open remains retained if close fails; an absent optional
sidecar remains an empty holder. This does not retire Vision Prepare, the outer
Model object or the numerical encoder.

October 17 selected outer-model holder: the adapter establishes a C17 resource
slot before `LieLoad` and passes the slot-owned empty `shared_ptr<Model>` holder
to the provider constructor. The adapter thereafter borrows a `Model*`. The
last C17 model-root loan first retires the reactive preparation owner, which
borrows model reader/staging resources, then asks the slot to close and destroy
the model. A failed close keeps the same holder attached for retry. The
format-only composition retains its existing ownership. This is a lifetime
transfer; the upstream `Model` methods and numerical forward still exist.

October 17 selected sequence holder: before `LieCreateSession`, the published
sequence adopts an empty `unique_ptr<Session>` holder into a C17 resource slot.
The adapter borrows `Session*` for its unchanged methods. Checked slot close
and destruction happen after preparation close but before returning the
sequence's C17 model-root loan. A partial construction or failed close keeps
the holder attached for retry. This transfers holder lifetime, not provider
Session methods, sampling or numerical forward.
