<!-- SPDX-License-Identifier: MIT -->

# E07 engine dispatch inventory

This is a source inventory for `feature/core-owner-phase4-integration` at
`5cd11f8a`, using the pinned Gufo source
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e` and the generated optimized
variant from `ref-e-selected-sampler-r195-20261017`. It records which host
decision selects a tensor format, numerical variant and launcher. It does not
qualify original-model output, a GPU kernel, or throughput. The diagnostic
format-only Qwen path keeps its provider sampler and must remain buildable.
CUDA work in the separate user-owned branch is outside this inventory and is
not transferred or merged here.

Both products enter through the same C model/sequence ABI: bench calls it
directly; the server reaches it through the worker and core. The selected
Qwen implementation is `adapters/gufo.cpp`; GLM's implementation is
`src/models/glm53/executor.c`. Their private numerical paths below are not
separate bench and server implementations. The standalone Gufo reference
bench is a comparison client, not the selected product executor.

| Family and reached operation | Tensor/variant decision | Actual caller and launcher | Current owner and E07 gap |
| --- | --- | --- | --- |
| Qwen dense projection, prefill/decode | `src/models/qwen_dense.c::lie_qwen_dense_route_make`: Q8_0 vector/F16/I8, F32 small/BLAS, F16 and BF16 small/BLASLt by row count, shape and `max_half_cols`. | Generated `rocm/executor.cpp::Executor::Dense` calls owned Q8 quantize/GEMM, SmallGemm, F16 GEMM or matrix runtime. | C17 owns route and stage identity; C++ still owns piece loop, producer reuse and launch sequence. Preserve all three Q8 paths and the format-only fallback. |
| Qwen fused HC and recurrent projections | C17 `qwen_hc.c`, `qwen_f16_projection.c`, `qwen_stage.c` and GDN plans own bounded geometry; generated `Executor::HcMix` and `Executor::LinearAttention` still test F16 producer, deferred norm, speculative state and output precision. | Selected C++ caller invokes owned projection, HC and recurrent HIP entries in their current order. | Source/host ports exist. Transfer remaining branch policy only with exact state and scratch lifetime; numerical reduction and half-output choice must not change. |
| Qwen attention and sparse indexer | C17 `qwen_attention.c` plans preparation, scalar and WMMA geometry, plus the selected fused F16 QKV host admission. The generated `Executor::Attention` still selects sparse score/mask, WMMA versus scalar split, and last-only behavior. | Generated `Executor::Attention` invokes owned attention/indexer HIP entries, then output projection through `Dense`. | The fused-QKV selection has a host/source receipt; its current selected-product link and original-model qualification remain open. Preserve mask, causal/tail, split and KV precision. |
| Qwen routed experts | C17 `qwen_route.c`, `qwen_routed.c` and `qwen_moe_vector.c` own map/tile/launch plans for IQ2_XXS, Q2_K, Q4_K, Q5_K, Q5_1 and Q8_0. | Generated `Executor::Experts`, `GatedExperts` and `MoeExperts` still choose vector, paired/tiled, scaled-half and down paths, then call owned MMQ/routed HIP entries. | The remaining C++ shape/format predicates and stage lifetimes are E07 work. Preserve task order, padding, empty experts, down accumulation and the existing fallback. |
| Qwen token, PLE and MTP head | C17 `qwen_token_ops.c`, recurrent and projection plans own bounded launch shapes; the generated executor retains topology and graph/session sequencing. | Generated `Executor::Ple`, `ForwardBody` and `MtpBody` call owned token/recurrent/HIP entries. | Numerical source is prepared; graph/state acceptance and model lifetime belong also to E08–E11. Do not conflate a built symbol with a reached qualified launcher. |
| GLM single and paired matrix, decode | `src/models/glm53/matrix_plan.c` resolves GGUF type, role, rank, K/M, phase, bank and profile into Qwen single/pair, Q8 decode-batch1, HC, low-rank or generic fallback. | `session_matrix.c::{lie_glm53_session_matrix,lie_glm53_session_matrix_pair}` consumes the catalog and calls GLM GPU wrappers. | C17 already owns the catalog. Preserve the generic fallback and explicit HC/low-rank refusals; verify the actual selected variants against original model roles. |
| GLM batched prefill matrix | `matrix_plan.c::lie_glm53_batch_matrix_route_make` selects Q8 dense/reconstruction, Qwen MMQ, BF16 matrix/direct and F32 router matrix/direct by GGUF type, role and exact shape. Its pair route preserves Q8-dense priority before the per-member MMQ planner. The shared per-head binder validates both K_B and V_B Q8_0 tensors. | `session_prefill.c::batch_matrix`, `batch_matrix_pair`, `batch_heads` and `session_decode.c::lie_glm53_session_decode_heads` consume C17 decisions and call their unchanged GLM GPU entries. | C17 owns single/pair route and per-head tensor binding; scratch checks and some prepared KDA branches remain in session code. Keep the OFF/direct routes and original type/shape checks. |
| GLM DSA/indexer attention | `index_plan.c` resolves dense/radix/stream selection and exact F32 score/I32 output contracts. `mha_layout.c` and `latent_prefill_layout.c` resolve batch geometry. | `session_prefill.c` and `session_decode.c` call owned GLM DSA, index-score, MHA and latent GPU entries. | Numerical leaves are HIP; keep selection and causal/sparse state in C17. Verify the reached launch and fallback under the supported C1 paths. |
| GLM KDA, HC and routed FFN | `matrix_plan.c`, `kda_chunk_layout.c`, `qwen_routed_layout.c` and session phase policy choose type, group, chunk and routed shape. The shared compact-expert binder checks the original IQ2_XXS gate/up and Q2_K down shapes in prefill and decode. | `session_prefill.c`, `session_decode.c` and `session_matrix.c` call owned KDA, HC, MMQ, dense and routed HIP entries. | C17 plans exist; session-local special cases and GPU wrapper dispatch still require source/host audit before any removal. Preserve Q4_K Q/K with Q8_0 V and the original fallback. |

E07 implementation order follows these boundaries: first eliminate duplicated
or unobserved host decisions without changing selected routes; then verify
the optimized, format-only and unsupported/OFF paths with focused dispatch
cases and linked products. Existing 5a.2 numerical source receipts are
preparation or bounded component evidence, not a blanket claim that all
original-model variants are qualified. Final original-weight parity and the
historical 2/4/6/8K performance comparison remain E11 and E13 respectively.
