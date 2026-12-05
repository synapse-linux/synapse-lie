/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MATRIX_H
#define LIE_QWEN_MATRIX_H
#include "lie/gguf.h"
#include "lie/kernel_plan.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Model-family binding for the actual output projection. Selection and launch
 * remain separate: this describes storage and shape, not a reached kernel. */
typedef struct {
    uint32_t storage_type, k, m;
    bool tied_embedding;
} lie_qwen_output_binding;
typedef enum {
    LIE_QWEN_OUTPUT_SMALL_GEMM = 1,
    LIE_QWEN_OUTPUT_Q8_VEC = 2
} lie_qwen_output_route;
lie_status lie_qwen_bind_output(const lie_gguf_catalog *,
                               lie_qwen_output_binding *, lie_error *);
/* A split model can place these descriptors in different admitted catalogs.
 * Borrowed for this call only; NULL output denotes tied embeddings after the
 * caller has checked the complete tensor directory. No payload is accessed. */
lie_status lie_qwen_bind_output_tensors(const lie_gguf_tensor *embedding,
    const lie_gguf_tensor *output, lie_qwen_output_binding *, lie_error *);
/* Ordinary one-logit-row C1 path: the provider forces head phase out of the
 * prefill matrix policy, so Q6_K has no small-matrix GPU launcher yet. */
lie_status lie_qwen_output_c1_route(const lie_qwen_output_binding *,
                                    lie_qwen_output_route *, lie_error *);
/* Exact existing gfx1151 dense row policy, now owned by C17. This plans only
 * the reached Dense(F32-input) boundary; paired/routed projections are distinct.
 * No allocation, GPU operation, payload read or client-specific default. */
typedef enum {
    LIE_QWEN_DENSE_SMALL = 1,
    LIE_QWEN_DENSE_Q8_VEC,
    LIE_QWEN_DENSE_Q8_F16,
    LIE_QWEN_DENSE_Q8_I8,
    LIE_QWEN_DENSE_F32_BLAS,
    LIE_QWEN_DENSE_F16_BLASLT,
    LIE_QWEN_DENSE_BF16_BLASLT,
    LIE_QWEN_DENSE_Q8_PLANAR,
    LIE_QWEN_DENSE_HC_DOWN_SILU_HALF,
    LIE_QWEN_DENSE_Q8_K_COOPERATIVE,
    LIE_QWEN_DENSE_Q8_K_CU_MODE,
    LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE,
    LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT,
    LIE_QWEN_DENSE_Q8_GREEDY,
    LIE_QWEN_DENSE_F16_ROUTER_FUSED,
    LIE_QWEN_DENSE_Q8_MOE_REUSE
} lie_qwen_dense_route;
typedef struct {
    uint32_t storage_type, k, m, rows;
    bool prefill;
    uint64_t max_half_cols;
} lie_qwen_dense_request;
#define LIE_QWEN_VEC_BATCH 8u
static inline bool lie_qwen_matrix_rows(bool prefill,uint32_t rows) {
    return prefill||rows>LIE_QWEN_VEC_BATCH;
}
static inline bool lie_qwen_expert_matrix_rows(bool prefill,uint32_t rows) {
    return prefill||rows>4u*LIE_QWEN_VEC_BATCH;
}
lie_status lie_qwen_dense_route_make(const lie_qwen_dense_request *,
                                    lie_qwen_dense_route *,lie_error *);
/* Exact one-row F16 router and SSM alpha/beta projections on gfx1151. */
bool lie_qwen_f16_stack_ar_eligible(const lie_qwen_dense_request *, lie_qwen_dense_route,
                                    bool ordinary_decode, uintptr_t weights, uintptr_t input);
/* Exact host policy for the two GatedDense projections and their activation.
 * The selected caller retains quantization, launches, errors and fallback. */
typedef struct {
    uint32_t storage_type, k, m;
} lie_qwen_gated_dense_binding;
typedef struct {
    lie_qwen_gated_dense_binding up, gate, down;
    uint32_t rows, max_batch;
    uint64_t max_half_cols;
    bool prefill, has_down;
} lie_qwen_gated_dense_request;
typedef enum {
    LIE_QWEN_GATED_GENERIC = 0,
    LIE_QWEN_GATED_VEC_PAIR,
    LIE_QWEN_GATED_SHARED_HALF,
    LIE_QWEN_GATED_HALF_ACT,
    LIE_QWEN_GATED_Q8_ACT
} lie_qwen_gated_dense_route;
lie_qwen_gated_dense_route lie_qwen_gated_dense_pre_route(
    const lie_qwen_gated_dense_request *);
lie_qwen_gated_dense_route lie_qwen_gated_dense_activation_route(
    const lie_qwen_gated_dense_request *);
/* Internal exact-verifier candidate. Admit only the original shared Q8
 * gate/up/down chain qualified against native singleton arithmetic. The
 * caller owns an exact row group, contiguous shared scratch and one stream.
 * This predicate does not change ordinary dense dispatch or allocate state. */
bool lie_qwen_shared_rows_candidate(const lie_qwen_gated_dense_request *);
/* Ordinary AR C1 route for the same exact Q8_0 triplet. */
bool lie_qwen_shared_gate_pack_candidate(const lie_qwen_gated_dense_request *,
    bool ordinary_decode);
bool lie_qwen_shared_gate_pack_default(uint32_t position);
uint64_t lie_qwen_shared_gate_pack_graph_key(uint64_t trunk, bool enabled);
/* Static row-policy IDs are distinct from observed launcher routes above.
 * storage_type in the public snapshot remains the original GGUF type, even
 * when the existing uploader creates an F16 numerical view of a router. */
enum { LIE_QWEN_POLICY_Q8=8,LIE_QWEN_POLICY_F32,LIE_QWEN_POLICY_F16,LIE_QWEN_POLICY_BF16,
       LIE_QWEN_POLICY_Q8_PLANAR,LIE_QWEN_POLICY_Q8_GENERIC_CU,
       LIE_QWEN_POLICY_Q8_WEIGHT_HINT,LIE_QWEN_POLICY_Q8_GREEDY,
       LIE_QWEN_POLICY_F16_ROUTER_FUSED,LIE_QWEN_POLICY_Q8_MOE_REUSE };
/* The linked model provider reports its actual compiled CU leaf. This pure
 * C17 query performs no device work and is shared by caller and observation.
 * Q8_VEC means the provider did not compile the optimized CU delivery. */
lie_qwen_dense_route lie_qwen_model_q8_cu_route(void);
typedef struct {
    lie_kernel_plan_info plan;
    uint32_t device_type[LIE_KERNEL_PLAN_MAX_ENTRIES];
    uint64_t allowed_routes[LIE_KERNEL_PLAN_MAX_ENTRIES];
    uint64_t max_half_cols;
    bool failed;
} lie_qwen_matrix_observer;
void lie_qwen_matrix_observer_init(lie_qwen_matrix_observer *,uint64_t max_half_cols);
/* Model owner binds actual retained device descriptors once after upload.
 * Equivalent roles/type/shape reuse entries; no device pointers cross this ABI.
 * The returned indices are immutable until model retirement. */
lie_status lie_qwen_matrix_observer_bind(lie_qwen_matrix_observer *,const char *role,
    uint32_t source_type,uint32_t device_type,uint32_t k,uint32_t m,
    uint16_t indices[2],lie_error *);
/* After model preparation and all descriptor bindings, before any launch.
 * Admit the prepared output mirror for singleton ordinary decode only; retain
 * native semantic prefill, including singleton final logits, and other row
 * regimes. No pointer or GPU work in the plan. */
lie_status lie_qwen_matrix_observer_bind_planar(lie_qwen_matrix_observer *,
    const uint16_t indices[2],lie_error *);
/* On a bound planar output, admit exact greedy selection with the same
 * planar fallback for consumers that need a full logit row. */
lie_status lie_qwen_matrix_observer_bind_greedy(lie_qwen_matrix_observer *,
    uint16_t decode_index,lie_error *);
/* Admit the exact singleton F16 router stack with the native Dense fallback.
 * Bind once after model upload and before host launcher observation. */
lie_status lie_qwen_matrix_observer_bind_fused_router(lie_qwen_matrix_observer *,lie_error *);
/* Admit the shared/routed gated pair as one decode activation reuse route
 * under the shared.up binding, before its first observed dispatch. */
lie_status lie_qwen_matrix_observer_bind_moe_q8_reuse(lie_qwen_matrix_observer *,lie_error *);
/* Private model profile: after all device descriptor bindings and before any
 * launch. Admit only reached original-Q8 indexer/down decode roles, include
 * the selection in the fingerprint, and retain native route fallbacks.
 * A model without matching roles is unsupported, not a successful empty plan. */
lie_status lie_qwen_matrix_observer_bind_generic_cu(lie_qwen_matrix_observer *,lie_error *);
/* Before any dispatch: admit only the original-Q8 stacked input decode roles.
 * LIE_UNSUPPORTED leaves a model without eligible roles unchanged. Caller
 * ordinary/non-MTP semantics are still required at numerical selection. */
lie_status lie_qwen_matrix_observer_bind_q8_weight_hint(lie_qwen_matrix_observer *,lie_error *);
/* Called only after a successful Dense or qualified HC-down-chain launcher return. This is a host call
 * witness, including graph construction, not a count of replayed GPU kernels.
 * Bounds/type/route mismatch is sticky and refuses the next owner snapshot. */
void lie_qwen_matrix_observer_record(lie_qwen_matrix_observer *,uint16_t index,
    const lie_qwen_dense_request *,lie_qwen_dense_route actual_route);
lie_status lie_qwen_matrix_observer_snapshot(const lie_qwen_matrix_observer *,
    lie_kernel_plan_info *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
