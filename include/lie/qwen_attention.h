/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_H
#define LIE_QWEN_ATTENTION_H
#include "lie/qwen_launch.h"
#include "lie/dispatch.h"
#include "lie/qwen_matrix.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    lie_qwen_launch_grid launch,merge;
    uint32_t heads_per_block,first_query_group,mask_capacity;
    bool sparse,late_v,noop,ordered_dense_k16;
} lie_qwen_attention_plan;
/* Exact host admission for the existing fused F16 QKV projection. This
 * selects a caller path only; the projection kernel and fallback are unchanged. */
typedef struct {
    lie_qwen_dense_request matrix;
    uint32_t max_batch, heads, kv_heads, head_dim, rotary_dim;
    bool projections_ready;
} lie_qwen_fused_qkv_request;
bool lie_qwen_attention_fused_qkv_select(const lie_qwen_fused_qkv_request *);
/* Qualified caller-surface candidate for ordinary 2048-row prefill only.
 * Reuses fused QKV admission; no device access or new precision policy.
 * The shared executor supplies its existing ordinary-session gate (excluding
 * MTP, speculation, steering, tracing and vision). Other shapes stay native. */
bool lie_qwen_attention_fixed_surface_select(
    const lie_qwen_fused_qkv_request *, bool ordinary_prefill);
/* Host dispatch and sparse-mask bounds for the selected attention caller.
 * Sparse callers supply a nonzero compression ratio, as before. The function
 * does not inspect device state, allocate scratch or launch a kernel. */
typedef struct {
    uint32_t max_blocks, first_query;
    bool prefer_wmma, split_scalar;
} lie_qwen_attention_host_route;
lie_qwen_attention_host_route lie_qwen_attention_host_route_make(
    uint32_t rows, uint32_t max_context, uint32_t ratio,
    bool prefill, bool sparse, bool last_only);
/* The caller computes its existing end position before entering this shared
 * decision: AR/MTP use uint32_t arithmetic, while batch uses size_t. Draft
 * admission intentionally has no ratio guard, matching the original path. */
typedef enum {
    LIE_QWEN_ATTENTION_TRUNK = 0,
    LIE_QWEN_ATTENTION_DRAFT
} lie_qwen_attention_sparse_mode;
bool lie_qwen_attention_sparse_admit(uint64_t end, uint32_t ratio,
    uint32_t token_budget, lie_qwen_attention_sparse_mode mode);
/* Pure existing launch rules. No pointer/device access or numerical policy.
 * Failure leaves the plan unchanged. Prepare retains valid rows==0 no-op. */
bool lie_qwen_attention_prepare_plan(uint32_t rows,uint32_t stride,
    uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t rotary,
    bool prefill,lie_qwen_attention_plan *out);
bool lie_qwen_attention_scalar_plan(uint32_t rows,uint32_t heads,
    uint32_t kv_heads,uint32_t dim,uint32_t ratio,uint32_t splits,
    bool has_partials,lie_qwen_attention_plan *out);
/* Refusal is NONE/GEOMETRY/MASK_PITCH exactly as in the existing selector.
 * Long workspace support is supplied by the compiled device target. */
bool lie_qwen_attention_wmma_plan(uint32_t rows,uint32_t start,
    uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t ratio,
    uint32_t mask_words,bool sparse,bool last_only,bool long_workspace,
    lie_qwen_attention_plan *out,lie_attention_refusal *refusal);
#ifdef __cplusplus
}
#endif
#endif
