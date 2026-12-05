/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTENTION_H
#define LIE_QWEN_ATTENTION_H
#include "lie/qwen_launch.h"
#include "lie/dispatch.h"
#include "lie/qwen_indexer.h"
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
/* Ordinary AR C1 scalar attention may publish the projection's Q8_1 row
 * directly. The dense and attention shapes must match the measured pair. */
bool lie_qwen_attention_q8_merge_plan_make(const lie_qwen_dense_request *projection,
    uint32_t heads, uint32_t kv_heads, uint32_t dim, uint32_t ratio,
    uint32_t splits, bool ordinary_decode, lie_qwen_attention_plan *out);
/* Call after confirming the original Antirez Q2 or Q4 tensor formats. */
bool lie_qwen_attention_q8_merge_default(uint32_t start_pos, bool antirez_q4, bool compact);
uint64_t lie_qwen_attention_q8_merge_graph_key(uint64_t trunk, bool enabled);
typedef struct {
    uint32_t rows, start_pos, context_capacity, heads, kv_heads, head_dim;
    uint32_t ratio, splits, selected_blocks, mask_words;
    size_t workspace_bytes;
    bool ordinary_decode, sparse, paired_heads;
} lie_qwen_attention_compact_decode_request;
typedef struct {
    lie_qwen_attention_plan scalar;
    uint32_t mask_words;
    size_t workspace_bytes;
    bool ordered_from_indexer, paired_heads;
} lie_qwen_attention_compact_decode_plan;
/* The borrowed list and count are available after indexer work on the same
 * stream. Unsupported contexts or workspaces leave the output untouched. */
bool lie_qwen_attention_compact_decode_plan_make(
    const lie_qwen_attention_compact_decode_request *,
    lie_qwen_attention_compact_decode_plan *);
/* The default is limited to trajectories measured after 64K and 256K prompts.
 * The ordinary decode and tensor shape checks still apply to every launch. */
bool lie_qwen_attention_compact_decode_default(uint32_t start_pos);
/* Both Antirez variants qualify paired heads at 64K and 256K. */
bool lie_qwen_attention_compact_paired_default(uint32_t start_pos, uint32_t context_capacity);
uint64_t lie_qwen_attention_compact_decode_graph_key(
    uint64_t trunk, const lie_qwen_attention_compact_decode_plan *);
/* Link two plans for the same one-row forward and the same base score
 * allocation. Failure preserves both plans and their separate launch paths. */
bool lie_qwen_attention_ordered_decode_bind(lie_qwen_indexer_partition_plan *,
    lie_qwen_attention_compact_decode_plan *);
/* The composed default is limited to format-specific measured decode intervals. */
bool lie_qwen_attention_composed_decode_window(uint32_t start_pos, uint32_t context_capacity);
/* Publish both plans together after validating their shared score allocation.
 * The measured 128K suffix pairs Q2 heads. At 256K both formats pair heads. */
bool lie_qwen_attention_composed_decode_plan_make(const lie_qwen_indexer_partition_request *,
    const lie_qwen_attention_compact_decode_request *, bool antirez_q2,
    lie_qwen_indexer_partition_plan *, lie_qwen_attention_compact_decode_plan *);
/* The native singleton mark publishes into the retired score row. */
bool lie_qwen_attention_native_ordered_decode_bind(const lie_qwen_indexer_partition_request *,
    lie_qwen_attention_compact_decode_plan *);
uint64_t lie_qwen_attention_ordered_decode_graph_key(uint64_t trunk, bool ordered);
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
