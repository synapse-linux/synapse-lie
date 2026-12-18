/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_ATTENTION_H
#define LIE_HIP_QWEN_ATTENTION_H
#include "lie/qwen_attention.h"
#include "lie/qwen_attention_view.h"
#include "lie/qwen_indexer.h"
#include "lie/qwen_device_rope.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_hip_qwen_attention_packed_v(const lie_qwen_attention_view *,
    void *scratch, size_t scratch_bytes, void *stream_handle);
/* Borrowed views/ordered stream. Half KV/pooled keys are opaque; queries,
 * probabilities and scalar accumulators retain F32. No allocation, wait,
 * implicit quantization or HIP last-error query. True means enqueue/no-op;
 * false means unsupported/invalid binding. The optional F32-prefill policy
 * remains the transitional caller's explicit refusal before WMMA admission. */
bool lie_hip_qwen_attention_unpack(const float* qg, uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, uint32_t n_tokens,
                 uint32_t heads, uint32_t d, uint32_t kv_width,
                 void* stream_handle);
bool lie_hip_qwen_attention_prepare(const float* packed, uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, void* k_cache_buffer, void* v_cache_buffer,
                      uint32_t n_tokens, uint32_t heads,
                      uint32_t kv_heads, uint32_t d,
                      uint32_t rotary_dim, const uint32_t* start_pos,
                      float theta, float eps, void* stream_handle,
                      const lie_qwen_device_rope* rope, bool prefill);
bool lie_hip_qwen_attention_rope(float* x, uint32_t n_tokens, uint32_t heads,
          uint32_t d, uint32_t rotary_dim,
          const uint32_t* start_pos, float theta, void* stream_handle,
          const lie_qwen_device_rope* rope);
bool lie_hip_qwen_attention_store_kv(const float* src, void* cache_buffer, uint32_t n_tokens,
             uint32_t row_dim, const uint32_t* start_pos,
             void* stream_handle);
bool lie_hip_qwen_attention_store_rows(const float* src, float* dst, uint32_t n_tokens,
               uint32_t row_dim, const uint32_t* start_pos,
               uint32_t capacity, void* stream_handle);
bool lie_hip_qwen_attention_pool(const float* raw_keys, const float* gamma,
                       void* blocks_buffer, const uint32_t* first_block,
                       const uint32_t* start_pos, uint32_t n_tokens,
                       uint32_t grid_blocks, uint32_t ratio,
                       uint32_t dim, uint32_t rotary_dim, float theta,
                       float eps, uint32_t capacity, void* stream_handle,
                       const lie_qwen_device_rope* rope);
bool lie_hip_qwen_attention_select(const float* q, const void* blocks_buffer, uint32_t* mask,
                  float* scores, uint32_t n_tokens,
                  const uint32_t* start_pos, uint32_t first_token,
                  uint32_t heads, uint32_t dim, uint32_t ratio,
                  uint32_t budget, uint32_t mask_words,
                  uint32_t max_blocks, void* stream_handle);
/* Enqueue the ordinary F32 score and the exact two-stage index mark. The
 * supplied C17 plan and position must describe the same singleton row. */
bool lie_hip_qwen_attention_select_partitioned(const float *query, const void *blocks,
    uint32_t *mask, float *scores, const uint32_t *position,
    const lie_qwen_indexer_partition_plan *plan, void *stream_handle);
/* Native F32 score and mark with the selected block IDs published in scores.
 * The caller reserves max_blocks floats and keeps scores alive through attention. */
bool lie_hip_qwen_attention_select_native_ordered(const float *query, const void *blocks,
    uint32_t *mask, float *scores, const uint32_t *position, uint32_t mask_words,
    uint32_t max_blocks, void *stream_handle);
bool lie_hip_qwen_attention_scalar(const float* q, const void* k_cache_buffer, const void* v_cache_buffer,
               const uint32_t* mask, uint32_t mask_words, float* out,
               float* partials, uint32_t splits, uint32_t n_tokens,
               const uint32_t* start_pos, uint32_t heads,
               uint32_t kv_heads, uint32_t d, uint32_t ratio,
               void* stream_handle);
bool lie_hip_qwen_attention_compact_decode(
    const lie_qwen_attention_compact_decode_plan *, const float* query, const void* keys,
    const void* values, const uint32_t* mask, float* output, float* partials,
    const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream_handle);
/* Exact singleton split merge, sigmoid and Q8_1 pack. A compact plan is
 * optional. packed_output borrows the ordinary 6144-column Q8_1 slot. */
bool lie_hip_qwen_attention_q8_merge(const lie_qwen_attention_plan *,
    const lie_qwen_attention_compact_decode_plan *, const float* query, const void* keys,
    const void* values, const uint32_t* mask, uint32_t mask_words, const float* gate,
    void* packed_output, float* partials, const uint32_t* position,
    void* workspace, size_t workspace_bytes, void* stream_handle);
/* Linkable in all HIP builds. Returns false when the qualified gfx1151
 * variant is absent or the borrowed buffers and plan do not agree. */
bool lie_hip_qwen_attention_head_pair(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream);
/* Same borrowed spans and stream contract with three heads per workgroup. */
bool lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream);
bool lie_hip_qwen_attention_head_triple_bitmap_dpp(const lie_qwen_attention_plan* plan,
                const float* q, const void* keys, const void* values,
                const uint32_t* mask, uint32_t mask_words, float* out,
                const uint32_t* start_pos, void* stream);
bool lie_hip_qwen_attention_head_triple_dense_finalized(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);
/* Same dense contract, with a separate loop for complete causal tiles. */
bool lie_hip_qwen_attention_head_triple_dense_full_tiles(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);
/* Fixed-shape diagnostic using the same ordered F32 wave sum. */
bool lie_hip_qwen_attention_head_triple_dense_dpp(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);
/* Same F32 wave sum and output boundaries with four query heads per KV packet. */
bool lie_hip_qwen_attention_head_quad_dense_dpp(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);
/* Same four-head F32 contract, with a lookahead load for complete key tiles. */
bool lie_hip_qwen_attention_head_quad_score_prefetch(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);
/* Same F32 reduction order using fixed lane partners in both softmax reductions. */
bool lie_hip_qwen_attention_head_quad_softmax_dpp(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);

bool lie_hip_qwen_attention_head_quad_scatter_ar(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);

bool lie_hip_qwen_attention_head_quad_scatter_prefetch(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* stream);

/* Enqueues mask packing and sparse attention on the same stream. The
 * workspace is borrowed until both stages retire. */
bool lie_hip_qwen_attention_head_pair_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
bool lie_hip_qwen_attention_head_triple_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
bool lie_hip_qwen_attention_head_quad_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
/* Same four-head binding with probabilities broadcast from their producing lane. */
bool lie_hip_qwen_attention_head_quad_readlane(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
/* Same four-head binding with one lane finalizing each head's softmax reduction. */
bool lie_hip_qwen_attention_head_quad_finalize(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
bool lie_hip_qwen_attention_head_six_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
bool lie_hip_qwen_attention_head_six_finalize(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
/* Qualified six-head route with wave-local keys in compact tiles. */
bool lie_hip_qwen_attention_head_six_finalize_wave_keys(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream);
bool lie_hip_qwen_attention_wmma(const float* q, const float* gate,
                         const void* k_cache_buffer, const void* v_cache_buffer,
                         const uint32_t* mask, uint32_t mask_words,
                         float* out, uint32_t n_tokens,
                         uint32_t start_pos, uint32_t heads,
                         uint32_t kv_heads, uint32_t d,
                         uint32_t ratio, void* stream_handle,
                         bool last_only, lie_attention_refusal* refusal);
/* Initial PP2048 Q4 tail. KV and output retain the full physical row layout. */
bool lie_hip_qwen_q4_final_dense_queries(const float *query, const float *gate,
    const void *keys, const void *values, float *output, void *stream);
#ifdef __cplusplus
}
#endif
#endif
