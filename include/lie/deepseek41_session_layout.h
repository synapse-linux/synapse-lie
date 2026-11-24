/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_SESSION_LAYOUT_H
#define LIE_DEEPSEEK41_SESSION_LAYOUT_H
#include "lie/deepseek41_hc_attention.h"
#include "lie/deepseek41_ffn.h"
#include "lie/deepseek41_engram_stage.h"
#include "lie/deepseek41_resident.h"
#include "lie/deepseek41_token_io.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_DEEPSEEK41_SESSION_ALIGNMENT 256u
typedef struct { size_t offset, bytes; } lie_deepseek41_session_range;
typedef struct {
    uint32_t context, max_rows, max_readout_rows, routed_capacity;
    size_t kv_bytes, scratch_bytes;
    lie_deepseek41_session_range ring[LIE_DEEPSEEK41_LAYERS];
    struct {
        lie_deepseek41_session_range latent, index, previous, previous_scores;
    } kv[LIE_DEEPSEEK41_KV_SOURCE_COUNT];
    struct {
        lie_deepseek41_session_range tokens, residual, after_attention;
        lie_deepseek41_session_range attention_split, ffn_split, flat_norm, mix, collapsed, normalized;
        lie_deepseek41_session_range selected, block_mask;
    } common;
    struct {
        lie_deepseek41_session_range query_rank, low, block, query, output, sorted;
        lie_deepseek41_session_range raw, prefill, compressor_kv, compressor_score, latent, index_keys;
        lie_deepseek41_session_range index_queries, index_weights, scores, block_scores, index_scratch;
    } attention;
    struct {
        lie_deepseek41_session_range logits, selected, weights, gate, up, middle, shared;
        lie_deepseek41_session_range slots, input_q8, routed_middle, routed_output, lane_carry;
    } ffn;
    struct {
        lie_deepseek41_session_range rows, projected, half_input;
    } engram;
    lie_deepseek41_session_range logits;
} lie_deepseek41_session_layout;

/* KV belongs to one sequence. Scratch belongs to the current operation.
 * Separate phases reuse the tail of the scratch arena on one stream.
 * routed_capacity is the maximum number of routes in a cache window,
 * or zero for a complete table. */
bool lie_deepseek41_session_layout_make(const lie_deepseek41_config *, uint32_t context,
    uint32_t max_rows, uint32_t max_readout_rows, uint32_t routed_capacity, lie_deepseek41_session_layout *);

typedef struct {
    lie_deepseek41_device_span kv, scratch;
    lie_deepseek41_resident_binding fixed;
} lie_deepseek41_session_arenas;

typedef struct {
    lie_deepseek41_hc_attention_buffers attention;
    lie_deepseek41_ffn_buffers ffn;
    lie_deepseek41_engram_buffers engram;
    bool add_engram;
} lie_deepseek41_session_layer_buffers;

/* Use a layout returned by session_layout_make. Bind one layer on the
 * physical frontier. A layer's FFN output goes back
 * to the original residual arena. That layer's FFN split becomes the
 * next layer's input. Transfer Engram rows before its addition stage. */
bool lie_deepseek41_session_layer_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_session_layout *, const lie_deepseek41_session_arenas *,
    const lie_deepseek41_attention_layer_request *, bool visual, lie_deepseek41_session_layer_buffers *);
bool lie_deepseek41_session_embed_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_session_layout *, const lie_deepseek41_session_arenas *, uint32_t rows,
    lie_deepseek41_embed_buffers *);
/* Select a span of rows from the final residual. The caller supplies
 * initialized rows. Readout uses the full-width FFN split stride. */
bool lie_deepseek41_session_readout_bind(const lie_deepseek41_gguf_catalog *,
    const lie_deepseek41_session_layout *, const lie_deepseek41_session_arenas *,
    uint32_t first_row, uint32_t rows, lie_deepseek41_readout_buffers *);
#ifdef __cplusplus
}
#endif
#endif
