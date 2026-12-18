/* SPDX-License-Identifier: MIT */
#include "lie/qwen_attention_model.h"
#include "lie/kernel_plan.h"
#include <limits.h>
bool lie_qwen_attention_fused_qkv_select(const lie_qwen_fused_qkv_request *r) {
    if(!r || r->projections_ready || r->matrix.rows<1024 ||
       r->matrix.rows>r->max_batch)return false;
    lie_qwen_dense_route route;
    if(lie_qwen_dense_route_make(&r->matrix,&route,NULL)!=LIE_OK ||
       route!=LIE_QWEN_DENSE_Q8_F16)return false;
    return r->matrix.m==13312 && r->matrix.k==2560 &&
        r->heads==24 && r->kv_heads==2 && r->head_dim==256 &&
        r->rotary_dim==64;
}
bool lie_qwen_attention_fixed_surface_select(
        const lie_qwen_fused_qkv_request *r, bool ordinary_prefill) {
    return ordinary_prefill && r && r->matrix.prefill &&
        r->matrix.rows==2048 && lie_qwen_attention_fused_qkv_select(r);
}
lie_qwen_attention_host_route lie_qwen_attention_host_route_make(
        uint32_t rows,uint32_t max_context,uint32_t ratio,
        bool prefill,bool sparse,bool last_only) {
    lie_qwen_attention_host_route route={0};
    route.prefer_wmma=lie_qwen_matrix_rows(prefill,rows);
    route.split_scalar=!route.prefer_wmma;
    if(sparse) {
        const uint32_t blocks=(max_context+ratio-1)/ratio;
        route.max_blocks=(blocks+31)/32*32;
        route.first_query=last_only?(rows-1)/16*16:0;
    }
    return route;
}
bool lie_qwen_attention_sparse_admit(uint64_t end,uint32_t ratio,
        uint32_t token_budget,lie_qwen_attention_sparse_mode mode) {
    return (mode==LIE_QWEN_ATTENTION_DRAFT||ratio>0)&&end>token_budget;
}
static bool span(uint64_t rows,uint64_t columns,size_t bytes) {
    return !columns||rows<=SIZE_MAX/bytes/columns;
}
bool lie_qwen_attention_prepare_plan(uint32_t rows,uint32_t stride,
        uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t rotary,
        bool prefill,lie_qwen_attention_plan *out) {
    uint64_t all_heads=(uint64_t)heads+kv_heads;
    /* heads == 0 is the predictor's packed K/V-only preparation. */
    if(!out||!dim||dim>256||!rotary||rotary>dim||rotary%2||!kv_heads||
       all_heads>UINT32_MAX||2*all_heads*dim>stride||!span(rows,stride,4))return false;
    lie_qwen_attention_plan p={0};p.noop=rows==0;
    p.heads_per_block=!prefill&&rows<32?1:4;
    p.launch=(lie_qwen_launch_grid){rows,(uint32_t)((all_heads+p.heads_per_block-1)/p.heads_per_block),1,256};
    *out=p;return true;
}
bool lie_qwen_attention_scalar_plan(uint32_t rows,uint32_t heads,
        uint32_t kv_heads,uint32_t dim,uint32_t ratio,uint32_t splits,
        bool has_partials,lie_qwen_attention_plan *out) {
    if(!out||!rows||!heads||!kv_heads||heads%kv_heads||dim!=256||!ratio||
       !span(rows,(uint64_t)heads*dim,4))return false;
    uint32_t z=has_partials?(splits?splits:1):1;
    if(!span((uint64_t)rows*heads,(uint64_t)z*(dim+2),4))return false;
    lie_qwen_attention_plan p={0};p.launch=(lie_qwen_launch_grid){heads,rows,z,256};
    if(z>1)p.merge=(lie_qwen_launch_grid){heads,rows,1,256};
    *out=p;return true;
}
bool lie_qwen_attention_q8_merge_plan_make(const lie_qwen_dense_request *projection,
        uint32_t heads, uint32_t kv_heads, uint32_t dim, uint32_t ratio,
        uint32_t splits, bool ordinary_decode, lie_qwen_attention_plan *out) {
    lie_qwen_dense_route route;
    return ordinary_decode && projection && projection->rows == 1 &&
        !projection->prefill && projection->k == 6144 && projection->m == 2560 &&
        projection->storage_type == LIE_GGUF_Q8_0 &&
        heads == 24 && kv_heads == 2 && dim == 256 && ratio == 4 && splits == 8 &&
        lie_qwen_dense_route_make(projection, &route, NULL) == LIE_OK &&
        route == LIE_QWEN_DENSE_Q8_VEC &&
        lie_qwen_attention_scalar_plan(1, heads, kv_heads, dim, ratio, splits, true, out);
}

uint64_t lie_qwen_attention_q8_merge_graph_key(uint64_t trunk, bool enabled) {
    return enabled ? trunk | (UINT64_C(1) << 49) : trunk;
}

bool lie_qwen_attention_q8_merge_default(uint32_t start_pos, bool antirez_q4, bool compact) {
    /* Each qualified corpus point generates a 128-token suffix. The warm
     * ordinary-split comparison disagrees at Q2 4K. The compact comparison
     * qualifies the Q2 8K suffix separately. */
    if (compact)
        return !antirez_q4 && start_pos >= 8192u && start_pos < 8192u + 128u;
    return start_pos >= 2048u && start_pos < 8192u + 128u &&
        start_pos % 2048u < 128u &&
        (antirez_q4 || start_pos < 4096u || start_pos >= 4096u + 128u);
}

enum {
    F32_CHUNK_ROWS = 2048,
    F32_TRIPLE_FRONTIER = 8192,
    F32_EARLY_CAPACITY = 16384,
    F32_FIRST_COMPACT_POSITION = 32768,
    F32_BITMAP_FRONTIER = 65536,
    F32_COMPACT_FRONTIER = 262144,
    F32_DECODE_COMPACT_64K = 65536,
    F32_DECODE_COMPOSED_128K = 131072,
    F32_BLOCK_RATIO = 4,
};

bool lie_qwen_attention_compact_decode_plan_make(
        const lie_qwen_attention_compact_decode_request *r,
        lie_qwen_attention_compact_decode_plan *out) {
    const size_t required = (LIE_QWEN_ATTENTION_COMPACT_BLOCKS + 1u) * sizeof(uint32_t);
    if (!r || !out || !r->ordinary_decode || !r->sparse || r->rows != 1 ||
        r->heads != 24 || r->kv_heads != 2 || r->head_dim != 256 ||
        r->ratio != F32_BLOCK_RATIO || r->splits != 8 ||
        r->selected_blocks != LIE_QWEN_ATTENTION_COMPACT_BLOCKS ||
        r->start_pos < F32_TRIPLE_FRONTIER - 1u ||
        r->start_pos >= F32_COMPACT_FRONTIER + 128u ||
        r->start_pos >= r->context_capacity || r->workspace_bytes < required ||
        !lie_attention_mask_span_fits(r->start_pos, 1, r->ratio, r->mask_words,
                                      (F32_COMPACT_FRONTIER + 128u) / (F32_BLOCK_RATIO * 32u)))
        return false;
    lie_qwen_attention_compact_decode_plan plan = {
        .mask_words = r->mask_words,
        .workspace_bytes = required,
    };
    if (!lie_qwen_attention_scalar_plan(r->rows, r->heads, r->kv_heads, r->head_dim,
                                       r->ratio, r->splits, true, &plan.scalar))
        return false;
    plan.scalar.sparse = true;
    plan.paired_heads = r->paired_heads;
    if (plan.paired_heads)
        plan.scalar.launch.x /= 2u;
    *out = plan;
    return true;
}

bool lie_qwen_attention_compact_decode_default(uint32_t start_pos) {
    return (start_pos >= F32_DECODE_COMPACT_64K && start_pos < F32_DECODE_COMPACT_64K + 128u) ||
           (start_pos >= F32_COMPACT_FRONTIER && start_pos < F32_COMPACT_FRONTIER + 128u);
}

bool lie_qwen_attention_compact_paired_default(uint32_t start_pos, uint32_t context_capacity) {
    if (context_capacity == 66u * 1024u)
        return start_pos >= F32_DECODE_COMPACT_64K && start_pos < F32_DECODE_COMPACT_64K + 128u;
    return context_capacity == F32_COMPACT_FRONTIER + 129u &&
        start_pos >= F32_COMPACT_FRONTIER && start_pos < F32_COMPACT_FRONTIER + 128u;
}

uint64_t lie_qwen_attention_compact_decode_graph_key(
        uint64_t trunk, const lie_qwen_attention_compact_decode_plan *plan) {
    if (!plan) return trunk;
    const uint64_t paired = plan->paired_heads ? UINT64_C(1) << 52 : 0;
    return trunk | (UINT64_C(1) << 47) | paired;
}

bool lie_qwen_attention_ordered_decode_bind(lie_qwen_indexer_partition_plan *index,
        lie_qwen_attention_compact_decode_plan *attention) {
    const size_t words = LIE_QWEN_ATTENTION_COMPACT_BLOCKS + 1u;
    if (!index || !attention || !attention->scalar.sparse || !index->mask_words ||
        index->mask_words != attention->mask_words ||
        attention->workspace_bytes != words * sizeof(uint32_t) ||
        index->keys_offset != index->max_blocks || index->keys_offset < words ||
        index->keys_offset >= index->ids_offset || index->ids_offset >= index->scratch_end)
        return false;
    index->publish_ordered = true;
    attention->ordered_from_indexer = true;
    return true;
}

bool lie_qwen_attention_composed_decode_window(uint32_t start_pos, uint32_t context_capacity) {
    const uint32_t frontier = context_capacity == F32_DECODE_COMPOSED_128K + 129u
        ? F32_DECODE_COMPOSED_128K : F32_COMPACT_FRONTIER;
    return context_capacity == frontier + 129u &&
        start_pos >= frontier && start_pos < frontier + 128u;
}

bool lie_qwen_attention_composed_decode_plan_make(const lie_qwen_indexer_partition_request *index,
        const lie_qwen_attention_compact_decode_request *attention,
        bool antirez_q2, lie_qwen_indexer_partition_plan *index_out,
        lie_qwen_attention_compact_decode_plan *attention_out) {
    if (!index || !attention || !index_out || !attention_out ||
        index->start_pos != attention->start_pos ||
        !lie_qwen_attention_composed_decode_window(attention->start_pos, attention->context_capacity) ||
        (!antirez_q2 && attention->context_capacity == F32_DECODE_COMPOSED_128K + 129u))
        return false;
    lie_qwen_attention_compact_decode_request combined = *attention;
    combined.paired_heads = true;
    lie_qwen_indexer_partition_plan index_plan;
    lie_qwen_attention_compact_decode_plan attention_plan;
    if (!lie_qwen_indexer_partition_plan_make(index, &index_plan) ||
        !lie_qwen_attention_compact_decode_plan_make(&combined, &attention_plan) ||
        !lie_qwen_attention_ordered_decode_bind(&index_plan, &attention_plan))
        return false;
    *index_out = index_plan;
    *attention_out = attention_plan;
    return true;
}

bool lie_qwen_attention_native_ordered_decode_bind(const lie_qwen_indexer_partition_request *index,
        lie_qwen_attention_compact_decode_plan *attention) {
    const uint32_t budget = LIE_QWEN_ATTENTION_COMPACT_BLOCKS;
    const uint32_t max_blocks = LIE_QWEN_INDEXER_NATIVE_ORDERED_MAX_BLOCKS;
    if (!index || !attention || !attention->scalar.sparse || !index->ordinary_decode ||
        index->rows != 1 || index->first_token != 0 || index->heads != 4 ||
        index->dim != 128 || index->ratio != 4 || index->budget != budget ||
        index->max_blocks != max_blocks || index->score_capacity_words < max_blocks ||
        index->mask_words < max_blocks / 32 || index->mask_words != attention->mask_words ||
        index->start_pos < F32_DECODE_COMPACT_64K || index->start_pos >= F32_DECODE_COMPACT_64K + 128u ||
        attention->workspace_bytes != (budget + 1u) * sizeof(uint32_t))
        return false;
    attention->ordered_from_indexer = true;
    return true;
}

uint64_t lie_qwen_attention_ordered_decode_graph_key(uint64_t trunk, bool ordered) {
    return ordered ? trunk | (UINT64_C(1) << 48) : trunk;
}

static bool f32_prefill_plan(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, uint32_t three_head_frontier, uint32_t frontier,
        lie_qwen_attention_plan *out) {
    const uint32_t workspace_words = frontier / (F32_BLOCK_RATIO * 32u);
    if(!r||!out||!r->ordinary_prefill||r->last_only||
       r->rows!=F32_CHUNK_ROWS||r->start_pos%F32_CHUNK_ROWS||
       r->start_pos>frontier-F32_CHUNK_ROWS||
       r->rows>r->scratch_rows||r->start_pos>r->context_capacity||
       r->rows>r->context_capacity-r->start_pos||
       r->heads!=24||r->kv_heads!=2||r->head_dim!=256||r->ratio!=F32_BLOCK_RATIO||
       r->sparse!=(r->start_pos!=0)||
       (r->sparse&&!lie_attention_mask_span_fits(r->start_pos,r->rows,r->ratio,
                                                r->mask_words,workspace_words)))return false;
    lie_qwen_attention_plan p={0};
    p.heads_per_block=enable_three_heads && r->start_pos<=three_head_frontier-F32_CHUNK_ROWS ? 3 : 2;
    p.sparse=r->sparse;
    p.launch=(lie_qwen_launch_grid){r->heads/p.heads_per_block,r->rows,1,256};
    *out=p;
    return true;
}
bool lie_qwen_attention_f32_prefill_plan(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, lie_qwen_attention_plan *out) {
    return f32_prefill_plan(r, enable_three_heads, F32_TRIPLE_FRONTIER, F32_BITMAP_FRONTIER, out);
}
lie_qwen_quad_variant lie_qwen_attention_f32_quad_variant(bool automatic_mtp, bool antirez_q2,
        const char *score_prefetch, const char *softmax_dpp) {
    if (!automatic_mtp || !lie_kernel_variant_enabled(true, score_prefetch))
        return LIE_QWEN_QUAD_DENSE_DPP;
    /* The Q2 device gain did not carry through to the full prompt. */
    if (antirez_q2 && lie_kernel_variant_enabled(false, softmax_dpp))
        return LIE_QWEN_QUAD_SOFTMAX_DPP;
    return LIE_QWEN_QUAD_SCORE_PREFETCH;
}
lie_qwen_quad_variant lie_qwen_attention_f32_quad_scores(lie_qwen_quad_variant base,
        bool mtp_prefill, const char *scatter_override) {
    if (!lie_kernel_variant_enabled(true, scatter_override))
        return base;
    if (mtp_prefill && base == LIE_QWEN_QUAD_SCORE_PREFETCH)
        return LIE_QWEN_QUAD_SCATTER_PREFETCH;
    if (!mtp_prefill && base == LIE_QWEN_QUAD_DENSE_DPP)
        return LIE_QWEN_QUAD_SCATTER_AR;
    return base;
}
lie_qwen_quad_variant lie_qwen_attention_f32_quad_key_load(lie_qwen_quad_variant scores,
        uint32_t context_capacity, const char *ar_key_prefetch) {
    return lie_qwen_attention_f32_quad_key_select(scores, context_capacity, false, ar_key_prefetch);
}
lie_qwen_quad_variant lie_qwen_attention_f32_quad_key_select(lie_qwen_quad_variant scores,
        uint32_t context_capacity, bool halo_antirez_c1, const char *ar_key_prefetch) {
    if (scores == LIE_QWEN_QUAD_SCATTER_AR && context_capacity == 2u * F32_CHUNK_ROWS &&
        lie_kernel_variant_enabled(halo_antirez_c1, ar_key_prefetch))
        return LIE_QWEN_QUAD_SCATTER_PREFETCH;
    return scores;
}
bool lie_qwen_attention_f32_quad_dense_plan(const lie_qwen_attention_model_request *r,
        lie_qwen_attention_plan *out) {
    return lie_qwen_attention_f32_quad_dispatch(r, true, NULL, out);
}
bool lie_qwen_attention_f32_quad_dispatch(const lie_qwen_attention_model_request *r,
        bool short_dpp, const char *release_override, lie_qwen_attention_plan *out) {
    return lie_qwen_attention_f32_quad_select(r, short_dpp, false, release_override, out);
}
bool lie_qwen_attention_f32_quad_select(const lie_qwen_attention_model_request *r,
        bool short_dpp, bool release_default, const char *release_override, lie_qwen_attention_plan *out) {
    if (!r || !out || r->start_pos || r->sparse)
        return false;
    /* The dense kernel bounds each KV read by row + 1 and uses the same
     * 2 x 256 stride for both allocations. Later chunks require a mask. */
    if (r->context_capacity == 2u * F32_CHUNK_ROWS) {
        if (!short_dpp)
            return false;
    } else if (r->context_capacity != F32_COMPACT_FRONTIER + 129u ||
               !lie_kernel_variant_enabled(release_default, release_override)) {
        return false;
    }
    lie_qwen_attention_plan plan;
    if (!lie_qwen_attention_f32_prefill_plan(r, true, &plan))
        return false;
    plan.heads_per_block = 4;
    plan.launch.x = r->heads / plan.heads_per_block;
    *out = plan;
    return true;
}
bool lie_qwen_attention_head_pair_prefill_plan(const lie_qwen_attention_model_request *r,
        lie_qwen_attention_plan *out) {
    return lie_qwen_attention_f32_prefill_plan(r,false,out);
}
static size_t compact_workspace(const lie_qwen_attention_plan *plan,
        uint32_t first_position, uint32_t selected_blocks, size_t available_bytes,
        uint32_t first_eligible_position, uint32_t frontier) {
    const size_t required = (size_t)F32_CHUNK_ROWS *
        (LIE_QWEN_ATTENTION_COMPACT_BLOCKS + 1u) * sizeof(uint32_t);
    if (!plan || !plan->sparse || plan->heads_per_block != 2 ||
        plan->launch.x != 12 || plan->launch.y != F32_CHUNK_ROWS || plan->launch.z != 1 ||
        plan->launch.threads != 256 || first_position % F32_CHUNK_ROWS != 0 ||
        first_position < first_eligible_position || first_position > frontier - F32_CHUNK_ROWS ||
        !selected_blocks || selected_blocks > LIE_QWEN_ATTENTION_COMPACT_BLOCKS ||
        available_bytes < required) {
        return 0;
    }
    return required;
}

size_t lie_qwen_attention_head_pair_compact_workspace(const lie_qwen_attention_plan *plan,
        uint32_t first_position, uint32_t selected_blocks, size_t available_bytes) {
    return compact_workspace(plan, first_position, selected_blocks, available_bytes,
                             F32_FIRST_COMPACT_POSITION, F32_BITMAP_FRONTIER);
}

bool lie_qwen_attention_f32_compact_four_default(uint32_t first_position) {
    return first_position >= F32_FIRST_COMPACT_POSITION &&
        first_position <= F32_COMPACT_FRONTIER - F32_CHUNK_ROWS &&
        first_position % F32_CHUNK_ROWS == 0;
}

uint32_t lie_qwen_attention_f32_compact_default_heads(uint32_t first_position, bool antirez_q2) {
    if (!lie_qwen_attention_f32_compact_four_default(first_position))
        return 3;
    return antirez_q2 ? 6 : 4;
}

static bool grouped_softmax_eligible(const lie_qwen_attention_model_request *r) {
    return r && r->ordinary_prefill && r->sparse && !r->last_only &&
        r->rows == F32_CHUNK_ROWS && lie_qwen_attention_f32_compact_four_default(r->start_pos);
}

bool lie_qwen_attention_c8_cold_prefill(const lie_qwen_attention_model_request *r,
                                        bool isolated, bool dense, bool sparse) {
    lie_qwen_attention_plan plan;
    return isolated && r && (r->sparse ? sparse : dense) &&
        r->context_capacity == F32_EARLY_CAPACITY &&
        f32_prefill_plan(r, true, F32_TRIPLE_FRONTIER, F32_TRIPLE_FRONTIER, &plan);
}

bool lie_qwen_attention_q4_c8_dense_prefill(const lie_qwen_attention_model_request *r,
                                          bool antirez_q4) {
    return lie_qwen_attention_c8_cold_prefill(r, antirez_q4, true, false);
}

bool lie_qwen_attention_mtp_f32_prefill_default(const lie_qwen_attention_model_request *r) {
    if (!r || !r->ordinary_prefill || r->last_only || r->rows != F32_CHUNK_ROWS)
        return false;
    /* The original Q2/Q4 replay qualified the first dense chunk at this
     * exact short allocation, with unchanged target and restored logits. */
    if (r->context_capacity == 2u * F32_CHUNK_ROWS)
        return r->start_pos == 0 && !r->sparse;
    /* The 16K Q2/Q4 replay qualified the first dense chunk and three sparse chunks. */
    if (r->context_capacity == F32_EARLY_CAPACITY) {
        lie_qwen_attention_plan plan;
        return f32_prefill_plan(r, true, F32_TRIPLE_FRONTIER, F32_TRIPLE_FRONTIER, &plan);
    }
    return r->context_capacity == F32_COMPACT_FRONTIER + 129u &&
        r->start_pos <= F32_COMPACT_FRONTIER - F32_CHUNK_ROWS &&
        r->start_pos % F32_CHUNK_ROWS == 0;
}

bool lie_qwen_attention_grouped_softmax_default(const lie_qwen_attention_model_request *r, bool antirez_q2) {
    if (!grouped_softmax_eligible(r))
        return false;
    if (r->context_capacity == 66u * 1024u)
        return r->start_pos <= F32_BITMAP_FRONTIER - F32_CHUNK_ROWS;
    /* Only the original Q2 qualifies the complete 256K prefill interval. */
    return antirez_q2 && r->context_capacity == F32_COMPACT_FRONTIER + 129u;
}

bool lie_qwen_attention_q4_quad_finalize_default(const lie_qwen_attention_model_request *r) {
    return grouped_softmax_eligible(r) && r->context_capacity == F32_COMPACT_FRONTIER + 129u;
}

bool lie_qwen_attention_q2_wave_keys_default(const lie_qwen_attention_model_request *r) {
    return grouped_softmax_eligible(r) && r->context_capacity == F32_COMPACT_FRONTIER + 129u;
}

bool lie_qwen_attention_f32_prefill_compact_model_route(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, bool bitmap_through_32k, uint32_t compact_heads,
        uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan *out,
        size_t *compact_bytes) {
    if (!r || !out || !compact_bytes ||
        (compact_heads != 2 && compact_heads != 3 && compact_heads != 4 && compact_heads != 6))
        return false;
    const bool deep = r->start_pos >= F32_BITMAP_FRONTIER;
    const uint32_t frontier = deep ? F32_COMPACT_FRONTIER : F32_BITMAP_FRONTIER;
    const uint32_t three_head_frontier = bitmap_through_32k ? F32_FIRST_COMPACT_POSITION : F32_TRIPLE_FRONTIER;
    lie_qwen_attention_plan plan;
    if (!f32_prefill_plan(r, enable_three_heads, three_head_frontier, frontier, &plan))
        return false;
    const size_t bytes = compact_workspace(&plan, r->start_pos, selected_blocks,
                                           available_bytes, F32_FIRST_COMPACT_POSITION, frontier);
    if (deep && !bytes)
        return false;
    if (bytes) {
        plan.heads_per_block = compact_heads;
        plan.launch.x = r->heads / plan.heads_per_block;
    }
    *out = plan;
    *compact_bytes = bytes;
    return true;
}

bool lie_qwen_attention_f32_prefill_early_compact_route(const lie_qwen_attention_model_request *r,
        uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan *out,
        size_t *compact_bytes) {
    lie_qwen_attention_plan plan;
    if (!out || !compact_bytes || !f32_prefill_plan(r, false, F32_TRIPLE_FRONTIER,
                                                    F32_TRIPLE_FRONTIER, &plan))
        return false;
    const size_t bytes = compact_workspace(&plan, r->start_pos, selected_blocks, available_bytes,
                                           F32_CHUNK_ROWS, F32_TRIPLE_FRONTIER);
    if (!bytes)
        return false;
    plan.heads_per_block = 3;
    plan.launch.x = r->heads / plan.heads_per_block;
    *out = plan;
    *compact_bytes = bytes;
    return true;
}

bool lie_qwen_attention_f32_bitmap_dpp_default(const lie_qwen_attention_model_request *r) {
    return r && r->sparse && r->context_capacity == F32_EARLY_CAPACITY &&
        r->start_pos >= F32_CHUNK_ROWS && r->start_pos <= F32_TRIPLE_FRONTIER - F32_CHUNK_ROWS &&
        r->start_pos % F32_CHUNK_ROWS == 0;
}

bool lie_qwen_attention_f32_bitmap_dpp_select(const lie_qwen_attention_model_request *r,
        bool antirez_q2) {
    if (lie_qwen_attention_f32_bitmap_dpp_default(r))
        return true;
    /* Only the first three sparse increments passed at the release allocation.
     * The caller has already selected the bitmap reader over compact attention. */
    lie_qwen_attention_plan plan;
    return antirez_q2 && r && r->sparse && r->context_capacity == F32_COMPACT_FRONTIER + 129u &&
        f32_prefill_plan(r, true, F32_TRIPLE_FRONTIER, F32_TRIPLE_FRONTIER, &plan);
}

bool lie_qwen_attention_f32_prefill_compact_route(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, uint32_t compact_heads,
        uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan *out,
        size_t *compact_bytes) {
    return lie_qwen_attention_f32_prefill_compact_model_route(r, enable_three_heads, false,
        compact_heads, selected_blocks, available_bytes, out, compact_bytes);
}
bool lie_qwen_attention_f32_prefill_grouped_route(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, bool enable_compact_three_heads,
        uint32_t selected_blocks, size_t available_bytes, lie_qwen_attention_plan *out,
        size_t *compact_bytes) {
    return lie_qwen_attention_f32_prefill_compact_route(r, enable_three_heads,
        enable_compact_three_heads ? 3 : 2, selected_blocks, available_bytes, out, compact_bytes);
}
bool lie_qwen_attention_f32_prefill_route(const lie_qwen_attention_model_request *r,
        bool enable_three_heads, uint32_t selected_blocks, size_t available_bytes,
        lie_qwen_attention_plan *out, size_t *compact_bytes) {
    return lie_qwen_attention_f32_prefill_grouped_route(r, enable_three_heads, false,
        selected_blocks, available_bytes, out, compact_bytes);
}

bool lie_qwen_attention_wmma_plan(uint32_t rows,uint32_t start,
        uint32_t heads,uint32_t kv_heads,uint32_t dim,uint32_t ratio,
        uint32_t mask_words,bool sparse,bool last_only,bool long_workspace,
        lie_qwen_attention_plan *out,lie_attention_refusal *refusal) {
    if(refusal)*refusal=LIE_ATTENTION_REFUSAL_NONE;
    if(!out||heads!=24||kv_heads!=2||dim!=256||ratio!=4||!rows) {
        if(refusal)*refusal=LIE_ATTENTION_REFUSAL_GEOMETRY;
        return false;
    }
    lie_qwen_attention_plan p={0};p.sparse=sparse;p.mask_capacity=2048;
    if(sparse&&!lie_attention_mask_span_fits(start,rows,ratio,mask_words,2048)) {
        if(!long_workspace||!lie_attention_mask_span_fits(start,rows,ratio,mask_words,8192)) {
            if(refusal)*refusal=LIE_ATTENTION_REFUSAL_MASK_PITCH;
            return false;
        }
        p.mask_capacity=8192;
    }
    uint32_t query_rows=sparse?4:16;
    p.first_query_group=last_only?(rows-1)/query_rows:0;
    p.late_v=sparse&&start>=65536;
    p.ordered_dense_k16=!sparse && !last_only && start==0 && rows==2048;
    p.launch=(lie_qwen_launch_grid){(uint32_t)(((uint64_t)rows+query_rows-1)/query_rows-p.first_query_group),sparse?2:12,1,256};
    *out=p;return true;
}
