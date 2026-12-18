/* SPDX-License-Identifier: MIT */
#include "lie/qwen_moe_vector.h"
#include "lie/gguf.h"
#include "lie/kernel_plan.h"
#include "lie/qwen_hc_state.h"
#include "lie/qwen_matrix.h"
#include "lie/qwen_vector.h"
#include <limits.h>
static bool gated_type(uint32_t t);
bool lie_qwen_iq2_fragment_candidate(const lie_qwen_gated_experts_request *r) {
    return r && !r->prefill && r->tokens >= 2 && r->tokens <= 8 && r->used == 10 &&
           r->gate.storage_type == LIE_GGUF_IQ2_XXS &&
           r->up.storage_type == LIE_GGUF_IQ2_XXS &&
           r->gate.k == 2560 && r->up.k == 2560 &&
           r->gate.m == 640 && r->up.m == 640 &&
           r->gate.experts == 512 && r->up.experts == 512 &&
           lie_qwen_gated_experts_route_select(r) == LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR;
}
bool lie_qwen_moe_q4_gate_pack_eligible(const lie_qwen_moe_host_request *r,
                                      bool ordinary_decode, size_t packed_capacity) {
    const size_t packed_bytes = 10 * (1024 / 32) * LIE_QWEN_Q8_1_BLOCK_BYTES;
    return ordinary_decode && r && !r->prefill && r->output_is_block &&
           r->tokens == 1 && r->used == 10 && r->hidden_size == 2560 &&
           r->expert_ff == 640 && r->hc_count == 4 && packed_capacity >= packed_bytes &&
           r->gate.storage_type == LIE_GGUF_Q4_K && r->up.storage_type == LIE_GGUF_Q4_K &&
           r->gate.k == 2560 && r->up.k == 2560 && r->gate.m == 640 && r->up.m == 640 &&
           r->down.storage_type == LIE_GGUF_MXFP4 && r->down.k == 640 && r->down.m == 2560 &&
           r->gate.experts == 512 && r->up.experts == 512 && r->down.experts == 512;
}

bool lie_qwen_moe_q4_gate_pack_default(uint32_t position) {
    /* Both warm ABBA pairs improve within these original Q4 AR ranges. */
    return (position >= 2048 && position < 2176) ||
           (position >= 6144 && position < 6272) ||
           (position >= 8192 && position < 8320);
}

bool lie_qwen_moe_input_reuse_default(uint32_t position, bool antirez_q2) {
    /* Q2 has exact logits and gains in both PP and TG pairs at 8K. */
    return antirez_q2 && position >= 8192 && position < 8320;
}

uint64_t lie_qwen_moe_input_reuse_graph_key(uint64_t trunk, bool enabled) {
    return enabled ? trunk | (UINT64_C(1) << 54) : trunk;
}

uint64_t lie_qwen_routed_gate_pack_graph_key(uint64_t trunk, bool enabled) {
    return enabled ? trunk | (UINT64_C(1) << 51) : trunk;
}

bool lie_qwen_router_rows_candidate(uint32_t storage_type, uint32_t k,
                                    uint32_t m, uint32_t rows, bool prefill) {
    return !prefill && rows >= 2 && rows <= 8 &&
           storage_type == LIE_GGUF_F16 && k == 2560 && m == 513;
}

lie_qwen_experts_route lie_qwen_experts_route_select(
    const lie_qwen_experts_request *r) {
    if (!r) return LIE_QWEN_EXPERTS_VECTOR;
    /* The Q2 predictor and Antirez Q4 use a vector down fallback. The
     * independent paired-map diagnostic is selected by the MoE executor. */
    if (r->weight.storage_type == LIE_GGUF_MXFP4)
        return LIE_QWEN_EXPERTS_VECTOR;
    const bool tiled=lie_qwen_expert_matrix_rows(r->prefill,r->rows) &&
        lie_qwen_matrix_rows(r->prefill,r->tokens);
    if (tiled) return LIE_QWEN_EXPERTS_TILED;
    const lie_qwen_expert_binding *w=&r->weight;
    if (!r->prefill && r->tokens==1 && r->rows==10 && r->used==1 &&
        w->storage_type==LIE_GGUF_Q2_K && w->m==2560 && w->k==768 &&
        r->expert_ff==640 && w->experts==512)
        return LIE_QWEN_EXPERTS_FIXED_Q2_DOWN;
    return LIE_QWEN_EXPERTS_VECTOR;
}

bool lie_qwen_experts_cohort_down_candidate(const lie_qwen_experts_request *r) {
    return r && !r->prefill && r->tokens == 16 && r->rows == 160 && r->used == 1 &&
           r->expert_ff == 640 && r->weight.storage_type == LIE_GGUF_Q2_K &&
           r->weight.k == 768 && r->weight.m == 2560 && r->weight.experts == 512;
}

bool lie_qwen_experts_wide_down_candidate(const lie_qwen_experts_request *r) {
    if (!r || r->prefill || r->tokens < 4 || r->tokens > 8 ||
        r->used != 1 || r->rows != r->tokens * 10 || r->expert_ff != 640)
        return false;
    const lie_qwen_expert_binding *w = &r->weight;
    return w->storage_type == LIE_GGUF_Q2_K && w->m == 2560 && w->k == 768 &&
           w->experts == 512 &&
           lie_qwen_experts_route_select(r) == LIE_QWEN_EXPERTS_VECTOR;
}

bool lie_qwen_experts_mxfp4_mmq_candidate(const lie_qwen_experts_request *r) {
    return r && r->prefill && r->tokens == 2048 && r->rows == 20480 &&
           r->used == 1 && r->expert_ff == 640 &&
           r->weight.storage_type == LIE_GGUF_MXFP4 &&
           r->weight.k == 640 && r->weight.m == 2560 && r->weight.experts == 512;
}

lie_qwen_gated_experts_route lie_qwen_gated_experts_route_select(
    const lie_qwen_gated_experts_request *r) {
    if (!r) return LIE_QWEN_GATED_EXPERTS_GENERIC;
    const bool same=r->gate.storage_type==r->up.storage_type &&
        r->gate.m==r->up.m && r->gate.k==r->up.k &&
        r->gate.experts==r->up.experts;
    const uint32_t type=r->gate.storage_type;
    if (!lie_qwen_matrix_rows(r->prefill,r->tokens) && r->used<=32 &&
        same && gated_type(type))
        return LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR;
    if (!lie_qwen_expert_matrix_rows(r->prefill,r->tokens) && same)
        return LIE_QWEN_GATED_EXPERTS_VECTOR_PAIR;
    if (same && type==LIE_GGUF_IQ2_XXS)
        return LIE_QWEN_GATED_EXPERTS_IQ2_PAIR;
    if (same && type==LIE_GGUF_Q4_K)
        return LIE_QWEN_GATED_EXPERTS_Q4_PAIR;
    return LIE_QWEN_GATED_EXPERTS_GENERIC;
}

bool lie_qwen_moe_input_reuse_eligible(const lie_qwen_gated_experts_request *r) {
    return r && !r->prefill && r->tokens == 1 && r->used == 10 &&
           r->gate.k == 2560 && r->gate.m == 640 && r->gate.experts == 512 &&
           (r->gate.storage_type == LIE_GGUF_IQ2_XXS || r->gate.storage_type == LIE_GGUF_Q4_K) &&
           lie_qwen_gated_experts_route_select(r) == LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR;
}

lie_qwen_moe_host_admission lie_qwen_moe_host_admit(
    const lie_qwen_moe_host_request *r) {
    lie_qwen_moe_host_admission a = {0};
    if (!r) return a;
    a.iq2_wmma = lie_qwen_expert_matrix_rows(r->prefill, r->tokens) &&
        r->gate.storage_type == LIE_GGUF_IQ2_XXS &&
        r->up.storage_type == LIE_GGUF_IQ2_XXS &&
        r->down.storage_type == LIE_GGUF_Q2_K &&
        r->hidden_size == 2560 && r->expert_ff == 640 &&
        r->down.k == 768;
    a.compact_down = a.iq2_wmma && !r->wide_mixer &&
        lie_qwen_hc_norm_rows(r->tokens) && r->hc_count == 4 &&
        r->hc_low_rank == 320 && r->used > 0 && r->used <= 32 &&
        r->output_is_block;
    return a;
}
lie_qwen_moe_host_dispatch lie_qwen_moe_host_dispatch_select(
    const lie_qwen_moe_host_request *r, lie_qwen_moe_host_admission a,
    uint32_t tile_rows, uint32_t tiles64, uint32_t down_tiles) {
    lie_qwen_moe_host_dispatch d = {0};
    if (!r) return d;
    d.wmma_experts = lie_qwen_expert_matrix_rows(r->prefill, r->tokens) &&
        (r->gate.storage_type == LIE_GGUF_Q4_K ||
         r->gate.storage_type == LIE_GGUF_Q5_K) &&
        r->up.storage_type == r->gate.storage_type &&
        (r->down.storage_type == LIE_GGUF_Q5_1 ||
         r->down.storage_type == LIE_GGUF_Q8_0) &&
        r->hidden_size % 256 == 0 && r->expert_ff % 64 == 0;
    d.pair_map = r->tokens >= 1024 && tile_rows == 48;
    d.wide_down = (r->down.storage_type == LIE_GGUF_Q5_1 ||
                   r->down.storage_type == LIE_GGUF_Q8_0) &&
        tile_rows == 48 && tiles64 != 0 && tiles64 * 4 <= down_tiles * 3;
    d.generic_q2_down = lie_qwen_expert_matrix_rows(r->prefill, r->tokens) &&
        r->down.storage_type == LIE_GGUF_Q2_K && r->expert_ff == 640 &&
        r->down.k == 768;
    if (d.wmma_experts || a.compact_down)
        d.epilogue = LIE_QWEN_MOE_EPILOGUE_F16;
    else if (a.iq2_wmma && !r->wide_mixer && r->tokens >= 16 &&
             r->hc_count == 4 && r->used > 0 && r->used <= 32 &&
             r->output_is_block)
        d.epilogue = LIE_QWEN_MOE_EPILOGUE_F32_PENDING;
    else if (lie_qwen_matrix_rows(r->prefill, r->tokens))
        d.epilogue = LIE_QWEN_MOE_EPILOGUE_VEC4;
    return d;
}
static bool wide_down_shape(const lie_qwen_moe_host_request *r) {
    return r && r->prefill && r->tokens >= 1024 && r->hidden_size == 2560 &&
        r->expert_ff == 640 && r->used == 10 &&
        r->gate.k == 2560 && r->gate.m == 640 && r->gate.experts == 512 &&
        r->up.k == 2560 && r->up.m == 640 && r->up.experts == 512 &&
        r->down.k == 640 && r->down.m == 2560 && r->down.experts == 512;
}
static bool mxfp4_wide_formats(const lie_qwen_moe_host_request *r) {
    return r->gate.storage_type == LIE_GGUF_Q4_K && r->up.storage_type == LIE_GGUF_Q4_K &&
           r->down.storage_type == LIE_GGUF_MXFP4;
}
bool lie_qwen_moe_q4_wide_down_eligible(const lie_qwen_moe_host_request *r,
    lie_qwen_moe_host_dispatch dispatch, uint32_t pair_rows, uint32_t pair_tiles) {
    return wide_down_shape(r) && dispatch.pair_map && pair_tiles &&
        dispatch.wmma_experts && pair_rows == 128 &&
        (r->down.storage_type == LIE_GGUF_Q5_1 || r->down.storage_type == LIE_GGUF_Q8_0);
}
bool lie_qwen_moe_mxfp4_wide_down_eligible(const lie_qwen_moe_host_request *r,
    lie_qwen_moe_host_dispatch dispatch, uint32_t pair_rows, uint32_t pair_tiles) {
    return wide_down_shape(r) && dispatch.pair_map && pair_tiles &&
        (pair_rows == 64 || pair_rows == 128) && mxfp4_wide_formats(r) &&
        dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_VEC4;
}
bool lie_qwen_moe_mxfp4_mixed_prefill_eligible(const lie_qwen_moe_host_request *r) {
    return wide_down_shape(r) && r->tokens == 2048 && mxfp4_wide_formats(r);
}

lie_qwen_q4_prefill_plan lie_qwen_q4_prefill_plan_resolve(bool recovered_default,
    const lie_qwen_q4_prefill_overrides *overrides) {
    if (!overrides || !(overrides->defer_residual || overrides->wide_down ||
                        overrides->mixed_tiles || overrides->wide_pair || overrides->fused_gdn))
        return (lie_qwen_q4_prefill_plan){recovered_default, recovered_default,
            recovered_default, recovered_default, recovered_default};
    return (lie_qwen_q4_prefill_plan){
        lie_kernel_variant_enabled(false, overrides->defer_residual),
        lie_kernel_variant_enabled(false, overrides->wide_down),
        lie_kernel_variant_enabled(false, overrides->mixed_tiles),
        lie_kernel_variant_enabled(false, overrides->wide_pair),
        lie_kernel_variant_enabled(false, overrides->fused_gdn)
    };
}

bool lie_qwen_q4_prefill_qualified_chunk(uint32_t prefix_tokens, uint32_t chunk_tokens,
    uint32_t context_capacity) {
    return lie_qwen_q4_prefill_chunk_selected(prefix_tokens, chunk_tokens, context_capacity, false);
}

bool lie_qwen_q4_prefill_chunk_selected(uint32_t prefix_tokens, uint32_t chunk_tokens,
    uint32_t context_capacity, bool extended) {
    if (context_capacity == 4096)
        return prefix_tokens == 0 && chunk_tokens == 2048;
    return context_capacity == 262273 && lie_qwen_moe_q4_mixed_gate_prefix(
        prefix_tokens, chunk_tokens, context_capacity, true, extended ? 20480 : 8192);
}

uint32_t lie_qwen_moe_q4_mixed_gate_limit(const char *override) {
    return lie_kernel_variant_enabled(true, override) ? 262144 : 8192;
}

bool lie_qwen_moe_q4_mixed_gate_prefix(uint32_t prefix_tokens, uint32_t chunk_tokens,
    uint32_t context_capacity, bool continued, uint32_t frontier_limit) {
    if (chunk_tokens != 2048 || prefix_tokens % 2048 != 0 ||
        context_capacity < prefix_tokens || context_capacity - prefix_tokens < chunk_tokens)
        return false;
    return prefix_tokens == 0 || (continued && prefix_tokens < frontier_limit);
}

static uint32_t block(uint32_t t) {
    switch (t) {
    case LIE_GGUF_Q5_1:
    case LIE_GGUF_Q8_0:
    case LIE_GGUF_MXFP4:
        return 32;
    case LIE_GGUF_Q4_K:
    case LIE_GGUF_Q5_K:
    case LIE_GGUF_Q2_K:
    case LIE_GGUF_IQ2_XXS:
        return 256;
    default:
        return 0;
    }
}
static bool gated_type(uint32_t t) {
    return t == LIE_GGUF_Q4_K || t == LIE_GGUF_Q5_K || t == LIE_GGUF_Q8_0 || t == LIE_GGUF_IQ2_XXS;
}
static bool groups(uint32_t tokens, uint32_t used, bool gated, size_t *bytes) {
    if (!gated || tokens <= 1) {
        *bytes = 0;
        return true;
    }
    if ((uint64_t)tokens * used > SIZE_MAX)
        return false;
    size_t slots = (size_t)tokens * used;
    size_t each = tokens > 8 ? sizeof(lie_qwen_moe_batch_group) : (tokens + 1u) * sizeof(int32_t);
    size_t extra = tokens > 8 ? sizeof(int32_t) : 0;
    if (slots > (SIZE_MAX - extra) / each)
        return false;
    *bytes = slots * each + extra;
    return true;
}
static void step(lie_qwen_moe_vector_plan *p, lie_qwen_moe_vector_operation op, uint32_t x,
                 uint32_t y, uint32_t z, uint32_t bx, uint32_t by) {
    p->steps[p->count++] = (lie_qwen_moe_vector_step){op, {x, y, z, bx * by}, bx, by};
}
bool lie_qwen_moe_vector_plan_make(const lie_qwen_moe_vector_shape *s,
                                   lie_qwen_moe_vector_plan *out) {
    if (!s || !out)
        return false;
    uint32_t qk = block(s->storage_type);
    if (!qk || !s->k || s->k > INT32_MAX || s->k % qk || !s->m || s->m > INT32_MAX - 7u ||
        !s->tokens || !s->used || s->input_stride < s->k / 32 || s->input_stride > INT32_MAX ||
        (uint64_t)s->tokens * s->used > INT32_MAX / s->m ||
        (uint64_t)s->m * (s->k / qk) > INT32_MAX)
        return false;
    lie_qwen_moe_vector_plan p = {0};
    p.row_group = 2;
    p.row_stride = s->k / qk;
    p.output_stride = s->m * s->used;
    p.expert_stride = s->m * p.row_stride;
    if (!groups(s->tokens, s->used, s->gated, &p.group_bytes))
        return false;
    if (s->fixed_q2_down) {
        if (s->gated || s->storage_type != LIE_GGUF_Q2_K || s->k != 768 || s->m != 2560 ||
            (s->tokens > 80 && s->tokens != 160) || s->tokens % 10 != 0 || s->used != 1 || s->input_stride != 32)
            return false;
        p.row_group = 4;
        step(&p, LIE_QWEN_MOE_FIXED_Q2_DOWN, 640, 1, (s->tokens + 7) / 8, 32, 8);
        *out = p;
        return true;
    }
    if (!s->gated) {
        if (s->k == 640 && s->used == 1 && s->tokens > 1) {
            if (s->storage_type == LIE_GGUF_Q5_1)
                p.row_group = s->tokens > 20 ? 8 : 4;
            else if (s->storage_type == LIE_GGUF_Q8_0)
                p.row_group = 4;
        }
        uint32_t max = s->storage_type == LIE_GGUF_Q4_K || s->storage_type == LIE_GGUF_Q5_K ? 4 : 8;
        uint32_t bt = s->tokens < max ? s->tokens : max;
        step(&p, LIE_QWEN_MOE_VECTOR, (s->m + p.row_group - 1) / p.row_group, s->used,
             (s->tokens + bt - 1) / bt, 32, bt);
    } else {
        if (!gated_type(s->storage_type) || s->used > 32 ||
            s->tokens > (s->storage_type == LIE_GGUF_Q4_K ? 64u : 8u))
            return false;
        if (s->tokens == 1)
            step(&p, LIE_QWEN_MOE_VECTOR, (s->m + 1) / 2, s->used, 1, 32, 2);
        else if (s->tokens <= 8) {
            step(&p, LIE_QWEN_MOE_GROUP_SLOTS, (s->tokens * s->used + 127) / 128, 1, 1, 128, 1);
            step(&p, LIE_QWEN_MOE_GROUPED, (s->m + 1) / 2, s->tokens * s->used, 1, 64, 1);
            if (s->storage_type == LIE_GGUF_Q4_K && s->tokens >= 3)
                step(&p, LIE_QWEN_MOE_GROUPED_SINGLE, (s->m + 1) / 2, s->tokens * s->used, 1, 64,
                     1);
        } else {
            p.wave64 = true;
            step(&p, LIE_QWEN_MOE_GROUP_BATCH, (s->tokens * s->used + 127) / 128, 1, 1, 128, 1);
            step(&p, LIE_QWEN_MOE_BATCH_WAVE64, (s->m + 1) / 2, 32, 1, 64, 1);
            step(&p, LIE_QWEN_MOE_BATCH_SINGLE_WAVE64, (s->m + 1) / 2, 32, 1, 64, 1);
        }
    }
    *out = p;
    return true;
}
bool lie_qwen_moe_q4_gate_one_plan_make(const lie_qwen_moe_vector_shape *s, uint32_t experts,
                                       lie_qwen_moe_vector_plan *out) {
    lie_qwen_moe_vector_plan p;
    if (!s || !out || !s->gated || s->fixed_q2_down || s->storage_type != LIE_GGUF_Q4_K ||
        s->k != 2560 || s->m != 640 || s->tokens != 16 || s->used != 10 ||
        s->input_stride != 80 || experts != 512 || !lie_qwen_moe_vector_plan_make(s, &p) ||
        !p.wave64 || p.count != 3 || p.steps[0].operation != LIE_QWEN_MOE_GROUP_BATCH ||
        p.steps[1].operation != LIE_QWEN_MOE_BATCH_WAVE64 ||
        p.steps[2].operation != LIE_QWEN_MOE_BATCH_SINGLE_WAVE64)
        return false;
    p.steps[1].operation = LIE_QWEN_MOE_BATCH_ALL_WAVE64;
    p.steps[2] = (lie_qwen_moe_vector_step){0};
    p.count = 2;
    *out = p;
    return true;
}

static bool mxfp4_rows4_plan(const lie_qwen_moe_vector_shape *s,
                            lie_qwen_moe_vector_plan *out) {
    if (!out || s->storage_type != LIE_GGUF_MXFP4 || s->gated || s->fixed_q2_down ||
        s->k != LIE_QWEN_MXFP4_DOWN_K || s->m != LIE_QWEN_MXFP4_DOWN_M ||
        s->used != 1 || s->input_stride != 32)
        return false;
    lie_qwen_moe_vector_plan plan;
    if (!lie_qwen_moe_vector_plan_make(s, &plan))
        return false;
    plan.row_group = 4;
    plan.steps[0].grid.x = s->m / plan.row_group;
    *out = plan;
    return true;
}

bool lie_qwen_moe_mxfp4_prefill_rows4_plan_make(const lie_qwen_moe_vector_shape *s,
                                               lie_qwen_moe_vector_plan *out) {
    return s && s->tokens == 2048u * 10u && mxfp4_rows4_plan(s, out);
}

bool lie_qwen_moe_mxfp4_decode_rows4_plan_make(const lie_qwen_moe_vector_shape *s,
                                              lie_qwen_moe_vector_plan *out) {
    if (!s || s->tokens % 10u != 0)
        return false;
    const uint32_t rows = s->tokens / 10u;
    return ((rows >= 9u && rows <= 16u) || rows == 22u || rows == 23u) &&
        mxfp4_rows4_plan(s, out);
}

bool lie_qwen_moe_mxfp4_plane128_plan_make(const lie_qwen_moe_vector_shape *s,
    uint32_t experts, size_t weight_bytes, lie_qwen_moe_vector_plan *out) {
    if (!s || !out || s->storage_type != LIE_GGUF_MXFP4 || s->gated || s->fixed_q2_down ||
        s->m != LIE_QWEN_MXFP4_DOWN_M || s->k != LIE_QWEN_MXFP4_DOWN_K ||
        experts != LIE_QWEN_MXFP4_DOWN_EXPERTS || weight_bytes != LIE_QWEN_MXFP4_DOWN_BYTES ||
        s->used != 1 || s->input_stride != 32)
        return false;
    lie_qwen_moe_vector_plan plan;
    if (!lie_qwen_moe_vector_plan_make(s, &plan))
        return false;
    plan.row_group = 4;
    plan.steps[0].grid.x = s->m / plan.row_group;
    *out = plan;
    return true;
}

bool lie_qwen_moe_iq2_fragment_plan_make(const lie_qwen_moe_vector_shape *s,
                                          lie_qwen_moe_vector_plan *out) {
    lie_qwen_moe_vector_plan p;
    if (!s || !out || !s->gated || s->fixed_q2_down || s->storage_type != LIE_GGUF_IQ2_XXS ||
        s->k != 2560 || s->m != 640 || s->used != 10 || s->tokens < 2 || s->tokens > 8 ||
        !lie_qwen_moe_vector_plan_make(s, &p) || p.count != 2 ||
        p.steps[1].operation != LIE_QWEN_MOE_GROUPED)
        return false;
    p.steps[1].operation = LIE_QWEN_MOE_IQ2_FRAGMENT;
    *out = p;
    return true;
}

static bool moe_scratch_size(uint32_t k, uint32_t tokens, uint32_t used, bool gated,
                             lie_qwen_moe_scratch_plan *out) {
    lie_qwen_moe_scratch_plan p = {0};
    p.padded_k = (k + 511) / 512 * 512;
    if ((uint64_t)tokens * (p.padded_k / 32) > SIZE_MAX / 36 ||
        !groups(tokens, used, gated, &p.group_bytes))
        return false;
    p.q8_bytes = (size_t)tokens * (p.padded_k / 32) * 36;
    if (p.group_bytes > SIZE_MAX - p.q8_bytes)
        return false;
    p.total_bytes = p.q8_bytes + p.group_bytes;
    *out = p;
    return true;
}

bool lie_qwen_moe_scratch_plan_make(uint32_t storage, uint32_t k, uint32_t input_k, uint32_t tokens,
                                    uint32_t experts, uint32_t used, bool gated,
                                    lie_qwen_moe_scratch_plan *out) {
    uint32_t qk = block(storage);
    if (!out || !qk || !k || k % qk || k > INT32_MAX - 511u || !tokens || !experts || !used ||
        used > experts)
        return false;
    if (!input_k)
        input_k = k;
    if (input_k > k || input_k % 32)
        return false;
    if (gated &&
        (!gated_type(storage) || used > 32 || tokens > (storage == LIE_GGUF_Q4_K ? 64u : 8u)))
        return false;
    return moe_scratch_size(k, tokens, used, gated, out);
}

bool lie_qwen_moe_iq2_cohort_plan_make(const lie_qwen_gated_experts_request *r,
                                     lie_qwen_iq2_cohort_plan *out) {
    if (!r || !out || r->prefill || r->tokens < 9 || r->tokens > 24 || r->used != 10 ||
        r->gate.storage_type != LIE_GGUF_IQ2_XXS || r->up.storage_type != LIE_GGUF_IQ2_XXS ||
        r->gate.k != 2560 || r->up.k != 2560 || r->gate.m != 640 || r->up.m != 640 ||
        r->gate.experts != 512 || r->up.experts != 512)
        return false;
    const uint32_t slots = r->tokens * r->used;
    lie_qwen_iq2_cohort_plan plan = {
        .grouping = {(slots + 127) / 128, 1, 1, 128},
        .gate = {r->gate.m / 2, slots, 1, 64},
    };
    if (!moe_scratch_size(r->gate.k, r->tokens, r->used, true, &plan.scratch))
        return false;
    *out = plan;
    return true;
}

bool lie_qwen_moe_batch_wave64_plan_make(uint32_t k, uint32_t rows, uint32_t used,
                                         uint32_t input_stride, lie_qwen_moe_vector_plan *out) {
    if (!out || !k || k > INT32_MAX || k % 256 || !rows || rows > INT32_MAX - 1u || !used ||
        used > 32 || input_stride < k / 32 || input_stride > INT32_MAX ||
        (uint64_t)rows * used > INT32_MAX || (uint64_t)rows * (k / 256) > INT32_MAX)
        return false;
    lie_qwen_moe_vector_plan p = {0};
    p.row_group = 2;
    p.row_stride = k / 256;
    p.output_stride = rows * used;
    p.expert_stride = rows * p.row_stride;
    p.wave64 = true;
    step(&p, LIE_QWEN_MOE_BATCH_WAVE64, (rows + 1) / 2, 32, 1, 64, 1);
    step(&p, LIE_QWEN_MOE_BATCH_SINGLE_WAVE64, (rows + 1) / 2, 32, 1, 64, 1);
    *out = p;
    return true;
}
