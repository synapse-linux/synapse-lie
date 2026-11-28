/* SPDX-License-Identifier: MIT */
#include "lie/qwen_routed.h"
#include "lie/gguf.h"
#include <limits.h>

bool lie_qwen_routed_plan_make(const lie_qwen_routed_request *r, lie_qwen_routed_plan *out) {
    if (!r || !out || !r->m || !r->k || !r->tiles || r->m > INT32_MAX - 255u ||
        r->k > INT32_MAX - 255u)
        return false;
    bool iq2 = r->operation == LIE_QWEN_ROUTED_IQ2_PAIR;
    bool pair = iq2 || r->operation == LIE_QWEN_ROUTED_F16_PAIR;
    uint32_t bn = r->tile_rows;
    bool query = false;
    switch (r->operation) {
    case LIE_QWEN_ROUTED_IQ2_PAIR:
        if (r->storage_type != LIE_GGUF_IQ2_XXS || r->k % 256 ||
            (bn != 16 && bn != 48 && bn != 64 && bn != 128))
            return false;
        break;
    case LIE_QWEN_ROUTED_Q2:
    case LIE_QWEN_ROUTED_Q2_SCALED:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS:
        if (r->storage_type != LIE_GGUF_Q2_K || r->k != 640 || (bn != 16 && bn != 48 && bn != 64))
            return false;
        if ((r->operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4 ||
             r->operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE ||
             r->operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS) &&
            (r->m != 2560 || bn != 48))
            return false;
        query = r->operation != LIE_QWEN_ROUTED_Q2;
        if (query && r->packed)
            return false;
        break;
    case LIE_QWEN_ROUTED_F16_WIDE_DOWN:
        if (bn != 128 || r->packed || r->m != 2560 || r->k != 640 ||
            (r->storage_type != LIE_GGUF_Q5_1 && r->storage_type != LIE_GGUF_Q8_0))
            return false;
        query = true;
        break;
    case LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN:
    case LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN:
        if ((bn != 64 && bn != 128) || r->packed || r->m != 2560 || r->k != 640 ||
            r->storage_type != LIE_GGUF_MXFP4)
            return false;
        query = true;
        break;
    case LIE_QWEN_ROUTED_F16: {
        size_t elems =
            r->storage_type == LIE_GGUF_Q4_K || r->storage_type == LIE_GGUF_Q5_K ? 256 : 64;
        if (r->packed || r->k % elems || (bn != 16 && bn != 48 && bn != 64))
            return false;
        switch (r->storage_type) {
        case LIE_GGUF_Q4_K:
        case LIE_GGUF_Q5_K:
            if (bn > 48)
                return false;
            break;
        case LIE_GGUF_Q5_1:
        case LIE_GGUF_Q8_0:
            break;
        default:
            return false;
        }
        break;
    }
    case LIE_QWEN_ROUTED_F16_PAIR:
        if (r->packed || r->k % 256 || (bn != 64 && bn != 128) ||
            (r->storage_type != LIE_GGUF_Q4_K && r->storage_type != LIE_GGUF_Q5_K))
            return false;
        break;
    default:
        return false;
    }
    size_t width = pair ? 64 : 128;
    lie_qwen_routed_plan p = {0};
    p.grid = (lie_qwen_launch_grid){(uint32_t)((r->m + width - 1) / width), r->tiles, 1, 256};
    p.tile_rows = bn;
    p.fixed_iq2_bounds =
        iq2 && !r->packed && (bn == 64 || bn == 128) && r->m == 640 && r->k == 2560;
    p.last_error_query = query;
    *out = p;
    return true;
}
bool lie_qwen_routed_mixed_pair_plan_make(const lie_qwen_routed_request *r,
                                         lie_qwen_routed_plan *out) {
    return r && r->operation == LIE_QWEN_ROUTED_F16_PAIR && r->storage_type == LIE_GGUF_Q4_K &&
           r->m == 640 && r->k == 2560 && r->tile_rows == 128 &&
           lie_qwen_routed_plan_make(r, out);
}
bool lie_qwen_routed_q2_down_diagnostic_eligible(const lie_qwen_routed_request *r) {
    lie_qwen_routed_plan p;
    return r && r->operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF &&
           r->m == 2560 && r->tile_rows == 48 && lie_qwen_routed_plan_make(r, &p);
}
bool lie_qwen_routed_pair_load_eligible(const lie_qwen_routed_request *r) {
    return lie_qwen_routed_q2_down_diagnostic_eligible(r);
}
bool lie_qwen_routed_fixed_surface_eligible(const lie_qwen_routed_request *r,
                                            uint32_t rows, bool ordinary_prefill) {
    return lie_qwen_routed_live_act_eligible(r, rows, ordinary_prefill);
}
bool lie_qwen_routed_live_act_eligible(const lie_qwen_routed_request *r,
                                      uint32_t rows, bool ordinary_prefill) {
    return ordinary_prefill && rows == 2048 &&
           lie_qwen_routed_q2_down_diagnostic_eligible(r);
}
bool lie_qwen_routed_code_global32_eligible(const lie_qwen_routed_request *r,
                                          uint32_t rows, bool ordinary_prefill) {
    return lie_qwen_routed_live_act_eligible(r, rows, ordinary_prefill);
}
bool lie_qwen_routed_iq2_halfwave_eligible(const lie_qwen_routed_request *r) {
    lie_qwen_routed_plan p;
    return r && r->operation == LIE_QWEN_ROUTED_IQ2_PAIR &&
           r->tile_rows == 128 && lie_qwen_routed_plan_make(r, &p) &&
           p.fixed_iq2_bounds;
}
bool lie_qwen_routed_bindings_valid(const lie_qwen_routed_request *r,
                                    const lie_qwen_routed_bindings *b) {
    if (!r || !b || !b->weights || !b->input || !b->tiles || !b->bounds || !b->rows_in ||
        !b->rows_out)
        return false;
    switch (r->operation) {
    case LIE_QWEN_ROUTED_IQ2_PAIR:
        return b->up && b->output;
    case LIE_QWEN_ROUTED_Q2:
        return b->output != NULL;
    case LIE_QWEN_ROUTED_Q2_SCALED:
        return b->inverse && b->output;
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS:
        return b->inverse && b->output_half;
    case LIE_QWEN_ROUTED_F16:
        return (b->output == NULL) != (b->output_half == NULL);
    case LIE_QWEN_ROUTED_F16_WIDE_DOWN:
        return !b->swiglu_gate && !b->output && b->output_half;
    case LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN:
    case LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN:
        return !b->swiglu_gate && b->output && !b->output_half;
    case LIE_QWEN_ROUTED_F16_PAIR:
        return b->up && b->output_half;
    default:
        return false;
    }
}
size_t lie_qwen_routed_compact_rows(size_t slots, size_t experts) {
    if (experts > (SIZE_MAX - slots) / 15)
        return 0;
    return slots + experts * 15;
}
bool lie_qwen_routed_compact_plan_make(uint32_t rows, uint32_t used, uint32_t experts,
                                       lie_qwen_routed_compact_plan *out) {
    if (!out || !rows || !used || !experts || experts > 1024)
        return false;
    size_t slots = (size_t)rows * used, count = lie_qwen_routed_compact_rows(slots, experts);
    if (slots > INT32_MAX || count > INT32_MAX || !count || count > SIZE_MAX / sizeof(int32_t))
        return false;
    lie_qwen_routed_compact_plan p = {{1, 1, 1, 1024},
                                      {(uint32_t)((slots + 255) / 256), 1, 1, 256},
                                      slots,
                                      count,
                                      count * sizeof(int32_t)};
    *out = p;
    return true;
}
bool lie_qwen_routed_scaled_pack_plan(uint32_t rows, uint32_t cols, lie_qwen_launch_grid *out) {
    if (!out || !rows || cols != 640 || SIZE_MAX / (size_t)rows < 640 * sizeof(float))
        return false;
    *out = (lie_qwen_launch_grid){(rows - 1) / 8 + 1, 1, 1, 256};
    return true;
}
