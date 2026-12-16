/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ssm_component.h"
#include "lie/gguf.h"
#include "lie/qwen_ssm_q8_address.h"

static bool disjoint(const void *const *pointers, const size_t *bytes, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const uintptr_t a = (uintptr_t)pointers[i];
        if (!a || bytes[i] > UINTPTR_MAX - a)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const uintptr_t b = (uintptr_t)pointers[j];
            if (a < b + bytes[j] && b < a + bytes[i])
                return false;
        }
    }
    return true;
}

bool lie_qwen_ssm_prefill_component_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!qualified || tile128 || !out || sizeof(uintptr_t)!=8 || rows!=2048 ||
        m!=16384 || k!=2560 || channels!=10240 || taps!=4 ||
        !lie_qwen_f16_ssm_variant_plan_make(false,rows,m,k,&p) ||
        !lie_qwen_f16_ssm_buffer_select(&p,rows,weights,true) ||
        !lie_ssm_q8_io_aligned(input,coefficients,history,qkv,convolved))return false;
    const void *ptrs[]={weights,input,coefficients,history,qkv,convolved};
    const size_t bytes[]={LIE_SSM_Q8_BYTES,(size_t)rows*k*2,
        (size_t)channels*taps*4,(size_t)channels*3*4,
        (size_t)rows*m*4,(size_t)rows*channels*4};
    if (!disjoint(ptrs, bytes, sizeof(ptrs) / sizeof(ptrs[0])))
        return false;
    *out=p;return true;
}

bool lie_qwen_ssm_lds_layout_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!out || !lie_qwen_ssm_prefill_component_plan(qualified,tile128,weights,
            input,coefficients,history,qkv,convolved,rows,m,k,channels,taps,&p))
        return false;
    p.route=LIE_QWEN_F16_CONV_LDS_COLOUR;
    *out=p;return true;
}

bool lie_qwen_ssm_grid4_fixed_plan(bool qualified,bool tile128,const void *weights,
    const void *input,const float *coefficients,const float *history,
    const float *qkv,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!out || !lie_qwen_ssm_prefill_component_plan(qualified,tile128,weights,
            input,coefficients,history,qkv,convolved,rows,m,k,channels,taps,&p))
        return false;
    p.route=LIE_QWEN_F16_CONV_GRID4_FIXED;
    *out=p;return true;
}

static bool q2_first_chunk(bool selected_c1, bool q2_prompt, uint32_t start, uint32_t rows) {
    return selected_c1 && q2_prompt && !start && rows == 2048;
}

bool lie_qwen_ssm_q2_native_chunk(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity) {
    return capacity == 4096 && q2_first_chunk(selected_c1, q2_prompt, start, rows);
}

bool lie_qwen_ssm_q2_panel_scope(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity, uint32_t deferred_rows) {
    return lie_qwen_ssm_q2_panel_dispatch(selected_c1, q2_prompt, start, rows,
        capacity, deferred_rows, false);
}

bool lie_qwen_ssm_q2_panel_dispatch(bool selected_c1, bool q2_prompt,
    uint32_t start, uint32_t rows, uint32_t capacity, uint32_t deferred_rows,
    bool release_panel) {
    return deferred_rows == rows && q2_first_chunk(selected_c1, q2_prompt, start, rows) &&
           (capacity == 4096 || (release_panel && capacity == 262273));
}

bool lie_qwen_ssm_packed_input_select(bool ordinary_prefill,
    uint32_t rows, uint32_t channels, uint32_t taps,
    uint32_t ssm_type, uint32_t ssm_m, uint32_t ssm_k,
    uint32_t alpha_type, uint32_t alpha_m, uint32_t alpha_k) {
    return ordinary_prefill && rows == 2048 && channels == 10240 && taps == 4 &&
        ssm_type == LIE_GGUF_Q8_0 && ssm_m == 16384 && ssm_k == 2560 &&
        alpha_type == LIE_GGUF_F16 && alpha_m == 96 && alpha_k == 2560;
}

bool lie_qwen_ssm_packed_plan(const lie_qwen_ssm_packed_binding *binding,
    lie_qwen_f16_projection_plan *ssm, lie_qwen_f16_projection_plan *alpha) {
    lie_qwen_f16_projection_plan ssm_plan, alpha_plan;
    if (!binding || !ssm || !alpha || ssm == alpha ||
        !lie_qwen_ssm_grid4_fixed_plan(true, false, binding->weights,
            binding->packed_input, binding->coefficients, binding->history,
            binding->qkv, binding->convolved, 2048, 16384, 2560, 10240, 4, &ssm_plan) ||
        !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_HALF, 2048, 96, 2560, &alpha_plan) ||
        (((uintptr_t)binding->alpha_weights | (uintptr_t)binding->alpha_beta) & 15u))
        return false;
    const void *ptrs[] = {binding->weights, binding->packed_input, binding->coefficients,
        binding->history, binding->qkv, binding->convolved, binding->alpha_weights,
        binding->alpha_beta};
    const size_t bytes[] = {LIE_SSM_Q8_BYTES, 2048u * 2560u * 2u, 10240u * 4u * 4u,
        10240u * 3u * 4u, 2048u * 16384u * 4u, 2048u * 10240u * 4u, 96u * 2560u * 2u,
        2048u * 96u * 4u};
    if (!disjoint(ptrs, bytes, sizeof(ptrs) / sizeof(ptrs[0])))
        return false;
    *ssm = ssm_plan;
    *alpha = alpha_plan;
    return true;
}
