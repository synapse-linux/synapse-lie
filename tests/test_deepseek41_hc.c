/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_hc.h"
#include "deepseek41_hc_math.h"
#include <assert.h>

static void split_values(void) {
    const float scales[] = {1.0f, 1.5f, 1.0f};
    float mix[24] = {0}, bias[24] = {0}, split[24];
    lie_deepseek41_hc_split_values(split, mix, scales, bias);
    for (uint32_t i = 0; i < 4u; ++i) {
        assert(split[i] == 0.5f + LIE_DEEPSEEK41_HC_EPSILON);
        assert(split[4u + i] == 1.0f);
    }
    for (uint32_t i = 8; i < 24u; ++i)
        assert(fabsf(split[i] - 0.25f) < 1.0e-6f);

    mix[1] = 200.0f;
    mix[5] = -100.0f;
    for (uint32_t row = 0; row < 4u; ++row)
        for (uint32_t col = 0; col < 4u; ++col)
            bias[8u + row * 4u + col] = row == col ? 60.0f : -60.0f;
    lie_deepseek41_hc_split_values(split, mix, scales, bias);
    assert(split[1] == 1.0f + LIE_DEEPSEEK41_HC_EPSILON);
    assert(split[5] == 0.0f);
    for (uint32_t col = 0; col < 4u; ++col) {
        float sum = 0.0f;
        for (uint32_t row = 0; row < 4u; ++row) {
            const float p = split[8u + row * 4u + col];
            assert(row == col ? p > 0.999f : p < 0.0001f);
            sum += p;
        }
        assert(fabsf(sum - 1.0f) < 2.0e-6f);
    }
}

static void plans(void) {
    static float residual[2u * 4u * 5120u], normalized[2u * 4u * 5120u];
    static float out[2u * 4u * 5120u], flat[2u * 5120u], add[2u * 5120u];
    static float mix[2u * 24u], split[2u * 24u], prior[2u * 24u], scales[3], bias[24];
    static uint16_t weights[4u * 5120u * 24u];
    lie_deepseek41_hc_prepare_buffers b = {
        {residual, sizeof(residual)}, {prior, sizeof(prior)}, {normalized, sizeof(normalized)},
        {mix, sizeof(mix)}, {split, sizeof(split)}, {flat, sizeof(flat)},
        {{weights, sizeof(weights)}, {scales, sizeof(scales)}, {bias, sizeof(bias)}}
    };
    lie_deepseek41_hc_prepare_request r = {2u, LIE_DEEPSEEK41_HC_SPLIT};
    lie_deepseek41_hc_prepare_plan p;
    assert(lie_deepseek41_hc_prepare_bind(&r, &b, &p));
    assert(p.previous_bytes == sizeof(prior) && p.previous_stride == 24u);
    assert(p.flat_bytes == sizeof(flat) && p.residual_bytes == sizeof(residual));
    assert(p.collapse.x == 40u && p.split.x == 1u);
    b.prior = b.split;
    assert(!lie_deepseek41_hc_prepare_bind(&r, &b, &p));
    r.previous = LIE_DEEPSEEK41_HC_INITIAL;
    b.prior = (lie_deepseek41_device_span){0};
    assert(lie_deepseek41_hc_prepare_bind(&r, &b, &p));
    assert(!p.previous_bytes && !p.previous_stride);
    r.previous = LIE_DEEPSEEK41_HC_PRE_ONLY;
    b.prior = (lie_deepseek41_device_span){prior, sizeof(prior)};
    assert(lie_deepseek41_hc_prepare_bind(&r, &b, &p));
    assert(p.previous_stride == 4u && p.previous_bytes == 8u * sizeof(float));

    lie_deepseek41_hc_expand_request request = {.rows = 2u, .add = true, .round_sum = true};
    lie_deepseek41_hc_expand_buffers expand = {
        {residual, sizeof(residual)}, {split, sizeof(split)}, {flat, sizeof(flat)},
        {add, sizeof(add)}, {out, sizeof(out)}
    };
    lie_gpu_launch_grid grid;
    assert(lie_deepseek41_hc_expand_bind(&request, &expand, &grid));
    assert(grid.x == 40u);
    expand.output = expand.residual;
    assert(!lie_deepseek41_hc_expand_bind(&request, &expand, &grid));
    request.add = false;
    assert(!lie_deepseek41_hc_expand_bind(&request, &expand, &grid));
}

int main(void) {
    split_values();
    plans();
    return 0;
}
