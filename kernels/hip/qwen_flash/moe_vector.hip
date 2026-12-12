// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_moe_vector.h"
#include "moe_vector.hpp"
#include "moe_batch_dispatch.hpp"
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
#include <cstdlib>
#include <cstring>
#endif
namespace {
using namespace lie::qwen_hip::moe_vector;
template <int Tokens = 2>
void iq2_fragment(const lie_qwen_moe_vector_shape &s, const lie_qwen_moe_vector_step &step,
                  const void *gate, const void *up, const void *input, const int32_t *groups,
                  float *out, hipStream_t stream) {
    if (s.tokens == Tokens) {
        hipLaunchKernelGGL((mul_mat_vec_iq2_fragment_grouped<Tokens>),
                           dim3(step.grid.x, step.grid.y, step.grid.z),
                           dim3(step.block_x, step.block_y), 0, stream,
                           gate, up, static_cast<const block_q8_1 *>(input), groups, out,
                           int(s.k), int(s.m), int(s.used), int(s.input_stride));
    } else if constexpr (Tokens < 8)
        iq2_fragment<Tokens + 1>(s, step, gate, up, input, groups, out, stream);
}
template <QuantType Type, int Rows, bool Gated = false>
void plain(const lie_qwen_moe_vector_shape &s, const lie_qwen_moe_vector_plan &p,
           const lie_qwen_moe_vector_step &step, const void *w, const void *up, const void *x,
           const int32_t *ids, float *out, hipStream_t stream) {
    const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
    hipLaunchKernelGGL((mul_mat_vec_q_moe<Type, Rows, Gated>), grid, block, 0, stream, w, x, ids,
                       out, s.k, s.m, p.row_stride, s.input_stride, p.output_stride,
                       p.expert_stride, s.m, s.tokens, s.used, up);
}
template <QuantType Type, int Tokens = 2>
void grouped(const lie_qwen_moe_vector_shape &s, const lie_qwen_moe_vector_step &step,
             const void *gate, const void *up, const void *input, const int32_t *groups, float *out,
             hipStream_t stream) {
    if (s.tokens == Tokens) {
        const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
        const auto run = [&]<bool Single, bool Ordered>() {
            hipLaunchKernelGGL((mul_mat_vec_moe_grouped<Type, Tokens, Single, Ordered>),
                               grid, block, 0, stream, gate, up,
                               static_cast<const block_q8_1 *>(input), groups, out,
                               int(s.k), int(s.m), int(s.used), int(s.input_stride));
        };
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
        if constexpr (Type == QuantType::Q4_K) {
            if (s.k == 2560 && s.m == 640 && s.used == 10) {
                if constexpr (Tokens >= 3) {
                    if (step.operation == LIE_QWEN_MOE_GROUPED_SINGLE) {
                        run.template operator()<true, true>();
                        return;
                    }
                }
                run.template operator()<false, true>();
                return;
            }
        }
#endif
        if (step.operation == LIE_QWEN_MOE_GROUPED_SINGLE) {
            if constexpr (Type == QuantType::Q4_K && Tokens >= 3)
                run.template operator()<true, false>();
        } else
            run.template operator()<false, false>();
    } else if constexpr (Tokens < 8)
        grouped<Type, Tokens + 1>(s, step, gate, up, input, groups, out, stream);
}
template <QuantType Type>
void launch(const lie_qwen_moe_vector_shape &s, const lie_qwen_moe_vector_plan &p,
            const lie_qwen_moe_vector_step &step, const void *w, const void *up, const void *x,
            const int32_t *ids, int32_t *groups, float *out, hipStream_t stream) {
    switch (step.operation) {
    case LIE_QWEN_MOE_VECTOR:
        if (s.gated) {
            if constexpr (Type == QuantType::Q4_K || Type == QuantType::Q5_K ||
                          Type == QuantType::Q8_0 || Type == QuantType::IQ2_XXS)
                plain<Type, 2, true>(s, p, step, w, up, x, ids, out, stream);
        } else {
            if constexpr (Type == QuantType::Q5_1) {
                if (p.row_group == 8)
                    plain<Type, 8>(s, p, step, w, nullptr, x, ids, out, stream);
                else if (p.row_group == 4)
                    plain<Type, 4>(s, p, step, w, nullptr, x, ids, out, stream);
                else
                    plain<Type, 2>(s, p, step, w, nullptr, x, ids, out, stream);
            } else if constexpr (Type == QuantType::Q8_0) {
                if (p.row_group == 4)
                    plain<Type, 4>(s, p, step, w, nullptr, x, ids, out, stream);
                else
                    plain<Type, 2>(s, p, step, w, nullptr, x, ids, out, stream);
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
            } else if constexpr (Type == QuantType::MXFP4) {
                if (p.row_group == 4)
                    plain<Type, 4>(s, p, step, w, nullptr, x, ids, out, stream);
                else
                    plain<Type, 2>(s, p, step, w, nullptr, x, ids, out, stream);
#endif
            } else
                plain<Type, 2>(s, p, step, w, nullptr, x, ids, out, stream);
        }
        break;
    case LIE_QWEN_MOE_GROUPED:
    case LIE_QWEN_MOE_GROUPED_SINGLE:
        if constexpr (Type == QuantType::Q4_K || Type == QuantType::Q5_K ||
                      Type == QuantType::Q8_0 || Type == QuantType::IQ2_XXS)
            grouped<Type>(s, step, w, up, x, groups, out, stream);
        break;
    case LIE_QWEN_MOE_FIXED_Q2_DOWN:
        if constexpr (Type == QuantType::Q2_K) {
            hipLaunchKernelGGL(
                (Q2DownRowsKernel<QuantType::Q2_K, 4>), dim3(step.grid.x, step.grid.y, step.grid.z),
                dim3(step.block_x, step.block_y), 0, stream, w, x, ids, out, s.k, s.m, p.row_stride,
                s.input_stride, p.output_stride, p.expert_stride, s.m, s.tokens, s.used);
        }
        break;
    default:
        break;
    }
}
} // namespace
extern "C" bool lie_hip_qwen_moe_mxfp4_decode_rows4(const lie_qwen_moe_vector_shape *s,
    const void *weights, const void *input, const int32_t *ids, float *out, void *opaque) {
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
    lie_qwen_moe_vector_plan plan;
    if (!weights || !input || !ids || !out ||
        !lie_qwen_moe_mxfp4_decode_rows4_plan_make(s, &plan))
        return false;
    plain<QuantType::MXFP4, 4>(*s, plan, plan.steps[0], weights, nullptr,
                               input, ids, out, static_cast<hipStream_t>(opaque));
    return true;
#else
    (void)s; (void)weights; (void)input; (void)ids; (void)out; (void)opaque;
    return false;
#endif
}
extern "C" bool lie_hip_qwen_moe_mxfp4_plane128(const lie_qwen_moe_vector_shape *s,
    uint32_t experts, const void *weights, size_t weight_bytes, const void *input,
    const int32_t *ids, float *out, void *opaque) {
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
    lie_qwen_moe_vector_plan plan;
    if (!weights || reinterpret_cast<uintptr_t>(weights) % 16 || !input || !ids || !out ||
        !lie_qwen_moe_mxfp4_plane128_plan_make(s, experts, weight_bytes, &plan))
        return false;
    const auto& step = plan.steps[0];
    hipLaunchKernelGGL(Mxfp4Plane128MoeVec, dim3(step.grid.x, step.grid.y, step.grid.z),
        dim3(step.block_x, step.block_y), 0, static_cast<hipStream_t>(opaque),
        static_cast<const std::uint8_t*>(weights), static_cast<const block_q8_1*>(input),
        ids, out, s->tokens);
    return true;
#else
    (void)s; (void)experts; (void)weights; (void)weight_bytes;
    (void)input; (void)ids; (void)out; (void)opaque;
    return false;
#endif
}
extern "C" bool lie_hip_qwen_moe_iq2_fragment(const lie_qwen_moe_vector_shape *s,
                                               const void *gate, const void *up,
                                               const void *input, const int32_t *ids,
                                               int32_t *groups, float *out, void *opaque) {
    lie_qwen_moe_vector_plan p;
    if (!gate || !up || !input || !ids || !groups || !out ||
        !lie_qwen_moe_iq2_fragment_plan_make(s, &p))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    const auto &map = p.steps[0];
    hipLaunchKernelGGL(group_moe_slots, dim3(map.grid.x, map.grid.y, map.grid.z),
                       dim3(map.block_x, map.block_y), 0, stream,
                       ids, groups, int(s->tokens), int(s->used));
    iq2_fragment(*s, p.steps[1], gate, up, input, groups, out, stream);
    return true;
}
extern "C" bool lie_hip_qwen_moe_q4_gate_target(
    const lie_qwen_moe_vector_shape *s, uint32_t experts, const void *gate, const void *up,
    const void *input, const int32_t *ids, int32_t *groups, float *out, void *opaque) {
#if LIE_QWEN_Q4_GATE_ONE_GFX1151
    lie_qwen_moe_vector_plan p;
    if (lie_qwen_moe_q4_gate_one_plan_make(s, experts, &p)) {
        if (!gate || !up || !input || !ids || !groups || !out)
            return false;
        const auto &step = p.steps[0];
        const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
        hipLaunchKernelGGL(group_moe_batch, grid, block, 0, static_cast<hipStream_t>(opaque),
                           ids, groups, int(s->tokens), int(s->used));
        launch_q4_all_groups(*s, p.steps[1], gate, up, input, groups, out, opaque);
        return true;
    }
#else
    (void)experts;
#endif
    return lie_hip_qwen_moe_vector(s, gate, up, input, ids, groups, out, opaque);
}
extern "C" bool lie_hip_qwen_moe_vector(const lie_qwen_moe_vector_shape *s, const void *weights,
                                        const void *up, const void *input, const int32_t *ids,
                                        int32_t *groups, float *out, void *opaque) {
    lie_qwen_moe_vector_plan p;
    if (!weights || !input || !ids || !out || !lie_qwen_moe_vector_plan_make(s, &p) ||
        (s->gated && (!up || (s->tokens > 1 && !groups))))
        return false;
#if LIE_QWEN_MXFP4_ROWS4_GFX1151
    static const bool rows4_enabled = [] {
        const char *value = std::getenv("LIE_QWEN_Q4_MXFP4_ROWS4");
        return !value || std::strcmp(value, "1") == 0;
    }();
    if (rows4_enabled)
        (void)lie_qwen_moe_mxfp4_prefill_rows4_plan_make(s, &p);
#endif
    auto stream = static_cast<hipStream_t>(opaque);
    for (uint32_t i = 0; i < p.count; ++i) {
        const auto &step = p.steps[i];
        const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
        if (step.operation == LIE_QWEN_MOE_GROUP_SLOTS) {
            hipLaunchKernelGGL(group_moe_slots, grid, block, 0, stream, ids, groups, int(s->tokens),
                               int(s->used));
            continue;
        }
        if (step.operation == LIE_QWEN_MOE_GROUP_BATCH) {
            hipLaunchKernelGGL(group_moe_batch, grid, block, 0, stream, ids, groups, int(s->tokens),
                               int(s->used));
            return lie_hip_qwen_moe_batch_wave64(weights, up, input, groups, out, s->k, s->m,
                                                 s->used, s->input_stride, opaque);
        }
        switch (static_cast<QuantType>(s->storage_type)) {
        case QuantType::Q5_1:
            launch<QuantType::Q5_1>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::Q8_0:
            launch<QuantType::Q8_0>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::Q4_K:
            launch<QuantType::Q4_K>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::Q5_K:
            launch<QuantType::Q5_K>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::IQ2_XXS:
            launch<QuantType::IQ2_XXS>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::Q2_K:
            launch<QuantType::Q2_K>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        case QuantType::MXFP4:
            launch<QuantType::MXFP4>(*s, p, step, weights, up, input, ids, groups, out, stream);
            break;
        }
    }
    return true;
}
