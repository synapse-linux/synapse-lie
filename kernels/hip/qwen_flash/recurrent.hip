// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_recurrent.h"
#include "lie/qwen_gdn_pair.h"
#include "lie/hip_qwen_ssm_project_conv.h"
#include "lie/kernel_plan.h"
#include "recurrent.hpp"
#include <cstdlib>
#include <cstring>
using namespace lie::qwen_hip::recurrent;
namespace {
static dim3 grid(const lie_qwen_recurrent_step &s) { return dim3(s.grid.x, s.grid.y, s.grid.z); }

} // namespace
extern "C" bool lie_hip_qwen_ple_gate(const float *key, const float *query, const float *value,
                                      float *gated, uint32_t rows, uint32_t hidden,
                                      uint32_t streams, void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!key || !query || !value || !gated || !lie_qwen_ple_gate_plan(rows, hidden, streams, &p))
        return false;
    const auto &s = p.steps[0];
    hipLaunchKernelGGL(PleGateKernel, grid(s), dim3(s.grid.threads), 0,
                       static_cast<hipStream_t>(queue), key, query, value, gated, hidden, streams);
    return true;
}
extern "C" bool lie_hip_qwen_ple_conv(const float *input, const float *weights, float *history,
                                      float *scratch, float *output,
                                      lie_qwen_rollback_rows snapshots, uint32_t rows,
                                      uint32_t channels, uint32_t kernel, uint32_t dilation,
                                      void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!input || !weights || !history || !scratch || !output ||
        !lie_qwen_rollback_rows_valid(snapshots, rows) ||
        !lie_qwen_ple_conv_plan(rows, channels, kernel, dilation, snapshots.rows[0] != nullptr, &p))
        return false;
    auto stream = static_cast<hipStream_t>(queue);
    for (uint32_t i = 0; i < p.step_count; ++i) {
        const auto &s = p.steps[i];
        switch (s.operation) {
        case LIE_QWEN_RECURRENT_PLE_CONV:
            hipLaunchKernelGGL(PleConvKernel, grid(s), dim3(s.grid.threads), 0, stream, input,
                               weights, history, output, rows, channels, kernel, dilation,
                               p.history);
            break;
        case LIE_QWEN_RECURRENT_SNAPSHOT:
            hipLaunchKernelGGL(RollingSnapshotKernel, grid(s), dim3(s.grid.threads), 0, stream,
                               input, channels, history, snapshots, rows - 1, channels, p.history);
            break;
        case LIE_QWEN_RECURRENT_HISTORY_SHIFT:
            hipLaunchKernelGGL(HistoryShiftKernel, grid(s), dim3(s.grid.threads), 0, stream, input,
                               channels, history, scratch, rows, channels, p.history);
            break;
        case LIE_QWEN_RECURRENT_COPY:
            hipLaunchKernelGGL(CopyKernel, grid(s), dim3(s.grid.threads), 0, stream, scratch,
                               history, p.history_elements);
            break;
        default:
            return false;
        }
    }
    return true;
}
extern "C" bool lie_hip_qwen_ple_inject(float *residual, const float *gated, const float *conv,
                                        size_t count, void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!residual || !gated || !conv || !lie_qwen_ple_inject_plan(count, &p))
        return false;
    const auto &s = p.steps[0];
    hipLaunchKernelGGL(PleInjectKernel, grid(s), dim3(s.grid.threads), 0,
                       static_cast<hipStream_t>(queue), residual, gated, conv, count);
    return true;
}
extern "C" bool lie_hip_qwen_gdn_restore(float *state, lie_qwen_rollback_rows snapshots,
                                         uint32_t keep, uint32_t kh, uint32_t vh, void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!state || !snapshots.rows[0] || !lie_qwen_gdn_restore_plan(keep, kh, vh, &p))
        return false;
    for (uint32_t i = 0; i < keep; ++i)
        if (!snapshots.rows[i])
            return false;
    const auto &s = p.steps[0];
    hipLaunchKernelGGL(RestoreGdnStateKernel, grid(s), dim3(s.grid.threads), 0,
                       static_cast<hipStream_t>(queue), state, snapshots, keep, kh, vh);
    return true;
}
extern "C" bool lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *b, uint32_t rows, uint32_t kh,
                                 uint32_t vh, uint32_t dim, uint32_t kernel, bool row_split,
                                 bool convolved, void *queue) {
    // Diagnostic comparison only. The C17 plan owns eligibility/fallback;
    // the qualified default stays at four tokens until performance admission.
    static const uint32_t window = [] {
        const char *requested = std::getenv("LIE_QWEN_GDN_WINDOW8");
        return requested && std::strcmp(requested, "1") == 0 ? 8u : 4u;
    }();
#if defined(LIE_QWEN_GDN_PREFILL_FUSED_GFX1151) && LIE_QWEN_GDN_PREFILL_FUSED_GFX1151
    static const bool fuse_prefill = [] {
        const char *requested = std::getenv("LIE_QWEN_GDN_PREFILL_FUSED");
        return requested && std::strcmp(requested, "1") == 0;
    }();
    if (fuse_prefill && window == 4 &&
        lie_hip_qwen_gdn_prefill_fused(b, rows, kh, vh, dim, kernel, row_split, convolved, queue))
        return true;
#endif
    return lie_hip_qwen_gdn_window(b, rows, kh, vh, dim, kernel, row_split,
                                    convolved, window, queue);
}
template<bool fused_half, bool fused_prefill = false, bool panel16 = false,
         bool packed_boundary = false, bool projected_c1 = false>
static bool gdn_window_owned(const lie_qwen_gdn_bindings *b, uint32_t rows,
    uint32_t kh, uint32_t vh, uint32_t dim, uint32_t kernel, bool row_split,
    bool convolved, uint32_t window, void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!b) return false;
    if constexpr (projected_c1) {
        static_assert(!fused_half && !fused_prefill && !panel16 && !packed_boundary);
        auto make_plan = lie_qwen_gdn_projected_c1_plan;
#if defined(LIE_QWEN_GDN_LOCAL_QK_C1_GFX1151) && LIE_QWEN_GDN_LOCAL_QK_C1_GFX1151
        static const bool local_qk = lie_kernel_variant_enabled(
            true, std::getenv("LIE_DIAG_GDN_LOCAL_QK_C1"));
        if (local_qk) make_plan = lie_qwen_gdn_projected_c1_local_qk_plan;
#endif
        if (b->out_half || b->out_q8 ||
            !make_plan(b->state_snapshots.rows[0] != nullptr,
                       b->conv_snapshots.rows[0] != nullptr, &p)) return false;
    } else if constexpr (fused_prefill) {
        const bool state_snapshots = b->state_snapshots.rows[0] != nullptr;
        const bool conv_snapshots = b->conv_snapshots.rows[0] != nullptr;
        const bool half_output = b->out_half && !b->out_q8;
        if constexpr (packed_boundary) {
            static_assert(panel16);
            if (b->qkv_stride != 16384 || !b->conv_w ||
                (reinterpret_cast<std::uintptr_t>(b->qkv) |
                 reinterpret_cast<std::uintptr_t>(b->conv_w) |
                 reinterpret_cast<std::uintptr_t>(b->conv_state)) % 16 ||
                !lie_qwen_gdn_prefill_boundary_plan(row_split, state_snapshots,
                    conv_snapshots, half_output, &p))
                return false;
        } else if (!lie_qwen_gdn_prefill_fused_plan(rows, kh, vh, dim, kernel, row_split,
                convolved, state_snapshots, conv_snapshots, half_output, &p)) {
            return false;
        }
        if (reinterpret_cast<std::uintptr_t>(b->conv_scratch) % 16 ||
            reinterpret_cast<std::uintptr_t>(b->state) % 16 ||
            reinterpret_cast<std::uintptr_t>(b->z) % 16 ||
            reinterpret_cast<std::uintptr_t>(b->out_half) % 2 || b->z_stride % 4)
            return false;
    } else if constexpr (fused_half) {
        if (!lie_qwen_gdn_fused_half_plan(rows,kh,vh,dim,kernel,row_split,convolved,
                b->state_snapshots.rows[0] != nullptr,
                b->conv_snapshots.rows[0] != nullptr,b->out_half && !b->out_q8,&p))
            return false;
        if (reinterpret_cast<std::uintptr_t>(b->conv_scratch) % 16 ||
            reinterpret_cast<std::uintptr_t>(b->state) % 16 ||
            reinterpret_cast<std::uintptr_t>(b->out_half) % 2)
            return false;
    } else if (!lie_qwen_gdn_delivery_plan(rows,kh,vh,dim,kernel,row_split,convolved,
                b->state_snapshots.rows[0] != nullptr,
                b->conv_snapshots.rows[0] != nullptr,window,&p)) return false;
    if ((!convolved && !b->conv_w) || !lie_qwen_gdn_bindings_valid(b, rows, p.channels, vh))
        return false;
    auto stream = static_cast<hipStream_t>(queue);
    for (uint32_t i = 0; i < p.step_count; ++i) {
        const auto &s = p.steps[i];
        switch (s.operation) {
        case LIE_QWEN_RECURRENT_CONV4_SAVED:
            hipLaunchKernelGGL((SsmConv4Kernel<true, false>), grid(s), dim3(s.grid.threads), 0,
                               stream, b->qkv, b->qkv_stride, b->conv_w, b->conv_state,
                               b->conv_scratch, rows, p.channels, b->conv_snapshots, nullptr, 0);
            break;
        case LIE_QWEN_RECURRENT_CONV4:
            hipLaunchKernelGGL((SsmConv4Kernel<false, false>), grid(s), dim3(s.grid.threads), 0,
                               stream, b->qkv, b->qkv_stride, b->conv_w, b->conv_state,
                               b->conv_scratch, rows, p.channels, RollbackRows{}, nullptr, 0);
            break;
        case LIE_QWEN_RECURRENT_CONV:
            hipLaunchKernelGGL(SsmConvKernel, grid(s), dim3(s.grid.threads), 0, stream, b->qkv,
                               b->qkv_stride, b->conv_w, b->conv_state, b->conv_scratch, rows,
                               p.channels, kernel);
            break;
        case LIE_QWEN_RECURRENT_SNAPSHOT:
            hipLaunchKernelGGL(RollingSnapshotKernel, grid(s), dim3(s.grid.threads), 0, stream,
                               b->qkv, b->qkv_stride, b->conv_state, b->conv_snapshots, rows - 1,
                               p.channels, p.history);
            break;
        case LIE_QWEN_RECURRENT_HISTORY_SHIFT:
            hipLaunchKernelGGL(HistoryShiftKernel, grid(s), dim3(s.grid.threads), 0, stream, b->qkv,
                               b->qkv_stride, b->conv_state, b->conv_scratch + p.elements, rows,
                               p.channels, p.history);
            break;
        case LIE_QWEN_RECURRENT_COPY:
            hipLaunchKernelGGL(CopyKernel, grid(s), dim3(s.grid.threads), 0, stream,
                               b->conv_scratch + p.elements, b->conv_state, p.history_elements);
            break;
        case LIE_QWEN_RECURRENT_PREP_KQ:
            hipLaunchKernelGGL(GdnPrepKqKernel, grid(s), dim3(s.grid.threads), 0, stream,
                               b->conv_scratch, b->qn, rows, kh, p.channels, b->eps);
            break;
        case LIE_QWEN_RECURRENT_PREP_AB:
            hipLaunchKernelGGL(GdnPrepAbKernel, grid(s), dim3(s.grid.threads), 0, stream,
                               b->alpha_beta, b->a, b->dt, b->kn, static_cast<size_t>(rows) * vh,
                               vh);
            break;
        case LIE_QWEN_RECURRENT_ROW_SPLIT:
            if (p.delivery_window == 8) {
                hipLaunchKernelGGL((GdnRowSplitKernel<8>), grid(s), dim3(s.grid.threads), 0,
                    stream, b->conv_scratch, b->qn, b->kn, b->state, b->raw, rows, kh, vh);
            } else {
                hipLaunchKernelGGL((GdnRowSplitKernel<4>), grid(s), dim3(s.grid.threads), 0,
                    stream, b->conv_scratch, b->qn, b->kn, b->state, b->raw, rows, kh, vh);
            }
            break;
        case LIE_QWEN_RECURRENT_PREP:
            hipLaunchKernelGGL(GdnPrepKernel<false>, grid(s), dim3(s.grid.threads), 0, stream,
                               b->conv_scratch, b->qn, b->kn, rows * kh, kh, p.channels, b->eps,
                               nullptr, 0);
            break;
#if defined(LIE_QWEN_GDN_LOCAL_QK_C1_GFX1151) && LIE_QWEN_GDN_LOCAL_QK_C1_GFX1151
        case LIE_QWEN_RECURRENT_GDN_LOCAL_QK_C1:
            if constexpr (!projected_c1) return false;
            hipLaunchKernelGGL(GdnLocalQkC1, grid(s), dim3(s.grid.threads), 0, stream,
                               b->conv_scratch, b->alpha_beta, b->a, b->dt, b->state, b->raw, b->eps);
            break;
#endif
        case LIE_QWEN_RECURRENT_GDN:
            hipLaunchKernelGGL(GdnKernel<false>, grid(s), dim3(s.grid.threads), 0, stream,
                               b->conv_scratch, b->qn, b->kn, b->alpha_beta, b->a, b->dt, b->state,
                               b->raw, b->state_snapshots, rows, kh, vh, nullptr, 0);
            break;
#if defined(LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC) && LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC
        case LIE_QWEN_RECURRENT_FUSED_HALF:
            hipLaunchKernelGGL((GdnFullHeadHalfKernel<4>),grid(s),dim3(s.grid.threads),0,
                stream,b->conv_scratch,b->qn,b->kn,b->state,b->z,b->z_stride,
                b->norm_w,static_cast<__half*>(b->out_half),b->eps,rows,kh,vh);
            break;
#endif
#if defined(LIE_QWEN_GDN_PREFILL_FUSED_GFX1151) && LIE_QWEN_GDN_PREFILL_FUSED_GFX1151
        case LIE_QWEN_RECURRENT_PREFILL_FUSED_HALF:
            if constexpr (packed_boundary) {
                hipLaunchKernelGGL(GdnPrefillBoundary2048Panel16Kernel, grid(s),
                    dim3(s.grid.threads), 0, stream, b->conv_scratch, b->alpha_beta,
                    b->a, b->dt, b->z, b->z_stride, b->norm_w, b->state,
                    static_cast<__half *>(b->out_half), rows, kh, vh, b->eps,
                    b->qkv, b->conv_w, b->conv_state);
            } else if constexpr (panel16) {
                hipLaunchKernelGGL(GdnPrefillFull2048Panel16Kernel, grid(s),
                    dim3(s.grid.threads), 0, stream, b->conv_scratch, b->alpha_beta,
                    b->a, b->dt, b->z, b->z_stride, b->norm_w, b->state,
                    static_cast<__half *>(b->out_half), rows, kh, vh, b->eps);
            } else {
                hipLaunchKernelGGL(GdnPrefillFusedHalfKernel, grid(s), dim3(s.grid.threads), 0,
                    stream, b->conv_scratch, b->alpha_beta, b->a, b->dt, b->z, b->z_stride,
                    b->norm_w, b->state, static_cast<__half *>(b->out_half), rows, kh, vh, b->eps);
            }
            break;
#endif
        case LIE_QWEN_RECURRENT_EPILOGUE:
            hipLaunchKernelGGL(GdnEpilogueKernel<false>, grid(s), dim3(s.grid.threads), 0, stream,
                               b->raw, b->z, b->z_stride, b->norm_w, b->out, b->out_q8,
                               static_cast<__half *>(b->out_half), rows * vh, vh, b->eps, nullptr,
                               0);
            break;
        default:
            return false;
        }
    }
    return true;
}
extern "C" bool lie_hip_qwen_gdn_window(const lie_qwen_gdn_bindings *b,uint32_t rows,
    uint32_t kh,uint32_t vh,uint32_t dim,uint32_t kernel,bool row_split,
    bool convolved,uint32_t window,void *queue) {
    return gdn_window_owned<false>(b,rows,kh,vh,dim,kernel,row_split,convolved,window,queue);
}
extern "C" bool lie_hip_qwen_gdn_projected_c1(const lie_qwen_gdn_bindings *b, void *queue) {
    return gdn_window_owned<false, false, false, false, true>(b, 1, 16, 48, 128, 4,
                                                             false, true, 4, queue) &&
        hipGetLastError() == hipSuccess;
}
#if defined(LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC) && LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC
extern "C" bool lie_hip_qwen_gdn_fused_half(const lie_qwen_gdn_bindings *b,uint32_t rows,
    uint32_t kh,uint32_t vh,uint32_t dim,uint32_t kernel,bool row_split,
    bool convolved,void *queue) {
    return gdn_window_owned<true>(b,rows,kh,vh,dim,kernel,row_split,convolved,4,queue);
}
#endif
#if defined(LIE_QWEN_GDN_PREFILL_FUSED_GFX1151) && LIE_QWEN_GDN_PREFILL_FUSED_GFX1151
extern "C" bool lie_hip_qwen_gdn_prefill_fused(const lie_qwen_gdn_bindings *b, uint32_t rows,
    uint32_t kh, uint32_t vh, uint32_t dim, uint32_t kernel, bool row_split,
    bool convolved, void *queue) {
    return gdn_window_owned<false, true>(b, rows, kh, vh, dim, kernel, row_split, convolved, 4, queue);
}

extern "C" bool lie_hip_qwen_gdn_prefill_panel16(const lie_qwen_gdn_bindings *b,
    bool row_split, void *queue) {
    return b && (reinterpret_cast<std::uintptr_t>(b->out_half) & 15u) == 0 &&
        gdn_window_owned<false, true, true>(b, 2048, 16, 48, 128, 4,
                                           row_split, true, 4, queue) &&
        hipGetLastError() == hipSuccess;
}
extern "C" bool lie_hip_qwen_gdn_prefill_boundary_panel16(const lie_qwen_gdn_bindings *b,
    bool row_split, void *queue) {
    return b && (reinterpret_cast<std::uintptr_t>(b->out_half) & 15u) == 0 &&
        gdn_window_owned<false, true, true, true>(b, 2048, 16, 48, 128, 4,
                                                 row_split, true, 4, queue) &&
        hipGetLastError() == hipSuccess;
}
#endif
template<bool Deferred>
static bool gdn_batch(const lie_qwen_gdn_batch_item *items, uint32_t count,
                      uint32_t max_tokens, uint32_t active,
                      const lie_qwen_gdn_batch_parameters *b, void *queue) {
    lie_qwen_recurrent_plan p{};
    if (!items || !b || !lie_qwen_gdn_batch_plan(count, max_tokens, b->k_heads, b->v_heads, &p))
        return false;
    if (!lie_qwen_gdn_batch_parameters_valid(b, count, active, p.channels))
        return false;
    auto stream = static_cast<hipStream_t>(queue);
    for (uint32_t i = 0; i < p.step_count; ++i) {
        const auto &s = p.steps[i];
        switch (s.operation) {
        case LIE_QWEN_RECURRENT_CONV4_SAVED:
            hipLaunchKernelGGL((SsmConv4Kernel<true, true>), grid(s), dim3(s.grid.threads), 0,
                               stream, nullptr, b->qkv_stride, b->conv_w, nullptr, nullptr,
                               max_tokens, p.channels, RollbackRows{}, items, active);
            break;
        case LIE_QWEN_RECURRENT_PREP:
            hipLaunchKernelGGL(GdnPrepKernel<true>, grid(s), dim3(s.grid.threads), 0, stream,
                               nullptr, nullptr, nullptr, max_tokens * b->k_heads, b->k_heads,
                               p.channels, b->eps, items, active);
            break;
        case LIE_QWEN_RECURRENT_GDN:
            hipLaunchKernelGGL((GdnKernel<true, Deferred>), grid(s), dim3(s.grid.threads), 0, stream, nullptr,
                               nullptr, nullptr, nullptr, b->a, b->dt, nullptr, nullptr,
                               RollbackRows{}, max_tokens, b->k_heads, b->v_heads, items, active);
            break;
        case LIE_QWEN_RECURRENT_EPILOGUE:
            hipLaunchKernelGGL(GdnEpilogueKernel<true>, grid(s), dim3(s.grid.threads), 0, stream,
                               nullptr, nullptr, b->z_stride, b->norm_w, nullptr, nullptr, nullptr,
                               max_tokens * b->v_heads, b->v_heads, b->eps, items, active);
            break;
        default:
            return false;
        }
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_gdn_batch(const lie_qwen_gdn_batch_item *items, uint32_t count,
                                       uint32_t max_tokens, uint32_t active,
                                       const lie_qwen_gdn_batch_parameters *b, void *queue) {
    return gdn_batch<false>(items, count, max_tokens, active, b, queue);
}

#if defined(LIE_QWEN_GDN_PAIR_GFX1151) && LIE_QWEN_GDN_PAIR_GFX1151
extern "C" bool lie_hip_qwen_gdn_pair_batch(const lie_qwen_gdn_batch_item *items, uint32_t count,
                                            uint32_t active, const lie_qwen_gdn_batch_parameters *b,
                                            void *queue) {
    return b && lie_qwen_gdn_pair_group_shape(count, 2 * count, b->k_heads, b->v_heads, 128, 4) &&
        active && !(active >> count) &&
        gdn_batch<true>(items, count, 2, active, b, queue);
}
#endif
