// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original selected numerical bodies and arguments; C17 owns eligibility/grid.
#include "lie/hip_qwen_routed.h"
#include "lie/qwen_moe_vector.h"
#include "routed.hpp"
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
#include "lie/kernel_plan.h"
#include "routed_compact_final.hpp"
#include "routed_wide_pair.hpp"
#include <cstdlib>
#include <cstring>
#endif
namespace {
using namespace lie::qwen_hip::routed;
template <WeightType Type, int BN, bool Pair = false>
void launch_half(const lie_qwen_routed_request &r, const lie_qwen_routed_bindings &b, dim3 grid,
                 hipStream_t stream) {
    hipLaunchKernelGGL((RoutedF16GEMMKernel<Type, 128, BN, 2, Pair>), grid, dim3(256), 0, stream,
                       b.weights, static_cast<const __half *>(b.input), b.tiles, b.bounds,
                       b.rows_in, b.rows_out, Pair ? nullptr : b.swiglu_gate,
                       Pair ? nullptr : static_cast<float *>(b.output),
                       static_cast<__half *>(b.output_half), r.m, r.k, Pair ? b.up : nullptr);
}
template <int BN>
bool enqueue(const lie_qwen_routed_request &r, const lie_qwen_routed_bindings &b,
             const lie_qwen_routed_plan &p, hipStream_t stream, bool retire16 = false,
             bool padding_row = false) {
    (void)retire16;
    (void)padding_row;
    const dim3 grid(p.grid.x, p.grid.y, p.grid.z), threads(p.grid.threads);
    const auto *x = static_cast<const __half *>(b.input);
    auto *out = static_cast<float *>(b.output);
    auto *out_half = static_cast<__half *>(b.output_half);
    switch (r.operation) {
    case LIE_QWEN_ROUTED_IQ2_PAIR:
        if constexpr (BN == 64 || BN == 128) {
            if (p.fixed_iq2_bounds) {
                hipLaunchKernelGGL(
                    (RoutedIq2FixedBoundsKernel<WeightType::kIQ2_XXS, 128, BN, 2, true, false>),
                    grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_in,
                    b.rows_out, nullptr, out, nullptr, r.m, r.k, b.up);
                return true;
            }
        }
        if (r.packed) {
            hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kIQ2_XXS, 128, BN, 2, true, true>),
                               grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_in,
                               b.rows_out, nullptr, out, nullptr, r.m, r.k, b.up);
        } else {
            hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kIQ2_XXS, 128, BN, 2, true, false>),
                               grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_in,
                               b.rows_out, nullptr, out, nullptr, r.m, r.k, b.up);
        }
        return true;
    case LIE_QWEN_ROUTED_Q2:
        if constexpr (BN != 128) {
            if (r.packed) {
                hipLaunchKernelGGL(
                    (RoutedF16GEMMKernel<WeightType::kQ2_K, 128, BN, 2, false, true>), grid,
                    threads, 0, stream, b.weights, static_cast<const float *>(b.input), b.tiles,
                    b.bounds, b.rows_out, b.rows_out, nullptr, out, nullptr, r.m, r.k, nullptr);
            } else {
                hipLaunchKernelGGL(
                    (RoutedF16GEMMKernel<WeightType::kQ2_K, 128, BN, 2, false, false>), grid,
                    threads, 0, stream, b.weights, static_cast<const float *>(b.input), b.tiles,
                    b.bounds, b.rows_out, b.rows_out, nullptr, out, nullptr, r.m, r.k, nullptr);
            }
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_Q2_SCALED:
        if constexpr (BN != 128) {
            hipLaunchKernelGGL(
                (RoutedF16GEMMKernel<WeightType::kQ2_K, 128, BN, 2, false, false, true>), grid,
                threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_out, b.rows_out,
                nullptr, out, nullptr, r.m, r.k, b.inverse);
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS:
        if constexpr (BN == 48) {
            hipLaunchKernelGGL(
                (RoutedQ2HalfStorageKernel<WeightType::kQ2_K, 128, BN, 2, false, false, true, true>),
                grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_out, b.rows_out,
                nullptr, reinterpret_cast<float *>(out_half), nullptr, r.m, r.k, b.inverse);
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE:
        if constexpr (BN == 48) {
            hipLaunchKernelGGL(RoutedQ2WaveStageKernel, grid, threads, 0, stream,
                b.weights, x, b.tiles, b.bounds, b.rows_out, b.rows_out,
                nullptr, reinterpret_cast<float *>(out_half), nullptr, r.m, r.k, b.inverse);
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4:
        if constexpr (BN == 48) {
            hipLaunchKernelGGL(
                (RoutedQ2HalfStorageKernel<WeightType::kQ2_K, 128, BN, 4, false, false, true>),
                grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_out, b.rows_out,
                nullptr, reinterpret_cast<float *>(out_half), nullptr, r.m, r.k, b.inverse);
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF:
        if constexpr (BN != 128) {
            hipLaunchKernelGGL(
                (RoutedQ2HalfStorageKernel<WeightType::kQ2_K, 128, BN, 2, false, false, true>),
                grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds, b.rows_out, b.rows_out,
                nullptr, reinterpret_cast<float *>(out_half), nullptr, r.m, r.k, b.inverse);
            return true;
        }
        return false;
    case LIE_QWEN_ROUTED_F16_WIDE_DOWN:
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
        if constexpr (BN == 128) {
            switch (r.storage_type) {
            case LIE_GGUF_Q5_1:
                hipLaunchKernelGGL((RoutedDownF16Kernel<WeightType::kQ5_1>), grid, threads,
                    0, stream, b.weights, x, b.tiles, b.bounds, b.rows_in, b.rows_out,
                    out_half, r.m, r.k);
                return true;
            case LIE_GGUF_Q8_0:
                hipLaunchKernelGGL((RoutedDownF16Kernel<WeightType::kQ8_0>), grid, threads,
                    0, stream, b.weights, x, b.tiles, b.bounds, b.rows_in, b.rows_out,
                    out_half, r.m, r.k);
                return true;
            }
        }
#endif
        return false;
    case LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN:
        return false; // The explicit packed binding owns this operation.
    case LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN:
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
        if constexpr (BN == 64 || BN == 128) {
            // The C17 plan has checked the supported format, M/K and tile width.
            if constexpr (BN == 64) {
                static const bool wide_features = lie_kernel_variant_enabled(
                    false, std::getenv("LIE_QWEN_Q4_DOWN_BM256"));
                if (wide_features) {
                    // The existing plan divides M2560 into blocks of 128.
                    hipLaunchKernelGGL(RoutedDownMxfp4Bn64Bm256,
                        dim3(grid.x / 2, grid.y, grid.z), dim3(512), 0, stream, b.weights, x,
                        b.tiles, b.bounds, b.rows_in, b.rows_out, out);
                    return true;
                }
            }
            static const bool lds_only = [] {
                const char* flag = std::getenv("LIE_DIAG_Q4_DOWN_LDS_FENCE");
                return flag && std::strcmp(flag, "1") == 0;
            }();
            static const bool persistent_zero = lie_kernel_variant_enabled(
                true, std::getenv("LIE_DIAG_QWEN_Q4_DOWN_WMMA_ZERO"));
            if constexpr (BN == 128) {
                if (persistent_zero && !lds_only && retire16) {
                    hipLaunchKernelGGL((RoutedDownWmmaZeroKernel<WeightType::kMXFP4, BN, true, 16>),
                        grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds,
                        b.rows_in, b.rows_out, out, r.m, r.k);
                    return true;
                }
            }
            if (lds_only) {
                hipLaunchKernelGGL((RoutedDownLdsOnlyKernel<WeightType::kMXFP4, BN, true>),
                    grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds,
                    b.rows_in, b.rows_out, out, r.m, r.k);
            } else if (persistent_zero) {
                if (padding_row) {
                    hipLaunchKernelGGL((RoutedDownPadAliasKernel<WeightType::kMXFP4, BN, true>),
                        grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds,
                        b.rows_in, b.rows_out, out, r.m, r.k);
                } else {
                    hipLaunchKernelGGL((RoutedDownWmmaZeroKernel<WeightType::kMXFP4, BN, true>),
                        grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds,
                        b.rows_in, b.rows_out, out, r.m, r.k);
                }
            } else {
                hipLaunchKernelGGL((RoutedDownF16Kernel<WeightType::kMXFP4, BN, true>),
                    grid, threads, 0, stream, b.weights, x, b.tiles, b.bounds,
                    b.rows_in, b.rows_out, out, r.m, r.k);
            }
            return true;
        }
#endif
        return false;
    case LIE_QWEN_ROUTED_F16:
        if constexpr (BN != 128) {
            switch (r.storage_type) {
            case LIE_GGUF_Q4_K:
                if constexpr (BN <= 48) {
                    launch_half<WeightType::kQ4_K, BN>(r, b, grid, stream);
                    return true;
                }
                break;
            case LIE_GGUF_Q5_K:
                if constexpr (BN <= 48) {
                    launch_half<WeightType::kQ5_K, BN>(r, b, grid, stream);
                    return true;
                }
                break;
            case LIE_GGUF_Q5_1:
                launch_half<WeightType::kQ5_1, BN>(r, b, grid, stream);
                return true;
            case LIE_GGUF_Q8_0:
                launch_half<WeightType::kQ8_0, BN>(r, b, grid, stream);
                return true;
            }
        }
        return false;
    case LIE_QWEN_ROUTED_F16_PAIR:
        if constexpr (BN == 64 || BN == 128) {
            switch (r.storage_type) {
            case LIE_GGUF_Q4_K:
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
                if (r.m == 640 && r.k == 2560) {
                    static const bool wide_pair = [] {
                        const char* flag = std::getenv("LIE_QWEN_Q4_WIDE_PAIR");
                        return flag && std::strcmp(flag, "1") == 0;
                    }();
                    if (wide_pair) {
                        hipLaunchKernelGGL((RoutedPairF16Kernel<BN>), grid, threads, 0,
                            stream, b.weights, b.up, x, b.tiles, b.bounds, b.rows_in,
                            b.rows_out, out_half, r.m, r.k);
                        return true;
                    }
                }
#endif
                launch_half<WeightType::kQ4_K, BN, true>(r, b, grid, stream);
                return true;
            case LIE_GGUF_Q5_K:
                launch_half<WeightType::kQ5_K, BN, true>(r, b, grid, stream);
                return true;
            }
        }
        return false;
    }
    return false;
}
} // namespace
extern "C" bool lie_hip_qwen_routed(const lie_qwen_routed_request *r,
                                    const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!lie_qwen_routed_plan_make(r, &p) || !lie_qwen_routed_bindings_valid(r, b))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    bool ok = false;
    switch (p.tile_rows) {
    case 16:
        ok = enqueue<16>(*r, *b, p, stream);
        break;
    case 48:
        ok = enqueue<48>(*r, *b, p, stream);
        break;
    case 64:
        ok = enqueue<64>(*r, *b, p, stream);
        break;
    case 128:
        ok = enqueue<128>(*r, *b, p, stream);
        break;
    }
    return ok && (!p.last_error_query || hipGetLastError() == hipSuccess);
}
extern "C" bool lie_hip_qwen_q4_down_retire16(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!r || r->operation != LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN ||
        !lie_qwen_routed_plan_make(r, &p) || p.tile_rows != 128 ||
        !lie_qwen_routed_bindings_valid(r, b))
        return false;
    const bool ok = enqueue<128>(*r, *b, p, static_cast<hipStream_t>(opaque), true);
    return ok && (!p.last_error_query || hipGetLastError() == hipSuccess);
}
extern "C" bool lie_hip_qwen_q4_down_padding_row(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, void *opaque) {
    lie_qwen_routed_plan p;
    if (!r || r->operation != LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN ||
        !lie_qwen_routed_plan_make(r, &p) || !lie_qwen_routed_bindings_valid(r, b) ||
        b->rows_in != b->rows_out)
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    const bool ok = p.tile_rows == 64 ? enqueue<64>(*r, *b, p, stream, false, true)
                                    : enqueue<128>(*r, *b, p, stream, false, true);
    return ok && (!p.last_error_query || hipGetLastError() == hipSuccess);
}
extern "C" bool lie_hip_qwen_mxfp4_plane128_pack(const void *raw, size_t raw_bytes,
    void *packed, size_t packed_bytes, void *opaque) {
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
    constexpr size_t bytes = LIE_QWEN_MXFP4_DOWN_BYTES;
    const auto src = reinterpret_cast<uintptr_t>(raw);
    const auto dst = reinterpret_cast<uintptr_t>(packed);
    if (!raw || !packed || raw_bytes != bytes || packed_bytes != bytes || dst % 16 ||
        src > UINTPTR_MAX - bytes || dst > UINTPTR_MAX - bytes ||
        (src < dst ? dst - src : src - dst) < bytes)
        return false;
    constexpr unsigned tasks = LIE_QWEN_MXFP4_DOWN_M * LIE_QWEN_MXFP4_DOWN_EXPERTS *
                               (LIE_QWEN_MXFP4_DOWN_K / 64);
    static_assert(tasks % 256 == 0 && tasks * 34u == bytes);
    hipLaunchKernelGGL(Mxfp4Plane128Pack, dim3(tasks / 256), dim3(256), 0,
        static_cast<hipStream_t>(opaque), static_cast<const std::uint8_t*>(raw),
        static_cast<std::uint8_t*>(packed));
    return hipGetLastError() == hipSuccess;
#else
    (void)raw; (void)raw_bytes; (void)packed; (void)packed_bytes; (void)opaque;
    return false;
#endif
}

extern "C" bool lie_hip_qwen_q4_down_plane128(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b, size_t weight_bytes, uint32_t activation_rows,
    bool padding_alias, void *opaque) {
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
    lie_qwen_routed_plan p;
    if (!r || r->operation != LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN ||
        weight_bytes != LIE_QWEN_MXFP4_DOWN_BYTES || !activation_rows ||
        !lie_qwen_routed_plan_make(r, &p) || !lie_qwen_routed_bindings_valid(r, b) ||
        reinterpret_cast<uintptr_t>(b->weights) % 16 ||
        reinterpret_cast<uintptr_t>(b->input) % 16 || (padding_alias && b->rows_in != b->rows_out))
        return false;
    const dim3 grid(p.grid.x, p.grid.y, p.grid.z), threads(p.grid.threads);
    const auto queue = static_cast<hipStream_t>(opaque);
    const auto launch = [&]<int BN, bool Alias, bool Typed = false>() {
        hipLaunchKernelGGL((RoutedDownPlane128Kernel<BN, Alias, Typed>), grid, threads, 0, queue,
            b->weights, static_cast<const __half*>(b->input), b->tiles, b->bounds,
            b->rows_in, b->rows_out, static_cast<float*>(b->output), r->m, r->k);
    };
    if (p.tile_rows == 64) {
        if (padding_alias) launch.template operator()<64, true>();
        else launch.template operator()<64, false>();
    } else if (padding_alias && activation_rows == 20480) {
        launch.template operator()<128, true, true>();
    } else if (padding_alias) {
        launch.template operator()<128, true>();
    } else {
        launch.template operator()<128, false>();
    }
    return hipGetLastError() == hipSuccess;
#else
    (void)r; (void)b; (void)weight_bytes; (void)activation_rows; (void)padding_alias; (void)opaque;
    return false;
#endif
}

static bool launch_mixed_pair(const lie_qwen_routed_request *request,
                              const lie_qwen_routed_bindings *binding, void *stream,
                              bool ds_weights) {
#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
    lie_qwen_routed_plan plan;
    if (!lie_qwen_routed_mixed_pair_plan_make(request, &plan) ||
        !lie_qwen_routed_bindings_valid(request, binding))
        return false;
    static const bool short_tails = lie_kernel_variant_enabled(
        false, std::getenv("LIE_DIAG_Q4_MIXED_SHORT_TAIL"));
    const dim3 grid(plan.grid.x, plan.grid.y, plan.grid.z), threads(plan.grid.threads);
    const auto queue = static_cast<hipStream_t>(stream);
    const auto *input = static_cast<const __half *>(binding->input);
    auto *output = static_cast<__half *>(binding->output_half);
    if (short_tails) {
        hipLaunchKernelGGL(RoutedPairSmallTailMixedWidthKernel, grid, threads, 0, queue,
            binding->weights, binding->up, input, binding->tiles, binding->bounds,
            binding->rows_in, binding->rows_out, output);
    } else if (ds_weights) {
        hipLaunchKernelGGL(RoutedPairDsHalfWaveKernel, grid, threads, 0, queue,
            binding->weights, binding->up, input, binding->tiles, binding->bounds,
            binding->rows_in, binding->rows_out, output);
    } else {
        hipLaunchKernelGGL(RoutedPairMixedWidthKernel, grid, threads, 0, queue,
            binding->weights, binding->up, input, binding->tiles, binding->bounds,
            binding->rows_in, binding->rows_out, output);
    }
    return hipGetLastError() == hipSuccess;
#else
    (void)request;
    (void)binding;
    (void)stream;
    (void)ds_weights;
    return false;
#endif
}
extern "C" bool lie_hip_qwen_routed_mixed_pair(const lie_qwen_routed_request *request,
    const lie_qwen_routed_bindings *binding, void *stream) {
    return launch_mixed_pair(request, binding, stream, false);
}
extern "C" bool lie_hip_qwen_q4_gate_half_wave_ds(const lie_qwen_routed_request *request,
    const lie_qwen_routed_bindings *binding, void *stream) {
    return launch_mixed_pair(request, binding, stream, true);
}
static bool launch_scaled_pack(const float *input, void *out, float *inverse,
                               uint32_t rows, uint32_t cols, void *opaque,
                               bool wave_max) {
    lie_qwen_launch_grid p;
    if (!input || !out || !inverse || !lie_qwen_routed_scaled_pack_plan(rows, cols, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
#if LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED
    if (wave_max)
        hipLaunchKernelGGL(PackQ2ScaledWaveMaxKernel, dim3(p.x), dim3(p.threads),
                           0, stream, input, static_cast<__half *>(out), inverse, rows);
    else
#else
    (void)wave_max;
#endif
        hipLaunchKernelGGL(PackQ2ScaledWaveRowsKernel, dim3(p.x), dim3(p.threads),
                           0, stream, input, static_cast<__half *>(out), inverse, rows);
    return hipGetLastError() == hipSuccess;
}
extern "C" bool lie_hip_qwen_routed_scaled_pack(const float *input, void *out, float *inverse,
                                                uint32_t rows, uint32_t cols, void *opaque) {
    return launch_scaled_pack(input, out, inverse, rows, cols, opaque, false);
}
#if LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED
extern "C" bool lie_hip_qwen_routed_scaled_pack_early(const float *input, void *out,
    float *inverse, uint32_t rows, uint32_t cols, void *opaque) {
    return launch_scaled_pack(input, out, inverse, rows, cols, opaque, true);
}
#endif
extern "C" bool lie_hip_qwen_routed_compact(const int32_t *ids, const uint32_t *counts,
                                            int32_t *bounds, int32_t *cursors, int32_t *rows_token,
                                            int32_t *rows_slot, uint32_t rows, uint32_t used,
                                            uint32_t experts, void *opaque) {
    lie_qwen_routed_compact_plan p;
    if (!ids || !counts || !bounds || !cursors || !rows_token || !rows_slot ||
        !lie_qwen_routed_compact_plan_make(rows, used, experts, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    (void)hipMemsetAsync(rows_token, 0xFF, p.bytes, stream);
    (void)hipMemsetAsync(rows_slot, 0xFF, p.bytes, stream);
    hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(p.bounds_grid.x), dim3(p.bounds_grid.threads), 0,
                       stream, counts, bounds, cursors, experts);
    hipLaunchKernelGGL(RoutedScatterKernel, dim3(p.scatter_grid.x), dim3(p.scatter_grid.threads), 0,
                       stream, ids, bounds, cursors, rows_token, rows_slot,
                       static_cast<uint32_t>(p.slots), used);
    return true;
}

#if LIE_QWEN_Q4_WIDE_DOWN_GFX1151
extern "C" bool lie_hip_qwen_q4_build_last_route(const std::int32_t* last_ids,
    std::int32_t* tiles, std::int32_t* bounds, std::int32_t* rows_in,
    std::int32_t* rows_out, void* stream) {
    if (!last_ids || !tiles || !bounds || !rows_in || !rows_out)
        return false;
    hipLaunchKernelGGL(lie::qwen_hip::routed::BuildLastQ4Route, dim3(1), dim3(256), 0,
      static_cast<hipStream_t>(stream), last_ids, tiles, bounds, rows_in, rows_out);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_q4_select_last_route_tiles(
    const std::int32_t* mixed, const std::int32_t* bounds, const std::int32_t* slots,
    std::uint32_t* out, unsigned tiles, void* stream) {
  if (!mixed || !bounds || !slots || !out || tiles < 10 || tiles > 2048 * 10)
    return false;
  const auto queue = static_cast<hipStream_t>(stream);
  if (hipMemsetAsync(out, 0xff, 10 * sizeof(*out), queue) != hipSuccess)
    return false;
  hipLaunchKernelGGL(lie::qwen_hip::routed::SelectLastQ4RouteTiles,
      dim3(tiles),dim3(128),0,queue,mixed,bounds,slots,out);
  return hipGetLastError() == hipSuccess;
}
#endif
