// SPDX-License-Identifier: MIT
#include "lie/qwen_routed.h"
#include "lie/gguf.h"
#include "reference/qwen_routed_launch.hpp"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
// Compile the actual C ABI dispatcher with host launch tags; numerical HIP
// bodies are excluded. This executes no GPU operation and compares arguments.
#define LIE_QWEN_ROUTED_HPP
#define LIE_HIP_QWEN_ROUTED_WIDE_DOWN_HPP
#define LIE_HIP_QWEN_ROUTED_WIDE_PAIR_HPP
#define LIE_HIP_QWEN_ROUTED_COMPACT_FINAL_HPP
#define LIE_QWEN_Q4_WIDE_DOWN_GFX1151 1
namespace lie::qwen_hip::routed {
using namespace lie::routed_reference;
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...)                               \
    ((void)stream, lie::routed_reference::record(kernel, grid, block, __VA_ARGS__))
#include "../kernels/hip/qwen_flash/routed.hip"
#undef hipLaunchKernelGGL
namespace ref = lie::routed_reference;
static void same(const ref::Launch &a, const ref::Launch &b) {
    if (a.kernel != b.kernel || a.tag.type != b.tag.type || a.tag.bm != b.tag.bm ||
        a.tag.bn != b.tag.bn || a.tag.bk != b.tag.bk || a.tag.pair != b.tag.pair ||
        a.tag.packed != b.tag.packed || a.tag.scaled != b.tag.scaled ||
        a.tag.row_scale != b.tag.row_scale || a.tag.output_stripe != b.tag.output_stripe ||
        a.grid.x != b.grid.x ||
        a.grid.y != b.grid.y || a.grid.z != b.grid.z || a.block.x != b.block.x ||
        a.block.y != b.block.y || a.block.z != b.block.z || a.args != b.args)
        throw std::runtime_error("actual HIP dispatcher differs from original launcher");
}
static void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
static lie_qwen_routed_bindings views(const lie_qwen_routed_request &r, bool half = false) {
    auto ptr = [](uintptr_t n) { return reinterpret_cast<void *>(n); };
    bool pair = r.operation == LIE_QWEN_ROUTED_F16_PAIR;
    bool halfout = half || pair || r.operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF ||
                   r.operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4 ||
                   r.operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE ||
                   r.operation == LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS;
    return {ptr(0x1000),
            ptr(0x1100),
            ptr(0x2000),
            static_cast<float *>(ptr(0x2100)),
            r.operation == LIE_QWEN_ROUTED_F16 ? static_cast<float *>(ptr(0x2200)) : nullptr,
            static_cast<int32_t *>(ptr(0x3000)),
            static_cast<int32_t *>(ptr(0x3100)),
            static_cast<int32_t *>(ptr(0x3200)),
            static_cast<int32_t *>(ptr(0x3300)),
            halfout ? nullptr : ptr(0x4000),
            halfout ? ptr(0x4100) : nullptr};
}
static bool original(const lie_qwen_routed_request &r, bool half = false) {
    auto b = views(r, half);
    auto *h = static_cast<const ref::__half *>(b.input);
    auto *out = static_cast<float *>(b.output);
    auto *oh = static_cast<ref::__half *>(b.output_half);
    switch (r.operation) {
    case LIE_QWEN_ROUTED_IQ2_PAIR:
        if (r.packed)
            return ref::RoutedGatedIQ2GemmPacked(
                b.weights, b.up, h, b.tiles, r.tiles, r.tile_rows, b.bounds, b.rows_in, b.rows_out,
                static_cast<uint32_t *>(b.output), r.m, r.k, nullptr);
        return ref::RoutedGatedIQ2Gemm(b.weights, b.up, h, b.tiles, r.tiles, r.tile_rows, b.bounds,
                                       b.rows_in, b.rows_out, out, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_Q2:
        if (r.packed)
            return ref::RoutedQ2GemmPacked(b.weights, static_cast<const uint32_t *>(b.input),
                                           b.tiles, r.tiles, r.tile_rows, b.bounds, b.rows_out, out,
                                           r.m, r.k, nullptr);
        return ref::RoutedQ2Gemm(b.weights, static_cast<const float *>(b.input), b.tiles, r.tiles,
                                 r.tile_rows, b.bounds, b.rows_out, out, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_Q2_SCALED:
        return ref::RoutedQ2ScaledGemm(b.weights, h, b.inverse, b.tiles, r.tiles, r.tile_rows,
                                       b.bounds, b.rows_out, out, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF:
        return ref::RoutedQ2ScaledHalfGemm(b.weights, h, b.inverse, b.tiles, r.tiles, r.tile_rows,
                                           b.bounds, b.rows_out, oh, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_F16:
        return ref::RoutedF16Gemm(b.weights, static_cast<ref::WeightType>(r.storage_type), h,
                                  b.tiles, r.tiles, r.tile_rows, b.bounds, b.rows_in, b.rows_out,
                                  b.swiglu_gate, out, oh, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_F16_PAIR:
        return ref::RoutedGatedF16Gemm(
            b.weights, b.up, static_cast<ref::WeightType>(r.storage_type), h, b.tiles, r.tiles,
            r.tile_rows, b.bounds, b.rows_in, b.rows_out, oh, r.m, r.k, nullptr);
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE:
    case LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS:
    case LIE_QWEN_ROUTED_F16_WIDE_DOWN:
    case LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN:
    case LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN:
        return false; // New diagnostic has a separate explicit dispatch test.
    }
    return false;
}
static unsigned cases = 0;
static void compare(const lie_qwen_routed_request &r, bool half = false) {
    ref::launches.clear();
    ref::last_error_queries = 0;
    bool old = original(r, half);
    lie_qwen_routed_plan plan;
    std::memset(&plan, 0x5a, sizeof(plan));
    const auto saved = plan;
    bool ok = lie_qwen_routed_plan_make(&r, &plan);
    if (ok != old)
        std::cerr << "op=" << r.operation << " type=" << r.storage_type << " m=" << r.m
                  << " k=" << r.k << " bn=" << r.tile_rows << " tiles=" << r.tiles
                  << " packed=" << r.packed << " old/new=" << old << "/" << ok << "\n";
    require(ok == old, "original eligibility mismatch");
    if (!ok) {
        require(std::memcmp(&plan, &saved, sizeof(plan)) == 0, "refused plan changed");
        require(ref::launches.empty(), "original refused after launch");
    } else {
        require(ref::launches.size() == 1, "original launch cardinality");
        const auto &l = ref::launches[0];
        require(l.grid.x == plan.grid.x && l.grid.y == plan.grid.y && l.grid.z == plan.grid.z &&
                    l.block.x == plan.grid.threads && l.block.y == 1 && l.block.z == 1,
                "original geometry mismatch");
        require(plan.last_error_query == (ref::last_error_queries == 1),
                "original last-error boundary mismatch");
        require(plan.fixed_iq2_bounds ==
                    (l.kernel.find("RoutedIq2FixedBoundsKernel") != std::string::npos),
                "fixed IQ2 dispatch mismatch");
        require(plan.tile_rows == (r.operation == LIE_QWEN_ROUTED_F16_PAIR
                                       ? (r.tile_rows == 128 ? 128 : 64)
                                       : r.tile_rows),
                "tile dispatch mismatch");
    }
    auto expected = ref::launches;
    auto queries = ref::last_error_queries;
    ref::launches.clear();
    ref::last_error_queries = 0;
    auto binding = views(r, half);
    require(lie_hip_qwen_routed(&r, &binding, nullptr) == old, "actual dispatcher eligibility");
    require(ref::launches.size() == expected.size() && ref::last_error_queries == queries,
            "actual dispatcher error/cardinality");
    for (size_t i = 0; i < expected.size(); ++i)
        same(expected[i], ref::launches[i]);
    ++cases;
}
static void mxfp4_plane128_contract() {
    constexpr size_t bytes = LIE_QWEN_MXFP4_DOWN_BYTES;
    const auto *raw = reinterpret_cast<void *>(0x1000);
    auto *packed = reinterpret_cast<void *>(0x80000000);
    ref::launches.clear();
    require(!lie_hip_qwen_mxfp4_plane128_pack(raw, bytes, packed, bytes - 1, nullptr) &&
                !lie_hip_qwen_mxfp4_plane128_pack(raw, bytes, reinterpret_cast<void *>(0x2000),
                                                 bytes, nullptr) && ref::launches.empty(),
            "invalid packed copy launched");
    require(lie_hip_qwen_mxfp4_plane128_pack(raw, bytes, packed, bytes, nullptr) &&
                ref::launches.size() == 1 &&
                ref::launches.front().kernel == "Mxfp4Plane128Pack" &&
                ref::launches.front().grid.x == bytes / (34 * 256),
            "packed copy grid changed");

    lie_qwen_routed_request request{LIE_QWEN_ROUTED_MXFP4_PLANE128_DOWN, LIE_GGUF_MXFP4,
                                   128, 3, LIE_QWEN_MXFP4_DOWN_M, LIE_QWEN_MXFP4_DOWN_K, false};
    auto b = views(request);
    ref::launches.clear();
    require(!lie_hip_qwen_routed(&request, &b, nullptr) &&
                !lie_hip_qwen_q4_down_plane128(&request, &b, bytes, 20480, true, nullptr) &&
                ref::launches.empty(), "raw dispatch or an invalid padded binding accepted");
    const auto check = [&](uint32_t rows, bool alias, bool typed) {
        ref::launches.clear();
        const auto binding = b;
        require(lie_hip_qwen_q4_down_plane128(&request, &binding, bytes, rows, alias, nullptr) &&
                    ref::launches.size() == 1, "valid packed down launch refused");
        const auto& call = ref::launches.front();
        require(call.kernel == "RoutedDownPlane128Kernel" && call.tag.bn == request.tile_rows &&
                    call.tag.pair == alias && call.tag.scaled == typed &&
                    call.grid.x == 20 && call.grid.y == 3 && call.block.x == 256,
                "wrong packed down launch");
    };
    check(73, false, false);
    b.rows_out = b.rows_in;
    check(20480, true, true);
    check(20479, true, false);
    request.tile_rows = 64;
    check(20480, true, false);
    check(20480, false, false);
}

int main() {
    try {
        mxfp4_plane128_contract();
        const lie_qwen_routed_request mixed{
            LIE_QWEN_ROUTED_F16_PAIR, LIE_GGUF_Q4_K, 128, 361, 640, 2560, false};
        auto mixed_binding = views(mixed);
        ref::launches.clear();
        ref::last_error_queries = 0;
        require(lie_hip_qwen_routed_mixed_pair(&mixed, &mixed_binding, nullptr) &&
                    ref::launches.size() == 1 && ref::last_error_queries == 1,
                "mixed pair launch or error query differs");
        const auto mixed_launch = ref::launches.front();
        ref::launches.clear();
        const char *short_override = std::getenv("LIE_DIAG_Q4_MIXED_SHORT_TAIL");
        const bool short_tails = short_override && std::strcmp(short_override, "1") == 0;
        const auto mixed_kernel = short_tails
            ? ref::RoutedPairSmallTailMixedWidthKernel : ref::RoutedPairMixedWidthKernel;
        ref::record(mixed_kernel, ref::dim3(10,361), ref::dim3(256),
                    mixed_binding.weights, mixed_binding.up, mixed_binding.input,
                    mixed_binding.tiles, mixed_binding.bounds, mixed_binding.rows_in,
                    mixed_binding.rows_out, mixed_binding.output_half);
        same(mixed_launch, ref::launches.front());
        ref::launches.clear();
        ref::last_error_queries = 0;
        require(lie_hip_qwen_q4_gate_half_wave_ds(&mixed, &mixed_binding, nullptr) &&
                    ref::launches.size() == 1 && ref::last_error_queries == 1,
                "DS mixed pair launch or error query differs");
        const auto ds_launch = ref::launches.front();
        ref::launches.clear();
        const auto ds_kernel = short_tails
            ? ref::RoutedPairSmallTailMixedWidthKernel : ref::RoutedPairDsHalfWaveKernel;
        ref::record(ds_kernel, ref::dim3(10,361), ref::dim3(256),
                    mixed_binding.weights, mixed_binding.up, mixed_binding.input,
                    mixed_binding.tiles, mixed_binding.bounds, mixed_binding.rows_in,
                    mixed_binding.rows_out, mixed_binding.output_half);
        same(ds_launch, ref::launches.front());
        ref::launches.clear();
        auto wrong_width = mixed;
        wrong_width.tile_rows = 64;
        auto wrong_type = mixed;
        wrong_type.storage_type = LIE_GGUF_Q5_K;
        require(!lie_hip_qwen_routed_mixed_pair(&wrong_width, &mixed_binding, nullptr) &&
                    !lie_hip_qwen_routed_mixed_pair(&wrong_type, &mixed_binding, nullptr) &&
                    !lie_hip_qwen_q4_gate_half_wave_ds(&wrong_width, &mixed_binding, nullptr) &&
                    !lie_hip_qwen_q4_gate_half_wave_ds(&wrong_type, &mixed_binding, nullptr),
                "mixed pair accepted the split-width format");
        mixed_binding.tiles = nullptr;
        require(!lie_hip_qwen_routed_mixed_pair(&mixed, &mixed_binding, nullptr) &&
                    !lie_hip_qwen_q4_gate_half_wave_ds(&mixed, &mixed_binding, nullptr) &&
                    ref::launches.empty(), "invalid mixed pair launched");
        for (auto op :
             {LIE_QWEN_ROUTED_IQ2_PAIR, LIE_QWEN_ROUTED_Q2, LIE_QWEN_ROUTED_Q2_SCALED,
              LIE_QWEN_ROUTED_Q2_SCALED_HALF, LIE_QWEN_ROUTED_F16, LIE_QWEN_ROUTED_F16_PAIR}) {
            for (uint32_t type : {7u, 8u, 10u, 12u, 13u, 16u, 30u}) {
                if ((op == LIE_QWEN_ROUTED_IQ2_PAIR && type != 16) ||
                    (op >= LIE_QWEN_ROUTED_Q2 && op <= LIE_QWEN_ROUTED_Q2_SCALED_HALF &&
                     type != 10))
                    continue;
                for (size_t m : {0u, 1u, 127u, 640u, 2560u})
                    for (size_t k : {0u, 64u, 255u, 256u, 640u, 2560u})
                        for (uint32_t bn : {0u, 16u, 48u, 64u, 128u, 256u})
                            for (uint32_t tiles : {0u, 1u, 17u})
                                for (bool packed : {false, true}) {
                                    if (packed && op != LIE_QWEN_ROUTED_Q2 &&
                                        op != LIE_QWEN_ROUTED_IQ2_PAIR)
                                        continue;
                                    compare({op, type, bn, tiles, m, k, packed});
                                }
            }
        }
        // Both original F32 and F16 output branches share geometry.
        for (uint32_t type : {7u, 8u, 12u, 13u})
            for (uint32_t bn : {16u, 48u, 64u})
                compare({LIE_QWEN_ROUTED_F16, type, bn, 3, 129, 256, false}, true);
        for (const uint32_t type : {LIE_GGUF_Q5_1, LIE_GGUF_Q8_0}) {
            lie_qwen_routed_request r{LIE_QWEN_ROUTED_F16_WIDE_DOWN, type, 128, 17, 2560, 640, false};
            auto b = views(r, true);
            ref::launches.clear();
            ref::last_error_queries = 0;
            require(lie_hip_qwen_routed(&r, &b, nullptr), "Q4 wide down launch refused");
            require(ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "Q4 wide down cardinality");
            const auto expected = ref::Launch{"RoutedDownF16Kernel",
                {"RoutedDownF16Kernel",type,128,128,2,false,false,false}, {20,17,1}, {256,1,1},
                {ref::arg(b.weights),ref::arg(b.input),ref::arg(b.tiles),ref::arg(b.bounds),
                 ref::arg(b.rows_in),ref::arg(b.rows_out),ref::arg(b.output_half),2560,640}};
            same(expected, ref::launches.front());
            ref::launches.clear();
            b.output = b.output_half; b.output_half = nullptr;
            require(!lie_hip_qwen_routed(&r, &b, nullptr), "Q4 wide down requires F16 output");
            b.output_half = b.output; b.output = nullptr;
            r.storage_type = LIE_GGUF_MXFP4;
            require(!lie_hip_qwen_routed(&r, &b, nullptr) && ref::launches.empty(),
                    "MXFP4 entered the Gufo Q5_1/Q8_0 kernel");
        }
        const char *lds_override = std::getenv("LIE_DIAG_Q4_DOWN_LDS_FENCE");
        const bool reuse_zero = lie_kernel_variant_enabled(
            true, std::getenv("LIE_DIAG_QWEN_Q4_DOWN_WMMA_ZERO"));
        const char *mxfp4_kernel = reuse_zero ? "RoutedDownWmmaZeroKernel" : "RoutedDownF16Kernel";
        if (lds_override && std::strcmp(lds_override, "1") == 0)
            mxfp4_kernel = "RoutedDownLdsOnlyKernel";
        for (uint32_t bn : {64u, 128u}) {
            lie_qwen_routed_request r{LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN,
                LIE_GGUF_MXFP4, bn, 17, 2560, 640, false};
            auto b = views(r);
            ref::launches.clear();
            ref::last_error_queries = 0;
            require(lie_hip_qwen_routed(&r, &b, nullptr), "MXFP4 wide down launch refused");
            require(ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "MXFP4 wide down cardinality");
            const uint32_t native_stripe = std::strcmp(mxfp4_kernel, "RoutedDownWmmaZeroKernel") == 0
                ? 32u : 0u;
            auto expected = ref::Launch{mxfp4_kernel,
                {mxfp4_kernel,LIE_GGUF_MXFP4,128,bn,2,false,false,false,true,native_stripe},
                {20,17,1}, {256,1,1}, {ref::arg(b.weights),ref::arg(b.input),
                 ref::arg(b.tiles),ref::arg(b.bounds),ref::arg(b.rows_in),ref::arg(b.rows_out),
                 ref::arg(b.output),2560,640}};
            same(expected, ref::launches.front());
            ref::launches.clear();
            ref::last_error_queries = 0;
            const bool optimized = lie_hip_qwen_q4_down_retire16(&r, &b, nullptr);
            require(optimized == (bn == 128), "Q4 prefill transpose accepted the wrong width");
            require(ref::launches.size() == (bn == 128 ? 1u : 0u) &&
                    ref::last_error_queries == (bn == 128 ? 1u : 0u),
                    "Q4 prefill transpose launch cardinality");
            if (optimized) {
                if (native_stripe) expected.tag.output_stripe = 16;
                same(expected, ref::launches.front());
            }
            ref::launches.clear();
            ref::last_error_queries = 0;
            require(!lie_hip_qwen_q4_down_padding_row(&r, &b, nullptr) &&
                    ref::launches.empty() && ref::last_error_queries == 0,
                    "MXFP4 padding row accepted separate maps");
            auto aliased = b;
            aliased.rows_in = aliased.rows_out;
            require(lie_hip_qwen_q4_down_padding_row(&r, &aliased, nullptr) &&
                    ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "MXFP4 padding row refused or changed launch cardinality");
            auto padding = expected;
            padding.args[4] = ref::arg(aliased.rows_in);
            if (native_stripe) {
                padding.kernel = "RoutedDownPadAliasKernel";
                padding.tag.kernel = "RoutedDownPadAliasKernel";
                padding.tag.output_stripe = 32;
            }
            same(padding, ref::launches.front());

            ref::launches.clear();
            b.output_half = b.output;
            b.output = nullptr;
            require(!lie_hip_qwen_routed(&r, &b, nullptr) && ref::launches.empty(),
                    "MXFP4 allowed half output");
            b.output = b.output_half;
            b.output_half = nullptr;
            r.tile_rows = 48;
            require(!lie_hip_qwen_routed(&r, &b, nullptr) && ref::launches.empty(),
                    "MXFP4 allowed unrelated tile map");
        }
        for (uint32_t rows : {1u, 8u, 9u, 2048u, 8192u})
            for (uint32_t used : {1u, 8u})
                for (uint32_t experts : {1u, 256u, 1024u}) {
                    ref::launches.clear();
                    ref::memset_bytes.clear();
                    auto *p = reinterpret_cast<int32_t *>(0x1000);
                    ref::RoutedCompact(p, reinterpret_cast<uint32_t *>(p), p, p, p, p, rows, used,
                                       experts, nullptr);
                    lie_qwen_routed_compact_plan plan;
                    require(lie_qwen_routed_compact_plan_make(rows, used, experts, &plan),
                            "valid compact refused");
                    require(ref::launches.size() == 2 && ref::memset_bytes.size() == 2,
                            "compact sequence");
                    require(plan.rows == ref::RoutedCompactRows(size_t(rows) * used, experts) &&
                                plan.bytes == ref::memset_bytes[0] &&
                                plan.bytes == ref::memset_bytes[1],
                            "compact bytes");
                    require(plan.bounds_grid.x == ref::launches[0].grid.x &&
                                plan.bounds_grid.threads == ref::launches[0].block.x &&
                                plan.scatter_grid.x == ref::launches[1].grid.x &&
                                plan.scatter_grid.threads == ref::launches[1].block.x,
                            "compact grids");
                    ++cases;
                }
        for (uint32_t rows : {0u, 1u, 7u, 8u, 9u, 2048u, 8192u})
            for (uint32_t cols : {639u, 640u, 641u}) {
                ref::launches.clear();
                ref::last_error_queries = 0;
                auto *f = reinterpret_cast<float *>(0x1000);
                auto *h = reinterpret_cast<ref::__half *>(f);
                bool old = ref::PackQ2ScaledRows(f, h, f, rows, cols, nullptr);
                lie_qwen_launch_grid p;
                bool ok = lie_qwen_routed_scaled_pack_plan(rows, cols, &p);
                require(old == ok, "pack eligibility");
                if (ok)
                    require(ref::launches.size() == 1 && p.x == ref::launches[0].grid.x &&
                                p.threads == ref::launches[0].block.x &&
                                ref::last_error_queries == 1,
                            "pack launch/error");
                ++cases;
            }
        // Exercise the real candidate dispatcher against the literal parent's
        // arguments. Only the admitted stage depth changes; output maps,
        // inverse scales and reinterpretation of the half destination do not.
        for (uint32_t tiles : {1u, 13u, 257u}) {
            lie_qwen_routed_request candidate{
                LIE_QWEN_ROUTED_Q2_SCALED_HALF_STAGE4, 10, 48, tiles, 2560, 640, false};
            auto parent = candidate;
            parent.operation = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
            ref::launches.clear(); ref::last_error_queries = 0;
            require(original(parent), "literal Q2 parent refused");
            auto expected = ref::launches[0]; expected.tag.bk = 4;
            ref::launches.clear(); ref::last_error_queries = 0;
            auto binding = views(candidate);
            require(lie_hip_qwen_routed(&candidate, &binding, nullptr), "Q2 stage4 refused");
            require(ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "Q2 stage4 error/cardinality");
            same(expected, ref::launches[0]);
            for (unsigned bad = 0; bad < 8; ++bad) {
                auto rbad = candidate;
                switch (bad) {
                case 0: rbad.m = 2559; break;
                case 1: rbad.k = 768; break;
                case 2: rbad.tile_rows = 16; break;
                case 3: rbad.tile_rows = 64; break;
                case 4: rbad.packed = true; break;
                case 5: rbad.storage_type = LIE_GGUF_IQ2_XXS; break;
                case 6: rbad.tiles = 0; break;
                case 7: rbad.m = SIZE_MAX; break;
                }
                lie_qwen_routed_plan plan, saved;
                std::memset(&plan, 0xa5, sizeof(plan)); saved = plan;
                ref::launches.clear();
                require(!lie_qwen_routed_plan_make(&rbad, &plan) &&
                            !std::memcmp(&plan, &saved, sizeof(plan)),
                        "Q2 stage4 invalid plan changed output");
                require(!lie_hip_qwen_routed(&rbad, &binding, nullptr) &&
                            ref::launches.empty(), "invalid Q2 stage4 launched");
            }
            auto absent = binding; absent.inverse = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 inverse missing");
            absent = binding; absent.output_half = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 half output missing");
            ++cases;
        }
        for (uint32_t tiles : {1u, 13u, 257u}) {
            lie_qwen_routed_request candidate{
                LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE, 10, 48, tiles, 2560, 640, false};
            auto parent = candidate;
            parent.operation = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
            ref::launches.clear(); ref::last_error_queries = 0;
            require(original(parent), "literal Q2 parent refused");
            auto expected = ref::launches[0]; expected.kernel = "RoutedQ2WaveStageKernel";
            expected.tag.kernel = "RoutedQ2WaveStageKernel";
            ref::launches.clear(); ref::last_error_queries = 0;
            auto binding = views(candidate);
            require(lie_hip_qwen_routed(&candidate, &binding, nullptr), "Q2 wave stage refused");
            require(ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "Q2 wave stage error/cardinality");
            same(expected, ref::launches[0]);
            for (unsigned bad = 0; bad < 8; ++bad) {
                auto rbad = candidate;
                switch (bad) {
                case 0: rbad.m = 2559; break;
                case 1: rbad.k = 768; break;
                case 2: rbad.tile_rows = 16; break;
                case 3: rbad.tile_rows = 64; break;
                case 4: rbad.packed = true; break;
                case 5: rbad.storage_type = LIE_GGUF_IQ2_XXS; break;
                case 6: rbad.tiles = 0; break;
                case 7: rbad.m = SIZE_MAX; break;
                }
                lie_qwen_routed_plan plan, saved;
                std::memset(&plan, 0xa5, sizeof(plan)); saved = plan;
                ref::launches.clear();
                require(!lie_qwen_routed_plan_make(&rbad, &plan) &&
                            !std::memcmp(&plan, &saved, sizeof(plan)),
                        "Q2 wave stage invalid plan changed output");
                require(!lie_hip_qwen_routed(&rbad, &binding, nullptr) &&
                            ref::launches.empty(), "invalid Q2 wave stage launched");
            }
            auto absent = binding; absent.inverse = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 inverse missing");
            absent = binding; absent.output_half = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 half output missing");
            ++cases;
        }
        for (uint32_t tiles : {1u, 13u, 257u}) {
            lie_qwen_routed_request candidate{
                LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS, 10, 48, tiles, 2560, 640, false};
            auto parent = candidate;
            parent.operation = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
            ref::launches.clear(); ref::last_error_queries = 0;
            require(original(parent), "literal Q2 parent refused");
            auto expected = ref::launches[0]; expected.kernel = "RoutedQ2BankedStorageKernel";
            expected.tag.kernel = "RoutedQ2BankedStorageKernel";
            ref::launches.clear(); ref::last_error_queries = 0;
            auto binding = views(candidate);
            require(lie_hip_qwen_routed(&candidate, &binding, nullptr), "Q2 bank layout refused");
            require(ref::launches.size() == 1 && ref::last_error_queries == 1,
                    "Q2 bank layout error/cardinality");
            same(expected, ref::launches[0]);
            for (unsigned bad = 0; bad < 8; ++bad) {
                auto rbad = candidate;
                switch (bad) {
                case 0: rbad.m = 2559; break;
                case 1: rbad.k = 768; break;
                case 2: rbad.tile_rows = 16; break;
                case 3: rbad.tile_rows = 64; break;
                case 4: rbad.packed = true; break;
                case 5: rbad.storage_type = LIE_GGUF_IQ2_XXS; break;
                case 6: rbad.tiles = 0; break;
                case 7: rbad.m = SIZE_MAX; break;
                }
                lie_qwen_routed_plan plan, saved;
                std::memset(&plan, 0xa5, sizeof(plan)); saved = plan;
                ref::launches.clear();
                require(!lie_qwen_routed_plan_make(&rbad, &plan) &&
                            !std::memcmp(&plan, &saved, sizeof(plan)),
                        "Q2 bank layout invalid plan changed output");
                require(!lie_hip_qwen_routed(&rbad, &binding, nullptr) &&
                            ref::launches.empty(), "invalid Q2 bank layout launched");
            }
            auto absent = binding; absent.inverse = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 inverse missing");
            absent = binding; absent.output_half = nullptr;
            require(!lie_qwen_routed_bindings_valid(&candidate, &absent), "Q2 half output missing");
            ++cases;
        }
        lie_qwen_routed_plan p;
        lie_qwen_routed_request r{LIE_QWEN_ROUTED_Q2, 10, 64, 1, SIZE_MAX, 640, false};
        require(!lie_qwen_routed_plan_make(&r, &p), "row overflow accepted");
        r.m = 640;
        r.packed = true;
        r.operation = LIE_QWEN_ROUTED_Q2_SCALED;
        require(!lie_qwen_routed_plan_make(&r, &p), "invalid scaled packed representation");
        require(lie_qwen_routed_compact_rows(SIZE_MAX, 1) == 0, "compact overflow");
        lie_qwen_routed_compact_plan cp;
        require(!lie_qwen_routed_compact_plan_make(1, 8, 1025, &cp), "LDS expert overflow");
        require(!lie_qwen_routed_compact_plan_make(UINT32_MAX, 8, 256, &cp), "slot overflow");
        auto *f = reinterpret_cast<float *>(0x1000);
        auto *i = reinterpret_cast<int32_t *>(f);
        lie_qwen_routed_bindings b{f, f, f, f, f, i, i, i, i, f, nullptr};
        r = {LIE_QWEN_ROUTED_F16, 8, 16, 1, 640, 640, false};
        require(lie_qwen_routed_bindings_valid(&r, &b), "valid F32 output binding");
        b.output_half = f;
        require(!lie_qwen_routed_bindings_valid(&r, &b), "ambiguous output binding");
        b.output = nullptr;
        require(lie_qwen_routed_bindings_valid(&r, &b), "valid F16 output binding");
        b.bounds = nullptr;
        require(!lie_qwen_routed_bindings_valid(&r, &b), "null routing bounds");
        std::cout << "Original routed host launch comparisons: " << cases
                  << "; no GPU execution.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
