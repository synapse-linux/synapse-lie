// SPDX-License-Identifier: MIT
#include "lie/qwen_moe_vector.h"
#include "reference/qwen_moe_vector_launch.hpp"
#include <iostream>
#include <cstring>
#include <limits>
// Compile actual enqueue dispatchers with host tags, excluding GPU arithmetic.
#define LIE_HIP_QWEN_MOE_VECTOR_HPP
#define LIE_HIP_QWEN_MOE_BATCH_WAVE64_HPP
namespace lie::qwen_hip::moe_vector {
using namespace lie::moe_vector_reference;
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...)                               \
    ((void)stream, lie::moe_vector_reference::record(kernel, grid, block, __VA_ARGS__))
#include "../kernels/hip/qwen_flash/moe_vector.hip"
#include "../kernels/hip/qwen_flash/moe_batch_wave64.hip"
#undef hipLaunchKernelGGL
namespace ref = lie::moe_vector_reference;
static_assert(sizeof(ref::MoeBatchGroup) == sizeof(lie_qwen_moe_batch_group));
static_assert(alignof(ref::MoeBatchGroup) == alignof(lie_qwen_moe_batch_group));
static_assert(offsetof(ref::MoeBatchGroup, slots) == offsetof(lie_qwen_moe_batch_group, slots));
static void require(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(what);
}
static unsigned cases = 0;
static void same(const ref::Launch &a, const ref::Launch &b) {
    require(std::string(a.tag.name) == b.tag.name && a.tag.type == b.tag.type &&
                a.tag.rows == b.tag.rows && a.tag.tokens == b.tag.tokens &&
                a.tag.gated == b.tag.gated && a.tag.single == b.tag.single &&
                a.grid.x == b.grid.x && a.grid.y == b.grid.y && a.grid.z == b.grid.z &&
                a.block.x == b.block.x && a.block.y == b.block.y && a.block.z == b.block.z &&
                a.args == b.args,
            "original/owned kernel, template, grid or argument mismatch");
}
static void compare(lie_qwen_moe_vector_shape s) {
    auto *w = reinterpret_cast<void *>(0x1000);
    auto *up = reinterpret_cast<void *>(0x2000);
    auto *x = reinterpret_cast<ref::block_q8_1 *>(0x3000);
    auto *ids = reinterpret_cast<int32_t *>(0x4000);
    auto *groups = reinterpret_cast<int32_t *>(0x5000);
    auto *out = reinterpret_cast<float *>(0x6000);
    ref::launches.clear();
    if (s.gated)
        ref::mul_mat_vec_moe_gated(w, up, static_cast<ref::QuantType>(s.storage_type), x, ids,
                                   groups, out, s.k, s.m, s.tokens, s.used, s.input_stride,
                                   nullptr);
    else
        ref::mul_mat_vec_moe_dispatch(w, static_cast<ref::QuantType>(s.storage_type), x, ids, out,
                                      s.k, s.m, s.tokens, s.used, s.input_stride, nullptr);
    const auto original = ref::launches;
    ref::launches.clear();
    require(lie_hip_qwen_moe_vector(&s, w, s.gated ? up : nullptr, x, ids, groups, out, nullptr),
            "valid owned vector refused");
    require(original.size() == ref::launches.size(), "original/owned launch count");
    for (size_t i = 0; i < original.size(); ++i)
        same(original[i], ref::launches[i]);
    lie_qwen_moe_vector_plan p;
    require(lie_qwen_moe_vector_plan_make(&s, &p), "valid plan refused");
    require(p.count == original.size(), "plan/actual step count");
    for (size_t i = 0; i < original.size(); ++i) {
        auto a = original[i];
        auto b = p.steps[i];
        require(a.grid.x == b.grid.x && a.grid.y == b.grid.y && a.grid.z == b.grid.z &&
                    a.block.x == b.block_x && a.block.y == b.block_y &&
                    a.block.x * a.block.y == b.grid.threads,
                "plan/original geometry");
    }
    ++cases;
}
int main() {
    try {
        for (uint32_t type : {7u, 8u, 10u, 12u, 13u, 16u})
            for (uint32_t k : {256u, 512u, 640u, 768u, 2560u, 8192u}) {
                if (k % (type == 7 || type == 8 ? 32u : 256u))
                    continue;
                for (uint32_t rows : {1u, 2u, 3u, 127u, 640u, 2560u})
                    for (uint32_t tokens : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 20u, 21u, 32u, 64u})
                        for (uint32_t used : {1u, 8u, 10u, 32u}) {
                            compare({type, k, rows, tokens, used, ((k + 511) / 512 * 512) / 32,
                                     false, false});
                            if ((type == 12 && tokens <= 64) ||
                                ((type == 8 || type == 13 || type == 16) && tokens <= 8))
                                compare({type, k, rows, tokens, used, ((k + 511) / 512 * 512) / 32,
                                         true, false});
                        }
            }
        lie_qwen_moe_vector_shape fixed{10, 768, 2560, 10, 1, 32, false, true};
        lie_qwen_moe_vector_plan fp;
        require(lie_qwen_moe_vector_plan_make(&fixed, &fp) && fp.count == 1 &&
                    fp.steps[0].grid.x == 640 && fp.steps[0].grid.z == 2 &&
                    fp.steps[0].block_x == 32 && fp.steps[0].block_y == 8 && fp.row_stride == 3 &&
                    fp.output_stride == 2560 && fp.expert_stride == 7680,
                "fixed original Q2 geometry");
        auto *a = reinterpret_cast<void *>(0x1000);
        auto *i = reinterpret_cast<int32_t *>(0x2000);
        auto *o = reinterpret_cast<float *>(0x3000);
        ref::launches.clear();
        auto *packed = reinterpret_cast<void *>(0x4000);
        ref::fixed_q2(a, packed, i, o, nullptr);
        auto expected = ref::launches;
        ref::launches.clear();
        require(lie_hip_qwen_moe_vector(&fixed, a, nullptr, packed, i, nullptr, o, nullptr),
                "fixed vector refused");
        require(ref::launches.size() == expected.size(), "fixed Q2 launch count");
        same(expected[0], ref::launches[0]);
        ++cases;
        const lie_qwen_moe_vector_shape mxfp4{39, 640, 2560, 2, 10, 20,
                                               false, false};
        lie_qwen_moe_vector_plan mp{};
        require(lie_qwen_moe_vector_plan_make(&mxfp4, &mp) &&
                    mp.row_stride == 20 && mp.expert_stride == 51200 &&
                    mp.count == 1 && mp.steps[0].operation == LIE_QWEN_MOE_VECTOR,
                "MXFP4 predictor down projection did not select vector geometry");
        const lie_qwen_experts_request mxfp4_prefill{{39, 640, 2560, 512},
                                                       64, 10, 64, 640, true};
        require(lie_qwen_experts_route_select(&mxfp4_prefill) ==
                    LIE_QWEN_EXPERTS_VECTOR,
                "MXFP4 predictor reached a Q4/Q8-only tiled path");
        ref::launches.clear();
        require(lie_hip_qwen_moe_vector(&mxfp4, a, nullptr, packed, i, nullptr,
                                        o, nullptr) &&
                    ref::launches.size() == 1 &&
                    ref::launches[0].tag.type == 39,
                "MXFP4 predictor did not reach its numerical kernel");
        ++cases;
        for (uint32_t type : {7u, 8u, 10u, 12u, 13u, 16u})
            for (uint32_t k : {256u, 640u, 768u, 2560u})
                for (uint32_t logical : {0u, 256u, 640u})
                    for (uint32_t tokens : {1u, 2u, 8u, 9u, 64u})
                        for (bool gated : {false, true}) {
                            if (k % (type == 7 || type == 8 ? 32u : 256u) || logical > k ||
                                (gated && (type == 7 || type == 10 || (type != 12 && tokens > 8))))
                                continue;
                            lie_qwen_moe_scratch_plan p;
                            require(lie_qwen_moe_scratch_plan_make(type, k, logical, tokens, 512, 8,
                                                                   gated, &p),
                                    "valid scratch refused");
                            size_t padded = (k + 511) / 512 * 512, expected = 0;
                            if (gated && tokens > 1)
                                expected =
                                    tokens > 8
                                        ? sizeof(int32_t) +
                                              size_t(tokens) * 8 * sizeof(ref::MoeBatchGroup)
                                        : size_t(tokens) * 8 * (tokens + 1) * sizeof(int32_t);
                            require(p.padded_k == padded &&
                                        p.q8_bytes == size_t(tokens) * padded * 36 / 32 &&
                                        p.group_bytes == expected &&
                                        p.total_bytes == p.q8_bytes + expected,
                                    "original scratch layout differs");
                            ++cases;
                        }
        lie_qwen_moe_vector_plan p;
        std::memset(&p, 0x5a, sizeof(p));
        auto saved = p;
        auto bad = fixed;
        bad.storage_type = 0;
        require(!lie_qwen_moe_vector_plan_make(&bad, &p) && std::memcmp(&p, &saved, sizeof(p)) == 0,
                "invalid format changed plan");
        bad = fixed;
        bad.k = 640;
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "invalid fixed physicalK accepted");
        bad = {12, 256, 640, 65, 8, 16, true, false};
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "grouped batch overflow accepted");
        bad = {13, 256, 640, 9, 8, 16, true, false};
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "Q5 grouped batch overflow accepted");
        bad = {12, 256, 640, 8, 33, 16, true, false};
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "slot mask overflow accepted");
        bad = {10, 768, UINT32_MAX, 10, 1, 32, false, false};
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "signed row overflow accepted");
        bad = {10, UINT32_C(0xffffff00), 1, 1, 1, UINT32_C(0xffffff00) / 32, false, false};
        require(!lie_qwen_moe_vector_plan_make(&bad, &p), "unsigned cast of negative K accepted");
        require(!lie_qwen_moe_batch_wave64_plan_make(UINT32_C(0xffffff00), 1, 1,
                                                     UINT32_C(0xffffff00) / 32, &p),
                "wave64 unsigned cast of negative K accepted");
        lie_qwen_moe_scratch_plan sp;
        require(!lie_qwen_moe_scratch_plan_make(10, 768, 641, 10, 512, 1, false, &sp),
                "partial logical block accepted");
        require(!lie_hip_qwen_moe_vector(&fixed, nullptr, nullptr, a, i, nullptr, o, nullptr),
                "null weights accepted");
        std::cout << "Original routed MMVQ actual-dispatch/scratch comparisons: " << cases
                  << "; no GPU execution.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
