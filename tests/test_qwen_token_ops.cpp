// SPDX-License-Identifier: MIT
#include "lie/qwen_token_ops.h"
#include "lie/hip_gpu_selection.h"
#include "reference/qwen_token_ops_launch.hpp"
#include <iostream>
#include <cstring>
#include <limits>
// Actual bridge compiled with launch-recording tags; device bodies excluded.
#define LIE_HIP_EMBEDDING_NORM_HPP
#define LIE_HIP_ROUTER_MOE_HPP
#define LIE_HIP_MTP_HIDDEN_HPP
#define LIE_HIP_SELECTION_HPP
namespace lie::qwen_hip::token_ops {
using namespace lie::token_ops_reference;
}
namespace lie::gpu_selection_hip {
using namespace lie::token_ops_reference;
}
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...)                               \
    ((void)stream, lie::token_ops_reference::record(kernel, grid, block, __VA_ARGS__))
#include "../kernels/hip/qwen_flash/embedding_norm.hip"
#include "../kernels/hip/qwen_flash/router_moe.hip"
#include "../kernels/hip/qwen_flash/mtp_hidden.hip"
#include "../kernels/hip/selection.hip"
#undef hipLaunchKernelGGL
namespace ref = lie::token_ops_reference;
static_assert(sizeof(ref::ArgmaxCandidate) == sizeof(lie_gpu_argmax_candidate));
static_assert(alignof(ref::ArgmaxCandidate) == alignof(lie_gpu_argmax_candidate));
static_assert(offsetof(ref::ArgmaxCandidate, value) == offsetof(lie_gpu_argmax_candidate, value));
static_assert(offsetof(ref::ArgmaxCandidate, index) == offsetof(lie_gpu_argmax_candidate, index));
static void require(bool v, const char *what) {
    if (!v)
        throw std::runtime_error(what);
}
static unsigned comparisons = 0;
template <class Original, class Owned> void compare(Original old, Owned now) {
    ref::reset();
    old();
    auto launches = ref::launches;
    auto memsets = ref::memsets;
    auto queries = ref::queries;
    ref::reset();
    require(now(), "valid owned call refused");
    require(queries == ref::queries && launches.size() == ref::launches.size() &&
                memsets.size() == ref::memsets.size(),
            "launch/memset/query count mismatch");
    for (size_t i = 0; i < launches.size(); ++i) {
        const auto &a = launches[i];
        const auto &b = ref::launches[i];
        require(std::string(a.tag.name) == b.tag.name && a.tag.variant == b.tag.variant &&
                    a.grid.x == b.grid.x && a.grid.y == b.grid.y && a.grid.z == b.grid.z &&
                    a.block.x == b.block.x && a.block.y == b.block.y && a.block.z == b.block.z &&
                    a.args == b.args,
                "actual dispatch/argument mismatch");
    }
    for (size_t i = 0; i < memsets.size(); ++i)
        require(memsets[i].pointer == ref::memsets[i].pointer &&
                    memsets[i].value == ref::memsets[i].value &&
                    memsets[i].bytes == ref::memsets[i].bytes,
                "memset mismatch");
    ++comparisons;
}
static void topk_rows_policy() {
    lie_qwen_token_shape s{};
    s.experts = 512; s.used = 10; s.stride = 513;
    require(!lie_qwen_router_topk_rows_candidate(nullptr, 8, false), "null top-k shape");
    for (uint32_t rows : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, UINT32_MAX}) {
        s.rows = rows;
        for (uint32_t capacity : {0u, 1u, 2u, 7u, 8u, 2048u})
            for (bool prefill : {false, true})
                require(lie_qwen_router_topk_rows_candidate(&s, capacity, prefill) ==
                            (!prefill && rows >= 2 && rows <= 8 && rows <= capacity),
                        "top-k row/capacity/phase boundary");
    }
    s.rows = 8;
    for (uint32_t experts : {0u, 511u, 512u, 513u, 1024u, UINT32_MAX}) {
        s.experts = experts;
        require(lie_qwen_router_topk_rows_candidate(&s, 8, false) == (experts == 512),
                "top-k expert envelope");
    }
    s.experts = 512;
    for (uint32_t used : {0u, 1u, 7u, 8u, 9u, 10u, 11u, 32u, UINT32_MAX}) {
        s.used = used;
        require(lie_qwen_router_topk_rows_candidate(&s, 8, false) == (used == 10),
                "top-k selected-expert envelope");
    }
    s.used = 10;
    for (uint32_t stride : {0u, 511u, 512u, 513u, 514u, UINT32_MAX}) {
        s.stride = stride;
        require(lie_qwen_router_topk_rows_candidate(&s, 8, false) == (stride == 513),
                "top-k shared-gate stride envelope");
    }
}
int main() {
    try {
        topk_rows_policy();
        auto *a = reinterpret_cast<float *>(0x1000);
        auto *b = reinterpret_cast<float *>(0x2000);
        auto *c = reinterpret_cast<float *>(0x3000);
        auto *d = reinterpret_cast<float *>(0x4000);
        auto *out = reinterpret_cast<float *>(0x5000);
        auto *ids = reinterpret_cast<int32_t *>(0x6000);
        auto *counts = reinterpret_cast<uint32_t *>(0x7000);
        auto *half = reinterpret_cast<ref::__half *>(0x8000);
        for (uint32_t rows : {1u, 2u, 8u, 9u, 17u, 1025u, 2048u, 8192u}) {
            for (uint32_t width : {32u, 128u, 256u, 640u, 2560u})
                for (uint32_t streams : {1u, 4u, 8u})
                    for (uint32_t storage : {0u, 1u, 8u, 30u})
                        compare(
                            [&] {
                                ref::EmbedTokens(a, static_cast<ref::WeightType>(storage), ids, out,
                                                 rows, width, streams, nullptr);
                            },
                            [&] {
                                return lie_hip_qwen_embed(a, storage, ids, out, rows, width,
                                                          streams, nullptr);
                            });
            for (uint32_t dim : {32u, 128u, 256u, 640u, 2560u})
                for (uint32_t groups : {1u, 2u, 4u, 8u})
                    for (bool gamma : {false, true})
                        compare(
                            [&] {
                                ref::RmsNormRows(a, gamma ? b : nullptr, out, rows, dim, groups,
                                                 1e-6f, nullptr);
                            },
                            [&] {
                                return lie_hip_qwen_rms(a, gamma ? b : nullptr, out, rows, dim,
                                                        groups, 1e-6f, nullptr);
                            });
            for (uint32_t experts : {1u, 64u, 256u, 511u, 512u, 513u, 1024u})
                for (uint32_t k : {1u, 8u, 32u})
                    if (k <= experts)
                        for (uint32_t pad : {0u, 7u}) {
                            compare(
                                [&] {
                                    ref::RouterTopK(a, experts + pad, ids, b, rows, experts, k,
                                                    nullptr);
                                },
                                [&] {
                                    return lie_hip_qwen_router(a, experts + pad, ids, b, rows,
                                                               experts, k, nullptr);
                                });
                            compare(
                                [&] { ref::ExpertCounts(ids, counts, rows, experts, k, nullptr); },
                                [&] {
                                    return lie_hip_qwen_expert_counts(ids, counts, rows, experts, k,
                                                                      nullptr);
                                });
                        }
            for (uint32_t dim : {1u, 31u, 32u, 127u, 128u, 256u, 640u, 2560u})
                for (uint32_t k : {1u, 8u, 32u})
                    for (uint32_t stride : {1u, 4u}) {
                        compare(
                            [&] {
                                ref::MoeEpilogue(a, b, c, d, stride, out, rows, k, dim, nullptr);
                            },
                            [&] {
                                return lie_hip_qwen_moe_epilogue(LIE_QWEN_TOKEN_MOE_SCALAR, a, b, c,
                                                                 d, stride, out, rows, k, dim,
                                                                 nullptr);
                            });
                        compare(
                            [&] {
                                ref::MoeEpilogueVec4(a, b, c, d, stride, out, rows, k, dim,
                                                     nullptr);
                            },
                            [&] {
                                return lie_hip_qwen_moe_epilogue(LIE_QWEN_TOKEN_MOE_VEC4, a, b, c,
                                                                 d, stride, out, rows, k, dim,
                                                                 nullptr);
                            });
                        if (dim % 4 == 0)
                            compare(
                                [&] {
                                    ref::MoeEpilogueVec4F16(half, b, c, d, stride, out, rows, k,
                                                            dim, nullptr);
                                },
                                [&] {
                                    return lie_hip_qwen_moe_epilogue(LIE_QWEN_TOKEN_MOE_HALF, half,
                                                                     b, c, d, stride, out, rows, k,
                                                                     dim, nullptr);
                                });
                    }
            for (uint32_t width : {1u, 3u, 4u, 255u, 256u, 1025u, 2560u, 10240u}) {
                // One misaligned view is enough to require the scalar fallback.
                for (uint32_t misaligned : {0u, 1u, 2u, 3u}) {
                    auto *base = reinterpret_cast<float *>(uintptr_t(a) + (misaligned == 1 ? 4 : 0));
                    auto *alt = reinterpret_cast<float *>(uintptr_t(b) + (misaligned == 2 ? 4 : 0));
                    auto *dst = reinterpret_cast<float *>(uintptr_t(out) + (misaligned == 3 ? 4 : 0));
                    compare([&] { ref::MtpHidden(base, alt, ids, dst, rows, width, nullptr); },
                            [&] { return lie_hip_qwen_mtp_hidden(base, alt, ids, dst,
                                                                 rows, width, nullptr); });
                    for (uint32_t streams : {1u, 3u, 4u, 8u})
                        compare([&] { ref::MtpAddEmbedding(base, dst, rows, width, streams, nullptr); },
                                [&] { return lie_hip_qwen_mtp_embed(base, dst, rows,
                                                                    width, streams, nullptr); });
                }
            }
            if (rows <= 7) {
                ref::GreedyPenaltyRows penalties{};
                penalties.penalties = reinterpret_cast<const lie_sampling_penalty *>(c);
                for (uint32_t i = 0; i <= rows; ++i) penalties.offsets[i] = i * 3;
                auto *partial = reinterpret_cast<ref::PenaltyArgmaxCandidate *>(b);
                auto *chosen = reinterpret_cast<ref::ArgmaxCandidate *>(out);
                compare([&] { ref::PenalizedArgmax(a, penalties, 1.1f, 0.2f, -0.3f,
                                                  partial, chosen, rows, 248320, nullptr); },
                        [&] { return lie_hip_penalized_argmax(a, penalties, 1.1f, 0.2f, -0.3f,
                                    partial, reinterpret_cast<lie_gpu_argmax_candidate *>(out),
                                    rows, 248320, nullptr); });
            }
            for (uint32_t vocab : {1u, 63u, 64u, 1023u, 1024u, 1025u, 248320u, UINT32_C(1048576)}) {
                auto *candidate = reinterpret_cast<ref::ArgmaxCandidate *>(b);
                auto *owned = reinterpret_cast<lie_gpu_argmax_candidate *>(b);
                compare([&] { ref::Argmax(a, candidate, ids, rows, vocab, nullptr); },
                        [&] { return lie_hip_argmax(a, owned, ids, rows, vocab, nullptr); });
                compare(
                    [&] {
                        ref::GatherArgmaxCandidates(a, counts, candidate, rows, vocab, nullptr);
                    },
                    [&] {
                        return lie_hip_gather_candidates(a, counts, owned, rows, vocab, nullptr);
                    });
            }
        }
        for (uint32_t vocab : {1u, 2u, 63u, 64u, 65u, 1023u, 1024u, 1025u, 2048u, 16384u, 248320u,
                               1048576u, 16777216u, UINT32_C(2147483647)}) {
            auto *scratch = reinterpret_cast<uint32_t *>(ids);
            compare(
                [&] { ref::MtpTopCandidates(a, counts, scratch, out, vocab, nullptr); },
                [&] { return lie_hip_topk_candidates(a, counts, scratch, out, vocab, nullptr); });
            require(ref::MtpCandidateWorkspaceSize(vocab) == lie_gpu_topk_workspace_ids(vocab),
                    "topk workspace differs");
            lie_gpu_topk_plan p;
            require(lie_gpu_topk_plan_make(vocab, &p) && p.steps[p.count - 1].destination == 0,
                    "final topk destination");
        }
        for (uint32_t hidden : {0u, 1u, 3u, 4u, 255u, 256u, 257u, 2560u, 10240u}) {
            require(lie_qwen_hc_inject_parts(hidden, false) == ref::HcInjectParts(hidden),
                    "scalar inject parts");
            require(lie_qwen_hc_inject_parts(hidden, true) == ref::HcInjectPartsVec4(hidden),
                    "vec4 inject parts");
        }
        lie_qwen_token_plan p;
        std::memset(&p, 0x5a, sizeof(p));
        auto saved = p;
        lie_qwen_token_shape s = {};
        s.rows = 1;
        s.width = 256;
        s.groups = 0;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_RMS, &s, &p) &&
                    std::memcmp(&p, &saved, sizeof(p)) == 0,
                "invalid RMS modified plan");
        s.groups = 3;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_RMS, &s, &p),
                "truncated RMS group accepted");
        s.width = 3;
        s.used = 8;
        s.stride = 1;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_MOE_HALF, &s, &p),
                "unsafe half vec4 tail accepted");
        s.width = 32;
        s.streams = 1;
        s.storage_type = 12;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_EMBED, &s, &p),
                "unsupported embed format accepted");
        s.experts = 1025;
        s.used = 8;
        s.stride = 2048;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_ROUTER, &s, &p),
                "router LDS overflow accepted");
        s.experts = 1024;
        s.used = 33;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_ROUTER, &s, &p),
                "router topk overflow accepted");
        lie_gpu_argmax_plan ap;
        require(!lie_gpu_argmax_plan_make(UINT32_MAX, 100, &ap),
                "argmax scratch index overflow accepted");
        lie_gpu_topk_plan tp;
        require(!lie_gpu_topk_plan_make(0, &tp) && !lie_gpu_topk_plan_make(UINT32_MAX, &tp),
                "invalid signed vocabulary accepted");
        require(!lie_hip_topk_candidates(a, counts, reinterpret_cast<uint32_t *>(ids), nullptr, 64,
                                         nullptr),
                "null score binding accepted");
        ref::GreedyPenaltyRows penalties{};
        lie_gpu_argmax_plan penalty_plan;
        require(lie_gpu_penalty_argmax_plan_make(7, 248320, &penalty_plan) &&
                    penalty_plan.scratch_bytes == 7 * LIE_GPU_ARGMAX_PARTS *
                                                  sizeof(lie_gpu_penalty_argmax_candidate),
                "FP64 penalty scratch geometry");
        require(!lie_gpu_penalty_argmax_plan_make(8, 248320, &penalty_plan),
                "penalty offsets overrun accepted");
        auto *partial = reinterpret_cast<lie_gpu_penalty_argmax_candidate *>(b);
        auto *chosen = reinterpret_cast<lie_gpu_argmax_candidate *>(out);
        ref::reset();
        penalties.offsets[1] = 2;
        require(!lie_hip_penalized_argmax(a, penalties, 1, 0, 0, partial, chosen, 1,
                                          248320, nullptr), "null penalty history accepted");
        penalties.penalties = reinterpret_cast<const lie_sampling_penalty *>(c);
        penalties.offsets[2] = 1;
        require(!lie_hip_penalized_argmax(a, penalties, 1, 0, 0, partial, chosen, 2,
                                          248320, nullptr), "unordered penalty offsets accepted");
        require(!lie_hip_penalized_argmax(a, {}, 0, 0, 0, partial, chosen, 1,
                                          248320, nullptr), "invalid repeat accepted");
        require(ref::launches.empty(), "invalid binding launched device work");
        s.rows = 1; s.width = UINT32_MAX; s.streams = 4;
        require(!lie_qwen_token_plan_make(LIE_QWEN_TOKEN_MTP_EMBED_VEC4, &s, &p),
                "MTP stream extent overflow accepted");
        std::cout << "Original token/selection actual-dispatch comparisons: " << comparisons
                  << "; no GPU execution.\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
