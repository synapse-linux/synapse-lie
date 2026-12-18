// SPDX-License-Identifier: MIT
#include "lie/qwen_moe_vector.h"
#include "lie/gguf.h"
#include "reference/qwen_moe_vector_launch.hpp"
#include <iostream>
#include <cstring>
#include <limits>
// Compile actual enqueue dispatchers with host tags, excluding GPU arithmetic.
#define LIE_HIP_QWEN_MOE_VECTOR_HPP
#define LIE_HIP_QWEN_MOE_BATCH_WAVE64_HPP
#define LIE_QWEN_MXFP4_ROWS4_GFX1151 1
#define LIE_QWEN_Q4_GATE_ONE_GFX1151 1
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
// Original UD layer 2 uses Q5_K gate/up and Q8_0 down. The Point carry
// correction belongs only to the grouped vector kernel. This host test
// guards dispatch. The separate device replay checks numerical parity.
static void point_ud_gate_contract() {
    const lie_qwen_expert_binding gate{LIE_GGUF_Q5_K, 2560, 640, 512};
    for (uint32_t n = 1; n <= 8; ++n) {
        lie_qwen_gated_experts_request request{gate, gate, n, 10, false};
        require(lie_qwen_gated_experts_route_select(&request) ==
                    LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR, "Missing UD vector route");
        const lie_qwen_moe_vector_shape shape{gate.storage_type, gate.k, gate.m, n, 10, 80, true, false};
        lie_qwen_moe_vector_plan plan{};
        require(lie_qwen_moe_vector_plan_make(&shape, &plan), "Missing UD gate plan");
        if (n == 1)
            require(plan.count == 1 && plan.steps[0].operation == LIE_QWEN_MOE_VECTOR,
                    "C1 entered grouped UD gate");
        else
            require(plan.count == 2 && plan.steps[0].operation == LIE_QWEN_MOE_GROUP_SLOTS &&
                        plan.steps[1].operation == LIE_QWEN_MOE_GROUPED,
                    "UD cohort lost grouped execution");
        request.prefill = true;
        require(lie_qwen_gated_experts_route_select(&request) !=
                    LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR, "Prefill entered UD gated vector");
    }
}

static void expert_input_loan_contract() {
    for (const uint32_t type : {LIE_GGUF_IQ2_XXS, LIE_GGUF_Q4_K}) {
        const lie_qwen_expert_binding gate{type, 2560, 640, 512};
        const lie_qwen_gated_experts_request request{gate, gate, 1, 10, false};
        require(lie_qwen_moe_input_reuse_eligible(&request), "Original one-row gate input refused");
        auto changed = request;
        changed.prefill = true;
        require(!lie_qwen_moe_input_reuse_eligible(&changed), "Prefill borrowed a decode row");
        changed = request;
        changed.tokens = 2;
        require(!lie_qwen_moe_input_reuse_eligible(&changed), "Batched decode borrowed a single row");
        changed = request;
        changed.used = 9;
        require(!lie_qwen_moe_input_reuse_eligible(&changed), "Mismatched fan-out used a borrowed row");
        changed = request;
        changed.up.k = 768;
        require(!lie_qwen_moe_input_reuse_eligible(&changed), "Different gate/up widths share an input");
    }
    const lie_qwen_expert_binding other{LIE_GGUF_Q8_0, 2560, 640, 512};
    const lie_qwen_gated_experts_request request{other, other, 1, 10, false};
    require(!lie_qwen_moe_input_reuse_eligible(&request), "Unsupported routed format used a borrowed row");
    for (uint32_t position = 0; position <= 8320; ++position) {
        require(lie_qwen_moe_input_reuse_default(position, true) ==
                    (position >= 8192 && position < 8320),
                "Q2 input reuse escaped the measured 8K suffix");
        require(!lie_qwen_moe_input_reuse_default(position, false),
                "Q4 input reuse should stay opt-in");
    }
    require(!lie_qwen_moe_input_reuse_default(UINT32_MAX, true), "Late context enabled reuse");
    constexpr uint64_t prefix = UINT64_C(1) << 35;
    constexpr uint64_t native = (UINT64_C(1) << 50) | 9;
    constexpr uint64_t loan = UINT64_C(1) << 54;
    require(lie_qwen_moe_input_reuse_graph_key(native, false) == native,
            "Native graph key changed");
    require(lie_qwen_moe_input_reuse_graph_key(native, true) == (native | loan) &&
                lie_qwen_moe_input_reuse_graph_key(native | prefix, true) == (native | prefix | loan),
            "Input reuse did not acquire distinct prefix and suffix graph keys");
}
static void routed_gate_pack_contract() {
    const lie_qwen_expert_binding gate{LIE_GGUF_Q4_K, 2560, 640, 512};
    const lie_qwen_expert_binding down{LIE_GGUF_MXFP4, 640, 2560, 512};
    const lie_qwen_moe_host_request q4{gate, gate, down, 1, 10, 2560, 640, 4, 320,
                                      false, true, true};
    constexpr size_t bytes = 11520;
    require(lie_qwen_moe_q4_gate_pack_eligible(&q4, true, bytes), "Q4 pack refused");
    require(!lie_qwen_moe_q4_gate_pack_eligible(&q4, false, bytes), "Non-AR route admitted");
    require(!lie_qwen_moe_q4_gate_pack_eligible(&q4, true, bytes - 1), "Short pack loan admitted");
    require(!lie_qwen_moe_q4_gate_pack_eligible(nullptr, true, bytes), "Missing model admitted");
    auto reject = [&](lie_qwen_moe_host_request changed) {
        require(!lie_qwen_moe_q4_gate_pack_eligible(&changed, true, bytes),
                "Q4 pack admitted a changed model binding");
    };
    auto changed = q4;
    changed.prefill = true;
    reject(changed);
    changed = q4;
    changed.output_is_block = false;
    reject(changed);
    changed = q4;
    changed.tokens = 2;
    reject(changed);
    changed = q4;
    changed.used = 9;
    reject(changed);
    changed = q4;
    changed.gate.storage_type = LIE_GGUF_IQ2_XXS;
    reject(changed);
    changed = q4;
    changed.up.experts = 511;
    reject(changed);
    changed = q4;
    changed.down.k = 768;
    reject(changed);
    for (const uint32_t first : {2048u, 6144u, 8192u}) {
        require(!lie_qwen_moe_q4_gate_pack_default(first - 1), "Before qualified Q4 frontier");
        for (auto position = first; position < first + 128; ++position)
            require(lie_qwen_moe_q4_gate_pack_default(position), "Qualified Q4 frontier");
        require(!lie_qwen_moe_q4_gate_pack_default(first + 128), "After qualified Q4 frontier");
    }
    require(!lie_qwen_moe_q4_gate_pack_default(4096), "Unstable Q4 4K result must stay native");
    require(!lie_qwen_moe_q4_gate_pack_default(UINT32_MAX), "Unqualified Q4 position");
    constexpr uint64_t parent = (UINT64_C(1) << 50) | 9;
    require(lie_qwen_routed_gate_pack_graph_key(parent, false) == parent,
            "Native graph key changed");
    require(lie_qwen_routed_gate_pack_graph_key(parent, true) ==
            (parent | (UINT64_C(1) << 51)), "Fused graph key collided");
}
static bool same_plan_fields(const lie_qwen_moe_vector_plan &a,
                             const lie_qwen_moe_vector_plan &b) {
    if (a.count != b.count || a.row_group != b.row_group || a.row_stride != b.row_stride ||
        a.output_stride != b.output_stride || a.expert_stride != b.expert_stride ||
        a.group_bytes != b.group_bytes || a.wave64 != b.wave64)
        return false;
    for (unsigned i = 0; i < 3; ++i) {
        const auto &x = a.steps[i];
        const auto &y = b.steps[i];
        if (x.operation != y.operation || x.block_x != y.block_x || x.block_y != y.block_y ||
            x.grid.x != y.grid.x || x.grid.y != y.grid.y || x.grid.z != y.grid.z ||
            x.grid.threads != y.grid.threads)
            return false;
    }
    return true;
}
static void q4_gate_one_contract() {
    const lie_qwen_moe_vector_shape valid{LIE_GGUF_Q4_K, 2560, 640, 16, 10, 80, true, false};
    lie_qwen_moe_vector_plan original{}, candidate{};
    require(lie_qwen_moe_vector_plan_make(&valid, &original) && original.count == 3,
            "Expected two original Q4 passes after grouping");
    auto expected = original;
    expected.steps[1].operation = LIE_QWEN_MOE_BATCH_ALL_WAVE64;
    expected.steps[2] = {};
    expected.count = 2;
    require(lie_qwen_moe_q4_gate_one_plan_make(&valid, 512, &candidate) &&
            same_plan_fields(expected, candidate), "Single pass changed scratch or geometry");
    const auto reject = [&](lie_qwen_moe_vector_shape s, uint32_t experts = 512) {
        require(!lie_qwen_moe_q4_gate_one_plan_make(&s, experts, &candidate) &&
                same_plan_fields(expected, candidate), "Unexpected Q4 target admitted or plan changed");
    };
    for (uint32_t width = 0; width <= 64; ++width) {
        auto s = valid;
        s.tokens = width;
        if (width != valid.tokens)
            reject(s);
    }
    for (auto field : {&lie_qwen_moe_vector_shape::k, &lie_qwen_moe_vector_shape::m,
                       &lie_qwen_moe_vector_shape::input_stride, &lie_qwen_moe_vector_shape::used}) {
        auto s = valid;
        ++(s.*field);
        reject(s);
    }
    auto s = valid;
    s.storage_type = LIE_GGUF_IQ2_XXS;
    reject(s);
    s = valid;
    s.gated = false;
    reject(s);
    s = valid;
    s.fixed_q2_down = true;
    reject(s);
    reject(valid, 511);
    require(!lie_qwen_moe_q4_gate_one_plan_make(nullptr, 512, &candidate) &&
            !lie_qwen_moe_q4_gate_one_plan_make(&valid, 512, nullptr), "Missing Q4 plan argument");

    int32_t ids{}, groups{};
    float gate{}, up{}, input{}, output{};
    ref::launches.clear();
    require(lie_hip_qwen_moe_vector(&valid, &gate, &up, &input, &ids, &groups, &output, nullptr)
            && ref::launches.size() == 3, "Default lost split dispatch");
    const auto control = ref::launches;
    const auto run = [&](uint32_t experts, int32_t *scratch) {
        ref::launches.clear();
        return lie_hip_qwen_moe_q4_gate_target(&valid, experts, &gate, &up, &input, &ids,
                                               scratch, &output, nullptr);
    };
    require(!run(512, nullptr) && ref::launches.empty(), "Dispatch without scratch");
    require(run(511, &groups) && ref::launches.size() == 3, "Missing Q4 geometry fallback");
    require(run(512, &groups) && ref::launches.size() == 2, "Expected one Q4 projection");
    const auto &group = ref::launches[0];
    const auto &pass = ref::launches[1];
    require(!std::strcmp(group.tag.name, "group_moe_batch") && group.args == control[0].args &&
            group.grid.x == 2 && group.block.x == 128, "Q4 grouping changed");
    require(!std::strcmp(pass.tag.name, "mul_mat_vec_moe_batch_all") &&
            pass.args == control[1].args && pass.grid.x == 320 && pass.grid.y == 32 &&
            pass.grid.z == 1 && pass.block.x == 64 && pass.block.y == 1,
            "Wrong single-pass kernel, arguments or launch geometry");
}
static void plan_comparison_contract() {
    lie_qwen_moe_vector_plan a{}, b{};
    // ABI padding is not a plan field. All named fields, including unused
    // steps, remain compared. Refusal tests below still require byte identity.
    constexpr auto end = offsetof(lie_qwen_moe_vector_plan, wave64) + sizeof(a.wave64);
    std::memset(reinterpret_cast<unsigned char *>(&a) + end, 0xa5, sizeof(a) - end);
    std::memset(reinterpret_cast<unsigned char *>(&b) + end, 0x5a, sizeof(b) - end);
    require(same_plan_fields(a, b), "plan comparison depended on trailing padding");
    for (auto field : {&lie_qwen_moe_vector_plan::count, &lie_qwen_moe_vector_plan::row_group,
                       &lie_qwen_moe_vector_plan::row_stride, &lie_qwen_moe_vector_plan::output_stride,
                       &lie_qwen_moe_vector_plan::expert_stride}) {
        auto changed = a; changed.*field = 1;
        require(!same_plan_fields(a, changed), "changed plan field was ignored");
    }
    auto changed = a; changed.group_bytes = 1;
    require(!same_plan_fields(a, changed), "changed workspace was ignored");
    changed = a; changed.wave64 = true;
    require(!same_plan_fields(a, changed), "changed wave mode was ignored");
    for (unsigned i = 0; i < 3; ++i) {
        changed = a; changed.steps[i].operation = LIE_QWEN_MOE_IQ2_FRAGMENT;
        require(!same_plan_fields(a, changed), "changed step operation was ignored");
        for (auto field : {&lie_qwen_moe_vector_step::block_x, &lie_qwen_moe_vector_step::block_y}) {
            changed = a; changed.steps[i].*field = 1;
            require(!same_plan_fields(a, changed), "changed block geometry was ignored");
        }
        for (auto field : {&lie_gpu_launch_grid::x, &lie_gpu_launch_grid::y,
                           &lie_gpu_launch_grid::z, &lie_gpu_launch_grid::threads}) {
            changed = a; changed.steps[i].grid.*field = 1;
            require(!same_plan_fields(a, changed), "changed launch grid was ignored");
        }
    }
}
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
static void mxfp4_rows4_contract() {
    constexpr lie_qwen_moe_vector_shape valid{39, 640, 2560, 20480, 1, 32, false, false};
    lie_qwen_moe_vector_plan control, candidate;
    require(lie_qwen_moe_vector_plan_make(&valid, &control), "MXFP4 control refused");
    require(lie_qwen_moe_mxfp4_prefill_rows4_plan_make(&valid, &candidate),
            "MXFP4 PP2048 candidate refused");
    require(control.row_group == 2 && control.steps[0].grid.x == 1280 &&
            candidate.row_group == 4 && candidate.steps[0].grid.x == 640,
            "MXFP4 row partition differs");
    candidate.row_group = control.row_group;
    candidate.steps[0].grid.x = control.steps[0].grid.x;
    require(same_plan_fields(control, candidate), "MXFP4 row variant changed other plan fields");

    for (uint32_t slots : {1u, 10u, 80u, 10240u, 20479u, 20481u}) {
        auto wrong = valid;
        wrong.tokens = slots;
        require(!lie_qwen_moe_mxfp4_prefill_rows4_plan_make(&wrong, &candidate) &&
                same_plan_fields(control, candidate), "Nonmatching schedule changed the plan");
    }

    auto *weights = reinterpret_cast<void *>(0x1000);
    auto *input = reinterpret_cast<ref::block_q8_1 *>(0x3000);
    auto *ids = reinterpret_cast<int32_t *>(0x4000);
    auto *output = reinterpret_cast<float *>(0x6000);
    const auto record_original = [&](lie_qwen_moe_vector_shape shape) {
        ref::launches.clear();
        ref::launch_moe<ref::QuantType::MXFP4>(weights, input, ids, output, shape.k, shape.m,
                                              shape.tokens, shape.used, shape.input_stride, nullptr);
        require(ref::launches.size() == 1, "Expected one original MXFP4 launch");
        return ref::launches[0];
    };
    auto expected = record_original(valid);
    expected.tag.rows = 4;
    expected.grid.x = 640;

    require(unsetenv("LIE_QWEN_Q4_MXFP4_ROWS4") == 0, "Cannot test default MXFP4 dispatch");
    ref::launches.clear();
    require(lie_hip_qwen_moe_vector(&valid, weights, nullptr, input, ids, nullptr, output, nullptr),
            "MXFP4 dispatch refused");
    require(ref::launches.size() == 1, "Expected one candidate MXFP4 launch");
    same(expected, ref::launches[0]);

    auto decode = valid;
    decode.tokens = 10;
    expected = record_original(decode);
    ref::launches.clear();
    require(lie_hip_qwen_moe_vector(&decode, weights, nullptr, input, ids, nullptr, output, nullptr),
            "MXFP4 decode dispatch refused");
    require(ref::launches.size() == 1, "Expected one decode MXFP4 launch");
    same(expected, ref::launches[0]);

    for (uint32_t slots = 0; slots <= 240; ++slots) {
        decode.tokens = slots;
        const uint32_t width = slots / 10;
        const bool admitted = slots % 10 == 0 &&
            ((width >= 9 && width <= 16) || width == 22 || width == 23);
        auto planned = control;
        ref::launches.clear();
        require(lie_qwen_moe_mxfp4_decode_rows4_plan_make(&decode, &planned) == admitted,
                "Unexpected wide MXFP4 decode admission");
        if (!admitted) {
            require(same_plan_fields(control, planned), "Refused MXFP4 decode changed the plan");
            require(!lie_hip_qwen_moe_mxfp4_decode_rows4(
                        &decode, weights, input, ids, output, nullptr) && ref::launches.empty(),
                    "Refused MXFP4 decode enqueued a kernel");
            continue;
        }
        expected = record_original(decode);
        ref::launches.clear();
        require(lie_hip_qwen_moe_vector(&decode, weights, nullptr, input, ids, nullptr, output, nullptr),
                "Ordinary wide MXFP4 decode refused");
        require(ref::launches.size() == 1, "Expected one ordinary wide decode launch");
        same(expected, ref::launches[0]);
        expected.tag.rows = 4;
        expected.grid.x = 640;
        ref::launches.clear();
        require(lie_hip_qwen_moe_mxfp4_decode_rows4(&decode, weights, input, ids, output, nullptr),
                "Wide MXFP4 decode candidate refused");
        require(ref::launches.size() == 1, "Expected one candidate wide decode launch");
        same(expected, ref::launches[0]);
    }
}
static void mxfp4_plane128_contract() {
    constexpr unsigned experts = LIE_QWEN_MXFP4_DOWN_EXPERTS;
    constexpr size_t bytes = LIE_QWEN_MXFP4_DOWN_BYTES;
    auto *weights = reinterpret_cast<void *>(0x1000);
    auto *input = reinterpret_cast<ref::block_q8_1 *>(0x2000);
    auto *ids = reinterpret_cast<int32_t *>(0x3000);
    auto *out = reinterpret_cast<float *>(0x4000);
    lie_qwen_moe_vector_shape shape{39, 640, 2560, 1, 1, 32, false, false};
    for (uint32_t slots : {1u, 10u, 73u, 80u, 20480u}) {
        shape.tokens = slots;
        const unsigned wave_rows = std::min(slots, 8u);
        ref::launches.clear();
        require(lie_hip_qwen_moe_mxfp4_plane128(&shape, experts, weights, bytes,
                    input, ids, out, nullptr), "valid packed MXFP4 binding refused");
        const ref::Launch expected{ref::Mxfp4Plane128MoeVec,
            ref::dim3(640, 1, (slots + wave_rows - 1) / wave_rows), ref::dim3(32, wave_rows),
            {0x1000, 0x2000, 0x3000, 0x4000, slots}};
        require(ref::launches.size() == 1, "expected one packed MXFP4 launch");
        same(expected, ref::launches[0]);
    }
    ref::launches.clear();
    lie_qwen_moe_vector_plan plan{};
    require(!lie_qwen_moe_mxfp4_plane128_plan_make(&shape, experts - 1, bytes, &plan) &&
            plan.count == 0, "invalid experts changed packed plan");
    require(!lie_hip_qwen_moe_mxfp4_plane128(&shape, experts, weights, bytes - 1,
                input, ids, out, nullptr), "short packed allocation accepted");
    require(!lie_hip_qwen_moe_mxfp4_plane128(&shape, experts, reinterpret_cast<void *>(0x1001),
                bytes, input, ids, out, nullptr), "misaligned packed allocation accepted");
    shape.gated = true;
    require(!lie_hip_qwen_moe_mxfp4_plane128(&shape, experts, weights, bytes,
                input, ids, out, nullptr) && ref::launches.empty(),
            "invalid packed binding launched");
}

static void fragment_candidate_contract() {
    const lie_qwen_gated_experts_request valid{{16, 2560, 640, 512},
                                               {16, 2560, 640, 512}, 8, 10, false};
    require(!lie_qwen_iq2_fragment_candidate(nullptr), "null fragment request accepted");
    for (uint32_t type : {1u, 7u, 8u, 10u, 12u, 13u, 16u, 39u})
        for (uint32_t rows = 0; rows <= 16; ++rows)
            for (bool prefill : {false, true}) {
                auto r = valid;
                r.gate.storage_type = r.up.storage_type = type;
                r.tokens = rows;
                r.prefill = prefill;
                require(lie_qwen_iq2_fragment_candidate(&r) ==
                            (type == 16 && rows >= 2 && rows <= 8 && !prefill),
                        "fragment format/phase/row envelope differs");
            }
    for (int field = 0; field < 9; ++field) {
        auto r = valid;
        switch (field) {
        case 0: r.gate.k = 2304; break;
        case 1: r.up.k = 2304; break;
        case 2: r.gate.m = 639; break;
        case 3: r.up.m = 641; break;
        case 4: r.gate.experts = 511; break;
        case 5: r.up.experts = 513; break;
        case 6: r.used = 8; break;
        case 7: r.used = 11; break;
        case 8: r.up.storage_type = 12; break;
        }
        require(!lie_qwen_iq2_fragment_candidate(&r), "fragment mismatched model admitted");
    }
    auto *gate = reinterpret_cast<void *>(0x1000);
    auto *up = reinterpret_cast<void *>(0x2000);
    auto *input = reinterpret_cast<ref::block_q8_1 *>(0x3000);
    auto *ids = reinterpret_cast<int32_t *>(0x4000);
    auto *groups = reinterpret_cast<int32_t *>(0x5000);
    auto *output = reinterpret_cast<float *>(0x6000);
    for (uint32_t rows = 2; rows <= 8; ++rows) {
        lie_qwen_moe_vector_shape s{16, 2560, 640, rows, 10, 80, true, false};
        lie_qwen_moe_vector_plan parent{}, candidate{};
        require(lie_qwen_moe_vector_plan_make(&s, &parent) &&
                    lie_qwen_moe_iq2_fragment_plan_make(&s, &candidate), "fragment plan refused");
        require(candidate.steps[1].operation == LIE_QWEN_MOE_IQ2_FRAGMENT,
                "fragment plan did not select candidate");
        candidate.steps[1].operation = parent.steps[1].operation;
        require(same_plan_fields(parent, candidate),
                "fragment changed grouping geometry or scratch layout");
        ref::launches.clear();
        require(lie_hip_qwen_moe_vector(&s, gate, up, input, ids, groups, output, nullptr),
                "fragment parent dispatch refused");
        const auto original = ref::launches;
        ref::launches.clear();
        require(lie_hip_qwen_moe_iq2_fragment(&s, gate, up, input, ids, groups, output, nullptr) &&
                    ref::launches.size() == 2, "fragment actual dispatch refused");
        same(original[0], ref::launches[0]);
        auto renamed = ref::launches[1];
        require(std::string(renamed.tag.name) == "mul_mat_vec_iq2_fragment_grouped",
                "fragment actual kernel was not selected");
        renamed.tag.name = original[1].tag.name;
        same(original[1], renamed);
        for (int missing = 0; missing < 7; ++missing) {
            ref::launches.clear();
            require(!lie_hip_qwen_moe_iq2_fragment(missing == 0 ? nullptr : &s,
                        missing == 1 ? nullptr : gate, missing == 2 ? nullptr : up,
                        missing == 3 ? nullptr : input, missing == 4 ? nullptr : ids,
                        missing == 5 ? nullptr : groups, missing == 6 ? nullptr : output,
                        nullptr) && ref::launches.empty(), "invalid fragment enqueued work");
        }
        ++cases;
    }
    for (int field = 0; field < 9; ++field) {
        lie_qwen_moe_vector_shape s{16, 2560, 640, 8, 10, 80, true, false};
        switch (field) {
        case 0: s.storage_type = 12; break;
        case 1: s.k = 2304; break;
        case 2: s.m = 639; break;
        case 3: s.tokens = 1; break;
        case 4: s.tokens = 9; break;
        case 5: s.used = 8; break;
        case 6: s.input_stride = 79; break;
        case 7: s.gated = false; break;
        case 8: s.fixed_q2_down = true; break;
        }
        lie_qwen_moe_vector_plan p;
        std::memset(&p, 0x5a, sizeof(p));
        const auto before = p;
        require(!lie_qwen_moe_iq2_fragment_plan_make(&s, &p) &&
                    std::memcmp(&p, &before, sizeof(p)) == 0,
                "invalid fragment shape accepted or mutated output plan");
    }
}
static void iq2_cohort_contract() {
    lie_qwen_gated_experts_request request{{16, 2560, 640, 512}, {16, 2560, 640, 512},
                                           16, 10, false};
    for (uint32_t count = 0; count <= 32; ++count) {
        request.tokens = count;
        lie_qwen_iq2_cohort_plan plan{};
        const bool admitted = count >= 9 && count <= 24;
        require(lie_qwen_moe_iq2_cohort_plan_make(&request, &plan) == admitted,
                "Unexpected IQ2 decode cohort admission");
        if (!admitted) {
            require(plan.scratch.total_bytes == 0, "Refused IQ2 cohort changed scratch");
            continue;
        }
        const size_t group_bytes = sizeof(int32_t) + count * 10 * sizeof(lie_qwen_moe_batch_group);
        require(plan.scratch.padded_k == 2560 && plan.scratch.q8_bytes == count * 2880 &&
                plan.scratch.group_bytes == group_bytes &&
                plan.scratch.total_bytes == plan.scratch.q8_bytes + group_bytes,
                "IQ2 cohort scratch layout changed");
        require(plan.grouping.x == (count * 10 + 127) / 128 &&
                plan.grouping.y == 1 && plan.grouping.z == 1 && plan.grouping.threads == 128 &&
                plan.gate.x == 320 && plan.gate.y == count * 10 &&
                plan.gate.z == 1 && plan.gate.threads == 64,
                "IQ2 cohort launch geometry changed");
        lie_qwen_moe_scratch_plan original{};
        require(!lie_qwen_moe_scratch_plan_make(16, 2560, 2560, count, 512, 10, true, &original),
                "Ordinary IQ2 scratch silently widened");
    }
    request.tokens = 16;
    request.prefill = true;
    lie_qwen_iq2_cohort_plan plan{};
    require(!lie_qwen_moe_iq2_cohort_plan_make(&request, &plan), "IQ2 cohort accepted prefill");
    request.prefill = false;
    request.up.experts = 511;
    require(!lie_qwen_moe_iq2_cohort_plan_make(&request, &plan), "IQ2 cohort accepted wrong expert count");
}
int main() {
    try {
        plan_comparison_contract();
        q4_gate_one_contract();
        point_ud_gate_contract();
        expert_input_loan_contract();
        routed_gate_pack_contract();
        mxfp4_rows4_contract();
        mxfp4_plane128_contract();
        fragment_candidate_contract();
        iq2_cohort_contract();
        // Sweep real and unsupported formats/row counts. Neither prefill nor
        // singleton decode may enter the diagnostic router reuse envelope.
        for (uint32_t type = 0; type < 32; ++type)
            for (uint32_t rows = 0; rows <= 128; ++rows)
                for (bool prefill : {false, true})
                    require(lie_qwen_router_rows_candidate(type, 2560, 513, rows, prefill) ==
                                (type == 1 && rows >= 2 && rows <= 8 && !prefill),
                            "router row candidate envelope");
        for (uint32_t k : {0u, 2559u, 2561u, UINT32_MAX})
            require(!lie_qwen_router_rows_candidate(1, k, 513, 8, false), "router K refusal");
        for (uint32_t m : {0u, 512u, 514u, UINT32_MAX})
            require(!lie_qwen_router_rows_candidate(1, 2560, m, 8, false), "router M refusal");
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
        // Changing only the flattened slot count retains the exact Rows4
        // specialization, output/expert strides, and the original ten-slot
        // tail guard. Inspect the actual owned enqueue dispatcher as well.
        for (uint32_t targets : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            auto batch = fixed;
            batch.tokens = targets * 10;
            require(lie_qwen_moe_vector_plan_make(&batch, &fp) && fp.count == 1 &&
                        fp.steps[0].operation == LIE_QWEN_MOE_FIXED_Q2_DOWN &&
                        fp.steps[0].grid.x == 640 && fp.steps[0].grid.y == 1 &&
                        fp.steps[0].grid.z == (batch.tokens + 7) / 8 &&
                        fp.steps[0].block_x == 32 && fp.steps[0].block_y == 8 &&
                        fp.row_group == 4 && fp.row_stride == 3 &&
                        fp.output_stride == 2560 && fp.expert_stride == 7680,
                    "batched exact Q2 geometry differs");
            ref::launches.clear();
            require(lie_hip_qwen_moe_vector(&batch, a, nullptr, packed, i, nullptr, o, nullptr) &&
                        ref::launches.size() == 1,
                    "batched exact Q2 enqueue refused");
            auto launch = ref::launches.front();
            require(launch.tag.rows == 4 && launch.tag.type == 10 &&
                        launch.grid.z == (batch.tokens + 7) / 8 &&
                        launch.args[11] == batch.tokens,
                    "batched exact Q2 kernel arguments differ");
            ++cases;
        }
        for (uint32_t slots : {0u, 1u, 9u, 11u, 79u, 81u, 90u, 150u, 159u, 161u, 170u, UINT32_MAX}) {
            auto invalid = fixed;
            invalid.tokens = slots;
            lie_qwen_moe_vector_plan unchanged;
            std::memset(&unchanged, 0x5a, sizeof(unchanged));
            auto sentinel = unchanged;
            require(!lie_qwen_moe_vector_plan_make(&invalid, &unchanged) &&
                        std::memcmp(&unchanged, &sentinel, sizeof(unchanged)) == 0,
                    "invalid exact Q2 slot count accepted or mutated plan");
        }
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
        // Main-model Q4 has Q4_K gate/up and an MXFP4 routed down matrix.
        // Down is called once per selected slot and must stay on the existing
        // MXFP4 vector route even during prefill.
        const lie_qwen_moe_vector_shape q4_main_down{
            39, 640, 2560, 640, 1, 20, false, false};
        lie_qwen_moe_vector_plan q4_down_plan{};
        require(lie_qwen_moe_vector_plan_make(&q4_main_down, &q4_down_plan) &&
                    q4_down_plan.count == 1 &&
                    q4_down_plan.steps[0].operation == LIE_QWEN_MOE_VECTOR,
                "Q4 main-model MXFP4 down did not select vector geometry");
        const lie_qwen_experts_request q4_main_route{
            {39, 640, 2560, 512}, 640, 1, 64, 640, true};
        require(lie_qwen_experts_route_select(&q4_main_route) ==
                    LIE_QWEN_EXPERTS_VECTOR,
                "Q4 main-model MXFP4 down reached a Q4/Q8-only tiled path");
        ref::launches.clear();
        require(lie_hip_qwen_moe_vector(&q4_main_down, a, nullptr, packed, i,
                                        nullptr, o, nullptr) &&
                    ref::launches.size() == 1 &&
                    ref::launches[0].tag.type == 39,
                "Q4 main-model MXFP4 down did not reach its numerical kernel");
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
