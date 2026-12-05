// SPDX-License-Identifier: MIT
#include "lie/qwen_recurrent.h"
#include "lie/gguf.h"
#include "lie/hip_qwen_ssm_project_conv.h"
#include "reference/qwen_recurrent_launch.hpp"
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <stdexcept>
namespace ref = lie::recurrent_reference;
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "Recurrent plan failed at %d: %s\n", __LINE__, #x);               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
static_assert(sizeof(lie_qwen_rollback_rows) == sizeof(ref::RollbackRows));
static_assert(alignof(lie_qwen_rollback_rows) == alignof(ref::RollbackRows));
static_assert(sizeof(lie_qwen_gdn_batch_item) == sizeof(ref::GdnBatchItem));
static_assert(alignof(lie_qwen_gdn_batch_item) == alignof(ref::GdnBatchItem));
static_assert(std::is_standard_layout_v<lie_qwen_gdn_batch_item> &&
              std::is_trivially_copyable_v<lie_qwen_gdn_batch_item>);
#define OFFSET(field)                                                                              \
    static_assert(offsetof(lie_qwen_gdn_batch_item, field) == offsetof(ref::GdnBatchItem, field))
OFFSET(qkv);
OFFSET(z);
OFFSET(alpha_beta);
OFFSET(conv_state);
OFFSET(conv_scratch);
OFFSET(qn);
OFFSET(kn);
OFFSET(raw);
OFFSET(state);
OFFSET(out);
OFFSET(state_snapshots);
OFFSET(conv_snapshots);
OFFSET(n_tokens);
#undef OFFSET
static lie_qwen_recurrent_operation operation(std::string name) {
    if (name.find("PleGateKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PLE_GATE;
    if (name.find("PleConvKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PLE_CONV;
    if (name.find("PleInjectKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PLE_INJECT;
    if (name.find("RollingSnapshotKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_SNAPSHOT;
    if (name.find("HistoryShiftKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_HISTORY_SHIFT;
    if (name.find("CopyKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_COPY;
    if (name.find("SsmConv4Kernel<true") != std::string::npos)
        return LIE_QWEN_RECURRENT_CONV4_SAVED;
    if (name.find("SsmConv4Kernel<false") != std::string::npos)
        return LIE_QWEN_RECURRENT_CONV4;
    if (name.find("SsmConvKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_CONV;
    if (name.find("GdnPrepKqKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PREP_KQ;
    if (name.find("GdnPrepAbKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PREP_AB;
    if (name.find("GdnRowSplitKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_ROW_SPLIT;
    if (name.find("GdnPrepKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_PREP;
    if (name.find("GdnKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_GDN;
    if (name.find("GdnEpilogueKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_EPILOGUE;
    if (name.find("RestoreGdnStateKernel") != std::string::npos)
        return LIE_QWEN_RECURRENT_RESTORE;
    throw std::runtime_error("Unknown original recurrent launch");
}
static bool same(const lie_qwen_recurrent_plan &p) {
    if (p.step_count != ref::launches.size())
        return false;
    for (unsigned i = 0; i < p.step_count; ++i) {
        const auto &s = p.steps[i];
        const auto &r = ref::launches[i];
        if (s.operation != operation(r.kernel) || s.grid.x != r.grid.x || s.grid.y != r.grid.y ||
            s.grid.z != r.grid.z || s.grid.threads != r.block.x || r.block.y != 1 || r.block.z != 1)
            return false;
    }
    return ref::last_error_queries == (p.batch ? 1u : 0u);
}
static void reset() {
    ref::launches.clear();
    ref::last_error_queries = 0;
}
int main() {
    lie_qwen_recurrent_plan p;
    float storage[8] = {0};
    unsigned comparisons = 0;
    lie_qwen_rollback_rows default_rows;
    for (auto pointer : default_rows.rows)
        CHECK(pointer == nullptr);
    for (unsigned n : {1u, 2u, 7u, 8u, 9u, 17u, 96u, 1024u, 1025u, 2048u, 8192u})
        for (unsigned kh : {1u, 4u, 16u})
            for (unsigned vh : {1u, 8u, 48u})
                for (unsigned kernel : {2u, 4u, 5u})
                    for (bool split : {false, true})
                        for (bool convolved : {false, true})
                            for (bool state_snap : {false, true})
                                for (bool conv_snap : {false, true}) {
                                    if (((state_snap || conv_snap) && n > 8) ||
                                        (convolved && (state_snap || conv_snap)))
                                        continue;
                                    CHECK(lie_qwen_gdn_plan(n, kh, vh, 128, kernel, split,
                                                            convolved, state_snap, conv_snap, &p));
                                    ref::RollbackRows ss{}, cs{};
                                    if (state_snap)
                                        for (auto &a : ss.rows)
                                            a = storage;
                                    if (conv_snap)
                                        for (auto &a : cs.rows)
                                            a = storage;
                                    reset();
                                    ref::GatedDeltaNet(
                                        storage, 32768, storage, 32768, storage, storage, storage,
                                        storage, storage, storage, storage, storage, storage,
                                        storage, storage, storage, nullptr, ss, cs, n, kh, vh, 128,
                                        kernel, split, convolved, 1e-6f, nullptr, nullptr);
                                    CHECK(same(p));
                                    ++comparisons;
                                }
    for (unsigned n : {1u, 2u, 7u, 8u, 9u, 17u, 1025u, 2048u, 8192u})
        for (unsigned channels : {1u, 256u, 10240u})
            for (unsigned kernel : {2u, 4u, 7u})
                for (unsigned dilation : {1u, 2u, 3u, 5u})
                    for (bool snapshot : {false, true}) {
                        if (snapshot && n > 8)
                            continue;
                        CHECK(lie_qwen_ple_conv_plan(n, channels, kernel, dilation, snapshot, &p));
                        ref::RollbackRows ss{};
                        if (snapshot)
                            for (auto &a : ss.rows)
                                a = storage;
                        reset();
                        ref::PleConv(storage, storage, storage, storage, storage, ss, n, channels,
                                     kernel, dilation, nullptr);
                        CHECK(same(p));
                        ++comparisons;
                    }
    for (unsigned n : {1u, 17u, 2048u})
        for (unsigned hidden : {31u, 128u, 2560u})
            for (unsigned streams : {1u, 4u, 8u}) {
                CHECK(lie_qwen_ple_gate_plan(n, hidden, streams, &p));
                reset();
                ref::PleGate(storage, storage, storage, storage, n, hidden, streams, nullptr);
                CHECK(same(p));
                ++comparisons;
            }
    for (size_t count : {size_t(1), size_t(255), size_t(256), size_t(257), size_t(20480)}) {
        CHECK(lie_qwen_ple_inject_plan(count, &p));
        reset();
        ref::PleInject(storage, storage, storage, count, nullptr);
        CHECK(same(p));
        ++comparisons;
    }
    for (unsigned count = 1; count <= 8; ++count)
        for (unsigned n = 1; n <= 8; ++n)
            for (unsigned kh : {1u, 16u})
                for (unsigned vh : {1u, 48u}) {
                    CHECK(lie_qwen_gdn_batch_plan(count, n, kh, vh, &p));
                    ref::GdnBatchItem item{};
                    reset();
                    CHECK(ref::GatedDeltaNetBatch(&item, count, n, 0, 32768, 32768, storage,
                                                  storage, storage, storage, kh, vh, 1e-6f,
                                                  nullptr));
                    CHECK(same(p));
                    ++comparisons;
                }
    for (unsigned keep = 1; keep <= 7; ++keep)
        for (unsigned kh : {1u, 16u})
            for (unsigned vh : {1u, 48u}) {
                CHECK(lie_qwen_gdn_restore_plan(keep, kh, vh, &p));
                ref::RollbackRows ss{};
                for (auto &a : ss.rows)
                    a = storage;
                reset();
                ref::RestoreGdnState(storage, ss, keep, kh, vh, nullptr);
                CHECK(same(p));
                ++comparisons;
                CHECK(lie_qwen_gdn_rollback_floats(0, kh, vh, 128) == size_t(vh) * 128 * 128);
                CHECK(lie_qwen_gdn_rollback_floats(keep, kh, vh, 128) ==
                      size_t(kh) * 128 + size_t(vh) * 130);
            }
    std::memset(&p, 0xa5, sizeof(p));
    auto saved = p;
    CHECK(!lie_qwen_gdn_plan(0, 16, 48, 128, 4, false, false, false, false, &p) &&
          !std::memcmp(&p, &saved, sizeof(p)));
    CHECK(!lie_qwen_gdn_plan(9, 16, 48, 128, 4, false, false, true, false, &p));
    CHECK(!lie_qwen_gdn_plan(8, 16, 48, 128, 4, false, true, true, false, &p));
    CHECK(!lie_qwen_gdn_plan(17, 1, 65, 128, 4, true, false, false, false, &p));
    CHECK(!lie_qwen_gdn_plan(17, 16, 48, 256, 4, true, false, false, false, &p));
    CHECK(!lie_qwen_gdn_plan(17, 16, 48, 128, 1, true, false, false, false, &p));
    CHECK(!lie_qwen_ple_conv_plan(17, 1, 1, 1, false, &p));
    CHECK(!lie_qwen_ple_conv_plan(17, 1, UINT32_MAX, UINT32_MAX, false, &p));
    CHECK(!lie_qwen_gdn_batch_plan(9, 8, 16, 48, &p) && !lie_qwen_gdn_batch_plan(8, 9, 16, 48, &p));
    CHECK(!lie_qwen_gdn_restore_plan(8, 16, 48, &p));
    CHECK(!lie_qwen_ple_inject_plan(SIZE_MAX, &p));
    CHECK(!lie_qwen_gdn_plan(INT32_MAX, UINT32_MAX, UINT32_MAX, 128, 4, true, false, false, false,
                             &p));
    // Delivery changes neither operation order nor state/snapshot eligibility.
    for (unsigned n : {1u, 7u, 8u, 15u, 16u, 17u, 2047u, 2048u, 2049u}) {
        CHECK(lie_qwen_gdn_delivery_plan(n, 16, 48, 128, 4, true, true,
                                         false, false, 8, &p));
        CHECK(p.delivery_window == (n >= 16 ? 8u : 4u));
        CHECK(p.steps[p.step_count - 2].operation == LIE_QWEN_RECURRENT_ROW_SPLIT);
        CHECK(lie_qwen_gdn_delivery_plan(n, 16, 48, 128, 4, false, true,
                                         false, false, 8, &p));
        CHECK(p.delivery_window == 0);
    }
    CHECK(lie_qwen_gdn_delivery_plan(8, 16, 48, 128, 4, true, false,
                                     true, true, 8, &p));
    CHECK(p.delivery_window == 0);
    saved = p;
    for (unsigned invalid : {0u, 3u, 16u, UINT32_MAX})
        CHECK(!lie_qwen_gdn_delivery_plan(2048, 16, 48, 128, 4, true, true,
                                         false, false, invalid, &p) &&
              !std::memcmp(&p, &saved, sizeof(p)));
    lie_qwen_recurrent_plan ordinary{};
    CHECK(lie_qwen_gdn_plan(1, 16, 48, 128, 4, false, false, false, false, &ordinary));
    CHECK(ordinary.steps[0].operation == LIE_QWEN_RECURRENT_CONV4_SAVED);
    CHECK(lie_qwen_gdn_projected_c1_plan(false, false, &p));
    CHECK(p.step_count + 1 == ordinary.step_count && p.channels == ordinary.channels &&
          p.elements == ordinary.elements && p.history_elements == ordinary.history_elements);
    for (unsigned i = 0; i < p.step_count; ++i)
        CHECK(!std::memcmp(&p.steps[i], &ordinary.steps[i + 1], sizeof(p.steps[i])));
    saved = p;
    CHECK(!lie_qwen_gdn_projected_c1_plan(true, false, &p));
    CHECK(!lie_qwen_gdn_projected_c1_plan(false, true, &p));
    CHECK(!lie_qwen_gdn_projected_c1_plan(false, false, nullptr));
    CHECK(!std::memcmp(&p, &saved, sizeof(p)));
    CHECK(lie_qwen_gdn_projected_c1_local_qk_plan(false, false, &p));
    CHECK(p.step_count == 2 && p.channels == saved.channels && p.elements == saved.elements &&
          p.history_elements == saved.history_elements && !p.delivery_window);
    CHECK(p.steps[0].operation == LIE_QWEN_RECURRENT_GDN_LOCAL_QK_C1);
    CHECK(!std::memcmp(&p.steps[0].grid, &saved.steps[1].grid, sizeof(p.steps[0].grid)));
    CHECK(!std::memcmp(&p.steps[1], &saved.steps[2], sizeof(p.steps[1])));
    saved = p;
    CHECK(!lie_qwen_gdn_projected_c1_local_qk_plan(true, false, &p));
    CHECK(!lie_qwen_gdn_projected_c1_local_qk_plan(false, true, &p));
    CHECK(!lie_qwen_gdn_projected_c1_local_qk_plan(false, false, nullptr));
    CHECK(!std::memcmp(&p, &saved, sizeof(p)));
    CHECK(lie_qwen_ssm_project_conv_context_limit(nullptr) == 16384);
    CHECK(lie_qwen_ssm_project_conv_context_limit("1") == 16384);
    CHECK(lie_qwen_ssm_project_conv_context_limit("0") == 0);
    CHECK(lie_qwen_ssm_project_conv_context_limit("unsupported") == 0);
    CHECK(lie_qwen_ssm_project_conv_context_limit("deep") == 262273);
    const auto automatic_limit = lie_qwen_ssm_project_conv_context_limit(nullptr);
    CHECK(lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, 8192, 16384));
    CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, 16384, 16384));
    CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, 0, 0));
    for (unsigned first : {63488u, 65536u}) {
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first - 1, 67584));
        CHECK(lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first, 67584));
        CHECK(lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first + 127, 67584));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first + 128, 67584));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first, 67583));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, first, 67585));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, false, first, 67584));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(0, false, first, 67584));
        CHECK(lie_qwen_ssm_project_conv_context_enabled(262273, false, first, 67584));
    }
    constexpr uint32_t start128k = 128u * 1024u, capacity128k = start128k + 129u;
    for (uint32_t position = start128k - 1; position < capacity128k; ++position) {
        const bool measured = position >= start128k && position < start128k + 128u;
        CHECK(lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, position, capacity128k) == measured);
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, false, position, capacity128k));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(0, false, position, capacity128k));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, position, capacity128k - 1));
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, position, capacity128k + 1));
        CHECK(lie_qwen_ssm_project_conv_context_enabled(262273, false, position, capacity128k));
    }
    constexpr uint32_t wide_capacity = 256u * 1024u;
    for (uint32_t position = 0; position <= 8320u; ++position) {
        const bool reached = (position >= 2048u && position < 2176u) ||
            (position >= 4096u && position < 4224u) ||
            (position >= 6144u && position < 6272u) ||
            (position >= 8192u && position < 8320u);
        CHECK(lie_qwen_ssm_project_conv_model_default(position, wide_capacity,
                  LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K) == reached);
        CHECK(!lie_qwen_ssm_project_conv_model_default(position, wide_capacity,
                  LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_MXFP4));
    }
    CHECK(!lie_qwen_ssm_project_conv_model_default(8192u, wide_capacity - 1,
              LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K));
    CHECK(!lie_qwen_ssm_project_conv_model_default(8192u, wide_capacity + 1,
              LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K));
    CHECK(!lie_qwen_ssm_project_conv_model_default(8192u, wide_capacity,
              LIE_GGUF_IQ2_XXS, LIE_GGUF_Q4_K, LIE_GGUF_Q2_K));
    constexpr uint32_t start256k = 256u * 1024u, capacity256k = start256k + 129u;
    for (uint32_t position = start256k - 1; position < capacity256k; ++position) {
        const bool reached = position >= start256k && position < start256k + 128u;
        CHECK(lie_qwen_ssm_project_conv_model_default(position, capacity256k,
                  LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K) == reached);
        CHECK(lie_qwen_ssm_project_conv_model_default(position, capacity256k,
                  LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_MXFP4) == reached);
        CHECK(!lie_qwen_ssm_project_conv_context_enabled(automatic_limit, true, position, capacity256k));
    }
    for (uint32_t capacity : {capacity256k - 1, capacity256k + 1}) {
        CHECK(!lie_qwen_ssm_project_conv_model_default(start256k, capacity,
                  LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K));
        CHECK(!lie_qwen_ssm_project_conv_model_default(start256k, capacity,
                  LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_MXFP4));
    }
    CHECK(!lie_qwen_ssm_project_conv_model_default(start256k, capacity256k,
              LIE_GGUF_Q4_K, LIE_GGUF_Q4_K, LIE_GGUF_Q2_K));
    CHECK(!lie_qwen_ssm_project_conv_model_default(capacity256k, capacity256k,
              LIE_GGUF_IQ2_XXS, LIE_GGUF_IQ2_XXS, LIE_GGUF_Q2_K));
    lie_qwen_dense_request request{LIE_GGUF_Q8_0, 2560, 16384, 1, false, 2560};
    CHECK(lie_qwen_ssm_project_conv_select(&request, true, false, false, false, false, 16, 48, 128, 4));
    CHECK(!lie_qwen_ssm_project_conv_select(&request, false, false, false, false, false, 16, 48, 128, 4));
    CHECK(!lie_qwen_ssm_project_conv_select(&request, true, false, true, false, false, 16, 48, 128, 4));
    CHECK(!lie_qwen_ssm_project_conv_select(&request, true, true, false, false, false, 16, 48, 128, 4));
    lie_qwen_ssm_project_conv_binding projection{
        {reinterpret_cast<const void*>(0x40000000u), reinterpret_cast<const void*>(0x50000000u),
         reinterpret_cast<float*>(0x60000000u), 16384u * 80u * 34u, 80u * 36u, 16384u * sizeof(float)},
        reinterpret_cast<const float*>(0x61000000u), reinterpret_cast<float*>(0x62000000u),
        reinterpret_cast<float*>(0x63000000u)};
    lie_qwen_vector_plan vector{};
    CHECK(lie_qwen_ssm_project_conv_bind(&projection, &request, &vector));
    CHECK(vector.grid_x == 16384 && vector.threads == 64);
    projection.convolved = projection.history;
    CHECK(!lie_qwen_ssm_project_conv_bind(&projection, &request, &vector));
    projection.convolved = reinterpret_cast<float*>(0x63000000u);
    projection.projection.input_bytes--;
    CHECK(!lie_qwen_ssm_project_conv_bind(&projection, &request, &vector));
    // Full-head fusion removes only the global raw/epilogue boundary.
    for (unsigned n : {16u,17u,31u,32u,33u,2047u,2048u,2049u,8192u}) {
        lie_qwen_recurrent_plan parent{};
        CHECK(lie_qwen_gdn_delivery_plan(n,16,48,128,4,true,true,false,false,4,&parent));
        CHECK(lie_qwen_gdn_fused_half_plan(n,16,48,128,4,true,true,false,false,true,&p));
        CHECK(p.delivery_window==4 && p.step_count+1==parent.step_count);
        for (unsigned i=0;i+1<p.step_count;++i)
            CHECK(!std::memcmp(&p.steps[i],&parent.steps[i],sizeof(p.steps[i])));
        const auto &last=p.steps[p.step_count-1];
        CHECK(last.operation==LIE_QWEN_RECURRENT_FUSED_HALF && last.grid.x==1 &&
              last.grid.y==48 && last.grid.z==1 && last.grid.threads==512);
        CHECK(p.elements==parent.elements && p.history_elements==parent.history_elements);
    }
    std::memset(&p,0xa5,sizeof(p));saved=p;
    for (unsigned n : {0u,1u,8u,15u,8193u,UINT32_MAX})
        CHECK(!lie_qwen_gdn_fused_half_plan(n,16,48,128,4,true,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,1,48,128,4,true,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,1,128,4,true,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,64,4,true,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,3,true,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,false,true,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,true,false,false,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,true,true,true,false,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,true,true,false,true,true,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,true,true,false,false,false,&p));
    CHECK(!lie_qwen_gdn_fused_half_plan(2048,16,48,128,4,true,true,false,false,true,nullptr));
    CHECK(!std::memcmp(&p,&saved,sizeof(p)));
    lie_qwen_recurrent_plan standard{};
    CHECK(lie_qwen_gdn_plan(2048, 16, 48, 128, 4, true, true, false, false, &standard));
    CHECK(lie_qwen_gdn_prefill_fused_plan(2048, 16, 48, 128, 4, true, true,
          false, false, true, &p));
    CHECK(p.step_count == 3 && p.elements == standard.elements &&
          p.history_elements == standard.history_elements);
    for (unsigned i = 0; i < 2; ++i)
        CHECK(!std::memcmp(&p.steps[i], &standard.steps[i], sizeof(p.steps[i])));
    CHECK(p.steps[2].operation == LIE_QWEN_RECURRENT_PREFILL_FUSED_HALF &&
          p.steps[2].grid.x == 48 && p.steps[2].grid.y == 1 &&
          p.steps[2].grid.z == 1 && p.steps[2].grid.threads == 256);
    saved = p;
    CHECK(!lie_qwen_gdn_prefill_fused_plan(2048, 16, 48, 128, 4, true, false,
          false, false, true, &p));
    CHECK(!lie_qwen_gdn_prefill_fused_plan(2048, 16, 48, 128, 4, true, true,
          false, false, false, &p));
    CHECK(!lie_qwen_gdn_prefill_fused_plan(8, 16, 48, 128, 4, false, false,
          true, true, true, &p));
    CHECK(!std::memcmp(&p, &saved, sizeof(p)));
    CHECK(lie_qwen_gdn_prefill_boundary_plan(true, false, false, true, &p));
    CHECK(p.step_count == saved.step_count && p.elements == saved.elements &&
          p.history_elements == saved.history_elements);
    CHECK(!std::memcmp(&p.steps[0], &saved.steps[2], sizeof(p.steps[0])));
    CHECK(!std::memcmp(&p.steps[1], &saved.steps[0], sizeof(p.steps[1])));
    CHECK(!std::memcmp(&p.steps[2], &saved.steps[1], sizeof(p.steps[2])));
    saved = p;
    CHECK(!lie_qwen_gdn_prefill_boundary_plan(false, false, false, true, &p));
    CHECK(!lie_qwen_gdn_prefill_boundary_plan(true, true, false, true, &p));
    CHECK(!lie_qwen_gdn_prefill_boundary_plan(true, false, true, true, &p));
    CHECK(!lie_qwen_gdn_prefill_boundary_plan(true, false, false, false, &p));
    CHECK(!std::memcmp(&p, &saved, sizeof(p)));
    lie_qwen_rollback_rows rows{};
    rows.rows[0] = storage;
    CHECK(lie_qwen_rollback_rows_valid(rows, 1) && !lie_qwen_rollback_rows_valid(rows, 3));
    rows.rows[1] = storage + 1;
    CHECK(lie_qwen_rollback_rows_valid(rows, 3));
    rows.rows[0] = nullptr;
    CHECK(lie_qwen_rollback_rows_valid(rows, 2048) && rows.rows[1] == storage + 1);
    lie_qwen_gdn_bindings b{storage, storage, storage, storage, storage, storage, storage,
                            storage, storage, storage, storage, storage, storage, storage,
                            nullptr, nullptr, {},      {},      10240,   6144,    1e-6f};
    CHECK(lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    b.out = nullptr;
    CHECK(!lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    b.out_half = storage;
    CHECK(lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    b.out_q8 = storage;
    CHECK(lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    b.qkv_stride = b.z_stride = 16384;
    CHECK(lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    b.qkv_stride = 10239;
    CHECK(!lie_qwen_gdn_bindings_valid(&b, 2048, 10240, 48));
    lie_qwen_gdn_batch_parameters params{nullptr, nullptr, nullptr, nullptr, 10240,
                                         6144,    16,      48,      1e-6f};
    CHECK(lie_qwen_gdn_batch_parameters_valid(&params, 4, 0, 10240));
    CHECK(!lie_qwen_gdn_batch_parameters_valid(&params, 4, 1, 10240));
    CHECK(lie_qwen_gdn_batch_parameters_valid(&params, 4, 1u << 7,
                                              10240)); /* Higher inactive bits remain ignored. */
    std::printf("Original PLE/GDN launch order and geometry matched: %u cases; no GPU execution\n",
                comparisons);
    return 0;
}
