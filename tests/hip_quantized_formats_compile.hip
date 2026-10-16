// SPDX-License-Identifier: MIT
// Compiler-only original/owned ABI and actual aliases; no device command runs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
#include <type_traits>
namespace original_formats {
#include "ggml-common.h"
}
#include "quantized_formats.hpp"
#include "quantized_codebooks.hpp"
#undef GGML_COMMON_DECL
#undef GGML_COMMON_IMPL
namespace bound_formats {
#include "quantized-formats-compat.hpp"
}
namespace owned=lie::hip_formats;
static_assert(sizeof(original_formats::block_q1_0)==sizeof(owned::block_q1_0));
static_assert(alignof(original_formats::block_q1_0)==alignof(owned::block_q1_0));
static_assert(std::is_trivially_copyable_v<owned::block_q1_0>);
static_assert(std::is_same_v<bound_formats::block_q1_0,owned::block_q1_0>);
static_assert(sizeof(original_formats::block_q4_0)==sizeof(owned::block_q4_0));
static_assert(alignof(original_formats::block_q4_0)==alignof(owned::block_q4_0));
static_assert(std::is_trivially_copyable_v<owned::block_q4_0>);
static_assert(std::is_same_v<bound_formats::block_q4_0,owned::block_q4_0>);
static_assert(sizeof(original_formats::block_q4_1)==sizeof(owned::block_q4_1));
static_assert(alignof(original_formats::block_q4_1)==alignof(owned::block_q4_1));
static_assert(std::is_trivially_copyable_v<owned::block_q4_1>);
static_assert(std::is_same_v<bound_formats::block_q4_1,owned::block_q4_1>);
static_assert(sizeof(original_formats::block_mxfp4)==sizeof(owned::block_mxfp4));
static_assert(alignof(original_formats::block_mxfp4)==alignof(owned::block_mxfp4));
static_assert(std::is_trivially_copyable_v<owned::block_mxfp4>);
static_assert(std::is_same_v<bound_formats::block_mxfp4,owned::block_mxfp4>);
static_assert(sizeof(original_formats::block_nvfp4)==sizeof(owned::block_nvfp4));
static_assert(alignof(original_formats::block_nvfp4)==alignof(owned::block_nvfp4));
static_assert(std::is_trivially_copyable_v<owned::block_nvfp4>);
static_assert(std::is_same_v<bound_formats::block_nvfp4,owned::block_nvfp4>);
static_assert(sizeof(original_formats::block_q5_0)==sizeof(owned::block_q5_0));
static_assert(alignof(original_formats::block_q5_0)==alignof(owned::block_q5_0));
static_assert(std::is_trivially_copyable_v<owned::block_q5_0>);
static_assert(std::is_same_v<bound_formats::block_q5_0,owned::block_q5_0>);
static_assert(sizeof(original_formats::block_q5_1)==sizeof(owned::block_q5_1));
static_assert(alignof(original_formats::block_q5_1)==alignof(owned::block_q5_1));
static_assert(std::is_trivially_copyable_v<owned::block_q5_1>);
static_assert(std::is_same_v<bound_formats::block_q5_1,owned::block_q5_1>);
static_assert(sizeof(original_formats::block_q8_0)==sizeof(owned::block_q8_0));
static_assert(alignof(original_formats::block_q8_0)==alignof(owned::block_q8_0));
static_assert(std::is_trivially_copyable_v<owned::block_q8_0>);
static_assert(std::is_same_v<bound_formats::block_q8_0,owned::block_q8_0>);
static_assert(sizeof(original_formats::block_q8_1)==sizeof(owned::block_q8_1));
static_assert(alignof(original_formats::block_q8_1)==alignof(owned::block_q8_1));
static_assert(std::is_trivially_copyable_v<owned::block_q8_1>);
static_assert(std::is_same_v<bound_formats::block_q8_1,owned::block_q8_1>);
static_assert(sizeof(original_formats::block_tq1_0)==sizeof(owned::block_tq1_0));
static_assert(alignof(original_formats::block_tq1_0)==alignof(owned::block_tq1_0));
static_assert(std::is_trivially_copyable_v<owned::block_tq1_0>);
static_assert(std::is_same_v<bound_formats::block_tq1_0,owned::block_tq1_0>);
static_assert(sizeof(original_formats::block_tq2_0)==sizeof(owned::block_tq2_0));
static_assert(alignof(original_formats::block_tq2_0)==alignof(owned::block_tq2_0));
static_assert(std::is_trivially_copyable_v<owned::block_tq2_0>);
static_assert(std::is_same_v<bound_formats::block_tq2_0,owned::block_tq2_0>);
static_assert(sizeof(original_formats::block_q2_K)==sizeof(owned::block_q2_K));
static_assert(alignof(original_formats::block_q2_K)==alignof(owned::block_q2_K));
static_assert(std::is_trivially_copyable_v<owned::block_q2_K>);
static_assert(std::is_same_v<bound_formats::block_q2_K,owned::block_q2_K>);
static_assert(sizeof(original_formats::block_q3_K)==sizeof(owned::block_q3_K));
static_assert(alignof(original_formats::block_q3_K)==alignof(owned::block_q3_K));
static_assert(std::is_trivially_copyable_v<owned::block_q3_K>);
static_assert(std::is_same_v<bound_formats::block_q3_K,owned::block_q3_K>);
static_assert(sizeof(original_formats::block_q4_K)==sizeof(owned::block_q4_K));
static_assert(alignof(original_formats::block_q4_K)==alignof(owned::block_q4_K));
static_assert(std::is_trivially_copyable_v<owned::block_q4_K>);
static_assert(std::is_same_v<bound_formats::block_q4_K,owned::block_q4_K>);
static_assert(sizeof(original_formats::block_q5_K)==sizeof(owned::block_q5_K));
static_assert(alignof(original_formats::block_q5_K)==alignof(owned::block_q5_K));
static_assert(std::is_trivially_copyable_v<owned::block_q5_K>);
static_assert(std::is_same_v<bound_formats::block_q5_K,owned::block_q5_K>);
static_assert(sizeof(original_formats::block_q6_K)==sizeof(owned::block_q6_K));
static_assert(alignof(original_formats::block_q6_K)==alignof(owned::block_q6_K));
static_assert(std::is_trivially_copyable_v<owned::block_q6_K>);
static_assert(std::is_same_v<bound_formats::block_q6_K,owned::block_q6_K>);
static_assert(sizeof(original_formats::block_q8_K)==sizeof(owned::block_q8_K));
static_assert(alignof(original_formats::block_q8_K)==alignof(owned::block_q8_K));
static_assert(std::is_trivially_copyable_v<owned::block_q8_K>);
static_assert(std::is_same_v<bound_formats::block_q8_K,owned::block_q8_K>);
static_assert(sizeof(original_formats::block_iq2_xxs)==sizeof(owned::block_iq2_xxs));
static_assert(alignof(original_formats::block_iq2_xxs)==alignof(owned::block_iq2_xxs));
static_assert(std::is_trivially_copyable_v<owned::block_iq2_xxs>);
static_assert(std::is_same_v<bound_formats::block_iq2_xxs,owned::block_iq2_xxs>);
static_assert(sizeof(original_formats::block_iq2_xs)==sizeof(owned::block_iq2_xs));
static_assert(alignof(original_formats::block_iq2_xs)==alignof(owned::block_iq2_xs));
static_assert(std::is_trivially_copyable_v<owned::block_iq2_xs>);
static_assert(std::is_same_v<bound_formats::block_iq2_xs,owned::block_iq2_xs>);
static_assert(sizeof(original_formats::block_iq2_s)==sizeof(owned::block_iq2_s));
static_assert(alignof(original_formats::block_iq2_s)==alignof(owned::block_iq2_s));
static_assert(std::is_trivially_copyable_v<owned::block_iq2_s>);
static_assert(std::is_same_v<bound_formats::block_iq2_s,owned::block_iq2_s>);
static_assert(sizeof(original_formats::block_iq3_xxs)==sizeof(owned::block_iq3_xxs));
static_assert(alignof(original_formats::block_iq3_xxs)==alignof(owned::block_iq3_xxs));
static_assert(std::is_trivially_copyable_v<owned::block_iq3_xxs>);
static_assert(std::is_same_v<bound_formats::block_iq3_xxs,owned::block_iq3_xxs>);
static_assert(sizeof(original_formats::block_iq3_s)==sizeof(owned::block_iq3_s));
static_assert(alignof(original_formats::block_iq3_s)==alignof(owned::block_iq3_s));
static_assert(std::is_trivially_copyable_v<owned::block_iq3_s>);
static_assert(std::is_same_v<bound_formats::block_iq3_s,owned::block_iq3_s>);
static_assert(sizeof(original_formats::block_iq1_s)==sizeof(owned::block_iq1_s));
static_assert(alignof(original_formats::block_iq1_s)==alignof(owned::block_iq1_s));
static_assert(std::is_trivially_copyable_v<owned::block_iq1_s>);
static_assert(std::is_same_v<bound_formats::block_iq1_s,owned::block_iq1_s>);
static_assert(sizeof(original_formats::block_iq1_m)==sizeof(owned::block_iq1_m));
static_assert(alignof(original_formats::block_iq1_m)==alignof(owned::block_iq1_m));
static_assert(std::is_trivially_copyable_v<owned::block_iq1_m>);
static_assert(std::is_same_v<bound_formats::block_iq1_m,owned::block_iq1_m>);
static_assert(sizeof(original_formats::iq1m_scale_t)==sizeof(owned::iq1m_scale_t));
static_assert(alignof(original_formats::iq1m_scale_t)==alignof(owned::iq1m_scale_t));
static_assert(std::is_trivially_copyable_v<owned::iq1m_scale_t>);
static_assert(std::is_same_v<bound_formats::iq1m_scale_t,owned::iq1m_scale_t>);
static_assert(sizeof(original_formats::block_iq4_nl)==sizeof(owned::block_iq4_nl));
static_assert(alignof(original_formats::block_iq4_nl)==alignof(owned::block_iq4_nl));
static_assert(std::is_trivially_copyable_v<owned::block_iq4_nl>);
static_assert(std::is_same_v<bound_formats::block_iq4_nl,owned::block_iq4_nl>);
static_assert(sizeof(original_formats::block_iq4_xs)==sizeof(owned::block_iq4_xs));
static_assert(alignof(original_formats::block_iq4_xs)==alignof(owned::block_iq4_xs));
static_assert(std::is_trivially_copyable_v<owned::block_iq4_xs>);
static_assert(std::is_same_v<bound_formats::block_iq4_xs,owned::block_iq4_xs>);
static_assert(std::is_same_v<decltype(original_formats::kmask_iq2xs),decltype(owned::kmask_iq2xs)>);
static_assert(std::is_same_v<decltype(original_formats::ksigns_iq2xs),decltype(owned::ksigns_iq2xs)>);
static_assert(std::is_same_v<decltype(original_formats::ksigns64),decltype(owned::ksigns64)>);
static_assert(std::is_same_v<decltype(original_formats::iq2xxs_grid),decltype(owned::iq2xxs_grid)>);
static_assert(std::is_same_v<decltype(original_formats::iq2xs_grid),decltype(owned::iq2xs_grid)>);
static_assert(std::is_same_v<decltype(original_formats::iq2s_grid),decltype(owned::iq2s_grid)>);
static_assert(std::is_same_v<decltype(original_formats::iq3xxs_grid),decltype(owned::iq3xxs_grid)>);
static_assert(std::is_same_v<decltype(original_formats::iq3s_grid),decltype(owned::iq3s_grid)>);
static_assert(std::is_same_v<decltype(original_formats::kvalues_iq4nl),decltype(owned::kvalues_iq4nl)>);
static_assert(std::is_same_v<decltype(original_formats::kvalues_mxfp4),decltype(owned::kvalues_mxfp4)>);
static_assert(std::is_same_v<decltype(original_formats::iq1s_grid_gpu),decltype(owned::iq1s_grid_gpu)>);
static_assert(offsetof(original_formats::block_q8_0,d)==offsetof(owned::block_q8_0,d));
static_assert(offsetof(original_formats::block_q8_0,qs)==offsetof(owned::block_q8_0,qs));
static_assert(offsetof(original_formats::block_q8_1,ds)==offsetof(owned::block_q8_1,ds));
static_assert(offsetof(original_formats::block_q8_1,qs)==offsetof(owned::block_q8_1,qs));
static_assert(offsetof(original_formats::block_q5_1,dm)==offsetof(owned::block_q5_1,dm));
static_assert(offsetof(original_formats::block_q5_1,qh)==offsetof(owned::block_q5_1,qh));
static_assert(offsetof(original_formats::block_q5_1,qs)==offsetof(owned::block_q5_1,qs));
static_assert(offsetof(original_formats::block_q2_K,scales)==offsetof(owned::block_q2_K,scales));
static_assert(offsetof(original_formats::block_q2_K,qs)==offsetof(owned::block_q2_K,qs));
static_assert(offsetof(original_formats::block_q2_K,dm)==offsetof(owned::block_q2_K,dm));
static_assert(offsetof(original_formats::block_q4_K,dm)==offsetof(owned::block_q4_K,dm));
static_assert(offsetof(original_formats::block_q4_K,scales)==offsetof(owned::block_q4_K,scales));
static_assert(offsetof(original_formats::block_q4_K,qs)==offsetof(owned::block_q4_K,qs));
static_assert(offsetof(original_formats::block_q5_K,dm)==offsetof(owned::block_q5_K,dm));
static_assert(offsetof(original_formats::block_q5_K,scales)==offsetof(owned::block_q5_K,scales));
static_assert(offsetof(original_formats::block_q5_K,qh)==offsetof(owned::block_q5_K,qh));
static_assert(offsetof(original_formats::block_q5_K,qs)==offsetof(owned::block_q5_K,qs));
static_assert(offsetof(original_formats::block_iq2_xxs,d)==offsetof(owned::block_iq2_xxs,d));
static_assert(offsetof(original_formats::block_iq2_xxs,qs)==offsetof(owned::block_iq2_xxs,qs));
