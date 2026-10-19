// SPDX-License-Identifier: MIT
// Compiler-only ABI and all-layout instantiations. No command executes on GPU.
#include "qfn_mmq_prelude.h"
namespace original_quantizer_layout {
#include "mmq.hpp"
}
#include "mmq_quantizer.hpp"
#if QK8_1 != 32 || WARP_SIZE != 32
#error "MMQ quantizer header changed caller format macros"
#endif
namespace owned = lie::hip_quantized;
using original_block = original_quantizer_layout::block_q8_1_mmq;
using owned_block = owned::block_q8_1_mmq;
static_assert(sizeof(original_block) == sizeof(owned_block));
static_assert(alignof(original_block) == alignof(owned_block));
static_assert(offsetof(original_block, qs) == offsetof(owned_block, qs));
static_assert(offsetof(original_block, d4) == offsetof(owned_block, d4));
static_assert(offsetof(original_block, ds4) == offsetof(owned_block, ds4));
static_assert(offsetof(original_block, d2s6) == offsetof(owned_block, d2s6));
static_assert(static_cast<int>(original_quantizer_layout::MMQ_Q8_1_DS_LAYOUT_D4) ==
              static_cast<int>(owned::MMQ_Q8_1_DS_LAYOUT_D4));
static_assert(static_cast<int>(original_quantizer_layout::MMQ_Q8_1_DS_LAYOUT_DS4) ==
              static_cast<int>(owned::MMQ_Q8_1_DS_LAYOUT_DS4));
static_assert(static_cast<int>(original_quantizer_layout::MMQ_Q8_1_DS_LAYOUT_D2S6) ==
              static_cast<int>(owned::MMQ_Q8_1_DS_LAYOUT_D2S6));
void lie_mmq_quantizer_compile(hipStream_t stream, const float *input,
                              const int32_t *ids, void *output) {
    hipLaunchKernelGGL((owned::quantize_mmq_q8_1<owned::MMQ_Q8_1_DS_LAYOUT_D4>),
        dim3(1), dim3(128), 0, stream, input, ids, output, 128, 128, 0, 0, 128, 1, 1);
    hipLaunchKernelGGL((owned::quantize_mmq_q8_1<owned::MMQ_Q8_1_DS_LAYOUT_DS4>),
        dim3(1), dim3(128), 0, stream, input, ids, output, 128, 128, 0, 0, 128, 1, 1);
    hipLaunchKernelGGL((owned::quantize_mmq_q8_1<owned::MMQ_Q8_1_DS_LAYOUT_D2S6>),
        dim3(1), dim3(128), 0, stream, input, ids, output, 128, 128, 0, 0, 128, 1, 1);
}
