// SPDX-License-Identifier: MIT
#ifndef LIE_HIP_QWEN_Q8_WAVE64_HPP
#define LIE_HIP_QWEN_Q8_WAVE64_HPP
#include <cstddef>
// Internal cross-translation-unit enqueue: caller must validate the C17 plan.
// The implementation requires native wave64 compilation, unlike the caller.
extern "C" void lie_hip_qwen_w8a8_wave64(const void*,const void*,float*,
    std::size_t,std::size_t,std::size_t,void*);
#endif
