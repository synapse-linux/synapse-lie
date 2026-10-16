// SPDX-License-Identifier: MIT
// Borrowed compatibility/error glue; no numerical or launch policy.
#ifndef LIE_HIP_VISION_KERNELS_HPP
#define LIE_HIP_VISION_KERNELS_HPP
#include "lie/hip_qwen_vision_kernels.h"
#include <stdexcept>
namespace lie::vision_kernels {
inline void Check(bool accepted) {
    if(!accepted)throw std::invalid_argument("invalid vision kernel binding");
}
}
#endif
