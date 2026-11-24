// SPDX-License-Identifier: MIT
#ifndef LIE_HIP_DEEPSEEK41_SPAN_HPP
#define LIE_HIP_DEEPSEEK41_SPAN_HPP
#include "lie/deepseek41_device.h"

namespace lie::deepseek41_hip {
/* Call only with a plan-checked offset. Unused spans have offset zero. */
inline lie_deepseek41_device_span after(lie_deepseek41_device_span span, size_t offset) {
    if (!offset)
        return span;
    return {static_cast<unsigned char *>(span.data) + offset, span.bytes - offset};
}
}
#endif
