/* SPDX-License-Identifier: MIT */
/* This HOST fixture covers staged host-weight upload; native source loans are
 * deliberately unselected and must never enter the fake CUDA runtime. */
#include "lie/cuda_weight_source.h"
#include <stdio.h>

lie_cuda_span lie_cuda_weight_tensor_span(const lie_cuda_weight_tensor *tensor) {
    (void)tensor;
    return (lie_cuda_span){0};
}

lie_status lie_cuda_weight_tensor_detach(lie_cuda_weight_tensor **tensor,
    lie_cuda_span *destination, lie_error *error) {
    (void)tensor;
    (void)destination;
    if (error) snprintf(error->message, sizeof(error->message),
        "Native CUDA tensor loans are unselected in this HOST fixture");
    return LIE_UNSUPPORTED;
}
