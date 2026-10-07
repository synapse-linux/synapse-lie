/* SPDX-License-Identifier: MIT */
#include "cuda_gather_internal.h"
lie_status lie_cuda_gather_i64_enqueue(const lie_cuda_gather_args *a,lie_error *e) {
    lie_cuda_gather_sizes z;
    lie_status r=lie_cuda_gather_i64_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_gather_i64_launch(a,&z,e):r;
}
