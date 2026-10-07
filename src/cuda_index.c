/* SPDX-License-Identifier: MIT */
#include "cuda_index_internal.h"
lie_status lie_cuda_index_i64_enqueue(const lie_cuda_index_args *a,lie_error *e) {
    lie_cuda_index_sizes z;lie_status r=lie_cuda_index_i64_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_index_i64_launch(a,&z,e):r;
}
