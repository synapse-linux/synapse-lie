/* SPDX-License-Identifier: MIT */
#include "cuda_logprob_pointwise_internal.h"
lie_status lie_cuda_logprob_pointwise_enqueue(const lie_cuda_logprob_pointwise_args *a,lie_error *e) {
    lie_cuda_logprob_pointwise_sizes z;lie_status r=lie_cuda_logprob_pointwise_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_logprob_pointwise_launch(a,&z,e):r;
}
