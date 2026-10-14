/* SPDX-License-Identifier: MIT */
#include "cuda_logprob_rows_internal.h"
lie_status lie_cuda_logprob_rows_enqueue(const lie_cuda_logprob_rows_args *a,lie_error *e) {
    lie_cuda_logprob_rows_sizes z;lie_status r=lie_cuda_logprob_rows_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_logprob_rows_launch(a,&z,e):r;
}
lie_status lie_cuda_logprob_rows_gather_enqueue(const lie_cuda_logprob_rows_gather_args *a,lie_error *e) {
    lie_cuda_logprob_rows_gather_sizes z;lie_status r=lie_cuda_logprob_rows_gather_validate(a,&z,e);
    return r==LIE_OK?lie_cuda_logprob_rows_gather_launch(a,&z,e):r;
}
