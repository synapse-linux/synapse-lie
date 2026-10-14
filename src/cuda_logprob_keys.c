/* SPDX-License-Identifier: MIT */
#include "cuda_logprob_keys_internal.h"
lie_status lie_cuda_logprob_keys_enqueue(const lie_cuda_logprob_keys_args *a,lie_error *e) {
    lie_cuda_logprob_keys_sizes sizes;lie_status r=lie_cuda_logprob_keys_validate(a,&sizes,e);if(r!=LIE_OK)return r;
    lie_cuda_logprob_pointwise_args program[14];r=lie_cuda_logprob_keys_program(a,program,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<14;++i){r=lie_cuda_logprob_pointwise_enqueue(program+i,e);if(r!=LIE_OK)return r;}
    return LIE_OK;
}
