/* SPDX-License-Identifier: MIT */
#include "cuda_nucleus_mass_internal.h"
lie_status lie_cuda_nucleus_mass_enqueue(const lie_cuda_nucleus_mass_args *a,lie_error *e) {
    lie_cuda_nucleus_mass_sizes z;lie_status status=lie_cuda_nucleus_mass_validate(a,&z,e);
    if(status!=LIE_OK)return status;
    lie_cuda_pointwise_args points[8];lie_cuda_reduce_args reductions[2];
    lie_cuda_nucleus_mass_pointwise_args(a,z.denominator,points);
    lie_cuda_nucleus_mass_reduce_args(a,&z,reductions);
    for(uint32_t i=0;i<3;++i) {
        status=lie_cuda_pointwise_enqueue(&points[i],e);if(status!=LIE_OK)return status;
    }
    for(uint32_t i=0;i<2;++i) {
        status=lie_cuda_reduce_enqueue(&reductions[i],e);if(status!=LIE_OK)return status;
    }
    for(uint32_t i=3;i<8;++i) {
        status=lie_cuda_pointwise_enqueue(&points[i],e);if(status!=LIE_OK)return status;
    }
    return LIE_OK;
}
