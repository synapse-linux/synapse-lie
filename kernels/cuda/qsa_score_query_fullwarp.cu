// SPDX-License-Identifier: MIT AND Apache-2.0
// New full-membermask consumers; old QSA device bodies remain in their modules.
// Derived arithmetic retains qsa_score.cu provenance and corresponding NOTICE.
#include "qsa_score_query_fullwarp_api.cuh"
#if defined(LIE_SPARK_QSA_QUERY_FAULTBITS) && LIE_SPARK_QSA_QUERY_FAULTBITS
#include "qsa_score_query_faultbits_api.cuh"
#endif
#include "triton_f32.cuh"
#include <cuda_bf16.h>
namespace {
#include "qsa_score_query_helpers.cuh"
#include "qsa_score_query_fullwarp.cuh"
}
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_force_score(
    const lie_cuda_qsa_score_args *a,unsigned stride,unsigned columns,
    const unsigned *upstream,unsigned width) {
    if(!a||!a->rows||!columns)return cudaErrorInvalidValue;
    const auto stream=static_cast<cudaStream_t>(a->stream);
    if(width==16u)
        score_query_fullwarp<16><<<dim3((a->rows-1u)/16u+1u,columns),128,0,stream>>>(
            *a,stride,upstream);
    else if(width==32u)
        score_query_fullwarp<32><<<dim3((a->rows-1u)/32u+1u,columns),128,0,stream>>>(
            *a,stride,upstream);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_score(
    const lie_cuda_qsa_score_args *a,unsigned stride,unsigned columns,
    const unsigned *upstream,unsigned width) {
#if defined(LIE_SPARK_QSA_QUERY_FAULTBITS) && LIE_SPARK_QSA_QUERY_FAULTBITS
    return lie_cuda_qsa_query_faultbits_score(a,stride,columns,upstream,width);
#else
    return lie_cuda_qsa_query_fullwarp_force_score(a,stride,columns,upstream,width);
#endif
}
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_attributes(unsigned width,cudaFuncAttributes *a) {
    if(!a)return cudaErrorInvalidValue;
    if(width==16u)return cudaFuncGetAttributes(a,score_query_fullwarp<16>);
    if(width==32u)return cudaFuncGetAttributes(a,score_query_fullwarp<32>);
    return cudaErrorInvalidValue;
}
