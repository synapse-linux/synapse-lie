/* SPDX-License-Identifier: MIT */
/* C17 submission boundary for the retained 7382bac21 CUDA composition. */
#include "cuda_qsa_refine.h"
#include "cuda_qsa_carrier_tile32x128.h"
#include <cuda_runtime_api.h>
#include <stdio.h>

extern const void *lie_cuda_qsa_matrix_carrier_tile32x128_kernel(void);
extern cudaError_t lie_cuda_qsa_matrix_carrier_tile32x128_launch(
    const lie_cuda_qsa_score_args *,unsigned,const unsigned *,float *,unsigned *);
extern cudaError_t lie_cuda_qsa_refine_compact_vector4_retained(
    const lie_cuda_qsa_score_args *,unsigned,float *,const unsigned *,
    unsigned *,unsigned *,unsigned *,const unsigned *);
extern cudaError_t lie_cuda_qsa_refine_rescore(const lie_cuda_qsa_score_args *,unsigned,
    const unsigned *,const unsigned *,const unsigned *,const unsigned *);
extern cudaError_t lie_cuda_qsa_refine_select_fallback(const lie_cuda_qsa_select_args *,unsigned,
    const unsigned *,const unsigned *,const unsigned *);
extern cudaError_t lie_cuda_qsa_refine_select_fast(const lie_cuda_qsa_select_args *,unsigned,
    const unsigned *,const unsigned *,const unsigned *,const unsigned *,const unsigned *);

static lie_status sdk_status(cudaError_t result,lie_error *e) {
    if(result==cudaSuccess)return LIE_OK;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA QSA refinement failed: %s",
        cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}

lie_status lie_cuda_qsa_refine_prepare(uint32_t *available,lie_error *e) {
    if(!available)return LIE_INVALID;
    int device=0,major=0,minor=0,sms=0,shared=0;
    cudaError_t result=cudaGetDevice(&device);
    if(result==cudaSuccess)
        result=cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device);
    if(result==cudaSuccess)
        result=cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device);
    if(result==cudaSuccess)
        result=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
    if(result==cudaSuccess)
        result=cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
    if(result!=cudaSuccess)return sdk_status(result,e);
    *available=0u;
    if(major!=12||minor!=1||sms!=48||shared<LIE_QSA_TILE32X128_SHARED)return LIE_OK;
    result=cudaFuncSetAttribute(lie_cuda_qsa_matrix_carrier_tile32x128_kernel(),
        cudaFuncAttributeMaxDynamicSharedMemorySize,LIE_QSA_TILE32X128_SHARED);
    if(result==cudaSuccess)*available=1u;
    return sdk_status(result,e);
}

lie_status lie_cuda_qsa_refine_enqueue(const lie_cuda_qsa_refine_args *a,lie_error *e) {
    lie_cuda_qsa_refine_sizes sizes;
    lie_status status=lie_cuda_qsa_refine_validate(a,&sizes,e);
    if(status!=LIE_OK)return status;
    const unsigned stride=(a->score.capacity+3u)/4u;
    const cudaStream_t stream=(cudaStream_t)a->score.stream;
    cudaError_t result=cudaMemsetAsync(a->score.row_status.data,0,
        (size_t)a->score.rows*sizeof(uint32_t),stream);
    if(result==cudaSuccess)result=cudaMemsetAsync(a->unsafe.data,0,sizes.unsafe,stream);
    if(result==cudaSuccess)result=lie_cuda_qsa_matrix_carrier_tile32x128_launch(&a->score,
        stride,a->upstream.data,a->absolute.data,a->unsafe.data);
    if(result==cudaSuccess)result=lie_cuda_qsa_refine_compact_vector4_retained(&a->score,
        stride,a->absolute.data,a->unsafe.data,a->candidates.data,a->candidate_counts.data,
        a->routes.data,a->upstream.data);
    if(result==cudaSuccess)result=lie_cuda_qsa_refine_rescore(&a->score,stride,
        a->candidates.data,a->candidate_counts.data,a->routes.data,a->upstream.data);
    if(result==cudaSuccess)result=lie_cuda_qsa_refine_select_fallback(&a->select,stride,
        a->score.pool_status.data,a->score.row_status.data,a->routes.data);
    if(result==cudaSuccess)result=lie_cuda_qsa_refine_select_fast(&a->select,stride,
        a->score.pool_status.data,a->score.row_status.data,a->routes.data,
        a->candidates.data,a->candidate_counts.data);
    return sdk_status(result,e);
}
