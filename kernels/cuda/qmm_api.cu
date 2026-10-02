// SPDX-License-Identifier: MIT
#include "qmm_internal.cuh"
#include <cuda_bf16.h>
#include <cstdio>

// One warp per group32: butterfly reduction of BF16 inputs in FP32.
template<bool GUARDED> __global__ void group_sums(const __nv_bfloat16 *x, float *sums, unsigned m, unsigned k, unsigned stride,const unsigned *guard) {
    if constexpr(GUARDED) { if(*guard)return; }
    unsigned group=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    unsigned row=blockIdx.y, groups=k/32;
    if (row>=m || group>=groups) return;
    float value=__bfloat162float(x[static_cast<size_t>(row)*stride+group*32+lane]);
    for (int offset=16;offset;offset/=2) value+=__shfl_xor_sync(0xffffffffu,value,offset);
    if (!lane) sums[static_cast<size_t>(row)*groups+group]=value;
}
static lie_status enqueue(const lie_cuda_qmm_args *a, lie_error *e,bool ready) {
    lie_cuda_qmm_sizes sizes;
    lie_status status=lie_cuda_qmm_validate(a,&sizes,e);
    if (status!=LIE_OK) return status;
    cudaError_t result;
    if (a->mode==LIE_CUDA_QMM_PREFILL) result=lie_qmm_prefill_launch(*a,sizes);
    else if (ready) result=lie_qmm_decode_launch(*a,sizes);
    else {
        group_sums<false><<<dim3((a->k/32+3)/4,a->m),128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),static_cast<float*>(a->sums.data),a->m,a->k,a->input_stride,nullptr);
        result=cudaGetLastError();
        if (result==cudaSuccess) result=lie_qmm_decode_launch(*a,sizes);
    }
    if (result!=cudaSuccess) {
        if (e) std::snprintf(e->message,sizeof(e->message),"CUDA affine32 enqueue failed: %s; drain stream",cudaGetErrorString(result));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
extern "C" lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *a,lie_error *e) { return enqueue(a,e,false); }
extern "C" lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) { return enqueue(a,e,true); }
static lie_status guarded(const lie_cuda_qmm_args *a,lie_cuda_span guard,bool ready,lie_error *e) {
    lie_status st=lie_cuda_qmm_guard_validate(a,guard,e);if (st!=LIE_OK) return st;
    lie_cuda_qmm_sizes s;lie_cuda_qmm_plan(a,&s,e);const unsigned *status=(const unsigned*)guard.data;
    cudaError_t r=cudaSuccess;
    if(!a->mode && !ready) {
        group_sums<true><<<dim3((a->k/32+3)/4,a->m),128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),static_cast<float*>(a->sums.data),a->m,a->k,a->input_stride,status);
        r=cudaGetLastError();
    }
    if(r==cudaSuccess)r=a->mode?lie_qmm_prefill_guarded_launch(*a,s,status):lie_qmm_decode_guarded_launch(*a,s,status);
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA guarded affine32 enqueue failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
extern "C" lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { return guarded(a,g,true,e); }
extern "C" lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { return guarded(a,g,false,e); }
extern "C" lie_status lie_cuda_qmm_partials_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_error *e) {
    lie_cuda_qmm_sizes sizes;lie_status s=lie_cuda_qmm_partials_validate(a,parts,&sizes,e);if (s!=LIE_OK) return s;
    cudaError_t r=lie_qmm_partials_launch(*a,sizes);
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA affine32 partials failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}

extern "C" lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_qmm_partials_guard_validate(a,parts,guard,e);if (st!=LIE_OK) return st;
    lie_cuda_qmm_sizes s;lie_cuda_qmm_partials_validate(a,parts,&s,e);
    cudaError_t r=lie_qmm_partials_guarded_launch(*a,s,(const unsigned*)guard.data);
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA guarded affine32 partials failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
