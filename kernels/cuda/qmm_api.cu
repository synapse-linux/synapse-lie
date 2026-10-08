// SPDX-License-Identifier: MIT
#include "qmm_internal.cuh"
#include <cuda_bf16.h>
#include <cstdio>
#include <climits>

lie_status lie_qmm_cuda_result(cudaError_t result,lie_error *e) {
    if(result==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA affine32 enqueue failed: %s; drain stream",cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}
static lie_status configure_shared(void *,const void *kernel,uint32_t property,uint64_t value,lie_error *e) {
    if(property!=LIE_KERNEL_SETUP_SHARED_LIMIT || !value || value>INT_MAX) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid CUDA kernel shared-memory limit");
        return LIE_INVALID;
    }
    return lie_qmm_cuda_result(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,static_cast<int>(value)),e);
}
lie_status lie_qmm_configure(const lie_cuda_qmm_args& a,const void *kernel,int shared,lie_error *e) {
    if(a.kernel_setup)return lie_kernel_setup_require(a.kernel_setup,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,
        static_cast<uint64_t>(shared),configure_shared,nullptr,e);
    return configure_shared(nullptr,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,static_cast<uint64_t>(shared),e);
}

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
    if (a->mode==LIE_CUDA_QMM_PREFILL) return lie_qmm_prefill_launch(*a,sizes,e);
    if (!ready) {
        group_sums<false><<<dim3((a->k/32+3)/4,a->m),128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),static_cast<float*>(a->sums.data),a->m,a->k,a->input_stride,nullptr);
        status=lie_qmm_cuda_result(cudaGetLastError(),e);if(status!=LIE_OK)return status;
    }
    return lie_qmm_decode_launch(*a,sizes,e);
}
extern "C" lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *a,lie_error *e) { return enqueue(a,e,false); }
extern "C" lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) { return enqueue(a,e,true); }
static lie_status guarded(const lie_cuda_qmm_args *a,lie_cuda_span guard,bool ready,lie_error *e) {
    lie_status st=lie_cuda_qmm_guard_validate(a,guard,e);if (st!=LIE_OK) return st;
    lie_cuda_qmm_sizes s;lie_cuda_qmm_plan(a,&s,e);const unsigned *status=(const unsigned*)guard.data;
    if(!a->mode && !ready) {
        group_sums<true><<<dim3((a->k/32+3)/4,a->m),128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),static_cast<float*>(a->sums.data),a->m,a->k,a->input_stride,status);
        st=lie_qmm_cuda_result(cudaGetLastError(),e);if(st!=LIE_OK)return st;
    }
    return a->mode?lie_qmm_prefill_guarded_launch(*a,s,status,e):lie_qmm_decode_guarded_launch(*a,s,status,e);
}
extern "C" lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { return guarded(a,g,true,e); }
extern "C" lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { return guarded(a,g,false,e); }
extern "C" lie_status lie_cuda_qmm_partials_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_error *e) {
    lie_cuda_qmm_sizes sizes;lie_status s=lie_cuda_qmm_partials_validate(a,parts,&sizes,e);if (s!=LIE_OK) return s;
    return lie_qmm_partials_launch(*a,sizes,e);
}

extern "C" lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_qmm_partials_guard_validate(a,parts,guard,e);if (st!=LIE_OK) return st;
    lie_cuda_qmm_sizes s;lie_cuda_qmm_partials_validate(a,parts,&s,e);
    return lie_qmm_partials_guarded_launch(*a,s,(const unsigned*)guard.data,e);
}
