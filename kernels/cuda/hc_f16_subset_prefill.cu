// SPDX-License-Identifier: MIT AND Apache-2.0
// Same original-F16 transport, tile and split/reduction as
// qwen4exp_scalar_mm.cu::wide_prefill<__half,true,true>. A creator-bound
// certificate permits omitting the identically-zero second weight component.
// Adapted numerical body: TensorFold v0.6.1, reference checkpoint 89eb38d9;
// imported from LIE 7382bac210. See third_party/tensorfold-v061-path/{LICENSE,NOTICE}
// and third_party/TensorFold-LICENSE.
#include "cuda_hc_f16_subset_prefill_internal.h"
#include "spark_prefill.cuh"
#include <cstdio>
#include <cstring>
namespace lie_spark_prefill {
struct native_f16_bf16_subset_source : native_source<__half> {
    static constexpr int planes=1;
    static constexpr bool exceptional=false,exact_f16=false;
};
}
namespace {
using source=lie_spark_prefill::native_f16_bf16_subset_source;
constexpr unsigned threads=256u,shared=LIE_HC_F16_SUBSET_SHARED_BYTES;
static_assert(source::bk==32&&source::raw==64&&source::format==1,
    "Original F16 source transport remains unchanged");
static_assert(3u*(128u*source::bk*2u+128u*source::raw)==shared,
    "Three complete parent input/weight stages");
auto kernel=lie_spark_prefill::dense_register_prefill<source,128,128,2,4,3,true,false>;
/* The parent's F32 reduction order is retained, including its 128-thread
 * traversal and split0+split1 order. This is charged to the same HC family. */
__global__ void hc_f16_subset_reduce(const float *__restrict__ partials,
    float *__restrict__ output,size_t elements) {
    for(unsigned lane=threadIdx.x;lane<1024u;lane+=128u) {
        const size_t at=(size_t)blockIdx.x*1024u+lane;
        if(at<elements)output[at]=partials[at]+partials[elements+at];
    }
}
lie_status result(cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),
        "HC F16 subset prefill: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
cudaError_t configure(void) {
    static thread_local int ready_device=-1;
    int current_device=-1;
    cudaError_t s=cudaGetDevice(&current_device);
    if(s!=cudaSuccess||current_device==ready_device)return s;
    s=cudaFuncSetAttribute(kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
    if(s==cudaSuccess)ready_device=current_device;
    return s;
}
}
extern "C" lie_status lie_cuda_hc_f16_subset_prefill_prepare(lie_error *e) {
    cudaError_t code=configure();
    cudaFuncAttributes attributes{};
    if(code==cudaSuccess)code=cudaFuncGetAttributes(&attributes,hc_f16_subset_reduce);
    return result(code,e);
}
extern "C" lie_status lie_cuda_hc_f16_subset_prefill_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a,lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes z;
    const lie_status st=lie_cuda_qwen4exp_scalar_mm_validate(a,&z,e);
    if(st!=LIE_OK)return st;
    if(!lie_hc_f16_subset_prefill_shape(a,&z))return LIE_UNSUPPORTED;
    cudaError_t code=configure();if(code!=cudaSuccess)return result(code,e);
    const auto stream=static_cast<cudaStream_t>(a->stream);
    kernel<<<dim3(3u,16u,2u),threads,shared,stream>>>(
        static_cast<const __nv_bfloat16 *>(a->x.data),
        static_cast<const __half *>(a->weights.data),a->output.data,
        static_cast<float *>(a->partials.data),a->m,a->n,a->k,a->input_stride,
        2u,nullptr,true);
    code=cudaGetLastError();if(code!=cudaSuccess)return result(code,e);
    const size_t elements=(size_t)a->m*a->n;
    hc_f16_subset_reduce<<<dim3((unsigned)((elements+1023u)/1024u)),128u,0u,stream>>>(
        static_cast<const float *>(a->partials.data),
        static_cast<float *>(a->output.data),elements);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_hc_f16_subset_prefill_info(
    uint32_t *out,uint32_t count,lie_error *e) {
    if(!out||count<20u)return LIE_INVALID;
    cudaDeviceProp prop{};int device=-1;uint32_t values[20]={};
    cudaError_t code=cudaGetDevice(&device);
    if(code==cudaSuccess)code=cudaGetDeviceProperties(&prop,device);
    if(code==cudaSuccess)code=configure();
    auto inspect=[&](auto entry,unsigned row,unsigned block,unsigned dynamic) {
        if(code!=cudaSuccess)return;
        cudaFuncAttributes attrs{};int blocks=0;
        code=cudaFuncGetAttributes(&attrs,entry);
        if(code==cudaSuccess)code=cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks,entry,block,dynamic);
        if(code==cudaSuccess) {
            const uint32_t v[]={(uint32_t)attrs.numRegs,(uint32_t)attrs.sharedSizeBytes,
                dynamic,(uint32_t)attrs.localSizeBytes,(uint32_t)blocks,
                (uint32_t)prop.multiProcessorCount,(uint32_t)prop.sharedMemPerMultiprocessor,
                (uint32_t)prop.regsPerMultiprocessor,(uint32_t)prop.maxThreadsPerMultiProcessor,block};
            std::memcpy(values+row*10u,v,sizeof(v));
        }
    };
    inspect(kernel,0u,threads,shared);
    inspect(hc_f16_subset_reduce,1u,128u,0u);
    if(code!=cudaSuccess)return result(code,e);
    std::memcpy(out,values,sizeof(values));return LIE_OK;
}
