// SPDX-License-Identifier: MIT
// Derived from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e:
// ds4_qwen4_cuda.cuh::pack_half_components, dense_f16_blas, dense_q8_blas,
// dense_blas, dense_rescale and dense_rescale2.
// Copyright (c) 2026 The ds4.c authors. Retain third_party/ds4-spark-top5/LICENSE.
// Boundary adaptations: BF16 activation loans, C17-owned bounded scratch and
// handle, explicit stream, optional immutable guard and final BF16 store.
#include "lie/cuda_ds4_dense_prefill.h"
#include "ds4_spark_native_prefill.cuh"
#include <cublas_v2.h>
#include <cstdio>

namespace {
using B=__nv_bfloat16;
static lie_status blas_status(cublasStatus_t s,lie_error *e,const char *where) {
    if(s==CUBLAS_STATUS_SUCCESS)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"DS4 dense cuBLAS %s failed (%d)",where,(int)s);
    return LIE_BACKEND_FAILED;
}
static lie_status cuda_status(lie_error *e) {
    const cudaError_t s=cudaGetLastError();
    if(s==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"DS4 dense prefill launch failed: %s",cudaGetErrorString(s));
    return LIE_BACKEND_FAILED;
}
template<unsigned TYPE>
__device__ __forceinline__ float source(const char *row,unsigned k) {
    if constexpr(TYPE==LIE_GGUF_F32)return ((const float *)row)[k];
    else if constexpr(TYPE==LIE_GGUF_BF16)return __bfloat162float(((const B *)row)[k]);
    else if constexpr(TYPE==LIE_GGUF_Q4_0) {
        // DS4 value<2>: Q4_0 stores low positions0..15 and high16..31.
        const char *b=row+(uint64_t)(k/32u)*18u;
        const unsigned q=((const unsigned char *)(b+2))[k%16u];
        const int code=(int)((k%32u<16u?q:q>>4u)&15u)-8;
        return __half2float(*(const __half *)b)*(float)code;
    }
    else return lie_ds4_spark::value<TYPE>(row,k);
}
// Same power-of-two row scale, leading half and 2^12 residual as upstream.
template<unsigned TYPE>
__global__ void pack_half_components(float *scales,__half *hi,__half *lo,
    const char *x,unsigned K,uint64_t rb,const unsigned *guard) {
    const unsigned row=blockIdx.x,tid=threadIdx.x;
    __shared__ float maxima[256],inv;
    const bool active=!guard||!*guard;
    float mx=0;
    for(unsigned k=tid;k<K;k+=256)
        mx=fmaxf(mx,active?fabsf(source<TYPE>(x+(uint64_t)row*rb,k)):0.f);
    maxima[tid]=mx;__syncthreads();
    for(unsigned d=128;d;d/=2) {
        if(tid<d)maxima[tid]=fmaxf(maxima[tid],maxima[tid+d]);
        __syncthreads();
    }
    if(!tid) {
        const int e=maxima[0]>0?max(-120,min(120,(int)((__float_as_uint(maxima[0])>>23)&255)-127)):0;
        inv=ldexpf(1,-e);scales[row]=ldexpf(1,e);
    }
    __syncthreads();
    for(unsigned k=tid;k<K;k+=256) {
        const float v=active?source<TYPE>(x+(uint64_t)row*rb,k)*inv:0.f;
        const __half h=__float2half_rn(v);
        hi[(uint64_t)row*K+k]=h;
        lo[(uint64_t)row*K+k]=__float2half_rn((v-__half2float(h))*4096);
    }
}
template<unsigned TYPE>
__global__ void unpack(float *out,const char *x,unsigned K,unsigned rows,
    uint64_t rb,const unsigned *guard) {
    const bool active=!guard||!*guard;
    for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
        i<(uint64_t)rows*K;i+=(uint64_t)gridDim.x*blockDim.x)
        out[i]=active?source<TYPE>(x+(i/K)*rb,(unsigned)(i%K)):0.f;
}
__global__ void dense_rescale(float *out,const float *scales,unsigned M,unsigned T) {
    for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
        i<(uint64_t)M*T;i+=(uint64_t)gridDim.x*blockDim.x)out[i]*=scales[i/M];
}
__global__ void dense_rescale2(float *out,const float *xs,const float *ws,
    unsigned M,unsigned T,unsigned stride) {
    for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
        i<(uint64_t)M*T;i+=(uint64_t)gridDim.x*blockDim.x) {
        const uint64_t dst=(i/M)*stride+i%M;
        out[dst]=out[dst]*xs[i/M]*ws[i%M];
    }
}
template<bool F32>
__global__ void publish(void *out,const float *src,uint64_t count,const unsigned *guard) {
    if(guard&&*guard)return;
    for(uint64_t i=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
        i<count;i+=(uint64_t)gridDim.x*blockDim.x) {
        if constexpr(F32)((float *)out)[i]=src[i];
        else ((B *)out)[i]=__float2bfloat16_rn(src[i]);
    }
}
static unsigned blocks(uint64_t count) {
    const uint64_t n=(count+255u)/256u;return (unsigned)(n<65535u?n:65535u);
}
}

extern "C" lie_status lie_cuda_ds4_dense_handle_create(void **out,lie_error *e) {
    if(!out||*out)return LIE_INVALID;
    cublasHandle_t h=nullptr;
    lie_status s=blas_status(cublasCreate(&h),e,"create");
    *out=h;
    if(s==LIE_OK)s=blas_status(cublasSetPointerMode(h,CUBLAS_POINTER_MODE_HOST),e,"host scalars");
    if(s==LIE_OK)s=blas_status(cublasSetMathMode(h,CUBLAS_DEFAULT_MATH),e,"math mode");
    if(s==LIE_OK)s=blas_status(cublasSetAtomicsMode(h,CUBLAS_ATOMICS_NOT_ALLOWED),e,"atomics mode");
    return s;
}
extern "C" lie_status lie_cuda_ds4_dense_handle_close(void **out,lie_error *e) {
    if(!out)return LIE_INVALID;
    if(!*out)return LIE_OK;
    cublasHandle_t h=(cublasHandle_t)*out;
    lie_status s=blas_status(cublasSetWorkspace(h,nullptr,0),e,"release workspace");
    if(s==LIE_OK)s=blas_status(cublasDestroy(h),e,"destroy");
    if(s==LIE_OK)*out=nullptr;
    return s;
}
extern "C" lie_status lie_cuda_ds4_dense_enqueue(const lie_cuda_ds4_dense_args *a,lie_error *e) {
    lie_cuda_ds4_dense_sizes z;
    lie_status s=lie_cuda_ds4_dense_validate(a,&z,e);if(s!=LIE_OK)return s;
    const unsigned T=a->m,K=a->k,M=a->n;
    const cudaStream_t stream=(cudaStream_t)a->stream;
    const cublasHandle_t handle=(cublasHandle_t)a->handle;
    char *scratch=(char *)a->scratch.data;
    float *out=(float *)(scratch+z.result);
    const unsigned *guard=(const unsigned *)a->guard.data;
    s=blas_status(cublasSetStream(handle,stream),e,"stream");
    // cublasSetStream resets the workspace: bind the admitted loan afterwards.
    if(s==LIE_OK)s=blas_status(cublasSetWorkspace(handle,scratch,
        (size_t)LIE_CUDA_DS4_BLAS_WORKSPACE_BYTES),e,"workspace");
    if(s!=LIE_OK)return s;
    const float zero=0,one=1,low=0x1p-12f;
    if(z.kind==LIE_DS4_DENSE_F32_PRODUCT) {
        float *x=(float *)(scratch+z.x_hi),*w=(float *)(scratch+z.w_hi);
        unpack<LIE_GGUF_BF16><<<blocks((uint64_t)T*K),256,0,stream>>>(x,
            (const char *)a->x.data,K,T,(uint64_t)a->input_stride*2u,guard);
        s=cuda_status(e);if(s!=LIE_OK)return s;
        const uint64_t rb=z.weight_bytes/M;
        for(unsigned r=0;r<M;r+=z.weight_tile) {
            const unsigned n=M-r<z.weight_tile?M-r:z.weight_tile;
            const char *raw=(const char *)a->weights.data+(uint64_t)r*rb;
            const float *wf=a->weight_type==LIE_GGUF_F32?(const float *)raw:w;
            if(a->weight_type!=LIE_GGUF_F32) {
                if(a->weight_type==LIE_GGUF_F16)
                    unpack<LIE_GGUF_F16><<<blocks((uint64_t)n*K),256,0,stream>>>(w,raw,K,n,rb,guard);
                else if(a->weight_type==LIE_GGUF_BF16)
                    unpack<LIE_GGUF_BF16><<<blocks((uint64_t)n*K),256,0,stream>>>(w,raw,K,n,rb,guard);
                else if(a->weight_type==LIE_GGUF_Q4_0)
                    unpack<LIE_GGUF_Q4_0><<<blocks((uint64_t)n*K),256,0,stream>>>(w,raw,K,n,rb,guard);
                else unpack<LIE_GGUF_Q8_0><<<blocks((uint64_t)n*K),256,0,stream>>>(w,raw,K,n,rb,guard);
                s=cuda_status(e);if(s!=LIE_OK)return s;
            }
            s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&one,wf,CUDA_R_32F,K,x,CUDA_R_32F,K,&zero,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT),e,"F32 projection");
            if(s!=LIE_OK)return s;
        }
    } else {
        __half *xh=(__half *)(scratch+z.x_hi),*xl=(__half *)(scratch+z.x_lo);
        float *xs=(float *)(scratch+z.x_scale);
        pack_half_components<LIE_GGUF_BF16><<<T,256,0,stream>>>(xs,xh,xl,
            (const char *)a->x.data,K,(uint64_t)a->input_stride*2u,guard);
        s=cuda_status(e);if(s!=LIE_OK)return s;
        if(z.kind==LIE_DS4_DENSE_F16_COMPONENTS) {
            const __half *w=(const __half *)a->weights.data;
            if(K<=512u&&K%64u==0u&&(T+63u)/64u<=65535u&&!((uintptr_t)w&15u)) {
                lie_ds4_spark::dense_f16_components<false,true><<<dim3((M+63u)/64u,(T+63u)/64u),256,0,stream>>>(
                    out,xh,xl,w,xs,T,K,M);
            } else {
                s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                    M,T,K,&low,w,CUDA_R_16F,K,xl,CUDA_R_16F,K,&zero,out,CUDA_R_32F,M,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"F16 residual projection");
                if(s==LIE_OK)s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                    M,T,K,&one,w,CUDA_R_16F,K,xh,CUDA_R_16F,K,&one,out,CUDA_R_32F,M,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"F16 leading projection");
                if(s!=LIE_OK)return s;
                dense_rescale<<<blocks((uint64_t)M*T),256,0,stream>>>(out,xs,M,T);
            }
            s=cuda_status(e);if(s!=LIE_OK)return s;
        } else {
            __half *wh=(__half *)(scratch+z.w_hi),*wl=(__half *)(scratch+z.w_lo);
            float *ws=(float *)(scratch+z.w_scale);
            const uint64_t rb=(uint64_t)(K/32u)*34u;
            for(unsigned r=0;r<M;r+=z.weight_tile) {
                const unsigned n=M-r<z.weight_tile?M-r:z.weight_tile;
                pack_half_components<LIE_GGUF_Q8_0><<<n,256,0,stream>>>(ws,wh,wl,
                    (const char *)a->weights.data+(uint64_t)r*rb,K,rb,guard);
                s=cuda_status(e);if(s!=LIE_OK)return s;
                s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                    n,T,K,&low,wl,CUDA_R_16F,K,xh,CUDA_R_16F,K,&zero,out+r,CUDA_R_32F,M,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"Q8 weight residual");
                if(s==LIE_OK)s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                    n,T,K,&low,wh,CUDA_R_16F,K,xl,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"Q8 input residual");
                if(s==LIE_OK)s=blas_status(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,
                    n,T,K,&one,wh,CUDA_R_16F,K,xh,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"Q8 leading product");
                if(s!=LIE_OK)return s;
                dense_rescale2<<<blocks((uint64_t)n*T),256,0,stream>>>(out+r,xs,ws,n,T,M);
                s=cuda_status(e);if(s!=LIE_OK)return s;
            }
        }
    }
    if(a->output_f32)publish<true><<<blocks((uint64_t)T*M),256,0,stream>>>(a->output.data,out,(uint64_t)T*M,guard);
    else publish<false><<<blocks((uint64_t)T*M),256,0,stream>>>(a->output.data,out,(uint64_t)T*M,guard);
    return cuda_status(e);
}

#ifdef LIE_SPARK_Q8_GDN_PREFILL
#include "cuda_q8_gdn_prefill.h"

namespace {
template<unsigned N,unsigned K>
__global__ void q8_gdn_prefill_operands(B *out,const char *original) {
    constexpr unsigned count=N*K;
    constexpr unsigned row_bytes=K/32u*34u;
    for(unsigned at=blockIdx.x*blockDim.x+threadIdx.x;at<count;at+=gridDim.x*blockDim.x) {
        const char *row=original+(at/K)*row_bytes;
        out[at]=__float2bfloat16_rn(source<LIE_GGUF_Q8_0>(row,at%K));
    }
}
}

extern "C" lie_status lie_cuda_q8_gdn_prefill_prepare(lie_cuda_span raw,
    lie_cuda_span operands,uint32_t n,uint32_t k,void *stream,lie_error *e) {
    if(!stream||!lie_cuda_q8_gdn_prefill_shape(n,k)||
       !raw.data||raw.bytes!=lie_cuda_q8_gdn_raw_bytes(n,k)||
       !operands.data||operands.bytes!=lie_cuda_q8_gdn_operand_bytes(n,k)||
       (uintptr_t)raw.data%16u||(uintptr_t)operands.data%16u)
        return LIE_INVALID;
    if(n==LIE_Q8_GDN_PREFILL_N)
        q8_gdn_prefill_operands<LIE_Q8_GDN_PREFILL_N,LIE_Q8_GDN_PREFILL_K>
            <<<65535u,256u,0,(cudaStream_t)stream>>>((B *)operands.data,(const char *)raw.data);
    else
        q8_gdn_prefill_operands<LIE_Q8_GDN_OUTPUT_N,LIE_Q8_GDN_OUTPUT_K>
            <<<65535u,256u,0,(cudaStream_t)stream>>>((B *)operands.data,(const char *)raw.data);
    return cuda_status(e);
}

/* Use the prepared BF16/FP32 geometries from LIE 7382bac210 and 9ed065fad.
 * The original Q8 view feeds startup preparation directly. Decode keeps
 * its separate packed representation. */
extern "C" lie_status lie_cuda_q8_gdn_prefill_enqueue(const lie_cuda_q8_0_mm_args *a,
    void *handle,lie_cuda_span operands,lie_cuda_span workspace,lie_error *e) {
    if(!a||!handle||!operands.data||!workspace.data||
       !lie_cuda_q8_gdn_prefill_shape(a->n,a->k)||
       operands.bytes!=lie_cuda_q8_gdn_operand_bytes(a->n,a->k)||
       workspace.bytes!=LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES||
       a->m!=LIE_Q8_GDN_PREFILL_M||a->input_stride!=a->k||a->output_f32||
       a->mode!=LIE_CUDA_QMM_PREFILL)
        return LIE_INVALID;
    const auto h=(cublasHandle_t)handle;
    lie_status s=blas_status(cublasSetStream(h,(cudaStream_t)a->stream),e,"Q8 GDN stream");
    if(s==LIE_OK)s=blas_status(cublasSetWorkspace(h,workspace.data,workspace.bytes),e,"Q8 GDN workspace");
    if(s!=LIE_OK)return s;
    const float one=1.0f,zero=0.0f;
    return blas_status(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,a->n,a->m,a->k,&one,
        operands.data,CUDA_R_16BF,a->k,a->x.data,CUDA_R_16BF,a->input_stride,
        &zero,a->output.data,CUDA_R_16BF,a->n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),e,"Q8 GDN GEMM");
}
#endif
