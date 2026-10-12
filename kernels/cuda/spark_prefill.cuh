// SPDX-License-Identifier: MIT AND Apache-2.0
// Register geometry, reuse, prefetch and L2 mapping adapted from the complete
// feature/dgx-spark qmm_prefill.cu shape table at 89eb38d9 / TensorFold v0.6.1.
// See third_party/tensorfold-v061-path/{LICENSE,NOTICE} and TensorFold-LICENSE.
// Original GGUF encodings stay resident. Q8 prefill follows the source's
// single rounded BF16 operand; native float sources retain component arithmetic.
#pragma once
#include "spark_decode_tile.cuh"
#include "cuda_spark_prefill_policy.h"
#include <cuda_fp16.h>
#include <type_traits>

namespace lie_spark_prefill {
struct q8_source {
    using element=unsigned char;
    static constexpr int bk=64,raw=68,planes=1,format=0;
    static constexpr bool exceptional=false;
    __device__ static const element *row(const element *w,unsigned n,unsigned k,unsigned k0) {
        return w+(size_t)n*(k/32u)*34u+(size_t)(k0/32u)*34u;
    }
    __device__ static float value(const element *w,int kc) {
        const element *block=w+(kc/32)*34;
        return (float)reinterpret_cast<const signed char*>(block+2)[kc%32]*
            __half2float(*reinterpret_cast<const __half*>(block));
    }
};
template<class Weight> struct native_source {
    using element=Weight;
    static constexpr int bk=32,raw=bk*sizeof(Weight);
    static constexpr int planes=std::is_same_v<Weight,float> ? 3 : 2;
    static constexpr int format=std::is_same_v<Weight,float> ? 2 : 1;
    static constexpr bool exceptional=true;
    __device__ static const Weight *row(const Weight *w,unsigned n,unsigned k,unsigned k0) {
        return w+(size_t)n*k+k0;
    }
    __device__ static float value(const Weight *w,int kc) {
        if constexpr(std::is_same_v<Weight,float>)return w[kc];
        else return __half2float(w[kc]);
    }
};

__device__ __forceinline__ void copy4(void *dst,const void *src,bool valid) {
    const unsigned address=qmm_frag::smem(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
        "r"(address),"l"(src),"r"(valid?4:0):"memory");
}
__device__ __forceinline__ void wait_pending(int count) {
    if(count>=4)qmm_frag::wait<3>();
    else if(count==3)qmm_frag::wait<2>();
    else if(count==2)qmm_frag::wait<1>();
    else qmm_frag::wait<0>();
}

template<class Source,int BM,int BN,int THREADS>
__device__ __forceinline__ void stage_raw(
    const __nv_bfloat16 *x,const typename Source::element *weights,
    unsigned char *buffer,unsigned m,unsigned n,unsigned k,unsigned stride,
    unsigned m0,unsigned n0,unsigned k0,int slot,bool pipeline) {
    constexpr int BK=Source::bk,X=BM*BK*2,STAGE=X+BN*Source::raw;
    unsigned char *base=buffer+(size_t)slot*STAGE;
    auto *sx=reinterpret_cast<__nv_bfloat16*>(base);
    unsigned char *raw=base+X;
    const int tid=threadIdx.x;
    if(pipeline) {
        for(int at=tid;at<BM*BK/8;at+=THREADS) {
            const unsigned r=(unsigned)at/(BK/8),col=(unsigned)at%(BK/8)*8u;
            const bool valid=m0+r<m;
            const auto *src=valid?x+(size_t)(m0+r)*stride+k0+col:x;
            qmm_frag::cp16z(sx+lie_spark_decode::activation_at<true>((int)r,(int)col,BK),src,valid);
        }
        constexpr int COPY=Source::format?16:4;
        for(int at=tid;at<BN*Source::raw/COPY;at+=THREADS) {
            const unsigned r=(unsigned)at/(Source::raw/COPY);
            const unsigned offset=(unsigned)at%(Source::raw/COPY)*COPY;
            const bool valid=n0+r<n;
            const auto *src=valid?reinterpret_cast<const unsigned char*>(
                Source::row(weights,n0+r,k,k0))+offset:
                reinterpret_cast<const unsigned char*>(weights);
            if constexpr(COPY==16)qmm_frag::cp16z(raw+(size_t)r*Source::raw+offset,src,valid);
            else copy4(raw+(size_t)r*Source::raw+offset,src,valid);
        }
        qmm_frag::commit();
    } else {
        for(int at=tid;at<BM*BK;at+=THREADS) {
            const unsigned r=(unsigned)at/BK,col=(unsigned)at%BK;
            sx[lie_spark_decode::activation_at<true>((int)r,(int)col,BK)]=
                m0+r<m?x[(size_t)(m0+r)*stride+k0+col]:__float2bfloat16_rn(0.f);
        }
        /* Native unaligned loans may be only element-aligned. Byte copies
         * preserve both original source encodings without an aligned cast. */
        for(int at=tid;at<BN*Source::raw;at+=THREADS) {
            const unsigned r=(unsigned)at/Source::raw,off=(unsigned)at%Source::raw;
            raw[at]=n0+r<n?reinterpret_cast<const unsigned char*>(
                Source::row(weights,n0+r,k,k0))[off]:0;
        }
    }
}

template<class Source,int BM,int BN,int WM,int WN,int STAGES,bool F32,bool GUARDED>
__global__ void __launch_bounds__(WM*WN*32) dense_register_prefill(
    const __nv_bfloat16 *__restrict__ x,const typename Source::element *__restrict__ weights,
    void *__restrict__ output,float *__restrict__ partials,unsigned m,unsigned n,
    unsigned k,unsigned stride,unsigned split_k,const unsigned *guard,bool pipeline) {
    if constexpr(GUARDED)if(*guard)return;
    constexpr int BK=Source::bk,THREADS=WM*WN*32,MT=BM/WM/16,NT=BN/WN/8;
    constexpr int STAGE=BM*BK*2+BN*Source::raw;
    using Tile=lie_spark_decode::tile16<true,NT>;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
    const uint2 at=lie_spark_decode::dense_origin<BM,BN>(m,n,k);
    const unsigned m0=at.x,n0=at.y,per=k/BK/split_k,first=blockIdx.z*per;
    extern __shared__ __align__(128) unsigned char buffer[];
    // Wider tiles retain the preceding N64 exceptional-fallback boundary.
    __shared__ unsigned fallback[BN/64];
    if(tid<BN/64)fallback[tid]=0u;
    __syncthreads();
    Tile acc[MT];
    #pragma unroll
    for(int i=0;i<MT;++i)acc[i].clear();
    int next=0,queued=0;
    if(pipeline)while(next<(int)per&&queued<STAGES-1) {
        stage_raw<Source,BM,BN,THREADS>(x,weights,buffer,m,n,k,stride,m0,n0,
            (first+(unsigned)next)*BK,next%STAGES,true);
        ++next;++queued;
    }
    for(unsigned block=0;block<per;++block) {
        const unsigned k0=(first+block)*BK;
        const int slot=pipeline?(int)(block%STAGES):0;
        if(pipeline)wait_pending(queued);
        else stage_raw<Source,BM,BN,THREADS>(x,weights,buffer,m,n,k,stride,m0,n0,k0,0,false);
        __syncthreads();
        const auto *sx=reinterpret_cast<const __nv_bfloat16*>(buffer+(size_t)slot*STAGE);
        const auto *raw=reinterpret_cast<const typename Source::element*>(
            buffer+(size_t)slot*STAGE+BM*BK*2);
        if(pipeline&&next<(int)per) {
            stage_raw<Source,BM,BN,THREADS>(x,weights,buffer,m,n,k,stride,m0,n0,
                (first+(unsigned)next)*BK,next%STAGES,true);
            ++next;++queued;
        }
        #pragma unroll
        for(int kb=0;kb<BK;kb+=16) {
            auto source=[&](int nr,int kc) {
                const auto *row=reinterpret_cast<const typename Source::element*>(
                    reinterpret_cast<const unsigned char*>(raw)+(wn*(BN/WN)+nr)*Source::raw);
                return Source::value(row,kc);
            };
            const auto fragment=Tile::template decode_source<Source::planes,Source::exceptional>(
                source,kb,fallback+wn*(BN/WN)/64);
            #pragma unroll
            for(int i=0;i<MT;++i) {
                uint32_t a[4];
                Tile::load_activation_swizzled(a,sx+(wm*(BM/WM)+i*16)*BK,kb,BK);
                acc[i].multiply_fragment(a,fragment);
            }
        }
        __syncthreads();
        if(pipeline)--queued;
    }
    qmm_frag::wait<0>();__syncthreads();
    const size_t elements=(size_t)m*n;
    if constexpr(Source::exceptional)if(fallback[wn*(BN/WN)/64]) {
        // The original GPU source-FMA/shuffle chain, independently per output.
        for(int i=0;i<BM/WM;++i)for(int j=0;j<BN/WN;++j) {
            const unsigned row=m0+wm*(BM/WM)+i,col=n0+wn*(BN/WN)+j;
            float value=0.f;
            if(row<m&&col<n)for(unsigned kc=first*BK+(unsigned)lane;
                kc<(first+per)*BK;kc+=32u)
                value=fmaf(__bfloat162float(x[(size_t)row*stride+kc]),
                    Source::value(Source::row(weights,col,k,0u),(int)kc),value);
            for(int offset=16;offset;offset>>=1)value+=__shfl_down_sync(0xffffffffu,value,offset);
            if(!lane&&row<m&&col<n) {
                const size_t index=(size_t)row*n+col;
                if(partials)partials[(size_t)blockIdx.z*elements+index]=value;
                else if constexpr(F32)static_cast<float*>(output)[index]=value;
                else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
            }
        }
        return;
    }
    #pragma unroll
    for(int i=0;i<MT;++i)
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const unsigned row=m0+wm*(BM/WM)+i*16+(lane>>2)+h*8;
                const unsigned col=n0+wn*(BN/WN)+j*8+(lane&3)*2;
                #pragma unroll
                for(int v=0;v<2;++v)if(row<m&&col+(unsigned)v<n) {
                    const size_t index=(size_t)row*n+col+v;
                    const float value=acc[i].acc[j][2*h+v];
                    if(partials)partials[(size_t)blockIdx.z*elements+index]=value;
                    else if constexpr(F32)static_cast<float*>(output)[index]=value;
                    else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
                }
            }
}

template<class Source,int BM,int BN,int WM,int WN,int STAGES,bool F32,bool GUARDED>
cudaError_t launch(const void *x,const void *weights,void *output,float *partials,
    unsigned m,unsigned n,unsigned k,unsigned stride,unsigned split_k,
    const unsigned *guard,cudaStream_t stream,bool pipeline) {
    constexpr size_t shared=(size_t)STAGES*(BM*Source::bk*2+BN*Source::raw);
    auto kernel=dense_register_prefill<Source,BM,BN,WM,WN,STAGES,F32,GUARDED>;
    if constexpr(shared+BN/64*sizeof(unsigned)>48u*1024u) {
        static thread_local bool configured=false;
        if(!configured) {
            const cudaError_t status=cudaFuncSetAttribute(kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared);
            if(status!=cudaSuccess) {
                if constexpr(STAGES>1) {
                    (void)cudaGetLastError();
                    return launch<Source,BM,BN,WM,WN,1,F32,GUARDED>(x,weights,
                        output,partials,m,n,k,stride,split_k,guard,stream,false);
                } else return status;
            }
            configured=true;
        }
    }
    kernel<<<dim3((n+BN-1u)/BN,(m+BM-1u)/BM,split_k),WM*WN*32,shared,stream>>>(
        static_cast<const __nv_bfloat16*>(x),static_cast<const typename Source::element*>(weights),
        output,partials,m,n,k,stride,split_k,guard,pipeline&&STAGES>1);
    return cudaGetLastError();
}

template<class Source,unsigned TILE,int BM,int BN,int WM,int WN,int REQUESTED,bool F32,bool GUARDED>
cudaError_t shape(const void *x,const void *w,void *y,float *p,unsigned m,unsigned n,
    unsigned k,unsigned stride,unsigned split,const unsigned *guard,cudaStream_t stream,bool pipe) {
    constexpr unsigned stage=BM*Source::bk*2+BN*Source::raw;
    constexpr unsigned fit=LIE_SPARK_PREFILL_DYNAMIC_LIMIT/stage;
    constexpr unsigned stages=REQUESTED<fit?REQUESTED:fit;
    static_assert(stages>=2,"Wide original-format prefill retains asynchronous staging");
    return launch<Source,BM,BN,WM,WN,stages,F32,GUARDED>(x,w,y,p,m,n,k,stride,split,guard,stream,pipe);
}

template<class Source,bool F32,bool GUARDED>
cudaError_t dispatch(unsigned tile,const void *x,const void *w,void *y,float *p,
    unsigned m,unsigned n,unsigned k,unsigned stride,unsigned split,
    const unsigned *guard,cudaStream_t stream,bool pipe) {
    #define LIE_PREFILL_CASE(ID,BM,BN,WM,WN,S) case ID:return shape<Source,ID,BM,BN,WM,WN,S,F32,GUARDED>(x,w,y,p,m,n,k,stride,split,guard,stream,pipe)
    switch(tile) {
        LIE_PREFILL_CASE(1,64,128,1,4,4);
        LIE_PREFILL_CASE(2,128,64,2,2,4);
        LIE_PREFILL_CASE(3,64,64,1,4,4);
        LIE_PREFILL_CASE(4,128,128,2,4,4);
        LIE_PREFILL_CASE(5,128,128,2,2,3);
        LIE_PREFILL_CASE(6,128,128,2,2,4);
        LIE_PREFILL_CASE(7,128,256,2,4,3);
        LIE_PREFILL_CASE(8,64,256,1,4,4);
        LIE_PREFILL_CASE(9,128,128,2,2,2);
        LIE_PREFILL_CASE(10,64,128,1,2,2);
        LIE_PREFILL_CASE(11,128,256,2,4,2);
        default:return shape<Source,0,128,128,2,4,3,F32,GUARDED>(x,w,y,p,m,n,k,stride,split,guard,stream,pipe);
    }
    #undef LIE_PREFILL_CASE
}
}
