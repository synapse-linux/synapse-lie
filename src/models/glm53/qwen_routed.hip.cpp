/* SPDX-License-Identifier: MIT */
/* Qwen's compact expert numerical path, adapted to the original Flash roles.
 * Provenance: config/glm53-qwen-routed-port.json. No upstream executor/state. */
#include "qwen_routed_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "ggml-common.h"
#ifndef LIE_GLM53_IQ2_PAIR_BM256
#define LIE_GLM53_IQ2_PAIR_BM256 0
#endif
#ifndef LIE_GLM53_IQ2_PAIR_ADAPTIVE
#define LIE_GLM53_IQ2_PAIR_ADAPTIVE 0
#endif
#ifndef LIE_GLM53_IQ2_PAIR_BN128
#define LIE_GLM53_IQ2_PAIR_BN128 0
#endif
#ifndef LIE_GLM53_Q2_DOWN_BM256
#define LIE_GLM53_Q2_DOWN_BM256 0
#endif
#ifndef LIE_GLM53_Q2_DOWN_BN64_PACKED
#define LIE_GLM53_Q2_DOWN_BN64_PACKED 0
#endif
#ifndef LIE_GLM53_Q2_DOWN_PACKED_PIPELINE
#define LIE_GLM53_Q2_DOWN_PACKED_PIPELINE 0
#endif
#ifndef LIE_GLM53_Q2_DOWN_WAVE4
#define LIE_GLM53_Q2_DOWN_WAVE4 0
#endif
#ifndef LIE_GLM53_ROUTED_SMALL_PREP
#define LIE_GLM53_ROUTED_SMALL_PREP 0
#endif
#ifndef LIE_GLM53_IQ2_SPLIT_PROJECTIONS
#define LIE_GLM53_IQ2_SPLIT_PROJECTIONS 0
#endif
#ifndef LIE_GLM53_IQ2_SORTED_INPUT
#define LIE_GLM53_IQ2_SORTED_INPUT 0
#endif
#ifndef LIE_GLM53_IQ2_LIVE_TILES_ENABLED
#define LIE_GLM53_IQ2_LIVE_TILES_ENABLED 0
#endif

#if LIE_GLM53_IQ2_LIVE_TILES_ENABLED
extern "C" void lie_glm53_iq2_live_tiles_launch(
    void *opaque,const lie_glm53_routed_plan *plan,const void *gate,
    const void *up,const __half *input,const std::int32_t *tiles,
    const std::int32_t *bounds,const std::int32_t *tokens,
    const std::int32_t *slots,float *out);
#endif

namespace glm53_qwen_routed {
enum class WeightType : std::uint32_t {
    kQ5_1=7,kQ8_0=8,kQ2_K=10,kQ4_K=12,kQ5_K=13,kIQ2_XXS=16
};
/* The other enum values parse the retained upstream template only. No other
 * format is instantiated or accepted by this compound Flash entry. */
__device__ __forceinline__ float SigmoidF(float x) {
    return 1.0F/(1.0F+__expf(-x));
}
__device__ __forceinline__ float SiluF(float x) {return x*SigmoidF(x);}
#include "helpers.inc"
#include "qwen_routed_body.hip.inc"
#include "scaled-rows.inc"

#if LIE_GLM53_IQ2_HALF_MID
/* Match the original power-of-two row scaling after widening the optional
 * F16 SwiGLU boundary. The original F32 path remains the decode route. */
__global__ void PackQ2ScaledHalfRowsKernel(const __half *x,__half *out,
    float *inverse,std::size_t cols) {
    const unsigned tid=threadIdx.x;
    const unsigned lane=tid&31u,wave=tid>>5u;
    const std::size_t row=blockIdx.x;
    __shared__ float maxima[8];
    __shared__ float multiplier;
    float local=0.0F;
    for(std::size_t c=tid;c<cols;c+=256)
        local=fmaxf(local,fabsf(__half2float(x[row*cols+c])));
    for(unsigned offset=16;offset;offset>>=1)
        local=fmaxf(local,__shfl_down(local,offset,32));
    if(lane==0)maxima[wave]=local;
    __syncthreads();
    if(tid==0) {
        float peak=0.0F;
        for(unsigned i=0;i<8;++i)peak=fmaxf(peak,maxima[i]);
        const unsigned bits=__builtin_bit_cast(unsigned,peak);
        const int exponent=int((bits>>23)&255U)-127;
        int shift=peak==0.0F?0:13-exponent;
        shift=shift<-120?-120:shift>120?120:shift;
        multiplier=__builtin_bit_cast(float,unsigned(127+shift)<<23);
        inverse[row]=__builtin_bit_cast(float,unsigned(127-shift)<<23);
    }
    __syncthreads();
    for(std::size_t c=tid;c<cols;c+=256)
        out[row*cols+c]=__float2half_rn(
            __half2float(x[row*cols+c])*multiplier);
}
#endif

/* C17 bounds the complete list; negative sentinels let unused CTAs retire
 * before numerical work. A single device scan avoids a host count wait. */
template<bool kSmall> __global__ void compact_bounds(const int32_t *bounds,int32_t *padded,
    int32_t *pair,int32_t *down,uint32_t experts,uint32_t pair_rows,uint32_t down_rows,
    const int32_t *src,const int32_t *dst,int32_t *tokens,int32_t *slots) {
#if LIE_GLM53_IQ2_PAIR_ADAPTIVE
    (void)pair_rows;
#endif
    if(threadIdx.x)return;
    int32_t start=0;uint32_t pi=0,di=0;
    for(uint32_t e=0;e<experts;++e) {
        const uint32_t rows=uint32_t(bounds[e+1]-bounds[e]);
        const uint32_t n=(rows+15u)/16u*16u;
        const int32_t base=start;
        padded[e]=base;start+=int32_t(n);
        if constexpr(kSmall)for(uint32_t i=0;i<rows;++i) {
            tokens[base+i]=src[bounds[e]+i];
            slots[base+i]=dst[bounds[e]+i];
        }
#if LIE_GLM53_IQ2_PAIR_ADAPTIVE
        const uint32_t n64=(n+63u)/64u;
        const uint32_t n80=(n+79u)/80u;
        const bool use80=n80<n64;
        const uint32_t tile_rows=use80?80u:64u;
        for(uint32_t j=0;j<(n+tile_rows-1)/tile_rows;++j)
            pair[pi++]=int32_t(e|(j<<16)|(use80?0x8000u:0u));
#else
        for(uint32_t j=0;j<(n+pair_rows-1)/pair_rows;++j)pair[pi++]=int32_t(e|(j<<16));
#endif
        for(uint32_t j=0;j<(n+down_rows-1)/down_rows;++j)down[di++]=int32_t(e|(j<<16));
    }
    padded[experts]=start;
}
__global__ void compact_rows(const int32_t *bounds,const int32_t *padded,
    const int32_t *src,const int32_t *dst,int32_t *tokens,int32_t *slots) {
    const uint32_t e=blockIdx.x;
    for(int32_t i=int32_t(threadIdx.x);i<bounds[e+1]-bounds[e];i+=int32_t(blockDim.x)) {
        tokens[padded[e]+i]=src[bounds[e]+i];
        slots[padded[e]+i]=dst[bounds[e]+i];
    }
}
__global__ void narrow(const float *input,__half *out,size_t count) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)out[i]=__float2half_rn(input[i]);
}
#if LIE_GLM53_IQ2_SORTED_INPUT
/* Write compact expert-rank rows into the existing expert-output buffer.
 * Its consumer (Q2 down) runs after paired IQ2 and overwrites the buffer.
 * Invalid padded rows stay zero; the routed kernel skips their WMMA work. */
__global__ void sorted_narrow(const float *input,const int32_t *rows_in,
    __half *out,size_t rows,size_t cols) {
    const size_t row=blockIdx.x;
    if(row>=rows)return;
    const int32_t src=rows_in[row];
    for(size_t c=threadIdx.x;c<cols;c+=blockDim.x)
        out[row*cols+c]=src<0?__float2half(0.0F):
            __float2half_rn(input[size_t(src)*cols+c]);
}
#endif
#if LIE_GLM53_IQ2_SPLIT_PROJECTIONS
/* Kyojin's projection/activation boundary adapted to original IQ2_XXS.
 * Gate is written in-place into the existing F32 middle allocation; the
 * retired expert-output allocation holds up until Q2 down overwrites it. */
__global__ void split_swiglu(float *gate,const float *up,size_t count) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const float g=fminf(gate[i],10.0F);
    const float u=fmaxf(-10.0F,fminf(up[i],10.0F));
#if LIE_GLM53_ROUTED_FAST_SWIGLU
    const float exponent=__expf(-g);
#else
    const float exponent=expf(-g);
#endif
    float value=(g/(1.0F+exponent))*u;
    asm volatile("" : "+v"(value));
    gate[i]=value;
}
#endif
static int prepare(hipStream_t stream,const lie_glm53_routed_plan &p,
    const lie_glm53_mmq_routes &r,const void *maps,const float *input,void *scratch,
    bool narrow_input=true) {
    auto at=[&](size_t n){return static_cast<char *>(scratch)+n;};
    auto read=[&](size_t n){return reinterpret_cast<const int32_t *>(static_cast<const char *>(maps)+n);};
    auto *bounds=reinterpret_cast<int32_t *>(at(p.bounds_offset));
    auto *tokens=reinterpret_cast<int32_t *>(at(p.token_offset));
    auto *slots=reinterpret_cast<int32_t *>(at(p.slot_offset));
    auto *pt=reinterpret_cast<int32_t *>(at(p.pair_offset));
    auto *dt=reinterpret_cast<int32_t *>(at(p.down_offset));
    auto *half_input=reinterpret_cast<__half *>(at(p.half_offset));
    hipError_t rc=hipMemsetAsync(tokens,0xff,p.scratch_bytes-p.token_offset,stream);
    if(rc!=hipSuccess)return int(rc);
    /* One-token AR and two/three-token MTP batches have at most 24
     * assignments. The bounds scan already visits every expert; copy their
     * live rows in that CTA and avoid a second 288-CTA launch. Larger prefill
     * batches retain parallel compaction. This changes scheduling only, not
     * the map or quantization. */
    const bool small_prep=lie_glm53_routed_short_prep(LIE_GLM53_ROUTED_SMALL_PREP,p.tokens)!=0;
    if(small_prep)
        hipLaunchKernelGGL(compact_bounds<true>,dim3(1),dim3(32),0,stream,
            read(r.bounds_offset),bounds,pt,dt,p.experts,p.pair_tile,p.down_tile,
            read(r.ids_src_offset),read(r.ids_dst_offset),tokens,slots);
    else
        hipLaunchKernelGGL(compact_bounds<false>,dim3(1),dim3(32),0,stream,
            read(r.bounds_offset),bounds,pt,dt,p.experts,p.pair_tile,p.down_tile,
            nullptr,nullptr,nullptr,nullptr);
    rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    if(!small_prep) {
        hipLaunchKernelGGL(compact_rows,dim3(p.experts),dim3(128),0,stream,
            read(r.bounds_offset),bounds,read(r.ids_src_offset),read(r.ids_dst_offset),tokens,slots);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    }
    if(narrow_input) {
        hipLaunchKernelGGL(narrow,dim3((size_t(p.tokens)*p.hidden+255)/256),dim3(256),0,stream,
            input,half_input,size_t(p.tokens)*p.hidden);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    }
    return int(hipSuccess);
}
static hipError_t trace_live_tiles(hipStream_t stream,
    const lie_glm53_routed_plan &p,const int32_t *bounds) {
    const char *enabled=std::getenv("LIE_GLM53_IQ2_LIVE_HISTOGRAM");
    if(!enabled || std::strcmp(enabled,"1") || p.pair_tile!=128 ||
       p.tokens<1024)return hipSuccess;
    void *host=nullptr;
    const size_t bytes=(size_t)(p.experts+1)*sizeof(int32_t);
    hipError_t rc=hipHostMalloc(&host,bytes,hipHostMallocDefault);
    if(rc!=hipSuccess)return rc;
    rc=hipMemcpyAsync(host,bounds,bytes,hipMemcpyDeviceToHost,stream);
    if(rc==hipSuccess)rc=hipStreamSynchronize(stream);
    uint64_t histogram[9]={0},tasks=0;
    if(rc==hipSuccess &&
       lie_glm53_routed_live_histogram(static_cast<const int32_t *>(host),
           p.experts,p.pair_tile,histogram,&tasks,nullptr)!=LIE_OK)
        rc=hipErrorInvalidValue;
    if(rc==hipSuccess && tasks>p.pair_capacity)rc=hipErrorInvalidValue;
    if(rc==hipSuccess)
        std::fprintf(stderr,
            "{\"event\":\"glm53_iq2_live_histogram\",\"tokens\":%u,\"experts\":%u,\"pair_tile\":%u,\"tasks\":%llu,\"live_tiles\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]}\n",
            p.tokens,p.experts,p.pair_tile,(unsigned long long)tasks,
            (unsigned long long)histogram[0],(unsigned long long)histogram[1],
            (unsigned long long)histogram[2],(unsigned long long)histogram[3],
            (unsigned long long)histogram[4],(unsigned long long)histogram[5],
            (unsigned long long)histogram[6],(unsigned long long)histogram[7],
            (unsigned long long)histogram[8]);
    const hipError_t released=hipHostFree(host);
    return rc==hipSuccess?released:rc;
}
template<int BN,bool kHalfMid=false,bool kSortedInput=false> static void pair(hipStream_t stream,const lie_glm53_routed_plan &p,
    const void *gate,const void *up,const __half *input,const int32_t *tiles,
    const int32_t *bounds,const int32_t *tokens,const int32_t *slots,float *out) {
#if LIE_GLM53_IQ2_PAIR_BM256
    if constexpr(BN==64 || BN==80) {
        hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kIQ2_XXS,256,BN,2,true,false,false,kHalfMid,8,kSortedInput>),
            dim3((p.ff+127)/128,p.pair_capacity),dim3(256),0,stream,
            gate,input,tiles,bounds,tokens,slots,nullptr,
            kHalfMid?nullptr:out,kHalfMid?reinterpret_cast<__half *>(out):nullptr,
            p.ff,p.hidden,up);
        return;
    }
#endif
#if LIE_GLM53_IQ2_LIVE_TILES_ENABLED
    if constexpr (BN == 128 && !kHalfMid && !kSortedInput) {
        ::lie_glm53_iq2_live_tiles_launch(stream,&p,gate,up,input,
            tiles,bounds,tokens,slots,out);
        return;
    }
#endif
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kIQ2_XXS,128,BN,2,true,false,false,kHalfMid,8,kSortedInput>),
        dim3((p.ff+63)/64,p.pair_capacity),dim3(256),0,stream,
        gate,input,tiles,bounds,tokens,slots,nullptr,
        kHalfMid?nullptr:out,kHalfMid?reinterpret_cast<__half *>(out):nullptr,
        p.ff,p.hidden,up);
}
template<int BN> static void pair_phase(hipStream_t stream,const lie_glm53_routed_plan &p,
    const void *gate,const void *up,const __half *input,const int32_t *tiles,
    const int32_t *bounds,const int32_t *tokens,const int32_t *slots,float *out,
    bool half_mid,bool sorted_input) {
#if LIE_GLM53_IQ2_SORTED_INPUT
    if constexpr(BN==128)if(sorted_input) {
        pair<BN,false,true>(stream,p,gate,up,input,tiles,bounds,tokens,slots,out);
        return;
    }
#else
    (void)sorted_input;
#endif
#if LIE_GLM53_IQ2_HALF_MID
    if(half_mid) {
        pair<BN,true>(stream,p,gate,up,input,tiles,bounds,tokens,slots,out);
        return;
    }
#else
    (void)half_mid;
#endif
    pair<BN>(stream,p,gate,up,input,tiles,bounds,tokens,slots,out);
}
template<int BN> static void down(hipStream_t stream,const lie_glm53_routed_plan &p,
    const void *w,const __half *input,const float *inverse,const int32_t *tiles,
    const int32_t *bounds,const int32_t *slots,float *out) {
    constexpr int kBM = LIE_GLM53_Q2_DOWN_BM256 ? 256 : 128;
#if LIE_GLM53_Q2_DOWN_WAVE4
    if constexpr (BN == 64) {
        hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ2_K,128,64,2,
                           false,false,true,false,4>),
            dim3((p.hidden+127)/128,p.down_capacity),dim3(128),0,stream,
            w,input,tiles,bounds,slots,slots,nullptr,out,nullptr,p.hidden,p.ff,inverse);
        return;
    }
#endif
#if LIE_GLM53_Q2_HALF_OUTPUT
    /* Reuse the original output allocation, but write only its logical F16
     * prefix. The immediate batch combiner is compiled for that boundary. */
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ2_K,kBM,BN,2,false,false,true,true>),
        dim3((p.hidden+kBM-1)/kBM,p.down_capacity),dim3(256),0,stream,
        w,input,tiles,bounds,slots,slots,nullptr,nullptr,
        reinterpret_cast<__half *>(out),p.hidden,p.ff,inverse);
#else
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ2_K,kBM,BN,2,false,false,true>),
        dim3((p.hidden+kBM-1)/kBM,p.down_capacity),dim3(256),0,stream,
        w,input,tiles,bounds,slots,slots,nullptr,out,nullptr,p.hidden,p.ff,inverse);
#endif
}
template<int BN> static void separate(hipStream_t stream,const lie_glm53_routed_plan &p,
    const void *w,const void *prepared,float *out) {
    auto at=[&](size_t n){return static_cast<const char *>(prepared)+n;};
    hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kIQ2_XXS,128,BN,2>),
        dim3((p.ff+127)/128,p.pair_capacity),dim3(256),0,stream,w,
        reinterpret_cast<const __half *>(at(p.half_offset)),
        reinterpret_cast<const int32_t *>(at(p.pair_offset)),
        reinterpret_cast<const int32_t *>(at(p.bounds_offset)),
        reinterpret_cast<const int32_t *>(at(p.token_offset)),
        reinterpret_cast<const int32_t *>(at(p.slot_offset)),nullptr,out,nullptr,p.ff,p.hidden,nullptr);
}
}
extern "C" int lie_glm53_qwen_routed_projections_launch(void *opaque,
    const lie_glm53_routed_plan *plan,const lie_glm53_mmq_routes *routes,const void *maps,
    const void *gate,const void *up,const float *input,void *prepared,float *g,float *u) {
    using namespace glm53_qwen_routed;
    lie_glm53_routed_plan p;lie_glm53_mmq_routes r;
    if(!opaque || !plan || !routes || !maps || !gate || !up || !input || !prepared || !g || !u ||
       lie_glm53_routed_plan_make(plan->tokens,plan->hidden,plan->ff,plan->experts,
        plan->slots,&p,nullptr)!=LIE_OK ||
       lie_glm53_mmq_routes_make(routes->tokens,routes->experts,routes->slots,&r,nullptr)!=LIE_OK ||
       r.tokens!=p.tokens || r.experts!=p.experts || r.slots!=p.slots)return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    const int status=prepare(stream,p,r,maps,input,prepared);if(status)return status;
    const void *w[]={gate,up};float *out[]={g,u};
    for(unsigned i=0;i<2;++i) {
        if(p.pair_tile==16)separate<16>(stream,p,w[i],prepared,out[i]);
        else if(p.pair_tile==48)separate<48>(stream,p,w[i],prepared,out[i]);
#if LIE_GLM53_IQ2_PAIR_ADAPTIVE
        else if(p.pair_tile==64)separate<80>(stream,p,w[i],prepared,out[i]);
#endif
#if LIE_GLM53_IQ2_PAIR80
        else if(p.pair_tile==80)separate<80>(stream,p,w[i],prepared,out[i]);
#endif
#if LIE_GLM53_IQ2_PAIR_BN128
        else if(p.pair_tile==128)separate<128>(stream,p,w[i],prepared,out[i]);
#endif
        else separate<64>(stream,p,w[i],prepared,out[i]);
        hipError_t rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    }
    return int(hipSuccess);
}
extern "C" int lie_glm53_qwen_routed_launch(void *opaque,const lie_glm53_routed_plan *plan,
    const lie_glm53_mmq_routes *routes,const void *maps,const void *gate,const void *up,
    const void *dw,const float *input,void *scratch,float *mid,float *output) {
    using namespace glm53_qwen_routed;
    lie_glm53_routed_plan p;lie_glm53_mmq_routes r;
    if(!opaque || !plan || !routes || !maps || !gate || !up || !dw || !input ||
       !scratch || !mid || !output ||
       lie_glm53_routed_plan_make(plan->tokens,plan->hidden,plan->ff,
        plan->experts,plan->slots,&p,nullptr)!=LIE_OK ||
       lie_glm53_mmq_routes_make(routes->tokens,routes->experts,routes->slots,&r,nullptr)!=LIE_OK ||
       r.tokens!=p.tokens || r.experts!=p.experts || r.slots!=p.slots)
        return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    auto at=[&](size_t n){return static_cast<char *>(scratch)+n;};
    auto *bounds=reinterpret_cast<int32_t *>(at(p.bounds_offset));
    auto *tokens=reinterpret_cast<int32_t *>(at(p.token_offset));
    auto *slots=reinterpret_cast<int32_t *>(at(p.slot_offset));
    auto *pt=reinterpret_cast<int32_t *>(at(p.pair_offset));
    auto *dt=reinterpret_cast<int32_t *>(at(p.down_offset));
    auto *half_input=reinterpret_cast<__half *>(at(p.half_offset));
    auto *scaled=reinterpret_cast<__half *>(at(p.scaled_offset));
    auto *inverse=reinterpret_cast<float *>(at(p.inverse_offset));
    const bool sorted_input=LIE_GLM53_IQ2_SORTED_INPUT && p.tokens>=1024 &&
        p.pair_tile==128 && p.output_bytes/2>=size_t(p.compact_rows)*p.hidden;
    hipError_t rc=static_cast<hipError_t>(prepare(stream,p,r,maps,input,scratch,
        !sorted_input));
    if(rc!=hipSuccess)return int(rc);
    rc=trace_live_tiles(stream,p,bounds);
    if(rc!=hipSuccess)return int(rc);
    if(sorted_input) {
#if LIE_GLM53_IQ2_SORTED_INPUT
        hipLaunchKernelGGL(sorted_narrow,dim3(p.compact_rows),dim3(256),0,stream,
            input,tokens,reinterpret_cast<__half *>(output),p.compact_rows,p.hidden);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
#endif
    }
    const __half *pair_input=sorted_input?
        reinterpret_cast<const __half *>(output):half_input;
    const bool split_mid=LIE_GLM53_IQ2_SPLIT_PROJECTIONS && p.tokens>16 &&
        p.pair_tile==128;
    const bool half_mid=LIE_GLM53_IQ2_HALF_MID && p.tokens>16 && !split_mid;
#if LIE_GLM53_IQ2_SPLIT_PROJECTIONS
    if(split_mid) {
        separate<128>(stream,p,gate,scratch,mid);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
        separate<128>(stream,p,up,scratch,output);
        rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
        const size_t count=size_t(p.assignments)*p.ff;
        hipLaunchKernelGGL(split_swiglu,dim3((count+255)/256),dim3(256),0,stream,
            mid,output,count);
    } else
#else
    (void)split_mid;
#endif
    if(p.pair_tile==16)pair_phase<16>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
    else if(p.pair_tile==48)pair_phase<48>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
#if LIE_GLM53_IQ2_PAIR_ADAPTIVE
    else if(p.pair_tile==64)pair_phase<80>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
#endif
#if LIE_GLM53_IQ2_PAIR80
    else if(p.pair_tile==80)pair_phase<80>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
#endif
#if LIE_GLM53_IQ2_PAIR_BN128
    else if(p.pair_tile==128)pair_phase<128>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
#endif
    else pair_phase<64>(stream,p,gate,up,pair_input,pt,bounds,tokens,slots,mid,half_mid,sorted_input);
    rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
#if LIE_GLM53_IQ2_HALF_MID
    if(half_mid)
        hipLaunchKernelGGL(PackQ2ScaledHalfRowsKernel,dim3(p.assignments),dim3(256),0,stream,
            reinterpret_cast<const __half *>(mid),scaled,inverse,p.ff);
    else
#endif
    hipLaunchKernelGGL(PackQ2ScaledRowsKernel,dim3(p.assignments),dim3(256),0,stream,
        mid,scaled,inverse,p.ff);
    rc=hipGetLastError();if(rc!=hipSuccess)return int(rc);
    if(p.down_tile==16)down<16>(stream,p,dw,scaled,inverse,dt,bounds,slots,output);
#if LIE_GLM53_Q2_DOWN_BN64_PACKED
    else if(p.down_tile==64)down<64>(stream,p,dw,scaled,inverse,dt,bounds,slots,output);
#endif
    else down<48>(stream,p,dw,scaled,inverse,dt,bounds,slots,output);
    return int(hipGetLastError());
}
