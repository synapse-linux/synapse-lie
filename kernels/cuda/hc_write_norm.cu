// SPDX-License-Identifier: MIT AND Apache-2.0
// One-row/four-warp translation of qwen4_exp/cuda/hc_fused.py, TensorFold
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788; retain its LICENSE/NOTICE.
// Checked C17 loans and immutable-input/guard integration: Synapse (MIT).
// Selected D2560/S4/SLOTS11 and power-of-two WORLD retain the original
// constexpr loops; generic admitted shapes keep their runtime fallback.
#include "lie/cuda_hc_write_norm.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include <cuda_bf16.h>
#include <cstdio>
namespace {
using B=__nv_bfloat16;
__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// vector [4],[32],[4]; partial [1,4],[1,32],[2,2]; group
// [1,4],[4,8],[4,1]. These layouts share four adjacent elements per lane.
template<int PAD,int MODE,int STREAMS,int DIMS=0,int SLOTS=0,int PARTS=0,int Y_F32=-1>
__global__ void __launch_bounds__(128)
write_norm(lie_cuda_hc_write_norm_args a,const unsigned *guard,float reciprocal_dims) {
    if(*guard)return;
    const auto &w=a.writeback;const unsigned row=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5;
    const unsigned dims=DIMS?DIMS:w.dims,slots=SLOTS?SLOTS:w.slots,parts=PARTS?PARTS:w.parts;
    const bool y_f32=Y_F32<0?w.y_f32!=0:Y_F32!=0;
    constexpr unsigned TILES=PAD/512;
    float branch[TILES][4];
    const B *h=(const B*)w.h.data,*inject=(const B*)w.inject.data;
    B *hout=(B*)w.hout.data,*normed=(B*)a.normed.data;
    #pragma unroll
    for(unsigned tile=0;tile<TILES;++tile) {
        unsigned d=tile*512+t*4;float values[4]={};
        // Admitted dimensions are divisible by256: each masked producer
        // contains four complete channels or none, before pointer formation.
        if(d<dims) {
            size_t at=(size_t)row*dims+d;
            if constexpr(MODE==1) {
                uint2 input=lie_bf16_vector::load4((const B*)w.branch.data+at);
                #pragma unroll
                for(unsigned j=0;j<4;++j)values[j]=lie_bf16_vector::component(input,j);
            }
            if constexpr(MODE==3 || MODE==4) {
                const float *p=(const float*)w.branch.data;float4 input=lie_bf16_vector::load_float4(p+at);
                #pragma unroll
                for(unsigned j=0;j<4;++j)values[j]=lie_bf16_vector::component(input,j);
                #pragma unroll
                for(unsigned k=1;k<parts;++k) {
                    input=lie_bf16_vector::load_float4(p+(size_t)k*w.rows*dims+at);
                    #pragma unroll
                    for(unsigned j=0;j<4;++j)values[j]=__fadd_rn(values[j],lie_bf16_vector::component(input,j));
                }
                #pragma unroll
                for(unsigned j=0;j<4;++j)values[j]=bf(values[j]);
            }
            if constexpr(MODE==2) {
                #pragma unroll
                for(unsigned k=0;k<slots;++k) {
                    size_t pos=((size_t)row*slots+k)*dims+d;float4 input;
                    if(y_f32)input=lie_bf16_vector::load_float4((const float*)w.y.data+pos);
                    else {
                        uint2 bits=lie_bf16_vector::load4((const B*)w.y.data+pos);
                        input=make_float4(lie_bf16_vector::component(bits,0),lie_bf16_vector::component(bits,1),
                            lie_bf16_vector::component(bits,2),lie_bf16_vector::component(bits,3));
                    }
                    float weight=((const float*)w.weights.data)[(size_t)row*slots+k];
                    #pragma unroll
                    for(unsigned j=0;j<4;++j)values[j]=__fmaf_rn(lie_bf16_vector::component(input,j),weight,values[j]);
                }
                #pragma unroll
                for(unsigned j=0;j<4;++j)values[j]=bf(values[j]);
            }
        }
        #pragma unroll
        for(unsigned j=0;j<4;++j)branch[tile][j]=values[j];
    }
    __shared__ float warp_sums[PAD/128];
    __shared__ float inverse;
    #pragma unroll
    for(unsigned s=0;s<STREAMS;++s) {
        float values[TILES][4];
        B injection;if constexpr(MODE!=0)injection=inject[row*STREAMS+s];
        #pragma unroll
        for(unsigned tile=0;tile<TILES;++tile) {
            unsigned d=tile*512+t*4;uint2 input=make_uint2(0,0);
            if(d<dims)input=lie_bf16_vector::load4(h+((size_t)row*STREAMS+s)*dims+d);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                float value=0;
                if(d<dims) {
                    value=lie_bf16_vector::component(input,j);
                    // Original final machine artifact contracts the BF16 blend.
                    if constexpr(MODE!=0)value=__bfloat162float(__hfma(__float2bfloat16_rn(branch[tile][j]),injection,
                        lie_bf16_vector::element(input,j)));
                }
                values[tile][j]=value;
            }
            if(d<dims && (MODE!=0 || h!=hout))lie_bf16_vector::store4(hout+((size_t)row*STREAMS+s)*dims+d,
                lie_bf16_vector::pack4(values[tile]));
            // Match the released/checked 256-column reduction, including
            // its four-element FMA order and two-warp final addition.
            float sum=__fmul_rn(values[tile][1],values[tile][1]);
            sum=__fmaf_rn(values[tile][0],values[tile][0],sum);
            sum=__fmaf_rn(values[tile][2],values[tile][2],sum);
            sum=__fmaf_rn(values[tile][3],values[tile][3],sum);
            for(unsigned offset=16;offset;offset/=2)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset));
            if(!lane)warp_sums[tile*4+warp]=sum;
        }
        __syncthreads();
        const unsigned chunks=dims/256;
        for(unsigned c=t;c<chunks;c+=128)((float*)w.pss.data)[((size_t)row*chunks+c)*STREAMS+s]=__fadd_rn(warp_sums[c*2],warp_sums[c*2+1]);
        if(!t) {
            float total=0;
            #pragma unroll
            for(unsigned c=0;c<chunks;++c)total=__fadd_rn(total,__fadd_rn(warp_sums[c*2],warp_sums[c*2+1]));
            inverse=lie_hc_reduction::inverse_rms(total,reciprocal_dims,a.epsilon);
        }
        __syncthreads();
        #pragma unroll
        for(unsigned tile=0;tile<TILES;++tile) {
            unsigned d=tile*512+t*4;float y[4]={};float4 scale=make_float4(0,0,0,0);
            if(d<dims)scale=lie_bf16_vector::load_float4((const float*)a.scale.data+s*dims+d);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                if(d<dims)y[j]=bf(__fmul_rn(__fmul_rn(values[tile][j],inverse),lie_bf16_vector::component(scale,j)));
            }
            if(d<dims)lie_bf16_vector::store4(normed+((size_t)row*STREAMS+s)*dims+d,lie_bf16_vector::pack4(y));
            float sum=__fadd_rn(__fadd_rn(__fadd_rn(y[0],y[1]),y[2]),y[3]);
            for(unsigned offset=4;offset;offset/=2)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset));
            if(!(lane&7) && d<dims)((float*)a.sums.data)[(size_t)row*(STREAMS*dims/32)+s*(dims/32)+d/32]=sum;
        }
        __syncthreads();
    }
}
template<int PAD,int MODE> void streams(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
#define STREAM(n) case n:write_norm<PAD,MODE,n><<<a.writeback.rows,128,0,(cudaStream_t)a.writeback.stream>>>(a,guard,1.f/(float)a.writeback.dims);break
    switch(a.writeback.streams) { STREAM(1);STREAM(2);STREAM(4);STREAM(8); }
#undef STREAM
}
template<int MODE,int SLOTS=0,int PARTS=0,int Y_F32=-1>
void selected(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
    write_norm<4096,MODE,4,2560,SLOTS,PARTS,Y_F32><<<a.writeback.rows,128,0,(cudaStream_t)a.writeback.stream>>>(a,guard,1.f/2560.f);
}
template<int Y_F32> void selected_slots(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
    if(a.writeback.slots==11)selected<2,11,0,Y_F32>(a,guard);
    else selected<2,0,0,Y_F32>(a,guard);
}
template<int MODE> void selected_mode(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
    if constexpr(MODE==2) {
        if(a.writeback.y_f32)selected_slots<1>(a,guard);else selected_slots<0>(a,guard);
    } else if constexpr(MODE==3 || MODE==4) {
#define PART(n) case n:selected<MODE,0,n>(a,guard);break
        switch(a.writeback.parts) { PART(1);PART(2);PART(4);PART(8);PART(16);PART(32);
            default:selected<MODE>(a,guard);break; }
#undef PART
    } else selected<MODE>(a,guard);
}
template<int PAD,int MODE> void launch_mode(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
    if constexpr(PAD==4096) {
        if(a.writeback.dims==2560 && a.writeback.streams==4) {selected_mode<MODE>(a,guard);return;}
    }
    streams<PAD,MODE>(a,guard);
}
template<int PAD> void mode(const lie_cuda_hc_write_norm_args &a,const unsigned *guard) {
#define MODE(n) case n:launch_mode<PAD,n>(a,guard);break
    switch(a.writeback.mode) { MODE(0);MODE(1);MODE(2);MODE(3);MODE(4); }
#undef MODE
}
}
extern "C" lie_status lie_cuda_hc_write_norm_guard_enqueue(const lie_cuda_hc_write_norm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=lie_cuda_hc_write_norm_validate(a,guard,e);if(r!=LIE_OK)return r;
    unsigned pad=512;while(pad<a->writeback.dims)pad*=2;
#define PAD(n) case n:mode<n>(*a,(const unsigned*)guard.data);break
    switch(pad) { PAD(512);PAD(1024);PAD(2048);PAD(4096);PAD(8192);PAD(16384);PAD(32768);PAD(65536); }
#undef PAD
    cudaError_t ce=cudaGetLastError();if(ce==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"CUDA HC write/norm failed: %s; drain stream",cudaGetErrorString(ce));
    return LIE_BACKEND_FAILED;
}
