// SPDX-License-Identifier: MIT AND Apache-2.0
// IQ2_XXS/Q2_K encoding adaptation of feature/dgx-spark 89eb38d9 experts.cu:
// four independent warp units, N32, two register stages and direct epilogues.
// TensorFold numerical provenance: 191188075bca56a7c71074a79375eb4c1cb22e1c
// and 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Retain their recorded licenses.
// Decode reads original GGUF blocks or the lossless SP02 lane-tiled sidecar.
#pragma once
#include "bf16_vector.cuh"
#include "qmm_frag.cuh"

namespace lie_qwen4exp_decode {
constexpr unsigned COLUMNS=32u,WARPS=4u,DEPTH=2u;
using B=__nv_bfloat16;

__device__ __forceinline__ unsigned short nc_half(const uint8_t *p) {
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0,[%1];"
        :"=h"(v):"l"(p):"memory");return v;
}
/* IQ2 group payloads can be only two-byte aligned. Never widen beyond a
 * complete encoded group or assume that the next row belongs to this loan. */
template<unsigned WORDS>
__device__ __forceinline__ uint4 nc_words(const uint8_t *p) {
    uint4 v={};
    if constexpr(WORDS==4u)if(!((uintptr_t)p&15u)) {
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];"
            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;
    }
    unsigned words[4]={};
    #pragma unroll
    for(unsigned i=0;i<WORDS;i+=2u) {
        if(!((uintptr_t)p&7u))
            asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1},[%2];"
                :"=r"(words[i]),"=r"(words[i+1u]):"l"(p+i*4u):"memory");
        else if(!((uintptr_t)p&3u)) {
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0,[%1];"
                :"=r"(words[i]):"l"(p+i*4u):"memory");
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0,[%1];"
                :"=r"(words[i+1u]):"l"(p+(i+1u)*4u):"memory");
        } else {
            words[i]=(unsigned)nc_half(p+i*4u)|((unsigned)nc_half(p+i*4u+2u)<<16u);
            words[i+1u]=(unsigned)nc_half(p+(i+1u)*4u)|
                ((unsigned)nc_half(p+(i+1u)*4u+2u)<<16u);
        }
    }
    return make_uint4(words[0],words[1],words[2],words[3]);
}
__device__ __forceinline__ unsigned word(uint4 v,unsigned at) {
    return at==0u?v.x:at==1u?v.y:at==2u?v.z:v.w;
}

template<unsigned GROUP,bool GROUPED>
__device__ __forceinline__ uint4 activation(const B *x,unsigned group,
    unsigned logical_k,unsigned lane) {
    if constexpr(!GROUPED)if(lane>>2u)return {};
    const unsigned first=group+(lane&3u)*(GROUP/4u);
    if constexpr(GROUP==32u) {
        if(first+8u<=logical_k&&!((uintptr_t)(x+first)&15u))
            return __ldg(reinterpret_cast<const uint4 *>(x+first));
    } else if(first+4u<=logical_k&&!((uintptr_t)(x+first)&7u)) {
        const uint2 v=__ldg(reinterpret_cast<const uint2 *>(x+first));
        return make_uint4(v.x,v.y,0u,0u);
    }
    unsigned packed[4]={};
    #pragma unroll
    for(unsigned i=0;i<GROUP/4u;++i)if(first+i<logical_k)
        packed[i/2u]|=(unsigned)__ldg(reinterpret_cast<const unsigned short *>(x+first+i))
            <<((i&1u)*16u);
    return make_uint4(packed[0],packed[1],packed[2],packed[3]);
}

template<bool IQ2,unsigned MATRICES,bool GROUPED> struct stage {
    uint4 x,xb,raw[MATRICES][4];
    float scale[MATRICES][4],bias[4],sum,sum_b;
};

template<bool IQ2,unsigned MATRICES,bool GROUPED,bool PACKED>
__device__ __forceinline__ void load(stage<IQ2,MATRICES,GROUPED> &s,const B *x,const B *xb,
    bool v0,bool v1,
    const uint8_t *w0,const uint8_t *w1,const uint8_t *packed,
    unsigned group,unsigned logical_k,
    uint64_t row_bytes,unsigned first,unsigned output_rows,unsigned lane,unsigned iq2_tile_bytes) {
    constexpr unsigned GROUP=IQ2?32u:16u;
    const unsigned local=group&255u,g=local/GROUP;
    s.x=v0?activation<GROUP,GROUPED>(x,group,logical_k,lane):uint4{};
    if constexpr(GROUPED)s.xb=v1?activation<GROUP,true>(xb,group,logical_k,lane):uint4{};
    if constexpr(!IQ2) {
        s.sum=0.f;if constexpr(GROUPED)s.sum_b=0.f;
        #pragma unroll
        for(unsigned i=0;i<GROUP/8u;++i) {
            s.sum+=lie_bf16_vector::component(word(s.x,i),0u);
            s.sum+=lie_bf16_vector::component(word(s.x,i),1u);
            if constexpr(GROUPED) {
                s.sum_b+=lie_bf16_vector::component(word(s.xb,i),0u);
                s.sum_b+=lie_bf16_vector::component(word(s.xb,i),1u);
            }
        }
        s.sum+=__shfl_xor_sync(0xffffffffu,s.sum,1u,4);
        s.sum+=__shfl_xor_sync(0xffffffffu,s.sum,2u,4);
        if constexpr(GROUPED) {
            s.sum_b+=__shfl_xor_sync(0xffffffffu,s.sum_b,1u,4);
            s.sum_b+=__shfl_xor_sync(0xffffffffu,s.sum_b,2u,4);
        }
    }
    #pragma unroll
    for(unsigned m=0;m<MATRICES;++m) {
        const uint8_t *weights=m?w1:w0;
        #pragma unroll
        for(unsigned j=0;j<4u;++j) {
            const unsigned row=first+j*8u+(lane>>2u);
            s.raw[m][j]={};s.scale[m][j]=0.f;
            if constexpr(!IQ2)s.bias[j]=0.f;
            if(row>=output_rows)continue;
            if constexpr(PACKED) {
                const unsigned blocks=(unsigned)(row_bytes/(IQ2?66u:84u));
                const unsigned local_row=row&31u;
                const uint8_t *tile=packed+
                    ((uint64_t)(row/32u)*blocks+group/256u)*(IQ2?iq2_tile_bytes:2688u);
                if constexpr(IQ2) {
                    const uint8_t *payload=tile+128u+((g*2u+m)*32u+local_row)*8u;
                    s.raw[m][j]=nc_words<2u>(payload);
                    s.scale[m][j]=__half2float(__ushort_as_half(
                        nc_half(tile+(m*32u+local_row)*2u)))*
                        (float)((s.raw[m][j].y>>27u)|1u)*.125f;
                } else {
                    const uint8_t *plane=tile+128u+g*160u;
                    s.raw[m][j].x=__ldg(reinterpret_cast<const unsigned *>(
                        plane+32u+local_row*4u));
                    const unsigned scale=__ldg(plane+local_row);
                    s.scale[m][j]=__half2float(__ushort_as_half(
                        nc_half(tile+local_row*4u)))*(float)(scale&15u);
                    s.bias[j]=-__half2float(__ushort_as_half(
                        nc_half(tile+local_row*4u+2u)))*(float)(scale>>4u);
                }
            } else {
                const uint8_t *block=weights+(uint64_t)row*row_bytes+
                    (uint64_t)(group/256u)*(IQ2?66u:84u);
                if constexpr(IQ2) {
                    s.raw[m][j]=nc_words<2u>(block+2u+g*8u);
                    s.scale[m][j]=__half2float(__ushort_as_half(nc_half(block)))*
                        (float)((s.raw[m][j].y>>27u)|1u)*.125f;
                } else {
                    s.raw[m][j]=nc_words<4u>(block+16u+(g/8u)*32u+(g&1u)*16u);
                    const unsigned scale=__ldg(block+g);
                    s.scale[m][j]=__half2float(__ushort_as_half(nc_half(block+80u)))*(float)(scale&15u);
                    s.bias[j]=-__half2float(__ushort_as_half(nc_half(block+82u)))*(float)(scale>>4u);
                }
            }
        }
    }
}

template<bool IQ2,bool PACKED>
__device__ __forceinline__ float integer(uint4 raw,unsigned k,unsigned group) {
    if constexpr(IQ2) {
        const unsigned sub=k/8u,sign7=(raw.y>>(sub*7u))&127u;
        const unsigned signs=sign7^((__popc(sign7)&1u)<<7u);
        const unsigned code=(raw.x>>(sub*8u))&255u;
        const float mag=(float)((__ldg(lie_qwen4exp_iq2xxs_grid+code)>>((k&7u)*8u))&255u);
        return signs&(1u<<(k&7u))?-mag:mag;
    } else {
        if constexpr(PACKED)return (float)((raw.x>>(k*2u))&3u);
        else return (float)((word(raw,k/4u)>>((k&3u)*8u+((group/16u)&7u)/2u*2u))&3u);
    }
}

template<bool IQ2,unsigned MATRICES,bool GROUPED,bool PACKED>
__device__ __forceinline__ void compute(float (&acc)[MATRICES][4][GROUPED?4:2],
    const stage<IQ2,MATRICES,GROUPED> &s,unsigned group,unsigned lane) {
    constexpr unsigned GROUP=IQ2?32u:16u;
    const unsigned t=lane&3u;
    /* Finish one independent N8 fragment before the next. Each output keeps
     * the source MMA/FMA order, while only one dot fragment remains live.
     * IQ2's lane consumes one codebook entry and sign byte for both K16 MMAs. */
    #pragma unroll
    for(unsigned m=0;m<MATRICES;++m)
        #pragma unroll
        for(unsigned j=0;j<4u;++j) {
            float dot[4]={};
            const uint4 raw=s.raw[m][j];
            uint64_t magnitudes=0;unsigned signs=0;
            if constexpr(IQ2) {
                const unsigned code=(raw.x>>(t*8u))&255u;
                magnitudes=__ldg(lie_qwen4exp_iq2xxs_grid+code);
                const unsigned sign7=(raw.y>>(t*7u))&127u;
                signs=sign7^((__popc(sign7)&1u)<<7u);
            }
            #pragma unroll
            for(unsigned step=0;step<GROUP/16u;++step) {
                uint32_t a[4]={word(s.x,step*2u),0u,word(s.x,step*2u+1u),0u};
                if constexpr(GROUPED) {a[1]=word(s.xb,step*2u);a[3]=word(s.xb,step*2u+1u);}
                float q[4];
                #pragma unroll
                for(unsigned v=0;v<4u;++v) {
                    if constexpr(IQ2) {
                        const unsigned at=step*4u+v;
                        const float mag=(float)((magnitudes>>(at*8u))&255u);
                        q[v]=(signs&(1u<<at))?-mag:mag;
                    } else q[v]=integer<false,PACKED>(raw,t*4u+v,group);
                }
                qmm_frag::mma(dot,a,lie_bf16_vector::pack_pair(q[0],q[1]),
                    lie_bf16_vector::pack_pair(q[2],q[3]));
            }
            #pragma unroll
            for(unsigned v=0;v<(GROUPED?4u:2u);++v) {
                const unsigned source=(t*2u+(v&1u))*4u;
                const float scale=__shfl_sync(0xffffffffu,s.scale[m][j],source);
                acc[m][j][v]=__fmaf_rn(dot[v],scale,acc[m][j][v]);
                if constexpr(!IQ2) {
                    const float bias=__shfl_sync(0xffffffffu,s.bias[j],source);
                    float sum=s.sum;
                    if constexpr(GROUPED)if(v>=2u)sum=s.sum_b;
                    acc[m][j][v]=__fmaf_rn(sum,bias,acc[m][j][v]);
                }
            }
        }
}

/* The shared expert retains its original Q8_0 groups (F16 scale +32 I8).
 * It uses the same N32 warp/quad mapping and two register stages as routed
 * decode. Integer BF16 MMA precedes one ordered F32 scale FMA per K32 group;
 * no Q2 requantization, shared staging or persistent decoded plane. */
template<unsigned MATRICES,bool GROUPED> struct q8_stage {
    uint4 x,xb,raw[MATRICES][4];
    float scale[MATRICES][4];
};
template<unsigned MATRICES,bool GROUPED>
__device__ __forceinline__ void load_q8(q8_stage<MATRICES,GROUPED> &s,
    const B *x,const B *xb,bool v0,bool v1,const uint8_t *w0,const uint8_t *w1,
    unsigned group,unsigned logical_k,unsigned first,unsigned output_rows,unsigned lane) {
    s.x=v0?activation<32u,GROUPED>(x,group,logical_k,lane):uint4{};
    if constexpr(GROUPED)s.xb=v1?activation<32u,true>(xb,group,logical_k,lane):uint4{};
    const uint64_t row_bytes=(uint64_t)(logical_k/32u)*34u;
    #pragma unroll
    for(unsigned m=0;m<MATRICES;++m)
        #pragma unroll
        for(unsigned j=0;j<4u;++j) {
            const unsigned row=first+j*8u+(lane>>2u);
            s.raw[m][j]={};s.scale[m][j]=0.f;
            if(row>=output_rows)continue;
            const uint8_t *block=(m?w1:w0)+(uint64_t)row*row_bytes+(group/32u)*34u;
            s.scale[m][j]=__half2float(__ushort_as_half(nc_half(block)));
            /* B needs this quad lane's contiguous8 values only. Keep an
             * eight-byte encoded register fragment, not all32 source bytes. */
            s.raw[m][j]=nc_words<2u>(block+2u+(lane&3u)*8u);
        }
}
__device__ __forceinline__ float q8_integer(uint4 raw,unsigned k) {
    const unsigned packed=word(raw,k/4u);
    return (float)(int8_t)(packed>>((k&3u)*8u));
}
template<unsigned MATRICES,bool GROUPED>
__device__ __forceinline__ void compute_q8(float (&acc)[MATRICES][4][GROUPED?4:2],
    const q8_stage<MATRICES,GROUPED> &s,unsigned lane) {
    float dot[MATRICES][4][4]={};
    const unsigned t=lane&3u;
    #pragma unroll
    for(unsigned step=0;step<2u;++step) {
        uint32_t a[4]={word(s.x,step*2u),0u,word(s.x,step*2u+1u),0u};
        if constexpr(GROUPED) {a[1]=word(s.xb,step*2u);a[3]=word(s.xb,step*2u+1u);}
        #pragma unroll
        for(unsigned m=0;m<MATRICES;++m)
            #pragma unroll
            for(unsigned j=0;j<4u;++j) {
                const uint4 raw=s.raw[m][j];
                const unsigned k=step*4u;
                const unsigned b0=lie_bf16_vector::pack_pair(q8_integer(raw,k),q8_integer(raw,k+1u));
                const unsigned b1=lie_bf16_vector::pack_pair(q8_integer(raw,k+2u),q8_integer(raw,k+3u));
                qmm_frag::mma(dot[m][j],a,b0,b1);
            }
    }
    #pragma unroll
    for(unsigned m=0;m<MATRICES;++m)
        #pragma unroll
        for(unsigned j=0;j<4u;++j)
            #pragma unroll
            for(unsigned v=0;v<(GROUPED?4u:2u);++v) {
                const unsigned source=(t*2u+(v&1u))*4u;
                acc[m][j][v]=__fmaf_rn(dot[m][j][v],
                    __shfl_sync(0xffffffffu,s.scale[m][j],source),acc[m][j][v]);
            }
}
template<unsigned MATRICES,bool GROUPED>
__device__ __forceinline__ void shared_q8_projection(
    float (&acc)[MATRICES][4][GROUPED?4:2],const B *x,const B *xb,
    bool v0,bool v1,const uint8_t *w0,const uint8_t *w1,unsigned logical_k,
    unsigned first,unsigned output_rows,unsigned lane) {
    q8_stage<MATRICES,GROUPED> stages[DEPTH];
    const unsigned groups=logical_k/32u;
    #pragma unroll
    for(unsigned d=0;d<DEPTH;++d)if(d<groups)
        load_q8(stages[d],x,xb,v0,v1,w0,w1,d*32u,logical_k,first,output_rows,lane);
    for(unsigned g0=0;g0<groups;g0+=DEPTH)
        #pragma unroll
        for(unsigned d=0;d<DEPTH;++d)if(g0+d<groups) {
            compute_q8(acc,stages[d],lane);
            if(g0+d+DEPTH<groups)
                load_q8(stages[d],x,xb,v0,v1,w0,w1,(g0+d+DEPTH)*32u,
                    logical_k,first,output_rows,lane);
        }
}

/* Each warp owns one (route-item,N32) unit. Grouped items have <=16
 * routes, mapped to gq and gq+8 exactly as the source Spark decode. The direct
 * specialization retains one row for the qualified baseline. No CTA staging. */
template<bool IQ2,bool GATE,bool GROUPED=false,bool SHARED=false,bool PACKED=false>
__global__ void __launch_bounds__(WARPS*32u) kernel(
    const B *__restrict__ x,const uint8_t *__restrict__ w0,
    const uint8_t *__restrict__ w1,const int32_t *__restrict__ ids,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,void *__restrict__ output,
    unsigned output_rows,unsigned physical_k,unsigned logical_k,
    unsigned input_stride,unsigned top_k,unsigned experts,
    unsigned shared_expert_id,unsigned input_per_route,unsigned output_bf16,
    float limit,unsigned *status,uint64_t units,
    const uint8_t *shared_w0=nullptr,const uint8_t *shared_w1=nullptr,
    const uint8_t *packed=nullptr,unsigned iq2_tile_bytes=4224u) {
    constexpr unsigned GROUP=IQ2?32u:16u,MATRICES=GATE?2u:1u;
    const unsigned lane=threadIdx.x&31u,gq=lane>>2u,columns=(output_rows+31u)/32u;
    if constexpr(GROUPED) {
        if(__ldg(counts+2)) {if(!threadIdx.x)atomicOr(status,1u);return;}
        units=(uint64_t)(unsigned)__ldg(counts)*columns;
    }
    for(uint64_t unit=(uint64_t)blockIdx.x*WARPS+(threadIdx.x>>5u);
        unit<units;unit+=(uint64_t)gridDim.x*WARPS) {
        const unsigned item=(unsigned)(unit/columns),first=(unsigned)(unit%columns)*COLUMNS;
        int id;unsigned route=item,route_b=0u;bool v0=gq==0u,v1=false;
        if constexpr(GROUPED) {
            id=__ldg(items+3u*item);
            const unsigned start=(unsigned)__ldg(items+3u*item+1u);
            const unsigned count=(unsigned)__ldg(items+3u*item+2u);
            v0=gq<count;v1=gq+8u<count;
            route=v0?(unsigned)__ldg(members+start+gq):0u;
            route_b=v1?(unsigned)__ldg(members+start+gq+8u):0u;
        } else id=__ldg(ids+route);
        const bool valid=id>=0&&(unsigned)id<experts;
        if(!valid) {
            const bool shared=shared_expert_id&&id==(int)shared_expert_id;
            if(!shared&&!lane)atomicOr(status,1u);
        }
        float acc[MATRICES][4][GROUPED?4:2]={};
        if(valid) {
            stage<IQ2,MATRICES,GROUPED> stages[DEPTH];
            const unsigned input_row=input_per_route?route:route/top_k;
            const unsigned input_row_b=input_per_route?route_b:route_b/top_k;
            const B *row_x=x+(uint64_t)input_row*input_stride;
            const B *row_b=x+(uint64_t)input_row_b*input_stride;
            const uint64_t row_bytes=(uint64_t)(physical_k/256u)*(IQ2?66u:84u);
            const uint64_t expert=(uint64_t)(unsigned)id*output_rows*row_bytes;
            const uint64_t packed_expert=(uint64_t)(unsigned)id*(output_rows/32u)*
                (physical_k/256u)*(IQ2?iq2_tile_bytes:2688u);
            /* The final GGUF K256 block may contain padding (640 -> 768).
             * Keep its physical row stride, but never load/MMA whole groups
             * whose activations are outside the logical projection. */
            const unsigned groups=(logical_k+GROUP-1u)/GROUP;
            #pragma unroll
            for(unsigned d=0;d<DEPTH;++d)if(d<groups)
                load<IQ2,MATRICES,GROUPED,PACKED>(stages[d],row_x,row_b,v0,v1,
                    PACKED?nullptr:w0+expert,GATE&&!PACKED?w1+expert:nullptr,
                    PACKED?packed+packed_expert:nullptr,
                    d*GROUP,logical_k,row_bytes,first,output_rows,lane,iq2_tile_bytes);
            for(unsigned g0=0;g0<groups;g0+=DEPTH) {
                #pragma unroll
                for(unsigned d=0;d<DEPTH;++d) {
                    const unsigned g=g0+d;
                    if(g<groups) {
                        compute<IQ2,MATRICES,GROUPED,PACKED>(acc,stages[d],g*GROUP,lane);
                        if(g+DEPTH<groups)
                            load<IQ2,MATRICES,GROUPED,PACKED>(stages[d],row_x,row_b,v0,v1,
                                PACKED?nullptr:w0+expert,GATE&&!PACKED?w1+expert:nullptr,
                                PACKED?packed+packed_expert:nullptr,
                                (g+DEPTH)*GROUP,logical_k,row_bytes,first,output_rows,lane,iq2_tile_bytes);
                    }
                }
            }
        }
        else {
            if constexpr(SHARED)if(shared_expert_id&&id==(int)shared_expert_id) {
                const unsigned row=input_per_route?route:route/top_k;
                const unsigned row_b=input_per_route?route_b:route_b/top_k;
                shared_q8_projection<MATRICES,GROUPED>(acc,x+(uint64_t)row*input_stride,
                    x+(uint64_t)row_b*input_stride,v0,v1,shared_w0,shared_w1,
                    logical_k,first,output_rows,lane);
            }
        }
        #pragma unroll
        for(unsigned row=0;row<(GROUPED?2u:1u);++row)if(row?v1:v0) {
            #pragma unroll
            for(unsigned j=0;j<4u;++j) {
                const unsigned col=first+j*8u+(lane&3u)*2u;
                if(col>=output_rows)continue;
                const size_t at=(size_t)(row?route_b:route)*output_rows+col;
                float v0=acc[0][j][row*2u],v1=acc[0][j][row*2u+1u];
                if constexpr(GATE) {
                    v0=swiglu(v0,acc[1][j][row*2u],limit);
                    v1=swiglu(v1,acc[1][j][row*2u+1u],limit);
                }
                if(GATE||output_bf16) {
                    if(col+1u<output_rows)
                        lie_bf16_vector::store2((B *)output+at,lie_bf16_vector::pack_pair(v0,v1));
                    else ((B *)output)[at]=__float2bfloat16_rn(v0);
                } else if(col+1u<output_rows&&!((uintptr_t)((float *)output+at)&7u))
                    *reinterpret_cast<float2 *>((float *)output+at)=make_float2(v0,v1);
                else {
                    ((float *)output)[at]=v0;
                    if(col+1u<output_rows)((float *)output)[at+1u]=v1;
                }
            }
        }
    }
}
}
