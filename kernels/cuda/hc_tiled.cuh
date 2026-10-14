// SPDX-License-Identifier: MIT AND Apache-2.0
// Original TensorFold v0.6.1 qwen4_exp/cuda/qmm.py HC down/upmix,
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026
// TensorFold contributors; retain capsule LICENSE/NOTICE and TensorFold-LICENSE.
// Native paired direct-load pipeline and C17 loan integration: Synapse (MIT).
// The one-row register experiment remains unselected; tiled dispatch uses the
// paired asynchronous shared pipeline for every admitted row count.
#pragma once
#include "cuda_hc_internal.h"
#include "hc_reduce.cuh"
#include "bf16_vector.cuh"
#include "qmm_frag.cuh"
#include "qmm_tiled_operand.cuh"
#include "qmm_tiled_pipeline.cuh"
#include "triton_f32.cuh"
namespace lie_hc_tiled {
using B=__nv_bfloat16;
using namespace qmm_frag;
constexpr unsigned BM=16,THREADS=128,D=2560,SS=4,LOW=320,GPI=2;
using Ring=qmm_tiled_pipeline::DirectDotRing<3,GPI>;
template<typename T> __device__ __forceinline__ T *buffer(const lie_cuda_hc_args &a,unsigned i) {
    return (T*)a.buffers[i].data;
}
__device__ __forceinline__ float bf(float x) {return __bfloat162float(__float2bfloat16_rn(x));}

template<bool GUARDED,bool INJECT,bool SINGLE_ROW=false>
__global__ void __launch_bounds__(THREADS)
down(lie_cuda_hc_args a,const unsigned *guard) {
    if constexpr(GUARDED)if(*guard)return;
    constexpr unsigned K=D*SS,N=LOW+(INJECT?SS:0),KG=K/32,PARTS=32,PER=KG/PARTS;
    constexpr unsigned H_BYTES=BM*32*2,SCALE_BYTES=32*4,W_BYTES=64*4*4;
    constexpr unsigned RAW_BYTES=H_BYTES+SCALE_BYTES+W_BYTES;
    static_assert(PER%GPI==0 && RAW_BYTES%128==0,"HC tiled down requires complete paired aligned groups");
    __shared__ __align__(128) unsigned char raw[SINGLE_ROW?1:Ring::ENTRIES*RAW_BYTES];
    __shared__ __align__(128) B normalized[SINGLE_ROW?1:BM*32];
    __shared__ __align__(128) unsigned short decoded_b[SINGLE_ROW?1:4*2*8*32];
    __shared__ float sums[SINGLE_ROW?1:BM],inv[SINGLE_ROW?1:BM];
    const unsigned tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const unsigned n0=blockIdx.y*64,slice=blockIdx.z,g0=slice*PER,stream=g0*32/D;
    float row_inv=0.f;
    if constexpr(SINGLE_ROW) {
        // Each warp borrows the same sole row without a CTA-wide exchange.
        if(!lane) {
            float total=0.f;
            for(unsigned c=0;c<D/256;++c)
                total=__fadd_rn(total,buffer<float>(a,LIE_HC_PSS)[c*SS+stream]);
            row_inv=lie_hc_reduction::inverse_rms(total,1.f/2560.f,a.epsilon);
        }
        row_inv=__shfl_sync(0xffffffffu,row_inv,0);
    } else {
    if(tid<BM) {
        float total=0.f;
        if(tid<a.rows)for(unsigned c=0;c<D/256;++c)
            total=__fadd_rn(total,buffer<float>(a,LIE_HC_PSS)[((size_t)tid*(D/256)+c)*SS+stream]);
        inv[tid]=lie_hc_reduction::inverse_rms(total,1.f/2560.f,a.epsilon);
    }
    __syncthreads();
    }
    qmm_tiled_operand::GroupOperands<2> prepared[Ring::ENTRIES];
    float prepared_sums[Ring::ENTRIES];
    auto prefetch=[&](unsigned position) {
        const unsigned g=g0+position;
        if constexpr(SINGLE_ROW) {
            auto &operands=prepared[Ring::slot(position)];
            const size_t tile=(size_t)(n0/64)*KG+g;
            #pragma unroll
            for(unsigned j=0;j<2;++j) {
                const unsigned col=warp*8+j*32+(lane>>2);
                const uint4 words=*(const uint4*)(buffer<unsigned>(a,LIE_HC_DOWN_WORDS)+tile*256+col*4);
                #pragma unroll
                for(unsigned k16=0;k16<2;++k16)
                    qmm_tiled_operand::pairs(words,lane,k16,operands.br[j][k16][0],operands.br[j][k16][1]);
            }
            // Eight lanes retain the original four-adjacent-value producer and
            // exact sum32_four tree. The other rows are zero MMA operands.
            B values[4];float fv[4];
            #pragma unroll
            for(unsigned c=0;c<4;++c) {values[c]=__ushort_as_bfloat16(0);fv[c]=0.f;}
            if(lane<8) {
                const unsigned first=g*32+lane*4;
                const uint2 hidden=lie_bf16_vector::load4(buffer<B>(a,LIE_HC_H)+first);
                const float4 scale=lie_bf16_vector::load_float4(buffer<float>(a,LIE_HC_SCALE)+first);
                #pragma unroll
                for(unsigned c=0;c<4;++c) {
                    values[c]=__float2bfloat16_rn(__fmul_rn(
                        __fmul_rn(lie_bf16_vector::component(hidden,c),row_inv),lie_bf16_vector::component(scale,c)));
                    fv[c]=__bfloat162float(values[c]);
                }
            }
            const uint2 bits=lie_bf16_vector::pack4(values);
            if(!n0 && !warp && lane<8)
                lie_bf16_vector::store4(buffer<B>(a,LIE_HC_NORMED)+g*32+lane*4,bits);
            const float sum=lie_hc_reduction::sum32_four(fv);
            prepared_sums[Ring::slot(position)]=__shfl_sync(0xffffffffu,sum,0);
            #pragma unroll
            for(unsigned k16=0;k16<2;++k16) {
                const unsigned source=k16*4+(lane&3u)/2;
                const unsigned lo0=__shfl_sync(0xffffffffu,bits.x,source);
                const unsigned lo1=__shfl_sync(0xffffffffu,bits.y,source);
                const unsigned hi0=__shfl_sync(0xffffffffu,bits.x,source+2);
                const unsigned hi1=__shfl_sync(0xffffffffu,bits.y,source+2);
                operands.ar[k16][0]=lane<4?((lane&1u)?lo1:lo0):0;
                operands.ar[k16][1]=0;
                operands.ar[k16][2]=lane<4?((lane&1u)?hi1:hi0):0;
                operands.ar[k16][3]=0;
            }
        } else {
        const bool active=position<PER;
        unsigned char *p=raw+Ring::slot(position)*RAW_BYTES;
        const unsigned row=warp*4+(lane>>3),first=(lane&7)*4;
        const B *hidden=buffer<B>(a,LIE_HC_H);
        if(active && row<a.rows)hidden+=(size_t)row*K+g*32+first;
        qmm_tiled_pipeline::copy8_zero(p+row*64+first*2,hidden,active && row<a.rows);
        commit();
        // TensorFold's blocked4 SCALE producer assigns one F32 to each lane
        // of warp zero, including when the admitted loan is only 4B aligned.
        if(active && tid<32)cp4(p+H_BYTES+tid*4,
            buffer<float>(a,LIE_HC_SCALE)+g*32+tid);
        commit();
        // blocked2: 64 rows x 4 words, two adjacent words per lane.
        const unsigned wr=warp*16+(lane&15u),wc=(lane>>4)*2u;
        const unsigned word_byte=wr*16+wc*4;
        if(active) {
            const size_t tile=(size_t)(n0/64)*KG+g;
            cp8(p+H_BYTES+SCALE_BYTES+word_byte,
                (const unsigned char*)buffer<unsigned>(a,LIE_HC_DOWN_WORDS)+tile*1024+word_byte);
        }
        commit();
        }
    };
    #pragma unroll
    for(unsigned position=0;position<Ring::ENTRIES;++position)prefetch(position);
    float acc[2][4]={};
    #pragma unroll (SINGLE_ROW ? PER/GPI : 1)
    for(unsigned i=0;i<PER/GPI;++i) {
        if constexpr(!SINGLE_ROW)Ring::wait_pair<3>();
        #pragma unroll
        for(unsigned jg=0;jg<GPI;++jg) {
            const unsigned position=i*GPI+jg,g=g0+position;
            qmm_tiled_operand::GroupOperands<2> operands;
            float xs[2];
            if constexpr(SINGLE_ROW) {
                operands=prepared[Ring::slot(position)];
                xs[0]=lane<4?prepared_sums[Ring::slot(position)]:0.f;xs[1]=0.f;
            } else {
            __syncthreads();
            const unsigned char *p=raw+Ring::slot(position)*RAW_BYTES;
            const unsigned row=warp*4+(lane>>3),first=(lane&7)*4;
            const uint2 hidden=lie_bf16_vector::load_shared4((const B*)p+row*32+first);
            const float4 scale=lie_bf16_vector::load_shared_float4((const float*)(p+H_BYTES)+first);
            B values[4];float fv[4];
            #pragma unroll
            for(unsigned c=0;c<4;++c) {
                values[c]=__ushort_as_bfloat16(0);
                if(row<a.rows)values[c]=__float2bfloat16_rn(__fmul_rn(
                    __fmul_rn(lie_bf16_vector::component(hidden,c),inv[row]),lie_bf16_vector::component(scale,c)));
                fv[c]=__bfloat162float(values[c]);
            }
            const uint2 bits=lie_bf16_vector::pack4(values);
            if(!n0 && row<a.rows)lie_bf16_vector::store4(
                buffer<B>(a,LIE_HC_NORMED)+(size_t)row*K+g*32+first,bits);
            lie_bf16_vector::store_shared4(normalized+row*32+swz<4>(row,first/8)*8+first%8,bits);
            const float sum=lie_hc_reduction::sum32_four(fv);
            if(!(lane&7))sums[row]=sum;
            __syncthreads();
            qmm_tiled_operand::prepare_group_shared((const unsigned char*)normalized,
                (const unsigned*)(p+H_BYTES+SCALE_BYTES),decoded_b,warp,lane,operands);
            xs[0]=sums[lane>>2];xs[1]=sums[(lane>>2)+8];
            // Every raw/normalized/XS reader now owns complete registers.
            // Retire this slot before refilling its two-outer-iteration future.
            __syncthreads();
            }
            float dot[2][4];qmm_tiled_operand::dot_group(operands,dot);
            float sv[2][2],bv[2][2];
            #pragma unroll
            for(unsigned j=0;j<2;++j) {
                const unsigned global=n0+warp*8+j*32+(lane&3)*2;
                unsigned sb=0,bb=0;
                if(global<N) {
                    const size_t at=(size_t)g*N+global;
                    sb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_DOWN_SCALES)+at);
                    bb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_DOWN_BIASES)+at);
                }
                #pragma unroll
                for(unsigned c=0;c<2;++c) {
                    sv[j][c]=__bfloat162float(lie_bf16_vector::element(sb,c));
                    bv[j][c]=__bfloat162float(lie_bf16_vector::element(bb,c));
                }
            }
            #pragma unroll
            for(unsigned j=0;j<2;++j) {
                #pragma unroll
                for(unsigned e=0;e<4;++e)
                    acc[j][e]=__fmaf_rn(xs[e>>1],bv[j][e&1],__fmaf_rn(dot[j][e],sv[j][e&1],acc[j][e]));
            }
        }
        // The original loop refills both retired slots after their ordered
        // dot/scale/bias consumers, before the next pair's dependency wait.
        #pragma unroll
        for(unsigned jg=0;jg<GPI;++jg) {
            const unsigned next=i*GPI+jg+Ring::ENTRIES;
            if constexpr(SINGLE_ROW) {if(next<PER)prefetch(next);}
            else prefetch(next);
        }
    }
    if constexpr(!SINGLE_ROW) {wait<0>();__syncthreads();}
    #pragma unroll
    for(unsigned j=0;j<2;++j) {
        #pragma unroll
        for(unsigned h=0;h<2;++h) {
            const unsigned row=(lane>>2)+h*8,col=n0+warp*8+j*32+(lane&3)*2;
            if(row<a.rows) {
                #pragma unroll
                for(unsigned c=0;c<2;++c)if(col+c<N)
                    buffer<float>(a,LIE_HC_DOWN)[((size_t)slice*a.rows+row)*N+col+c]=acc[j][h*2+c];
            }
        }
    }
}

template<bool GUARDED,bool SINGLE_ROW=false>
__global__ void __launch_bounds__(THREADS)
upmix(lie_cuda_hc_args a,const unsigned *guard) {
    if constexpr(GUARDED)if(*guard)return;
    constexpr unsigned K=LOW,N=D*SS,KG=K/32,X_BYTES=BM*32*2,W_BYTES=32*4*4;
    constexpr unsigned RAW_BYTES=X_BYTES+W_BYTES;
    static_assert(KG%GPI==0 && RAW_BYTES%128==0,"HC tiled up requires complete paired aligned groups");
    __shared__ __align__(128) unsigned char raw[SINGLE_ROW?BM*32*2:Ring::ENTRIES*RAW_BYTES];
    __shared__ __align__(128) unsigned short decoded_b[SINGLE_ROW?1:4*8*32];
    const unsigned tid=threadIdx.x,lane=tid&31,warp=tid>>5,dim0=blockIdx.y*32;
    float total[4]={};
    #pragma unroll
    for(unsigned stream=0;stream<SS;++stream) {
        const unsigned n0=stream*D+dim0;
        qmm_tiled_operand::GroupOperands<1> prepared[Ring::ENTRIES];
        auto prefetch=[&](unsigned position) {
            if constexpr(SINGLE_ROW) {
                // With one live row, every warp needs the same 32 BF16
                // activation values. Load directly into the exact m16n8k16
                // A registers instead of publishing a mostly zero BM tile
                // through a CTA-wide shared-memory ring. The four-group
                // lookahead and increasing group/stream arithmetic stay.
                auto &operands=prepared[Ring::slot(position)];
                const size_t tile=(size_t)(n0/64)*KG+position;
                const unsigned col=n0%64+warp*8+(lane>>2);
                const uint4 words=*(const uint4*)(buffer<unsigned>(a,LIE_HC_UP_WORDS)+tile*256+col*4);
                #pragma unroll
                for(unsigned k16=0;k16<2;++k16)
                    qmm_tiled_operand::pairs(words,lane,k16,operands.br[0][k16][0],operands.br[0][k16][1]);
                #pragma unroll
                for(unsigned k16=0;k16<2;++k16) {
                    unsigned lo=0,hi=0;
                    if(lane<4) {
                        const B *x=buffer<B>(a,LIE_HC_ACT)+position*32+k16*16+(lane&3u)*2;
                        lo=lie_bf16_vector::load2(x);hi=lie_bf16_vector::load2(x+8);
                    }
                    operands.ar[k16][0]=lo;operands.ar[k16][1]=0;
                    operands.ar[k16][2]=hi;operands.ar[k16][3]=0;
                }
            } else {
            const bool active=position<KG;
            unsigned char *p=raw+Ring::slot(position)*RAW_BYTES;
            // blocked3: 32 rows x 4 words, one word per lane.
            const unsigned wr=warp*8+(lane&7u),wc=lane>>3;
            const unsigned word_byte=wr*16+wc*4;
            const unsigned char *words=(const unsigned char*)buffer<unsigned>(a,LIE_HC_UP_WORDS);
            if(active) {
                const size_t tile=(size_t)(n0/64)*KG+position;
                words+=tile*1024+(n0%64)*16+word_byte;
            }
            qmm_tiled_pipeline::copy4_zero(p+X_BYTES+word_byte,words,active);
            commit();
            // blocked2: 16 rows x 32 BF16, four adjacent values per lane.
            const unsigned row=warp*4+(lane>>3),ch=lane&7u;
            const B *act=buffer<B>(a,LIE_HC_ACT);
            if(active && row<a.rows)act+=(size_t)row*K+position*32+ch*4;
            qmm_tiled_pipeline::copy8_zero(
                p+row*64+swz<4>(row,ch/2)*16+(ch&1u)*8,act,active && row<a.rows);
            commit();
            }
        };
        #pragma unroll
        for(unsigned position=0;position<Ring::ENTRIES;++position)prefetch(position);
        float acc[4]={};
        // Original SM121 up/mix cubin expands all five GPI2 pairs per stream.
        // The earlier shared path forced a five-trip device loop instead.
        #pragma unroll (KG/GPI)
        for(unsigned i=0;i<KG/GPI;++i) {
            if constexpr(!SINGLE_ROW)Ring::wait_pair<2>();
            #pragma unroll
            for(unsigned jg=0;jg<GPI;++jg) {
                const unsigned position=i*GPI+jg;
                qmm_tiled_operand::GroupOperands<1> operands;
                if constexpr(SINGLE_ROW)operands=prepared[Ring::slot(position)];
                else {
                    __syncthreads();
                    const unsigned char *p=raw+Ring::slot(position)*RAW_BYTES;
                    qmm_tiled_operand::prepare_group_shared(p,(const unsigned*)(p+X_BYTES),decoded_b,warp,lane,operands);
                    __syncthreads();
                }
                float dot[1][4];qmm_tiled_operand::dot_group(operands,dot);
                const unsigned col=warp*8+(lane&3)*2;
                const size_t at=(size_t)position*N+n0+col;
                const unsigned sb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_UP_SCALES)+at);
                const unsigned bb=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_UP_BIASES)+at);
                float sv[2],bv[2],xs[2]={};
                #pragma unroll
                for(unsigned c=0;c<2;++c) {
                    sv[c]=__bfloat162float(lie_bf16_vector::element(sb,c));
                    bv[c]=__bfloat162float(lie_bf16_vector::element(bb,c));
                }
                #pragma unroll
                for(unsigned h=0;h<2;++h) {
                    const unsigned row=(lane>>2)+h*8;
                    if(row<a.rows)xs[h]=buffer<float>(a,LIE_HC_ACT_SUMS)[(size_t)row*KG+position];
                }
                #pragma unroll
                for(unsigned e=0;e<4;++e)
                    acc[e]=__fmaf_rn(xs[e>>1],bv[e&1],__fmaf_rn(dot[0][e],sv[e&1],acc[e]));
            }
            #pragma unroll
            for(unsigned jg=0;jg<GPI;++jg) {
                const unsigned next=i*GPI+jg+Ring::ENTRIES;
                if constexpr(SINGLE_ROW) {if(next<KG)prefetch(next);}
                else prefetch(next);
            }
        }
        if constexpr(!SINGLE_ROW) {wait<0>();__syncthreads();}
        B projected[4],product[4];float normed[4],gate[4];
        #pragma unroll
        for(unsigned e=0;e<4;++e)projected[e]=__float2bfloat16_rn(acc[e]);
        #pragma unroll
        for(unsigned h=0;h<2;++h) {
            const unsigned row=(lane>>2)+h*8,col=n0+warp*8+(lane&3)*2;
            unsigned bits=0;
            if(row<a.rows)bits=lie_bf16_vector::load2(buffer<B>(a,LIE_HC_NORMED)+(size_t)row*N+col);
            #pragma unroll
            for(unsigned c=0;c<2;++c)normed[h*2+c]=__bfloat162float(lie_bf16_vector::element(bits,c));
        }
        #pragma unroll
        for(unsigned e=0;e<4;++e)gate[e]=bf(lie_triton_f32::sigmoid(__bfloat162float(projected[e])));
        #pragma unroll
        for(unsigned e=0;e<4;++e)product[e]=__float2bfloat16_rn(__fmul_rn(gate[e],normed[e]));
        #pragma unroll
        for(unsigned e=0;e<4;++e)
            if((lane>>2)+(e>>1)*8<a.rows)total[e]=__fadd_rn(total[e],__bfloat162float(product[e]));
        if constexpr(!SINGLE_ROW)__syncthreads();
    }
    // All asynchronous groups and stream readers have retired. Reuse the first
    // raw slot for the unchanged rounded mixed tensor/group-layout conversion.
    B *mixed=(B*)raw,rounded[4];
    #pragma unroll
    for(unsigned e=0;e<4;++e)rounded[e]=__float2bfloat16_rn(total[e]/SS);
    #pragma unroll
    for(unsigned h=0;h<2;++h) {
        const unsigned row=(lane>>2)+h*8,col=warp*8+(lane&3)*2;
        const unsigned bits=lie_bf16_vector::pack2(rounded[h*2],rounded[h*2+1]);
        lie_bf16_vector::store_shared2(mixed+row*32+col,bits);
        if(row<a.rows)lie_bf16_vector::store2(buffer<B>(a,LIE_HC_MIXED)+(size_t)row*D+dim0+col,bits);
    }
    __syncthreads();
    const unsigned row=warp*4+(lane>>3),first=(lane&7)*4;
    const uint2 bits=lie_bf16_vector::load_shared4(mixed+row*32+first);float values[4];
    #pragma unroll
    for(unsigned c=0;c<4;++c)values[c]=lie_bf16_vector::component(bits,c);
    const float sum=lie_hc_reduction::sum32_four(values);
    if(!(lane&7) && row<a.rows)buffer<float>(a,LIE_HC_MIX_SUMS)[(size_t)row*(D/32)+dim0/32]=sum;
}
}
