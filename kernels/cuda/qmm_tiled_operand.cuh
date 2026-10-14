// SPDX-License-Identifier: MIT AND Apache-2.0
// Original TensorFold v0.6.1 qmm._deq raw [N,4] word-to-[N,32] nibble order,
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Retain capsule LICENSE/NOTICE.
// Explicit native MMA register ownership and transport: Synapse (MIT).
#pragma once
#include "qmm_frag.cuh"
namespace qmm_tiled_operand {
// Complete four-word raw column. The resident tile and every column/stage
// offset are sixteen-byte aligned; padding is physically present in words.
__device__ __forceinline__ uint4 column4(const unsigned *p) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(qmm_frag::smem(p)):"memory");
    return v;
}
// Each m16n8k16 B lane owns one output column lane/4 and adjacent K pair
// 2*(lane%4). The two B registers cover K and K+8. Raw MLX words contain
// eight consecutive channels; no cold B-fragment nibble permutation is used.
__device__ __forceinline__ unsigned adjacent(unsigned word,unsigned shift) {
    const unsigned q0=(word>>shift)&15u,q1=(word>>(shift+4))&15u;
    return qmm_frag::pair(q0|(q1<<16),0); // Exact BF16 integers0..15.
}
__device__ __forceinline__ void pairs(uint4 words,unsigned lane,unsigned k16,unsigned &b0,unsigned &b1) {
    const unsigned shift=(lane&3u)*8u;
    b0=adjacent(k16?words.z:words.x,shift);
    b1=adjacent(k16?words.w:words.y,shift);
}
// Complete raw-word/dequantized-B/A producers precede the two ordered k16
// MMA consumers. Four N warps cover one 32-column band; register repeat j
// then covers column +32. NT is two n8 tiles for down and one for up/mix.
// This follows the retained MMAv2 N-first layout reference; actual installed
// original compiler-layout acceptance remains separate from this mapping.
template<int NT> struct GroupOperands {
    unsigned br[NT][2][2],ar[2][4];
};
// The selected TensorFold MMAv2 lowering publishes each dequantized B tile
// through shared memory before ldmatrix.x4. A row is one output column and
// its 32 entries are the four checkpoint words in increasing K order.
template<int NT>
__device__ __forceinline__ void prepare_group_shared(const unsigned char *x,const unsigned *w,
    unsigned short *b,unsigned warp,unsigned lane,GroupOperands<NT> &operands) {
    static_assert(NT==1 || NT==2,"Tiled HC dot requires one or two N repetitions");
    uint4 words[NT];
    #pragma unroll
    for(int j=0;j<NT;++j)words[j]=column4(w+(warp*8+j*32+(lane>>2))*4);
    #pragma unroll
    for(int j=0;j<NT;++j) {
        unsigned short *tile=b+(warp*NT+j)*8*32;
        unsigned short *column=tile+(lane>>2)*32+2*(lane&3);
        #pragma unroll
        for(int k16=0;k16<2;++k16) {
            unsigned lo,hi;
            pairs(words[j],lane,k16,lo,hi);
            *(unsigned *)(column+k16*16)=lo;
            *(unsigned *)(column+k16*16+8)=hi;
        }
    }
    __syncwarp();
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const unsigned short *tile=b+(warp*NT+j)*8*32;
        const unsigned short *provider=tile+(lane&7)*32+(lane>>3)*8;
        unsigned loaded[4];qmm_frag::ldmatrix4(loaded,provider);
        operands.br[j][0][0]=loaded[0];operands.br[j][0][1]=loaded[1];
        operands.br[j][1][0]=loaded[2];operands.br[j][1][1]=loaded[3];
    }
    #pragma unroll
    for(int k16=0;k16<2;++k16) {
        const int row=(lane&7)+((lane>>3)&1)*8,ch=k16*2+(lane>>4);
        qmm_frag::ldmatrix4(operands.ar[k16],x+row*64+qmm_frag::swz<4>(row,ch)*16);
    }
}
template<int NT>
__device__ __forceinline__ void prepare_group(const unsigned char *x,const unsigned *w,
    unsigned warp,unsigned lane,GroupOperands<NT> &operands) {
    static_assert(NT==1 || NT==2,"Tiled HC dot requires one or two N repetitions");
    uint4 words[NT];
    #pragma unroll
    for(int j=0;j<NT;++j)words[j]=column4(w+(warp*8+j*32+(lane>>2))*4);
    #pragma unroll
    for(int k16=0;k16<2;++k16) {
        #pragma unroll
        for(int j=0;j<NT;++j)pairs(words[j],lane,k16,operands.br[j][k16][0],operands.br[j][k16][1]);
    }
    #pragma unroll
    for(int k16=0;k16<2;++k16) {
        const int row=(lane&7)+((lane>>3)&1)*8,ch=k16*2+(lane>>4);
        qmm_frag::ldmatrix4(operands.ar[k16],x+row*64+qmm_frag::swz<4>(row,ch)*16);
    }
}
// All shared input readers retire before the caller reuses their ring slot.
// These consumers use only the complete register loan prepared above.
template<int NT>
__device__ __forceinline__ void dot_group(const GroupOperands<NT> &operands,float (&dot)[NT][4]) {
    #pragma unroll
    for(int k16=0;k16<2;++k16) {
        #pragma unroll
        for(int j=0;j<NT;++j) {
            if(!k16)qmm_frag::mma0(dot[j],operands.ar[k16],operands.br[j][k16][0],operands.br[j][k16][1]);
            else qmm_frag::mma(dot[j],operands.ar[k16],operands.br[j][k16][0],operands.br[j][k16][1]);
        }
    }
}
// Compatibility overload for the retained historical, uninstantiated tiled
// body. Actual selected paired kernels use explicit preparation and consumption.
template<int NT>
__device__ __forceinline__ void dot_group(const unsigned char *x,const unsigned *w,
    unsigned warp,unsigned lane,float (&dot)[NT][4]) {
    GroupOperands<NT> operands;prepare_group(x,w,warp,lane,operands);dot_group(operands,dot);
}
}
