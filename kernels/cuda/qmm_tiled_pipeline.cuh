// SPDX-License-Identifier: MIT
// Direct MMAv2 load-distance policy from the independently retained official
// Triton f797708c0626e5f9840ca5b0a98790e2c7cb09ad source (MIT).
// Native bounded ring, masks and CUDA transport: Synapse contributors.
// No compiler implementation is linked; actual installed scheduling is unrun.
#pragma once
#include "qmm_frag.cuh"
namespace qmm_tiled_pipeline {
// Ordinary direct dot operands have distance stages-1 outer iterations.
// GPI statically unrolled loads each retain that many independent buffers.
template<unsigned STAGES,unsigned GPI> struct DirectDotRing {
    static_assert(STAGES>=2 && GPI>=1,"Direct dot ring requires positive distance and GPI");
    static constexpr unsigned DISTANCE=STAGES-1,ENTRIES=DISTANCE*GPI;
    static_assert(ENTRIES<=8,"Direct dot ring exceeds cp.async group capacity");
    __device__ __forceinline__ static unsigned slot(unsigned group) {
        return ((group/GPI)%DISTANCE)*GPI+group%GPI;
    }
    template<unsigned MAX> __device__ __forceinline__ static void wait_count(unsigned count) {
        if constexpr(!MAX)qmm_frag::wait<0>();
        else if(count>=MAX)qmm_frag::wait<MAX>();
        else wait_count<MAX-1>(count);
    }
    __device__ __forceinline__ static void wait_pair(unsigned first,unsigned total) {
        // Triton's outer iteration consumes all GPI groups after one wait.
        // Native commits once per group, so at most ENTRIES-GPI newer groups
        // may remain. The tail drains real commits without dummy groups.
        wait_count<ENTRIES-GPI>(total-first-GPI);
    }
};
// The caller supplies an admitted base for masked rows, so zero filling never
// needs to construct a global pointer beyond the physical input extent.
__device__ __forceinline__ void copy8_zero(void *dst,const void *src,bool read) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
        ::"r"(qmm_frag::smem(dst)),"l"(src),"r"(read?8:0):"memory");
}
// Original resident F32 scales take the aligned vector path. The public C17
// loan also admits four-byte alignment; retain it with bitwise async copies.
__device__ __forceinline__ void copy16_aligned4(void *dst,const void *src) {
    if(!((uintptr_t)src&15u))qmm_frag::cp16(dst,src);
    else {
        #pragma unroll
        for(unsigned i=0;i<4;++i)qmm_frag::cp4((unsigned char*)dst+i*4,(const unsigned char*)src+i*4);
    }
}
}
