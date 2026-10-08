// SPDX-License-Identifier: MIT AND Apache-2.0
// Original TensorFold v0.6.1 qmm._deq raw [N,4] word-to-[N,32] nibble order,
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Retain capsule LICENSE/NOTICE.
// Explicit native MMA register ownership and transport: Synapse (MIT).
#pragma once
#include "qmm_frag.cuh"
namespace qmm_tiled_operand {
// Each m16n8k16 B lane owns one output column lane/4 and adjacent K pair
// 2*(lane%4). The two B registers cover K and K+8. Raw MLX words contain
// eight consecutive channels; no cold B-fragment nibble permutation is used.
__device__ __forceinline__ unsigned adjacent(unsigned word,unsigned shift) {
    const unsigned q0=(word>>shift)&15u,q1=(word>>(shift+4))&15u;
    return qmm_frag::pair(q0|(q1<<16),0); // Exact BF16 integers0..15.
}
__device__ __forceinline__ void pairs(const unsigned *column,unsigned lane,unsigned k16,unsigned &b0,unsigned &b1) {
    const unsigned shift=(lane&3u)*8u;
    b0=adjacent(column[k16*2],shift);
    b1=adjacent(column[k16*2+1],shift);
}
}
