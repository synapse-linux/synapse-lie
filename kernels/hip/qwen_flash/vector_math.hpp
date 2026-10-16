// SPDX-License-Identifier: MIT
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Selected ggml-org/llama.cpp MIT helpers, via the pinned Gufo HIP adaptation.
// ggml pin5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a; see port provenance.
#ifndef LIE_HIP_QWEN_VECTOR_MATH_HPP
#define LIE_HIP_QWEN_VECTOR_MATH_HPP
#include "q8_math.hpp"
#include "../packed_dot.hpp"
#include "../quantized_support.hpp"
#include <hip/hip_runtime.h>
namespace lie::qwen_hip::vector_math {
using block_q8_0=q8_math::Q8_0Block;
using block_q8_1=::lie::hip_formats::block_q8_1;
static_assert(sizeof(block_q8_1)==36 && alignof(block_q8_1)==4);
constexpr int QK8_0=32,QK8_1=32,QI8_0=8,VDR_Q8_0_Q8_1_MMVQ=2;
using ::lie::hip_quantized::ggml_hip_dp4a;
template<int width = 32>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return ::lie::hip_support::warp_reduce_sum<width>(x);
}

template<int width = 32>
static __device__ __forceinline__ float warp_reduce_max(float x) {
    return ::lie::hip_support::warp_reduce_max<width>(x);
}

using ::lie::hip_support::fastdiv;

using ::lie::hip_quantized::get_int_b2;

using ::lie::hip_quantized::get_int_b4;

using ::lie::hip_quantized::vec_dot_q8_0_q8_1_impl;

static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q8_0 * bq8_0 = (const block_q8_0 *) vbq + kbx;

    int v[VDR_Q8_0_Q8_1_MMVQ];
    int u[VDR_Q8_0_Q8_1_MMVQ];

#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        v[i] = get_int_b2(bq8_0->qs, iqs + i);
        u[i] = get_int_b4(bq8_1->qs, iqs + i);
    }

    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d, __low2half(bq8_1->ds));
}

__device__ __forceinline__ float ggml_hip_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}
}
#endif
