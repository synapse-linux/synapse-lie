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
#ifndef LIE_HIP_QWEN_MOE_DOT_HPP
#define LIE_HIP_QWEN_MOE_DOT_HPP
#include "moe_layout.hpp"
#include "iq2_magnitudes.hpp"
namespace lie::qwen_hip::moe_vector {
using vector_math::get_int_b2;using vector_math::get_int_b4;using vector_math::ggml_hip_dp4a;
using vector_math::warp_reduce_sum;using vector_math::vec_dot_q8_0_q8_1;
using ::lie::hip_quantized::vec_dot_q5_1_q8_1_impl;

using ::lie::hip_quantized::vec_dot_q2_K_q8_1_impl_mmvq;

using ::lie::hip_quantized::vec_dot_q4_K_q8_1_impl_vmmq;

using ::lie::hip_quantized::vec_dot_q5_K_q8_1_impl_vmmq;

using ::lie::hip_dot::vec_dot_q5_1_q8_1;

using ::lie::hip_dot::vec_dot_q2_K_q8_1;

using ::lie::hip_dot::vec_dot_q4_K_q8_1;

using ::lie::hip_dot::vec_dot_q5_K_q8_1;

using ::lie::hip_dot::vec_dot_mxfp4_q8_1;

using ::lie::hip_dot::iq2_ordered::vec_dot_iq2_xxs_q8_1;
using ::lie::hip_dot::Q4MoeFragment;

}
#endif
