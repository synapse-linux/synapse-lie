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
#ifndef LIE_HIP_QWEN_MOE_LAYOUT_HPP
#define LIE_HIP_QWEN_MOE_LAYOUT_HPP
#include "vector_math.hpp"
#include "lie/qwen_moe_vector.h"
#include "lie/gguf.h"
namespace lie::qwen_hip::moe_vector {
using vector_math::block_q8_0;using vector_math::block_q8_1;
using MoeBatchGroup=lie_qwen_moe_batch_group;
using block_q5_1=::lie::hip_formats::block_q5_1;
using block_q2_K=::lie::hip_formats::block_q2_K;
using block_q4_K=::lie::hip_formats::block_q4_K;
using block_q5_K=::lie::hip_formats::block_q5_K;
using block_iq2_xxs=::lie::hip_formats::block_iq2_xxs;
using block_mxfp4=::lie::hip_formats::block_mxfp4;
static_assert(sizeof(block_q5_1)==24 && alignof(block_q5_1)==4);
static_assert(sizeof(block_q2_K)==84 && alignof(block_q2_K)==4 && offsetof(block_q2_K,dm)==80);
static_assert(sizeof(block_q4_K)==144 && alignof(block_q4_K)==4 && offsetof(block_q4_K,qs)==16);
static_assert(sizeof(block_q5_K)==176 && alignof(block_q5_K)==4 && offsetof(block_q5_K,qh)==16 && offsetof(block_q5_K,qs)==48);
static_assert(sizeof(block_iq2_xxs)==66 && alignof(block_iq2_xxs)==2);
static_assert(sizeof(block_mxfp4)==17 && alignof(block_mxfp4)==1);
static_assert(sizeof(MoeBatchGroup)==72 && alignof(MoeBatchGroup)==4);
enum class QuantType:uint32_t {Q5_1=LIE_GGUF_Q5_1,Q8_0=LIE_GGUF_Q8_0,Q2_K=LIE_GGUF_Q2_K,Q4_K=LIE_GGUF_Q4_K,Q5_K=LIE_GGUF_Q5_K,IQ2_XXS=LIE_GGUF_IQ2_XXS,MXFP4=LIE_GGUF_MXFP4};
// These private aliases retain exact numerical template text, not runtime types.
using ggml_type=QuantType;
inline constexpr auto GGML_TYPE_Q5_1=QuantType::Q5_1,GGML_TYPE_Q8_0=QuantType::Q8_0,GGML_TYPE_Q2_K=QuantType::Q2_K,GGML_TYPE_Q4_K=QuantType::Q4_K,GGML_TYPE_Q5_K=QuantType::Q5_K,GGML_TYPE_IQ2_XXS=QuantType::IQ2_XXS,GGML_TYPE_MXFP4=QuantType::MXFP4;
inline constexpr int QK_K=256,QK5_1=32,QK8_1=32,QI5_1=4,QI8_1=8;
inline constexpr int QR2_K=4,QR4_K=2,QR5_K=2,QI2_K=16,QI4_K=32,QI5_K=32,QI2_XXS=16;
inline constexpr int VDR_Q5_1_Q8_1_MMVQ=2,VDR_Q8_0_Q8_1_MMVQ=2,VDR_Q2_K_Q8_1_MMVQ=1,VDR_Q4_K_Q8_1_MMVQ=2,VDR_Q5_K_Q8_1_MMVQ=2,VDR_IQ2_XXS_Q8_1_MMVQ=2,VDR_MXFP4_Q8_1_MMVQ=2;
inline constexpr int MMVQ_MAX_BATCH_SIZE=8;
template<QuantType>struct ggml_hip_type_traits;
template<>struct ggml_hip_type_traits<QuantType::Q5_1>{static constexpr int qk=32,qi=4;};
template<>struct ggml_hip_type_traits<QuantType::Q8_0>{static constexpr int qk=32,qi=8;};
template<>struct ggml_hip_type_traits<QuantType::Q2_K>{static constexpr int qk=256,qi=16;};
template<>struct ggml_hip_type_traits<QuantType::Q4_K>{static constexpr int qk=256,qi=32;};
template<>struct ggml_hip_type_traits<QuantType::Q5_K>{static constexpr int qk=256,qi=32;};
template<>struct ggml_hip_type_traits<QuantType::IQ2_XXS>{static constexpr int qk=256,qi=16;};
template<>struct ggml_hip_type_traits<QuantType::MXFP4>{static constexpr int qk=32,qi=4;};
constexpr __host__ __device__ int mmvq_moe_max_batch(QuantType type){return type==QuantType::Q4_K||type==QuantType::Q5_K?4:8;}
}
#endif
