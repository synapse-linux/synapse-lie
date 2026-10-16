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
// Canonical encoded layouts and codebooks only; no runtime/model object types.
#ifndef LIE_HIP_QUANTIZED_FORMATS_HPP
#define LIE_HIP_QUANTIZED_FORMATS_HPP
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#pragma push_macro("GGML_COMMON_AGGR_U")
#undef GGML_COMMON_AGGR_U
#pragma push_macro("GGML_COMMON_AGGR_S")
#undef GGML_COMMON_AGGR_S
#pragma push_macro("GGML_COMMON_DECL")
#undef GGML_COMMON_DECL
#pragma push_macro("static_assert")
#undef static_assert
#pragma push_macro("QK_K")
#undef QK_K
#pragma push_macro("K_SCALE_SIZE")
#undef K_SCALE_SIZE
#pragma push_macro("QI1_0")
#undef QI1_0
#pragma push_macro("QR1_0")
#undef QR1_0
#pragma push_macro("QI4_0")
#undef QI4_0
#pragma push_macro("QR4_0")
#undef QR4_0
#pragma push_macro("QI4_1")
#undef QI4_1
#pragma push_macro("QR4_1")
#undef QR4_1
#pragma push_macro("QI_MXFP4")
#undef QI_MXFP4
#pragma push_macro("QR_MXFP4")
#undef QR_MXFP4
#pragma push_macro("QI_NVFP4")
#undef QI_NVFP4
#pragma push_macro("QR_NVFP4")
#undef QR_NVFP4
#pragma push_macro("QI5_0")
#undef QI5_0
#pragma push_macro("QR5_0")
#undef QR5_0
#pragma push_macro("QI5_1")
#undef QI5_1
#pragma push_macro("QR5_1")
#undef QR5_1
#pragma push_macro("QI8_0")
#undef QI8_0
#pragma push_macro("QR8_0")
#undef QR8_0
#pragma push_macro("QI8_1")
#undef QI8_1
#pragma push_macro("QR8_1")
#undef QR8_1
#pragma push_macro("QI2_K")
#undef QI2_K
#pragma push_macro("QR2_K")
#undef QR2_K
#pragma push_macro("QI3_K")
#undef QI3_K
#pragma push_macro("QR3_K")
#undef QR3_K
#pragma push_macro("QI4_K")
#undef QI4_K
#pragma push_macro("QR4_K")
#undef QR4_K
#pragma push_macro("QI5_K")
#undef QI5_K
#pragma push_macro("QR5_K")
#undef QR5_K
#pragma push_macro("QI6_K")
#undef QI6_K
#pragma push_macro("QR6_K")
#undef QR6_K
#pragma push_macro("QI2_XXS")
#undef QI2_XXS
#pragma push_macro("QR2_XXS")
#undef QR2_XXS
#pragma push_macro("QI2_XS")
#undef QI2_XS
#pragma push_macro("QR2_XS")
#undef QR2_XS
#pragma push_macro("QI2_S")
#undef QI2_S
#pragma push_macro("QR2_S")
#undef QR2_S
#pragma push_macro("QI3_XXS")
#undef QI3_XXS
#pragma push_macro("QR3_XXS")
#undef QR3_XXS
#pragma push_macro("QI3_XS")
#undef QI3_XS
#pragma push_macro("QR3_XS")
#undef QR3_XS
#pragma push_macro("QI1_S")
#undef QI1_S
#pragma push_macro("QR1_S")
#undef QR1_S
#pragma push_macro("QI1_M")
#undef QI1_M
#pragma push_macro("QR1_M")
#undef QR1_M
#pragma push_macro("QI4_NL")
#undef QI4_NL
#pragma push_macro("QR4_NL")
#undef QR4_NL
#pragma push_macro("QI4_XS")
#undef QI4_XS
#pragma push_macro("QR4_XS")
#undef QR4_XS
#pragma push_macro("QI3_S")
#undef QI3_S
#pragma push_macro("QR3_S")
#undef QR3_S
#pragma push_macro("GGML_EXTENSION")
#undef GGML_EXTENSION
#pragma push_macro("QK1_0")
#undef QK1_0
#pragma push_macro("QK4_0")
#undef QK4_0
#pragma push_macro("QK4_1")
#undef QK4_1
#pragma push_macro("QK_MXFP4")
#undef QK_MXFP4
#pragma push_macro("QK_NVFP4")
#undef QK_NVFP4
#pragma push_macro("QK_NVFP4_SUB")
#undef QK_NVFP4_SUB
#pragma push_macro("QK5_0")
#undef QK5_0
#pragma push_macro("QK5_1")
#undef QK5_1
#pragma push_macro("QK8_0")
#undef QK8_0
#pragma push_macro("QK8_1")
#undef QK8_1
#pragma push_macro("IQ3S_N_SCALE")
#undef IQ3S_N_SCALE
#pragma push_macro("QK4_NL")
#undef QK4_NL
namespace lie::hip_formats {
#ifndef GGML_COMMON_DECL


typedef half  ggml_half;
typedef half2 ggml_half2;

#define GGML_COMMON_AGGR_U
#define GGML_COMMON_AGGR_S data

#define GGML_COMMON_DECL

#if defined(GGML_COMMON_DECL)

#ifndef __cplusplus
#ifndef static_assert
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201100L)
#define static_assert(cond, msg) _Static_assert(cond, msg)
#else
#define static_assert(cond, msg) struct global_scope_noop_trick
#endif
#endif
#endif // __cplusplus

// QK = number of values after dequantization
// QK_K = super-block size

#define QK_K 256
#define K_SCALE_SIZE 12

// QR = QK / number of values before dequantization
// QI = number of 32 bit integers before dequantization

#define QI1_0 (QK1_0 / 32)
#define QR1_0 1


#define QI4_0 (QK4_0 / (4 * QR4_0))
#define QR4_0 2

#define QI4_1 (QK4_1 / (4 * QR4_1))
#define QR4_1 2

#define QI_MXFP4 (QK_MXFP4 / (4 * QR_MXFP4))
#define QR_MXFP4 2

#define QI_NVFP4 (QK_NVFP4 / (4 * QR_NVFP4))
#define QR_NVFP4 2

#define QI5_0 (QK5_0 / (4 * QR5_0))
#define QR5_0 2

#define QI5_1 (QK5_1 / (4 * QR5_1))
#define QR5_1 2

#define QI8_0 (QK8_0 / (4 * QR8_0))
#define QR8_0 1

#define QI8_1 (QK8_1 / (4 * QR8_1))
#define QR8_1 1

#define QI2_K (QK_K / (4*QR2_K))
#define QR2_K 4

#define QI3_K (QK_K / (4*QR3_K))
#define QR3_K 4

#define QI4_K (QK_K / (4*QR4_K))
#define QR4_K 2

#define QI5_K (QK_K / (4*QR5_K))
#define QR5_K 2

#define QI6_K (QK_K / (4*QR6_K))
#define QR6_K 2

#define QI2_XXS (QK_K / (4*QR2_XXS))
#define QR2_XXS 4

#define QI2_XS (QK_K / (4*QR2_XS))
#define QR2_XS 4

#define QI2_S (QK_K / (4*QR2_S))
#define QR2_S 4

#define QI3_XXS (QK_K / (4*QR3_XXS))
#define QR3_XXS 4

#define QI3_XS (QK_K / (4*QR3_XS))
#define QR3_XS 4

#define QI1_S (QK_K / (4*QR1_S))
#define QR1_S 8

#define QI1_M (QK_K / (4*QR1_M))
#define QR1_M 8

#define QI4_NL (QK4_NL / (4*QR4_NL))
#define QR4_NL 2

#define QI4_XS (QK_K / (4*QR4_XS))
#define QR4_XS 2

#define QI3_S (QK_K / (4*QR3_S))
#define QR3_S 4

#ifdef _MSC_VER
#define GGML_EXTENSION
#else // _MSC_VER
#define GGML_EXTENSION __extension__
#endif // _MSC_VER

#define QK1_0 128
typedef struct {
    ggml_half d;           // delta
    uint8_t qs[QK1_0 / 8]; // bits / quants
} block_q1_0;
static_assert(sizeof(block_q1_0) == sizeof(ggml_half) + QK1_0 / 8, "wrong q1_0 block size/padding");

#define QK4_0 32
typedef struct {
    ggml_half d;           // delta
    uint8_t qs[QK4_0 / 2]; // nibbles / quants
} block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2, "wrong q4_0 block size/padding");

#define QK4_1 32
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d; // delta
            ggml_half m; // min
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t qs[QK4_1 / 2]; // nibbles / quants
} block_q4_1;
static_assert(sizeof(block_q4_1) == 2 * sizeof(ggml_half) + QK4_1 / 2, "wrong q4_1 block size/padding");

#define QK_MXFP4 32
typedef struct {
    uint8_t e; // E8M0
    uint8_t qs[QK_MXFP4/2];
} block_mxfp4;
static_assert(sizeof(block_mxfp4) == sizeof(uint8_t) + QK_MXFP4/2, "wrong mxfp4 block size/padding");

#define QK_NVFP4 64
#define QK_NVFP4_SUB 16  // sub-block size for per-group scales
typedef struct {
    uint8_t d[QK_NVFP4/QK_NVFP4_SUB]; // UE4M3 scales (4 bytes, one per 16-element sub-block)
    uint8_t qs[QK_NVFP4/2];           // packed 4-bit E2M1 values (32 bytes)
} block_nvfp4;
static_assert(sizeof(block_nvfp4) == sizeof(uint8_t)*(QK_NVFP4/QK_NVFP4_SUB) + QK_NVFP4/2, "wrong nvfp4 block size/padding");

#define QK5_0 32
typedef struct {
    ggml_half d;           // delta
    uint8_t qh[4];         // 5-th bit of quants
    uint8_t qs[QK5_0 / 2]; // nibbles / quants
} block_q5_0;
static_assert(sizeof(block_q5_0) == sizeof(ggml_half) + sizeof(uint32_t) + QK5_0 / 2, "wrong q5_0 block size/padding");

#define QK5_1 32
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d; // delta
            ggml_half m; // min
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t qh[4];         // 5-th bit of quants
    uint8_t qs[QK5_1 / 2]; // nibbles / quants
} block_q5_1;
static_assert(sizeof(block_q5_1) == 2 * sizeof(ggml_half) + sizeof(uint32_t) + QK5_1 / 2, "wrong q5_1 block size/padding");

#define QK8_0 32
typedef struct {
    ggml_half d;       // delta
    int8_t  qs[QK8_0]; // quants
} block_q8_0;
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, "wrong q8_0 block size/padding");

#define QK8_1 32
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d; // delta
            ggml_half s; // d * sum(qs[i])
        } GGML_COMMON_AGGR_S;
        ggml_half2 ds;
    } GGML_COMMON_AGGR_U;
    int8_t qs[QK8_1]; // quants
} block_q8_1;
static_assert(sizeof(block_q8_1) == 2*sizeof(ggml_half) + QK8_1, "wrong q8_1 block size/padding");

//
// Ternary quantization
//

// 1.6875 bpw
typedef struct {
    uint8_t qs[(QK_K - 4 * QK_K / 64) / 5]; // 5 elements per byte (3^5 = 243 < 256)
    uint8_t qh[QK_K/64]; // 4 elements per byte
    ggml_half d;
} block_tq1_0;
static_assert(sizeof(block_tq1_0) == sizeof(ggml_half) + QK_K / 64 + (QK_K - 4 * QK_K / 64) / 5, "wrong tq1_0 block size/padding");

// 2.0625 bpw
typedef struct {
    uint8_t qs[QK_K/4]; // 2 bits per element
    ggml_half d;
} block_tq2_0;
static_assert(sizeof(block_tq2_0) == sizeof(ggml_half) + QK_K / 4, "wrong tq2_0 block size/padding");

//
// Super-block quantization structures
//

// 2-bit quantization
// weight is represented as x = a * q + b
// 16 blocks of 16 elements each
// Effectively 2.625 bits per weight
typedef struct {
    uint8_t scales[QK_K/16]; // scales and mins, quantized with 4 bits
    uint8_t qs[QK_K/4];      // quants
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
} block_q2_K;
static_assert(sizeof(block_q2_K) == 2*sizeof(ggml_half) + QK_K/16 + QK_K/4, "wrong q2_K block size/padding");

// 3-bit quantization
// weight is represented as x = a * q
// 16 blocks of 16 elements each
// Effectively 3.4375 bits per weight
typedef struct {
    uint8_t hmask[QK_K/8]; // quants - high bit
    uint8_t qs[QK_K/4];    // quants - low 2 bits
    uint8_t scales[12];    // scales, quantized with 6 bits
    ggml_half d;           // super-block scale
} block_q3_K;
static_assert(sizeof(block_q3_K) == sizeof(ggml_half) + QK_K / 4 + QK_K / 8 + 12, "wrong q3_K block size/padding");

// 4-bit quantization
// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
// Effectively 4.5 bits per weight
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4--bit quants
} block_q4_K;
static_assert(sizeof(block_q4_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2, "wrong q4_K block size/padding");

// 5-bit quantization
// 8 blocks of 32 elements each
// weight is represented as x = a * q + b
// Effectively 5.5 bits per weight
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qh[QK_K/8];           // quants, high bit
    uint8_t qs[QK_K/2];           // quants, low 4 bits
} block_q5_K;
static_assert(sizeof(block_q5_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2 + QK_K/8, "wrong q5_K block size/padding");

// 6-bit quantization
// weight is represented as x = a * q
// 16 blocks of 16 elements each
// Effectively 6.5625 bits per weight
typedef struct {
    uint8_t ql[QK_K/2];      // quants, lower 4 bits
    uint8_t qh[QK_K/4];      // quants, upper 2 bits
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits
    ggml_half d;             // super-block scale
} block_q6_K;
static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K / 16 + 3*QK_K/4, "wrong q6_K block size/padding");

// This is only used for intermediate quantization and dot products
typedef struct {
    float   d;              // delta
    int8_t  qs[QK_K];       // quants
    int16_t bsums[QK_K/16]; // sum of quants in groups of 16
} block_q8_K;
static_assert(sizeof(block_q8_K) == sizeof(float) + QK_K + QK_K/16*sizeof(int16_t), "wrong q8_K block size/padding");

// (Almost) "true" 2-bit quantization.
// Due to the need to use blocks as per ggml design, it ends up using
// 2.0625 bpw because of the 16-bit scale for each block of 256.
typedef struct {
    ggml_half d;
    uint16_t qs[QK_K/8];
} block_iq2_xxs;
static_assert(sizeof(block_iq2_xxs) == sizeof(ggml_half) + QK_K/8*sizeof(uint16_t), "wrong iq2_xxs block size/padding");

// 2.3125 bpw quants
typedef struct {
    ggml_half d;
    uint16_t qs[QK_K/8];
    uint8_t  scales[QK_K/32];
} block_iq2_xs;
static_assert(sizeof(block_iq2_xs) == sizeof(ggml_half) + QK_K/8*sizeof(uint16_t) + QK_K/32, "wrong iq2_xs block size/padding");

// 2.5625 bpw quants
typedef struct {
    ggml_half d;
    uint8_t qs[QK_K/4];
    uint8_t qh[QK_K/32];
    uint8_t scales[QK_K/32];
} block_iq2_s;
static_assert(sizeof(block_iq2_s) == sizeof(ggml_half) + QK_K/4 + QK_K/16, "wrong iq2_s block size/padding");

// (Almost) "true" 3-bit quantization.
// Due to the need to use blocks as per ggml design, it ends up using
// 3.0625 bpw because of the 16-bit scale for each block of 256.
typedef struct {
    ggml_half d;
    uint8_t qs[3*QK_K/8];
} block_iq3_xxs;
static_assert(sizeof(block_iq3_xxs) == sizeof(ggml_half) + 3*(QK_K/8), "wrong iq3_xxs block size/padding");

// 3.4375 bpw
#define IQ3S_N_SCALE QK_K/64
typedef struct {
    ggml_half d;
    uint8_t qs[QK_K/4];
    uint8_t qh[QK_K/32];
    uint8_t signs[QK_K/8];
    uint8_t scales[IQ3S_N_SCALE];
} block_iq3_s;
static_assert(sizeof(block_iq3_s) == sizeof(ggml_half) + 13*(QK_K/32) + IQ3S_N_SCALE, "wrong iq3_s block size/padding");

// 1.5625 bpw
typedef struct {
    ggml_half d;
    uint8_t  qs[QK_K/8];
    uint16_t qh[QK_K/32];
} block_iq1_s;
static_assert(sizeof(block_iq1_s) == sizeof(ggml_half) + QK_K/8 + QK_K/16, "wrong iq1_s block size/padding");

// 1.75 bpw
typedef struct {
    uint8_t  qs[QK_K/8];      // grid index, low 8 bits
    uint8_t  qh[QK_K/16];     // grid index, high 3 bits + grid shift bit (for two groups of 8)
    uint8_t  scales[QK_K/32]; // 3-bit block scales (4-bit if QK_K == 64)
} block_iq1_m;
static_assert(sizeof(block_iq1_m) == QK_K/8 + QK_K/16 + QK_K/32, "wrong iq1_m block size/padding");

// Used by IQ1_M quants
typedef union {
    ggml_half f16;
    uint16_t  u16;
} iq1m_scale_t;

// Non-linear quants
#define QK4_NL 32
typedef struct {
    ggml_half d;
    uint8_t qs[QK4_NL/2];
} block_iq4_nl;
static_assert(sizeof(block_iq4_nl) == sizeof(ggml_half) + QK4_NL/2, "wrong iq4_nl block size/padding");

typedef struct {
    ggml_half d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K/64];
    uint8_t  qs[QK_K/2];
} block_iq4_xs;
static_assert(sizeof(block_iq4_xs) == sizeof(ggml_half) + sizeof(uint16_t) + QK_K/64 + QK_K/2, "wrong iq4_xs block size/padding");

#endif // GGML_COMMON_DECL
#endif // GGML_COMMON_DECL


}
#pragma pop_macro("QK4_NL")
#pragma pop_macro("IQ3S_N_SCALE")
#pragma pop_macro("QK8_1")
#pragma pop_macro("QK8_0")
#pragma pop_macro("QK5_1")
#pragma pop_macro("QK5_0")
#pragma pop_macro("QK_NVFP4_SUB")
#pragma pop_macro("QK_NVFP4")
#pragma pop_macro("QK_MXFP4")
#pragma pop_macro("QK4_1")
#pragma pop_macro("QK4_0")
#pragma pop_macro("QK1_0")
#pragma pop_macro("GGML_EXTENSION")
#pragma pop_macro("QR3_S")
#pragma pop_macro("QI3_S")
#pragma pop_macro("QR4_XS")
#pragma pop_macro("QI4_XS")
#pragma pop_macro("QR4_NL")
#pragma pop_macro("QI4_NL")
#pragma pop_macro("QR1_M")
#pragma pop_macro("QI1_M")
#pragma pop_macro("QR1_S")
#pragma pop_macro("QI1_S")
#pragma pop_macro("QR3_XS")
#pragma pop_macro("QI3_XS")
#pragma pop_macro("QR3_XXS")
#pragma pop_macro("QI3_XXS")
#pragma pop_macro("QR2_S")
#pragma pop_macro("QI2_S")
#pragma pop_macro("QR2_XS")
#pragma pop_macro("QI2_XS")
#pragma pop_macro("QR2_XXS")
#pragma pop_macro("QI2_XXS")
#pragma pop_macro("QR6_K")
#pragma pop_macro("QI6_K")
#pragma pop_macro("QR5_K")
#pragma pop_macro("QI5_K")
#pragma pop_macro("QR4_K")
#pragma pop_macro("QI4_K")
#pragma pop_macro("QR3_K")
#pragma pop_macro("QI3_K")
#pragma pop_macro("QR2_K")
#pragma pop_macro("QI2_K")
#pragma pop_macro("QR8_1")
#pragma pop_macro("QI8_1")
#pragma pop_macro("QR8_0")
#pragma pop_macro("QI8_0")
#pragma pop_macro("QR5_1")
#pragma pop_macro("QI5_1")
#pragma pop_macro("QR5_0")
#pragma pop_macro("QI5_0")
#pragma pop_macro("QR_NVFP4")
#pragma pop_macro("QI_NVFP4")
#pragma pop_macro("QR_MXFP4")
#pragma pop_macro("QI_MXFP4")
#pragma pop_macro("QR4_1")
#pragma pop_macro("QI4_1")
#pragma pop_macro("QR4_0")
#pragma pop_macro("QI4_0")
#pragma pop_macro("QR1_0")
#pragma pop_macro("QI1_0")
#pragma pop_macro("K_SCALE_SIZE")
#pragma pop_macro("QK_K")
#pragma pop_macro("static_assert")
#pragma pop_macro("GGML_COMMON_DECL")
#pragma pop_macro("GGML_COMMON_AGGR_S")
#pragma pop_macro("GGML_COMMON_AGGR_U")
#endif
