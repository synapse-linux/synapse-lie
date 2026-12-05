// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Preserved selected Gufo arithmetic at f783fedb; see third_party/gufo-NOTICE.
#ifndef LIE_QWEN_ROUTED_HPP
#define LIE_QWEN_ROUTED_HPP
#include "f16_math.hpp"
#include "q2_wmma_banks.hpp"
#include "q8_math.hpp"
#include "scalar.hpp"
#include "iq2_signs.hpp"
#if LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED
#include "q8_native_math.hpp"
#endif
#include "lie/gguf.h"
#include <type_traits>
#if defined(LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY) || \
    (LIE_QWEN_Q2_CODE_ADDRESS_MODE != 1 && LIE_QWEN_Q2_CODE_ADDRESS_MODE != 2)
#error "Q2 code addressing requires a private explicit transport instance"
#endif
#if (defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) && LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) && LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC)
#error "Do not combine private Q2 code transport and numerical/layout axes"
#endif
#include "q2_code_address.hpp"
#endif
#if defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC
#include "q2_palette_stage.hpp"
#endif
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
#error "Compact-code transport is private qualification only"
#endif
#if (defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) || \
    (defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) && LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC)
#error "Do not combine private numerical axes"
#endif
#endif
#if defined(LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) && LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
#error "Global Q2 weight panels are private qualification only"
#endif
#if (defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) || (defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) || (defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) || (defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) && LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC)
#error "Do not combine private global-panel and numerical axes"
#endif
#endif
namespace lie::qwen_hip::routed {
enum class WeightType:std::uint32_t {kQ5_1=LIE_GGUF_Q5_1,kQ8_0=LIE_GGUF_Q8_0,kQ2_K=LIE_GGUF_Q2_K,kQ4_K=LIE_GGUF_Q4_K,kQ5_K=LIE_GGUF_Q5_K,kIQ2_XXS=LIE_GGUF_IQ2_XXS,kMXFP4=LIE_GGUF_MXFP4};
using scalar::kThreads;
using scalar::Blocks;
using scalar::SiluF;
using scalar::SigmoidF;
using f16_math::v16h;
using f16_math::v8f;
using f16_math::Wmma;
using q8_math::Q8_0Block;
constexpr std::size_t kRoutedTileTokens = 16;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

/// Byte `i` of the 16-byte block header (d, dmin, scales[12]).
__device__ __forceinline__ std::uint32_t HeaderByte(const uint4& h,
                                                    std::uint32_t i) {
  const std::uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
using lie::qwen_hip::f16_math::kHalfMagic;

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kIQ2_XXS ? (k / 256) * 66
         : kType == WeightType::kQ2_K  ? ((k + 255) / 256) * 84
         : kType == WeightType::kQ4_K  ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K  ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1  ? (k / 32) * sizeof(Q5_1Block)
                                       : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
using lie::qwen_hip::f16_math::CodesToHalves;

// SPDX-License-Identifier: MIT
// Lossless half high-byte encoding of the independently pinned
// IQ2 codebook above; its original table and notices remain.
static const __device__ std::uint64_t kIq2HalfHighGrid[256] = {
    0x4848484848484848ULL, 0x4848484848484851ULL, 0x4848484848484e4eULL,
    0x4848484848485148ULL, 0x4848484848485151ULL, 0x48484848484e484eULL,
    0x48484848484e4e48ULL, 0x4848484848514848ULL, 0x4848484848514851ULL,
    0x4848484848515148ULL, 0x4848484848515151ULL, 0x484848484e48484eULL,
    0x484848484e484e48ULL, 0x484848484e4e4848ULL, 0x484848484e4e5148ULL,
    0x484848484e51484eULL, 0x484848484e514e48ULL, 0x4848484851484848ULL,
    0x4848484851484851ULL, 0x4848484851485151ULL, 0x4848484851514851ULL,
    0x4848484e4848484eULL, 0x4848484e48484e48ULL, 0x4848484e484e4848ULL,
    0x4848484e484e4e4eULL, 0x4848484e4e484848ULL, 0x4848484e51484e48ULL,
    0x4848484e514e5148ULL, 0x4848485148484848ULL, 0x4848485148484851ULL,
    0x4848485148514851ULL, 0x4848485151484851ULL, 0x48484e484848484eULL,
    0x48484e4848484e48ULL, 0x48484e48484e4848ULL, 0x48484e484851484eULL,
    0x48484e4848514e48ULL, 0x48484e484e484848ULL, 0x48484e484e484851ULL,
    0x48484e484e485148ULL, 0x48484e484e514848ULL, 0x48484e485148484eULL,
    0x48484e4851484e48ULL, 0x48484e48514e4848ULL, 0x48484e4851514e48ULL,
    0x48484e4e48484848ULL, 0x48484e4e48484851ULL, 0x48484e4e48485148ULL,
    0x48484e4e48514848ULL, 0x48484e4e4e484e51ULL, 0x48484e4e4e51514eULL,
    0x48484e4e51484848ULL, 0x48484e4e514e484eULL, 0x48484e514848514eULL,
    0x48484e51484e4848ULL, 0x48484e514e484848ULL, 0x48484e5151484e48ULL,
    0x48484e5151514e48ULL, 0x4848514848484848ULL, 0x4848514848484e4eULL,
    0x4848514848485148ULL, 0x48485148484e4e48ULL, 0x4848514848515148ULL,
    0x484851484e48484eULL, 0x484851484e484e48ULL, 0x484851484e4e4848ULL,
    0x484851484e4e4851ULL, 0x4848514851485148ULL, 0x4848514e48484e48ULL,
    0x4848514e4e484848ULL, 0x4848515148484851ULL, 0x48485151484e4e48ULL,
    0x484e48484848484eULL, 0x484e484848484e48ULL, 0x484e4848484e4848ULL,
    0x484e48484851484eULL, 0x484e48484e484848ULL, 0x484e48484e514848ULL,
    0x484e484851484e48ULL, 0x484e4848514e4848ULL, 0x484e4848514e4e4eULL,
    0x484e484e48484848ULL, 0x484e484e48485148ULL, 0x484e484e48514848ULL,
    0x484e484e4e4e4848ULL, 0x484e484e4e4e5151ULL, 0x484e484e51484848ULL,
    0x484e485148514e48ULL, 0x484e48514e484e4eULL, 0x484e4e4848484848ULL,
    0x484e4e4848485148ULL, 0x484e4e4848514848ULL, 0x484e4e4848514e4eULL,
    0x484e4e484e48514eULL, 0x484e4e4851484848ULL, 0x484e4e4e484e5148ULL,
    0x484e4e4e4e514851ULL, 0x484e4e5148484848ULL, 0x484e4e51484e4e51ULL,
    0x484e51484848484eULL, 0x484e514848484e48ULL, 0x484e5148484e4848ULL,
    0x484e51484e484848ULL, 0x484e51485148484eULL, 0x484e514e48484848ULL,
    0x484e514e48484e4eULL, 0x484e514e51514848ULL, 0x484e51514e4e484eULL,
    0x4851484848484848ULL, 0x4851484848484851ULL, 0x4851484848485151ULL,
    0x485148484e484e48ULL, 0x485148484e51484eULL, 0x4851484851484848ULL,
    0x4851484851484851ULL, 0x4851484e4851514eULL, 0x4851484e4e485148ULL,
    0x4851485148484848ULL, 0x4851485148484851ULL, 0x48514e484848484eULL,
    0x48514e4848484e48ULL, 0x48514e48484e4848ULL, 0x48514e484e484848ULL,
    0x48514e484e4e4e51ULL, 0x48514e4e48484848ULL, 0x48514e4e4e48484eULL,
    0x48514e4e4e514e48ULL, 0x48514e51514e4848ULL, 0x4851514848485148ULL,
    0x4851514848514848ULL, 0x48515148514e4e48ULL, 0x485151514e484e48ULL,
    0x4e4848484848484eULL, 0x4e48484848484e48ULL, 0x4e484848484e4848ULL,
    0x4e484848484e5148ULL, 0x4e4848484851484eULL, 0x4e48484848514e48ULL,
    0x4e4848484e484848ULL, 0x4e4848484e485148ULL, 0x4e4848484e4e4e51ULL,
    0x4e4848484e514848ULL, 0x4e4848485148484eULL, 0x4e48484851484e48ULL,
    0x4e484848514e4848ULL, 0x4e48484e48484848ULL, 0x4e48484e48514848ULL,
    0x4e48484e4e51484eULL, 0x4e48484e51484848ULL, 0x4e48484e51484e4eULL,
    0x4e4848514848484eULL, 0x4e484851484e4848ULL, 0x4e4848514e485148ULL,
    0x4e4848514e4e4e51ULL, 0x4e4848514e515148ULL, 0x4e484e4848484848ULL,
    0x4e484e4848485148ULL, 0x4e484e4848514848ULL, 0x4e484e4851484848ULL,
    0x4e484e48514e514eULL, 0x4e484e4e484e4851ULL, 0x4e484e4e48514e48ULL,
    0x4e484e5148484848ULL, 0x4e4851484848484eULL, 0x4e48514848484e48ULL,
    0x4e485148484e4848ULL, 0x4e4851484e484848ULL, 0x4e4851484e484e4eULL,
    0x4e48514e48484848ULL, 0x4e48514e4e4e5148ULL, 0x4e48514e4e51484eULL,
    0x4e48514e51484851ULL, 0x4e4851514e484e4eULL, 0x4e485151514e4848ULL,
    0x4e4e484848484848ULL, 0x4e4e484848485148ULL, 0x4e4e4848484e484eULL,
    0x4e4e4848484e514eULL, 0x4e4e484848514848ULL, 0x4e4e484851484848ULL,
    0x4e4e484851485148ULL, 0x4e4e484e48484e48ULL, 0x4e4e484e4e484851ULL,
    0x4e4e484e51514e48ULL, 0x4e4e4851514e484eULL, 0x4e4e4e48514e4848ULL,
    0x4e4e4e48514e4851ULL, 0x4e4e4e4e48485151ULL, 0x4e4e4e514848484eULL,
    0x4e4e4e514e4e4e48ULL, 0x4e4e514848484848ULL, 0x4e4e5148484e484eULL,
    0x4e4e5148484e514eULL, 0x4e4e51484e514e48ULL, 0x4e4e514e4e484848ULL,
    0x4e4e515148485148ULL, 0x4e51484848484e48ULL, 0x4e514848484e4848ULL,
    0x4e5148484e484848ULL, 0x4e5148484e515148ULL, 0x4e51484e48484848ULL,
    0x4e51484e4e4e4e4eULL, 0x4e514851484e5148ULL, 0x4e5148514e514848ULL,
    0x4e514e4848484848ULL, 0x4e514e4848484e4eULL, 0x4e514e4e484e4848ULL,
    0x4e514e4e484e4851ULL, 0x4e514e4e51484e48ULL, 0x4e5151484e484851ULL,
    0x5148484848484848ULL, 0x5148484848484851ULL, 0x5148484848485151ULL,
    0x514848484e48484eULL, 0x5148484851484851ULL, 0x5148484e48484e48ULL,
    0x5148484e484e5148ULL, 0x5148484e4e484848ULL, 0x51484851484e484eULL,
    0x51484e484848484eULL, 0x51484e4848484e48ULL, 0x51484e48484e4848ULL,
    0x51484e48484e4e4eULL, 0x51484e484e484848ULL, 0x51484e484e514848ULL,
    0x51484e4e48484848ULL, 0x51484e4e4e484e51ULL, 0x51484e4e514e4e48ULL,
    0x51484e514848514eULL, 0x51484e514e484848ULL, 0x51484e514e514848ULL,
    0x5148514848484851ULL, 0x5148514e48484e48ULL, 0x51485151484e484eULL,
    0x514e484848484e48ULL, 0x514e4848484e4848ULL, 0x514e484848514e48ULL,
    0x514e48484e484848ULL, 0x514e48485151484eULL, 0x514e484e484e4e51ULL,
    0x514e484e51484848ULL, 0x514e48514e484e4eULL, 0x514e4e4848484848ULL,
    0x514e4e4848514851ULL, 0x514e4e484e484e48ULL, 0x514e4e4e4e4e484eULL,
    0x514e51485148484eULL, 0x514e514e48514848ULL, 0x5151484848484851ULL,
    0x515148484e4e4848ULL, 0x5151484851484e4eULL, 0x5151484e4848514eULL,
    0x5151485148484848ULL, 0x51514e48484e5148ULL, 0x515151484e4e4848ULL,
    0x5151514e48484e48ULL,
};

/// Each IQ2 magnitude is exactly8,25 or43. Their F16 high bytes
/// are48,4e or51; the low bytes are00,40 or60. The sign stays in bit7.
/// Keep one byte per weight in LDS and reconstruct the original F16 bits.
__device__ __forceinline__ void Iq2HalfBytesToHalves(std::uint32_t high,
                                                     __half2 scale2,
                                                     __half2 bias2, __half2& lo,
                                                     __half2& hi) {
  const std::uint32_t selectors = high & 0x03030303U;
  const std::uint32_t low =
      __builtin_amdgcn_perm(0x00406000U, 0x00406000U, selectors);
  const std::uint32_t p0 = __builtin_amdgcn_perm(low, high, 0x01050004U);
  const std::uint32_t p1 = __builtin_amdgcn_perm(low, high, 0x03070206U);
  // These are the exact signed magnitude operands of the original half add.
  // Retain the same rounded scale, packed half FMA and zero bias.
  lo = __hfma2(__builtin_bit_cast(__half2, p0), scale2, bias2);
  hi = __hfma2(__builtin_bit_cast(__half2, p1), scale2, bias2);
}

template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kPacked = false, bool kScaled = false>
__launch_bounds__(256) __global__ void RoutedF16GEMMKernel(
    const void* __restrict__ w,
    const std::conditional_t<kType == WeightType::kQ2_K && !kScaled, float,
                             __half>* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float* __restrict__ swiglu_gate, float* __restrict__ out,
    __half* __restrict__ out_half, std::size_t m, std::size_t k,
    const void* __restrict__ w_up) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kQ2 = kType == WeightType::kQ2_K;
  constexpr bool kResidual = kQ2 && !kScaled;
  static_assert(!kScaled || (kQ2 && !kPacked && !kPair));
  constexpr bool kIQ2 = kType == WeightType::kIQ2_XXS;
  constexpr bool kSigned = kQ8 || kIQ2;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = (kSigned || kQ2) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = (kQ2 ? 4 : 1) * BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActPlaneBytes = BK * 4 * kActStride * 16;
  constexpr int kActBytes = (kResidual ? 2 : 1) * kActPlaneBytes;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  uint2 f_iq2_group[kWaveRowTiles];
  __half f_iq2_d[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];
  uint4 a_residual[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  using Activation = std::conditional_t<kResidual, float, __half>;
  const Activation* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // Every K stage consumes only the live 16-row fragments. Keep
    // zero padding inside the last live fragment; wholly dead fragments
    // have no LDS reader. Decide this once, outside the stage loop.
    const bool store_live =
        chunk < kActChunks &&
        (!(kIQ2 && kPair && kTokTiles > 1) || t < live_tok_tiles * 16);
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = store_live ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kIQ2) {
        const int sb32 = kb0 + f_c;
        const auto* block = f_ptr[u] + (sb32 / 8) * 66;
        // SPDX-License-Identifier: MIT
        // Keep only the original group/header live across current-stage WMMA.
        // No codebook/sign lookup or conversion waits on these loads here.
        __builtin_memcpy(&f_iq2_group[u], block + 2 + (sb32 % 8) * 8, 8);
        __builtin_memcpy(&f_iq2_d[u], block, 2);
      } else if constexpr (kQ2) {
        // Each Q2_K superblock stores 256 codes with independent affine
        // scales every 16 elements. The input's logical K may end halfway
        // through the last block; row storage remains padded to 256.
        const int sb32 = kb0 + f_c;
        const auto* blk = f_ptr[u] + ((sb32 / 8) * 84);
        const auto* codes = blk + 16 + ((sb32 % 8) / 4) * 32;
        __builtin_memcpy(&f_codes[u], codes, 16);
        __builtin_memcpy(&f_codes_hi[u], codes + 16, 16);
        __builtin_memcpy(&f_dm[u], blk + 80, 4);
        f_high[u] = blk[2 * (sb32 % 8)] |
                    (std::uint32_t(blk[2 * (sb32 % 8) + 1]) << 8U);
        const unsigned shift = 2U * unsigned(sb32 % 4);
        const auto unpack = [shift](uint4 v) {
          return make_uint4(
              (v.x >> shift) & 0x03030303U, (v.y >> shift) & 0x03030303U,
              (v.z >> shift) & 0x03030303U, (v.w >> shift) & 0x03030303U);
        };
        f_codes[u] = unpack(f_codes[u]);
        f_codes_hi[u] = unpack(f_codes_hi[u]);
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          f_codes[u] = group == 0   ? code_cache[u][0]
                       : group == 1 ? code_cache[u][1]
                       : group == 2 ? code_cache[u][2]
                                    : code_cache[u][3];
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if constexpr (kResidual && kPacked) {
        // Eight existing 32-bit slots hold (half high, scaled half residual).
        // Read each slot once; extracting halves replaces repeated conversion
        // of the same F32 activation in every output-row block.
        const auto* packed = reinterpret_cast<const uint4*>(
            a_src[i] != nullptr ? a_src[i] + kb0 * 32 : nullptr);
        const uint4 a = packed ? packed[0] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b = packed ? packed[1] : make_uint4(0u, 0u, 0u, 0u);
        const auto high = [](uint4 v) {
          return make_uint2((v.x & 0xFFFFU) | (v.y << 16U),
                            (v.z & 0xFFFFU) | (v.w << 16U));
        };
        const auto low = [](uint4 v) {
          return make_uint2((v.x >> 16U) | (v.y & 0xFFFF0000U),
                            (v.z >> 16U) | (v.w & 0xFFFF0000U));
        };
        const uint2 ah = high(a), bh = high(b), al = low(a), bl = low(b);
        a_data[i] = make_uint4(ah.x, ah.y, bh.x, bh.y);
        a_residual[i] = make_uint4(al.x, al.y, bl.x, bl.y);
      } else if constexpr (kResidual) {
        __half hi[8], lo[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const float value =
              a_src[i] != nullptr ? a_src[i][kb0 * 32 + v] : 0.0F;
          hi[v] = __float2half_rn(value);
          // Scale the residual to retain small/subnormal activations.
          lo[v] = __float2half_rn((value - __half2float(hi[v])) * 4096.0F);
        }
        __builtin_memcpy(&a_data[i], hi, 16);
        __builtin_memcpy(&a_residual[i], lo, 16);
      } else {
        a_data[i] = a_src[i] != nullptr
                        ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kIQ2) {
        const uint2 group = f_iq2_group[u];
        const __half d = f_iq2_d[u];
        // SPDX-License-Identifier: MIT
        // Each lane retains its original ten-byte prefetch and scale owner.
        // Four lanes transpose decode ownership: each writes one eight-value
        // slice for each peer's group, preserving every compact LDS byte.
        const int part = lane_id & 3;
#pragma unroll
        for (int owner = 0; owner < 4; ++owner) {
          const int peer_lane = (lane_id & ~3) + owner;
          const int peer_tid = (tid & ~3) + owner;
          const std::uint32_t indices = __shfl(group.x, peer_lane, 32);
          const std::uint32_t signs = __shfl(group.y, peer_lane, 32);
          const unsigned code = (indices >> (8 * part)) & 255U;
          const unsigned sign = (signs >> (7 * part)) & 127U;
          const uint2 magnitude =
              reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          const uint2 decoded =
              make_uint2(magnitude.x ^ (mask.x & 0x80808080U),
                         magnitude.y ^ (mask.y & 0x80808080U));
          const int peer_row = (peer_tid >> 1) + (u * 128);
          const int chunk = 2 * (peer_tid & 1) + (part >> 1);
          reinterpret_cast<uint2*>(
              s_codes + swizzle(peer_row, chunk))[part & 1] = decoded;
        }
        const float scale =
            __half2float(d) * float(2 * (group.y >> 28) + 1) * 0.125F;
        const std::uint32_t dm =
            __builtin_bit_cast(std::uint16_t, __float2half_rn(scale));
        scale_bias = f_live[u] ? dm : 0U;
      } else if constexpr (kSigned || kQ2) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ2) {
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
          const unsigned sm = (f_high[u] >> (8 * part)) & 0xFFU;
          const float d = f_live[u] ? __low2float(dm) * float(sm & 15U) : 0.0F;
          const float b =
              f_live[u] ? -__high2float(dm) * float(sm >> 4U) : 0.0F;
          // Keep the affine in F32. Rounding its coefficients separately
          // to F16 amplifies cancellation in small routed outputs.
          auto* affine = reinterpret_cast<float*>(s_scale) +
                         2 * (((2 * f_c + part) * BM) + row);
          affine[0] = d;
          affine[1] = b;
        }
      } else if constexpr (kSigned) {
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        const float mn = f_live[u] ? __high2float(dm) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kQ2)
        s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
        if constexpr (kResidual)
          s_act[kActPlaneBytes / 16 + a_slot[i]] = a_residual[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
  v8f acc_residual[kResidual ? kWaveRowTiles : 1][kResidual ? kTokTiles : 1];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      if constexpr (kResidual)
        acc_residual[u][j] = acc[u][j];
    }
  }

  const __half2 magic = __floats2half2_rn(kSigned ? -1152.0F : -1024.0F,
                                          kSigned ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kSigned && !kQ2) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        const __half2 sb =
            kQ2 ? __float2half2_rn(0.0F)
                : __builtin_bit_cast(__half2, s_scale[(kb * BM) + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
        if constexpr (kSigned || kQ2) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (kSigned && !kIQ2) ? words[i] ^ 0x80808080U : words[i];
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
        uint2 palette[kQ2 && (kPacked || kScaled) ? 2 : 1];
        if constexpr (kQ2 && (kPacked || kScaled)) {
          // A sixteen-element affine group has only four possible weights.
          // Preserve each F32 FMA and F16 rounding, then select its exact
          // half bits instead of repeating the affine for every element.
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + part) * BM) + row);
            const float d = affine[0], bias = affine[1];
            palette[part] = make_uint2(
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(0.0F, d, bias),
                                                     fmaf(1.0F, d, bias))),
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(2.0F, d, bias),
                                                     fmaf(3.0F, d, bias))));
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if constexpr (kQ2 && (kPacked || kScaled)) {
            const uint2 values = palette[i / 4];
            // Duplicate each two-bit code into the two byte selectors for
            // its half; perm indices 0..3 read the second source word.
            const auto lo =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x01010000U) << 1U) |
                0x01000100U;
            const auto hi =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x03030202U) << 1U) |
                0x01000100U;
            h[2 * i] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, lo));
            h[2 * i + 1] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, hi));
          } else if constexpr (kQ2) {
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + (i / 4)) * BM) + row);
            const float d = affine[0], bias = affine[1];
            h[2 * i] =
                __floats2half2_rn(fmaf(float(nib[i] & 3U), d, bias),
                                  fmaf(float((nib[i] >> 8U) & 3U), d, bias));
            h[2 * i + 1] =
                __floats2half2_rn(fmaf(float((nib[i] >> 16U) & 3U), d, bias),
                                  fmaf(float((nib[i] >> 24U) & 3U), d, bias));
          } else if constexpr (kIQ2) {
            Iq2HalfBytesToHalves(nib[i], scale2, bias2, h[2 * i], h[2 * i + 1]);
          } else {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
        if constexpr (kResidual) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            b[q] = frag[kActPlaneBytes / 16 + q * kActStride];
          __builtin_memcpy(&b_lo, &b[0], 32);
          __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            acc_residual[u][j] = Wmma(a_lo[u], b_lo, acc_residual[u][j]);
            acc_residual[u][j] = Wmma(a_hi[u], b_hi, acc_residual[u][j]);
          }
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kResidual) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u)
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j)
        acc[u][j] += acc_residual[u][j] * (1.0F / 4096.0F);
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows && r_block + r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
            float wide_values[2];
            std::uint32_t packed_values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float product = base[idx + v + 4 * plane] * base[idx + v];
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(base[idx + v]);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
              if constexpr (kIQ2 && kPacked) {
                const __half residual = __float2half_rn(
                    (value - __half2float(values[v])) * 4096.0F);
                packed_values[v] = __builtin_bit_cast(
                    std::uint32_t, __halves2half2(values[v], residual));
              } else if constexpr (kIQ2) {
                wide_values[v] = value;
              }
            }
            const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
            if constexpr (kIQ2 && kPacked) {
              auto* packed_out = reinterpret_cast<std::uint32_t*>(out);
              if (m % 2 == 0 && r_block + r + 1 < m_i)
                *reinterpret_cast<uint2*>(packed_out + offset) =
                    make_uint2(packed_values[0], packed_values[1]);
              else {
                packed_out[offset] = packed_values[0];
                if (r_block + r + 1 < m_i)
                  packed_out[offset + 1] = packed_values[1];
              }
            } else if constexpr (kIQ2) {
              if (m % 2 == 0 && r_block + r + 1 < m_i)
                *reinterpret_cast<float2*>(out + offset) =
                    make_float2(wide_values[0], wide_values[1]);
              else {
                out[offset] = wide_values[0];
                if (r_block + r + 1 < m_i)
                  out[offset + 1] = wide_values[1];
              }
            } else if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              if constexpr (kScaled)
                out[o] = v * static_cast<const float*>(w_up)[dst];
              else
                out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}


// SPDX-License-Identifier: MIT
// Official-Gufo-derived fixed geometry; original arithmetic unchanged.
template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kPacked = false, bool kScaled = false
#if defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
         , bool kHalfWaveDecode = false
#endif
         >
__launch_bounds__(256) __global__ void RoutedIq2FixedBoundsKernel(
    const void* __restrict__ w,
    const std::conditional_t<kType == WeightType::kQ2_K && !kScaled, float,
                             __half>* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float* __restrict__ swiglu_gate, float* __restrict__ out,
    __half* __restrict__ out_half, std::size_t input_m, std::size_t input_k,
    const void* __restrict__ w_up) {
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
  // Keep the qualified generic entry's ABI. Extra experiment parameters
  // belong to isolated instances, including the admitted direct-commit body.
  constexpr bool kHalfWaveDecode = false;
#endif
  static_assert(kType == WeightType::kIQ2_XXS && kPair && !kPacked && !kScaled);
  static_assert(BM == 128 && (BN == 64 || BN == 128) && BK == 2);
  static_assert(!kHalfWaveDecode || BN == 128);
  // Only the guarded 640x2560 launcher may enter this private body.
  constexpr std::size_t m = 640, k = 2560;
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kQ2 = kType == WeightType::kQ2_K;
  constexpr bool kResidual = kQ2 && !kScaled;
  static_assert(!kScaled || (kQ2 && !kPacked && !kPair));
  constexpr bool kIQ2 = kType == WeightType::kIQ2_XXS;
  constexpr bool kSigned = kQ8 || kIQ2;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = (kSigned || kQ2) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = (kQ2 ? 4 : 1) * BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActPlaneBytes = BK * 4 * kActStride * 16;
  constexpr int kActBytes = (kResidual ? 2 : 1) * kActPlaneBytes;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = true;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  uint2 f_iq2_group[kWaveRowTiles];
  __half f_iq2_d[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];
  uint4 a_residual[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  using Activation = std::conditional_t<kResidual, float, __half>;
  const Activation* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // Every K stage consumes only the live 16-row fragments. Keep
    // zero padding inside the last live fragment; wholly dead fragments
    // have no LDS reader. Decide this once, outside the stage loop.
    const bool store_live =
        chunk < kActChunks &&
        (!(kIQ2 && kPair && kTokTiles > 1) || t < live_tok_tiles * 16);
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = store_live ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kIQ2) {
        const int sb32 = kb0 + f_c;
        const auto* block = f_ptr[u] + (sb32 / 8) * 66;
        // SPDX-License-Identifier: MIT
        // Keep only the original group/header live across current-stage WMMA.
        // No codebook/sign lookup or conversion waits on these loads here.
        __builtin_memcpy(&f_iq2_group[u], block + 2 + (sb32 % 8) * 8, 8);
        __builtin_memcpy(&f_iq2_d[u], block, 2);
      } else if constexpr (kQ2) {
        // Each Q2_K superblock stores 256 codes with independent affine
        // scales every 16 elements. The input's logical K may end halfway
        // through the last block; row storage remains padded to 256.
        const int sb32 = kb0 + f_c;
        const auto* blk = f_ptr[u] + ((sb32 / 8) * 84);
        const auto* codes = blk + 16 + ((sb32 % 8) / 4) * 32;
        __builtin_memcpy(&f_codes[u], codes, 16);
        __builtin_memcpy(&f_codes_hi[u], codes + 16, 16);
        __builtin_memcpy(&f_dm[u], blk + 80, 4);
        f_high[u] = blk[2 * (sb32 % 8)] |
                    (std::uint32_t(blk[2 * (sb32 % 8) + 1]) << 8U);
        const unsigned shift = 2U * unsigned(sb32 % 4);
        const auto unpack = [shift](uint4 v) {
          return make_uint4(
              (v.x >> shift) & 0x03030303U, (v.y >> shift) & 0x03030303U,
              (v.z >> shift) & 0x03030303U, (v.w >> shift) & 0x03030303U);
        };
        f_codes[u] = unpack(f_codes[u]);
        f_codes_hi[u] = unpack(f_codes_hi[u]);
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          f_codes[u] = group == 0   ? code_cache[u][0]
                       : group == 1 ? code_cache[u][1]
                       : group == 2 ? code_cache[u][2]
                                    : code_cache[u][3];
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if constexpr (kResidual && kPacked) {
        // Eight existing 32-bit slots hold (half high, scaled half residual).
        // Read each slot once; extracting halves replaces repeated conversion
        // of the same F32 activation in every output-row block.
        const auto* packed = reinterpret_cast<const uint4*>(
            a_src[i] != nullptr ? a_src[i] + kb0 * 32 : nullptr);
        const uint4 a = packed ? packed[0] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b = packed ? packed[1] : make_uint4(0u, 0u, 0u, 0u);
        const auto high = [](uint4 v) {
          return make_uint2((v.x & 0xFFFFU) | (v.y << 16U),
                            (v.z & 0xFFFFU) | (v.w << 16U));
        };
        const auto low = [](uint4 v) {
          return make_uint2((v.x >> 16U) | (v.y & 0xFFFF0000U),
                            (v.z >> 16U) | (v.w & 0xFFFF0000U));
        };
        const uint2 ah = high(a), bh = high(b), al = low(a), bl = low(b);
        a_data[i] = make_uint4(ah.x, ah.y, bh.x, bh.y);
        a_residual[i] = make_uint4(al.x, al.y, bl.x, bl.y);
      } else if constexpr (kResidual) {
        __half hi[8], lo[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const float value =
              a_src[i] != nullptr ? a_src[i][kb0 * 32 + v] : 0.0F;
          hi[v] = __float2half_rn(value);
          // Scale the residual to retain small/subnormal activations.
          lo[v] = __float2half_rn((value - __half2float(hi[v])) * 4096.0F);
        }
        __builtin_memcpy(&a_data[i], hi, 16);
        __builtin_memcpy(&a_residual[i], lo, 16);
      } else {
        a_data[i] = a_src[i] != nullptr
                        ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kIQ2) {
        const uint2 group = f_iq2_group[u];
        const __half d = f_iq2_d[u];
#if defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
        // Original group ownership, same compact high-byte LDS representation.
        // This retained historical delivery alternative is qualified separately
        // on the actual fixed-bounds entry; it changes neither K16 arithmetic
        // nor the original ten-byte prefetch and half-rounded scale boundary.
        uint2 signed_codes[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
          const unsigned code = (group.x >> (8 * part)) & 255U;
          const unsigned sign = (group.y >> (7 * part)) & 127U;
          const uint2 magnitude =
              reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          signed_codes[part] = make_uint2(
              magnitude.x ^ (mask.x & 0x80808080U),
              magnitude.y ^ (mask.y & 0x80808080U));
        }
        s_codes[swizzle(row, 2 * f_c)] =
            make_uint4(signed_codes[0].x, signed_codes[0].y,
                       signed_codes[1].x, signed_codes[1].y);
        s_codes[swizzle(row, 2 * f_c + 1)] =
            make_uint4(signed_codes[2].x, signed_codes[2].y,
                       signed_codes[3].x, signed_codes[3].y);
#else
        // SPDX-License-Identifier: MIT
        // Each lane retains its original ten-byte prefetch and scale owner.
        // Four lanes transpose decode ownership: each writes one eight-value
        // slice for each peer's group, preserving every compact LDS byte.
        const int part = lane_id & 3;
#pragma unroll
        for (int owner = 0; owner < 4; ++owner) {
          const int peer_lane = (lane_id & ~3) + owner;
          const int peer_tid = (tid & ~3) + owner;
          const std::uint32_t indices = __shfl(group.x, peer_lane, 32);
          const std::uint32_t signs = __shfl(group.y, peer_lane, 32);
          const unsigned code = (indices >> (8 * part)) & 255U;
          const unsigned sign = (signs >> (7 * part)) & 127U;
          const uint2 magnitude =
              reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          const uint2 decoded =
              make_uint2(magnitude.x ^ (mask.x & 0x80808080U),
                         magnitude.y ^ (mask.y & 0x80808080U));
          const int peer_row = (peer_tid >> 1) + (u * 128);
          const int chunk = 2 * (peer_tid & 1) + (part >> 1);
          reinterpret_cast<uint2*>(
              s_codes + swizzle(peer_row, chunk))[part & 1] = decoded;
        }
#endif
        const float scale =
            __half2float(d) * float(2 * (group.y >> 28) + 1) * 0.125F;
        const std::uint32_t dm =
            __builtin_bit_cast(std::uint16_t, __float2half_rn(scale));
        scale_bias = f_live[u] ? dm : 0U;
      } else if constexpr (kSigned || kQ2) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ2) {
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
          const unsigned sm = (f_high[u] >> (8 * part)) & 0xFFU;
          const float d = f_live[u] ? __low2float(dm) * float(sm & 15U) : 0.0F;
          const float b =
              f_live[u] ? -__high2float(dm) * float(sm >> 4U) : 0.0F;
          // Keep the affine in F32. Rounding its coefficients separately
          // to F16 amplifies cancellation in small routed outputs.
          auto* affine = reinterpret_cast<float*>(s_scale) +
                         2 * (((2 * f_c + part) * BM) + row);
          affine[0] = d;
          affine[1] = b;
        }
      } else if constexpr (kSigned) {
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        const float mn = f_live[u] ? __high2float(dm) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kQ2)
        s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
        if constexpr (kResidual)
          s_act[kActPlaneBytes / 16 + a_slot[i]] = a_residual[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
  v8f acc_residual[kResidual ? kWaveRowTiles : 1][kResidual ? kTokTiles : 1];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      if constexpr (kResidual)
        acc_residual[u][j] = acc[u][j];
    }
  }

  const __half2 magic = __floats2half2_rn(kSigned ? -1152.0F : -1024.0F,
                                          kSigned ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kSigned && !kQ2) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        if constexpr (kHalfWaveDecode) {
          // Paired half-waves address the same weight row. Reconstruct each
          // K16 operand only once, then exchange its already-rounded bits.
          // Compact LDS bytes,scale boundary and WMMA K order stay original.
          const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * BM + row]);
          const __half2 scale2 = __low2half2(sb), bias2 = __high2half2(sb);
          const uint4 raw_half = s_codes[swizzle(row, 2 * kb + half_id)];
          const std::uint32_t words[4] = {raw_half.x, raw_half.y, raw_half.z, raw_half.w};
          __half2 h[8];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            Iq2HalfBytesToHalves(words[i], scale2, bias2, h[2 * i], h[2 * i + 1]);
          std::uint32_t lo[8], hi[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const auto own = __builtin_bit_cast(std::uint32_t, h[i]);
            const auto peer = __builtin_amdgcn_permlanex16(
                own, own, 0x76543210U, 0xFEDCBA98U, false, false);
            lo[i] = half_id == 0 ? own : peer;
            hi[i] = half_id == 0 ? peer : own;
          }
          __builtin_memcpy(&a_lo[u], lo, 32);
          __builtin_memcpy(&a_hi[u], hi, 32);
        } else {
        const __half2 sb =
            kQ2 ? __float2half2_rn(0.0F)
                : __builtin_bit_cast(__half2, s_scale[(kb * BM) + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
        if constexpr (kSigned || kQ2) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (kSigned && !kIQ2) ? words[i] ^ 0x80808080U : words[i];
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
        uint2 palette[kQ2 && (kPacked || kScaled) ? 2 : 1];
        if constexpr (kQ2 && (kPacked || kScaled)) {
          // A sixteen-element affine group has only four possible weights.
          // Preserve each F32 FMA and F16 rounding, then select its exact
          // half bits instead of repeating the affine for every element.
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + part) * BM) + row);
            const float d = affine[0], bias = affine[1];
            palette[part] = make_uint2(
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(0.0F, d, bias),
                                                     fmaf(1.0F, d, bias))),
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(2.0F, d, bias),
                                                     fmaf(3.0F, d, bias))));
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if constexpr (kQ2 && (kPacked || kScaled)) {
            const uint2 values = palette[i / 4];
            // Duplicate each two-bit code into the two byte selectors for
            // its half; perm indices 0..3 read the second source word.
            const auto lo =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x01010000U) << 1U) |
                0x01000100U;
            const auto hi =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x03030202U) << 1U) |
                0x01000100U;
            h[2 * i] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, lo));
            h[2 * i + 1] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, hi));
          } else if constexpr (kQ2) {
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + (i / 4)) * BM) + row);
            const float d = affine[0], bias = affine[1];
            h[2 * i] =
                __floats2half2_rn(fmaf(float(nib[i] & 3U), d, bias),
                                  fmaf(float((nib[i] >> 8U) & 3U), d, bias));
            h[2 * i + 1] =
                __floats2half2_rn(fmaf(float((nib[i] >> 16U) & 3U), d, bias),
                                  fmaf(float((nib[i] >> 24U) & 3U), d, bias));
          } else if constexpr (kIQ2) {
            Iq2HalfBytesToHalves(nib[i], scale2, bias2, h[2 * i], h[2 * i + 1]);
          } else {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
        if constexpr (kResidual) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            b[q] = frag[kActPlaneBytes / 16 + q * kActStride];
          __builtin_memcpy(&b_lo, &b[0], 32);
          __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            acc_residual[u][j] = Wmma(a_lo[u], b_lo, acc_residual[u][j]);
            acc_residual[u][j] = Wmma(a_hi[u], b_hi, acc_residual[u][j]);
          }
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kResidual) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u)
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j)
        acc[u][j] += acc_residual[u][j] * (1.0F / 4096.0F);
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#if defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
      // Private exact-shape probe only. Bounds and tile descriptors are CTA-
      // uniform, so every thread skips the same wholly dead 16-token tile.
      // The final compute-stage barrier and both barriers of every live
      // epilogue tile remain. No lane in a dead tile has a valid output.
      if (j >= live_tok_tiles)
        continue;
#endif
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
            float wide_values[2];
            std::uint32_t packed_values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float product = base[idx + v + 4 * plane] * base[idx + v];
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(base[idx + v]);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
              if constexpr (kIQ2 && kPacked) {
                const __half residual = __float2half_rn(
                    (value - __half2float(values[v])) * 4096.0F);
                packed_values[v] = __builtin_bit_cast(
                    std::uint32_t, __halves2half2(values[v], residual));
              } else if constexpr (kIQ2) {
                wide_values[v] = value;
              }
            }
            const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
            if constexpr (kIQ2 && kPacked) {
              auto* packed_out = reinterpret_cast<std::uint32_t*>(out);
              if (m % 2 == 0 && r_block + r + 1 < m_i)
                *reinterpret_cast<uint2*>(packed_out + offset) =
                    make_uint2(packed_values[0], packed_values[1]);
              else {
                packed_out[offset] = packed_values[0];
                if (r_block + r + 1 < m_i)
                  packed_out[offset + 1] = packed_values[1];
              }
            } else if constexpr (kIQ2) {
              *reinterpret_cast<float2*>(out + offset) =
                  make_float2(wide_values[0], wide_values[1]);
            } else if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              if constexpr (kScaled)
                out[o] = v * static_cast<const float*>(w_up)[dst];
              else
                out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}


/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}


// SPDX-License-Identifier: MIT
#endif // Header-defined common kernels; templates remain usable independently.

// Isolated experiment derived from the retained official Gufo provider.
// Encoded weights and ordered F32 arithmetic stay intact; the down
// result is explicitly rounded to F16 before the original combine.
// Existing F32 specializations remain available as literal controls.

template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kPacked = false, bool kScaled = false, bool kWmmaBanks = false
#if defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
         , bool kPairedCodeLoad = false, bool kLiveActStores = false,
         bool kTemporalCodeReuse = false
#endif
         >
__launch_bounds__(256) __global__ void RoutedQ2HalfStorageKernel(
    const void* __restrict__ w,
    const std::conditional_t<kType == WeightType::kQ2_K && !kScaled, float,
                             __half>* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
#if defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC
    const std::int32_t* __restrict__ rows_out,
    __half* __restrict__ output_half, const float* __restrict__ inverse) {
  constexpr std::size_t m = 2560, k = 640;
  const std::int32_t* const rows_in = rows_out;
  const float* const swiglu_gate = nullptr;
  __half* const out_half = nullptr;
  float* const out = reinterpret_cast<float*>(output_half);
  const void* const w_up = inverse;
#else
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float* __restrict__ swiglu_gate, float* __restrict__ out,
    __half* __restrict__ out_half, std::size_t m, std::size_t k,
    const void* __restrict__ w_up) {
#endif
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
  constexpr bool kPairedCodeLoad = false;
  constexpr bool kLiveActStores = false;
  constexpr bool kTemporalCodeReuse = false;
#endif
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2 || BK == 4, "Q2 stages contain two or four K32 blocks");
  constexpr int kStagePairs = BK / 2;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kQ2 = kType == WeightType::kQ2_K;
  static_assert(kQ2 && kScaled && !kPair && !kPacked);
  static_assert(!kWmmaBanks || (BM == 128 && BN == 48 && BK == 2));
  static_assert(!kPairedCodeLoad || (BM == 128 && BN == 48 && BK == 2));
  static_assert(!kLiveActStores || (!kPairedCodeLoad && BM == 128 && BN == 48 && BK == 2));
  static_assert(!kTemporalCodeReuse ||
                (!kPairedCodeLoad && !kLiveActStores && !kWmmaBanks &&
                 BM == 128 && BN == 48 && BK == 2));
#if defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC
  static_assert(BM == 128 && BN == 48 && BK == 2 &&
                !kPairedCodeLoad && !kLiveActStores && !kWmmaBanks &&
                !kTemporalCodeReuse, "One private palette-owner axis only");
#endif
#if defined(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC
#if defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC
#error "Fixed runtime surface must retain the native palette construction"
#endif
  static_assert(BM == 128 && BN == 48 && BK == 2 &&
                !kPairedCodeLoad && !kLiveActStores && !kWmmaBanks &&
                !kTemporalCodeReuse, "One private parameter-surface axis only");
#endif
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
  static_assert(BM == 128 && BN == 48 && BK == 2 && kQ2 && kScaled &&
                !kPair && !kPacked && !kWmmaBanks && !kPairedCodeLoad &&
                !kLiveActStores && !kTemporalCodeReuse,
                "One private compact-code stage axis only");
#endif
#if defined(LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) && LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC
  static_assert(BM == 128 && BN == 48 && BK == 2 && kQ2 && kScaled &&
                !kPair && !kPacked && !kWmmaBanks && !kPairedCodeLoad &&
                !kLiveActStores && !kTemporalCodeReuse,
                "One private original-byte global-panel axis only");
#endif
  constexpr bool kResidual = kQ2 && !kScaled;
  static_assert(!kScaled || (kQ2 && !kPacked && !kPair));
  constexpr bool kIQ2 = kType == WeightType::kIQ2_XXS;
  constexpr bool kSigned = kQ8 || kIQ2;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = (kSigned || kQ2) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
  constexpr int kCodeBytes = BM * 2 * 16;
#else
  constexpr int kCodeBytes = BM * kChunks * 16;
#endif
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = (kQ2 ? 4 : 1) * BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActPlaneBytes = BK * 4 * kActStride * 16;
  constexpr int kActBytes = (kResidual ? 2 : 1) * kActPlaneBytes;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  uint2 f_iq2_group[kWaveRowTiles];
  __half f_iq2_d[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  // Keep the literal BK2 transport. BK4 has twice the K panel, including
  // the third producer slot needed by the reached BN48 specialization.
  constexpr int kActFetch = BK == 2 ? (BN <= 64 ? 2 : 4)
                                    : (BN * BK * 4 + 255) / 256;
  uint4 q2_codes[kStagePairs][kWaveRowTiles];
  uint4 q2_codes_hi[kStagePairs][kWaveRowTiles];
  std::uint32_t q2_dm[kStagePairs][kWaveRowTiles];
  std::uint32_t q2_high[kStagePairs][kWaveRowTiles];
  // Private Q2 transport experiment: two consecutive BK2 stages select
  // different two-bit planes of the same32 raw bytes. Retain only those
  // bytes, independently in each original fetch lane. No inter-lane exchange,
  // coefficient caching, extra LDS/barrier or numerical change.
  uint4 q2_raw_cache[kTemporalCodeReuse ? kWaveRowTiles : 1][2];
#if defined(LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC
  static_assert(kQ2 && kScaled && !kPair && !kPacked && BM == 128 && BN == 48 && BK == 2 &&
                !kWmmaBanks && !kPairedCodeLoad && !kLiveActStores && !kTemporalCodeReuse,
                "One private original-code address/transport axis only");
#if LIE_QWEN_Q2_CODE_ADDRESS_MODE == 2
  const auto q2_code_resource = lie_q2_code_resource(w_expert);
#endif
#endif
  uint4 a_data[kActFetch];
  uint4 a_residual[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  using Activation = std::conditional_t<kResidual, float, __half>;
  const Activation* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // Every K stage consumes only the live 16-row fragments. Keep
    // zero padding inside the last live fragment; wholly dead fragments
    // have no LDS reader. Decide this once, outside the stage loop.
    const bool store_live =
        chunk < kActChunks &&
        (!(kIQ2 && kPair && kTokTiles > 1) || t < live_tok_tiles * 16) &&
        // Every live16token WMMA fragment still needs its zero-padded
        // quarters. Suppress only complete fragments with no reader.
        (!kLiveActStores || t < live_tok_tiles * 16);
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = store_live ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
    return int(::lie_q2_compact_code_slot(unsigned(row), unsigned(c)));
#else
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
#endif
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kIQ2) {
        const int sb32 = kb0 + f_c;
        const auto* block = f_ptr[u] + (sb32 / 8) * 66;
        // SPDX-License-Identifier: MIT
        // Keep only the original group/header live across current-stage WMMA.
        // No codebook/sign lookup or conversion waits on these loads here.
        __builtin_memcpy(&f_iq2_group[u], block + 2 + (sb32 % 8) * 8, 8);
        __builtin_memcpy(&f_iq2_d[u], block, 2);
      } else if constexpr (kQ2) {
        // Each Q2_K superblock stores 256 codes with independent affine
        // scales every 16 elements. The input's logical K may end halfway
        // through the last block; row storage remains padded to 256.
#pragma unroll
        for (int pair = 0; pair < kStagePairs; ++pair) {
          const int sb32 = kb0 + 2 * pair + f_c;
#if defined(LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC) && LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC
          const unsigned weight_row = unsigned(r_block) + unsigned(tid >> 1);
          // Only source addresses change. The exact original raw words,
          // affine construction, shifts, LDS, WMMA and epilogue stay below.
          __builtin_memcpy(&q2_codes[pair][u],w_expert +
              lie_q2_weight_panel_code(weight_row,unsigned(sb32),0),16);
          __builtin_memcpy(&q2_codes_hi[pair][u],w_expert +
              lie_q2_weight_panel_code(weight_row,unsigned(sb32),1),16);
          __builtin_memcpy(&q2_dm[pair][u],w_expert +
              lie_q2_weight_panel_dm(weight_row,unsigned(sb32)),4);
          const auto* packed_scale = w_expert +
              lie_q2_weight_panel_scale(weight_row,unsigned(sb32));
          q2_high[pair][u] = packed_scale[0] | (std::uint32_t(packed_scale[1]) << 8U);
#else
          const auto* blk = f_ptr[u] + ((sb32 / 8) * 84);
          const auto* codes = blk + 16 + ((sb32 % 8) / 4) * 32;
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
          // Adjacent producers own disjoint raw halves. Publish before the
          // original barrier;no inter-lane register exchange or new buffer.
          __builtin_memcpy(&q2_codes[pair][u], codes + 16 * f_c, 16);
#elif defined(LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC) && LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC
          const auto source_row = static_cast<std::uint32_t>(f_live[u] ?
              r_block + (tid >> 1) + u * 128 : m_i - 1);
          const auto code_offset = lie_q2_code_offset(source_row,
              static_cast<std::uint32_t>(sb32), 0);
#if LIE_QWEN_Q2_CODE_ADDRESS_MODE == 1
          // Generality-matched global-address control for the same offset.
          __builtin_memcpy(&q2_codes[pair][u], w_expert + code_offset, 16);
          __builtin_memcpy(&q2_codes_hi[pair][u], w_expert + code_offset + 16, 16);
#else
          // A four-byte-aligned original Q2 source is sufficient; no weight
          // repacking, new mirror, early unpack or changed affine follows.
          q2_codes[pair][u] = lie_q2_code_buffer128(q2_code_resource, code_offset);
          q2_codes_hi[pair][u] = lie_q2_code_buffer128(q2_code_resource, code_offset + 16);
#endif
#else
          if constexpr (kTemporalCodeReuse) {
            if ((kb0 & 3) == 0) {
              __builtin_memcpy(&q2_raw_cache[u][0], codes, 16);
              __builtin_memcpy(&q2_raw_cache[u][1], codes + 16, 16);
            }
            q2_codes[pair][u] = q2_raw_cache[u][0];
            q2_codes_hi[pair][u] = q2_raw_cache[u][1];
          } else if constexpr (kPairedCodeLoad) {
            // The two adjacent fetch lanes own the same output row and raw
            // 32-byte code group, but later use different two-bit shifts.
            // Fetch disjoint halves, then exchange them before either shift.
            // Every lane participates, including padded output rows; f_ptr
            // already redirects those rows to the same last valid row.
            uint4 own;
            __builtin_memcpy(&own, codes + 16 * f_c, 16);
            // Adjacent pairs are inside each four-lane quad. A literal
            // DPP quad permutation [1,0,3,2] avoids the general shuffle's
            // LDS permute pipe; all rows and bank masks participate.
            const uint4 peer = make_uint4(
                __builtin_amdgcn_mov_dpp(own.x, 0xB1, 0xF, 0xF, false),
                __builtin_amdgcn_mov_dpp(own.y, 0xB1, 0xF, 0xF, false),
                __builtin_amdgcn_mov_dpp(own.z, 0xB1, 0xF, 0xF, false),
                __builtin_amdgcn_mov_dpp(own.w, 0xB1, 0xF, 0xF, false));
            q2_codes[pair][u] = f_c ? peer : own;
            q2_codes_hi[pair][u] = f_c ? own : peer;
          } else {
            __builtin_memcpy(&q2_codes[pair][u], codes, 16);
            __builtin_memcpy(&q2_codes_hi[pair][u], codes + 16, 16);
          }
#endif
          __builtin_memcpy(&q2_dm[pair][u], blk + 80, 4);
          q2_high[pair][u] = blk[2 * (sb32 % 8)] |
                      (std::uint32_t(blk[2 * (sb32 % 8) + 1]) << 8U);
#endif
#if !(defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC)
          const unsigned shift = 2U * unsigned(sb32 % 4);
          const auto unpack = [shift](uint4 v) {
            return make_uint4(
                (v.x >> shift) & 0x03030303U, (v.y >> shift) & 0x03030303U,
                (v.z >> shift) & 0x03030303U, (v.w >> shift) & 0x03030303U);
          };
          q2_codes[pair][u] = unpack(q2_codes[pair][u]);
          q2_codes_hi[pair][u] = unpack(q2_codes_hi[pair][u]);
#endif
        }
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          f_codes[u] = group == 0   ? code_cache[u][0]
                       : group == 1 ? code_cache[u][1]
                       : group == 2 ? code_cache[u][2]
                                    : code_cache[u][3];
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if constexpr (kResidual && kPacked) {
        // Eight existing 32-bit slots hold (half high, scaled half residual).
        // Read each slot once; extracting halves replaces repeated conversion
        // of the same F32 activation in every output-row block.
        const auto* packed = reinterpret_cast<const uint4*>(
            a_src[i] != nullptr ? a_src[i] + kb0 * 32 : nullptr);
        const uint4 a = packed ? packed[0] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b = packed ? packed[1] : make_uint4(0u, 0u, 0u, 0u);
        const auto high = [](uint4 v) {
          return make_uint2((v.x & 0xFFFFU) | (v.y << 16U),
                            (v.z & 0xFFFFU) | (v.w << 16U));
        };
        const auto low = [](uint4 v) {
          return make_uint2((v.x >> 16U) | (v.y & 0xFFFF0000U),
                            (v.z >> 16U) | (v.w & 0xFFFF0000U));
        };
        const uint2 ah = high(a), bh = high(b), al = low(a), bl = low(b);
        a_data[i] = make_uint4(ah.x, ah.y, bh.x, bh.y);
        a_residual[i] = make_uint4(al.x, al.y, bl.x, bl.y);
      } else if constexpr (kResidual) {
        __half hi[8], lo[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
          const float value =
              a_src[i] != nullptr ? a_src[i][kb0 * 32 + v] : 0.0F;
          hi[v] = __float2half_rn(value);
          // Scale the residual to retain small/subnormal activations.
          lo[v] = __float2half_rn((value - __half2float(hi[v])) * 4096.0F);
        }
        __builtin_memcpy(&a_data[i], hi, 16);
        __builtin_memcpy(&a_residual[i], lo, 16);
      } else {
        a_data[i] = a_src[i] != nullptr
                        ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kIQ2) {
        const uint2 group = f_iq2_group[u];
        const __half d = f_iq2_d[u];
        // SPDX-License-Identifier: MIT
        // Each lane retains its original ten-byte prefetch and scale owner.
        // Four lanes transpose decode ownership: each writes one eight-value
        // slice for each peer's group, preserving every compact LDS byte.
        const int part = lane_id & 3;
#pragma unroll
        for (int owner = 0; owner < 4; ++owner) {
          const int peer_lane = (lane_id & ~3) + owner;
          const int peer_tid = (tid & ~3) + owner;
          const std::uint32_t indices = __shfl(group.x, peer_lane, 32);
          const std::uint32_t signs = __shfl(group.y, peer_lane, 32);
          const unsigned code = (indices >> (8 * part)) & 255U;
          const unsigned sign = (signs >> (7 * part)) & 127U;
          const uint2 magnitude =
              reinterpret_cast<const uint2*>(kIq2HalfHighGrid)[code];
          const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          const uint2 decoded =
              make_uint2(magnitude.x ^ (mask.x & 0x80808080U),
                         magnitude.y ^ (mask.y & 0x80808080U));
          const int peer_row = (peer_tid >> 1) + (u * 128);
          const int chunk = 2 * (peer_tid & 1) + (part >> 1);
          reinterpret_cast<uint2*>(
              s_codes + swizzle(peer_row, chunk))[part & 1] = decoded;
        }
        const float scale =
            __half2float(d) * float(2 * (group.y >> 28) + 1) * 0.125F;
        const std::uint32_t dm =
            __builtin_bit_cast(std::uint16_t, __float2half_rn(scale));
        scale_bias = f_live[u] ? dm : 0U;
      } else if constexpr (kQ2) {
#pragma unroll
        for (int pair = 0; pair < kStagePairs; ++pair) {
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
          s_codes[swizzle(row, f_c)] = q2_codes[pair][u];
#else
          const int column = 2 * pair + f_c;
          s_codes[swizzle(row, 2 * column)] = q2_codes[pair][u];
          s_codes[swizzle(row, 2 * column + 1)] = q2_codes_hi[pair][u];
#endif
        }
      } else if constexpr (kSigned) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ2) {
#pragma unroll
        for (int pair = 0; pair < kStagePairs; ++pair) {
          const __half2 dm = __builtin_bit_cast(__half2, q2_dm[pair][u]);
#pragma unroll
          for (int part = 0; part < 2; ++part) {
            const unsigned sm = (q2_high[pair][u] >> (8 * part)) & 0xFFU;
            const float d = f_live[u] ? __low2float(dm) * float(sm & 15U) : 0.0F;
            const float b =
                f_live[u] ? -__high2float(dm) * float(sm >> 4U) : 0.0F;
            // Keep the affine in F32. Rounding its coefficients separately
            // to F16 amplifies cancellation in small routed outputs.
            auto* affine = reinterpret_cast<float*>(s_scale) +
                           2 * (((2 * (2 * pair + f_c) + part) * BM) + row);
#if defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC
            // The native LDS publication rounds both coefficients to F32
            // before consumer FMAs. Retain that boundary in registers before
            // publishing the four already-rounded half values, in the same
            // eight-byte slot. No coefficient is independently narrowed.
            float exact_d = d, exact_b = b;
            asm volatile("" : "+v"(exact_d), "+v"(exact_b));
            reinterpret_cast<uint2*>(s_scale)[
                lie_q2_palette_producer_slot(static_cast<unsigned>(tid), part)] =
                q2_palette_stage::Rounded(exact_d, exact_b);
#else
            affine[0] = d;
            affine[1] = b;
#endif
          }
        }
      } else if constexpr (kSigned) {
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        const float mn = f_live[u] ? __high2float(dm) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kQ2)
        s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
        if constexpr (kResidual)
          s_act[kActPlaneBytes / 16 + a_slot[i]] = a_residual[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
  v8f acc_residual[kResidual ? kWaveRowTiles : 1][kResidual ? kTokTiles : 1];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
      if constexpr (kResidual)
        acc_residual[u][j] = acc[u][j];
    }
  }

  const __half2 magic = __floats2half2_rn(kSigned ? -1152.0F : -1024.0F,
                                          kSigned ? -1152.0F : -1024.0F);
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
  const auto compute_stage = [&](int stage_kb) {
#else
  const auto compute_stage = [&]() {
#endif
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kSigned && !kQ2) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#if defined(LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC) && LIE_QWEN_Q2_HALF_FRAGMENT_DIAGNOSTIC
        static_assert(BM == 128 && BN == 48 && BK == 2 && kQ2 && kScaled &&
                      !kPair && !kPacked && !kWmmaBanks &&
                      !kPairedCodeLoad && !kLiveActStores);
        q2_half_fragment::Decode(
            s_codes[swizzle(row, 2 * kb + half_id)],
            reinterpret_cast<const float*>(s_scale) +
                2 * (((2 * kb + half_id) * BM) + row),
            half_id, a_lo[u], a_hi[u]);
#else
        const __half2 sb =
            kQ2 ? __float2half2_rn(0.0F)
                : __builtin_bit_cast(__half2, s_scale[(kb * BM) + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
        if constexpr (kSigned || kQ2) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
          const uint4 c0 = s_codes[swizzle(row, 0)];
          const uint4 c1 = s_codes[swizzle(row, 1)];
#else
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
#endif
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
            nib[i] = ::lie_q2_compact_code_word(words[i],unsigned(stage_kb),unsigned(kb));
#else
            nib[i] = (kSigned && !kIQ2) ? words[i] ^ 0x80808080U : words[i];
#endif
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        __half2 h[16];
        uint2 palette[kQ2 && (kPacked || kScaled) ? 2 : 1];
        if constexpr (kQ2 && (kPacked || kScaled)) {
          // A sixteen-element affine group has only four possible weights.
          // Preserve each F32 FMA and F16 rounding, then select its exact
          // half bits instead of repeating the affine for every element.
#pragma unroll
          for (int part = 0; part < 2; ++part) {
#if defined(LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC
            palette[part] = reinterpret_cast<const uint2*>(s_scale)[
                lie_q2_palette_consumer_slot(wave_id, lane_id, kb, part)];
#else
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + part) * BM) + row);
            const float d = affine[0], bias = affine[1];
            palette[part] = make_uint2(
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(0.0F, d, bias),
                                                     fmaf(1.0F, d, bias))),
                __builtin_bit_cast(std::uint32_t,
                                   __floats2half2_rn(fmaf(2.0F, d, bias),
                                                     fmaf(3.0F, d, bias))));
#endif
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if constexpr (kQ2 && (kPacked || kScaled)) {
            const uint2 values = palette[i / 4];
            // Duplicate each two-bit code into the two byte selectors for
            // its half; perm indices 0..3 read the second source word.
            const auto lo =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x01010000U) << 1U) |
                0x01000100U;
            const auto hi =
                (__builtin_amdgcn_perm(nib[i], nib[i], 0x03030202U) << 1U) |
                0x01000100U;
            h[2 * i] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, lo));
            h[2 * i + 1] = __builtin_bit_cast(
                __half2, __builtin_amdgcn_perm(values.y, values.x, hi));
          } else if constexpr (kQ2) {
            const auto* affine = reinterpret_cast<const float*>(s_scale) +
                                 2 * (((2 * kb + (i / 4)) * BM) + row);
            const float d = affine[0], bias = affine[1];
            h[2 * i] =
                __floats2half2_rn(fmaf(float(nib[i] & 3U), d, bias),
                                  fmaf(float((nib[i] >> 8U) & 3U), d, bias));
            h[2 * i + 1] =
                __floats2half2_rn(fmaf(float((nib[i] >> 16U) & 3U), d, bias),
                                  fmaf(float((nib[i] >> 24U) & 3U), d, bias));
          } else if constexpr (kIQ2) {
            Iq2HalfBytesToHalves(nib[i], scale2, bias2, h[2 * i], h[2 * i + 1]);
          } else {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
#endif
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          if constexpr (kWmmaBanks) {
            if (j == 0) acc[u][j] = q2_wmma_banks::Pair<0>(a_lo[u], a_hi[u], b_lo, b_hi, acc[u][j]);
            if (j == 1) acc[u][j] = q2_wmma_banks::Pair<1>(a_lo[u], a_hi[u], b_lo, b_hi, acc[u][j]);
            if (j == 2) acc[u][j] = q2_wmma_banks::Pair<2>(a_lo[u], a_hi[u], b_lo, b_hi, acc[u][j]);
          } else {
            acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
            acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
          }
        }
        if constexpr (kResidual) {
#pragma unroll
          for (int q = 0; q < 4; ++q)
            b[q] = frag[kActPlaneBytes / 16 + q * kActStride];
          __builtin_memcpy(&b_lo, &b[0], 32);
          __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
          for (int u = 0; u < kWaveRowTiles; ++u) {
            acc_residual[u][j] = Wmma(a_lo[u], b_lo, acc_residual[u][j]);
            acc_residual[u][j] = Wmma(a_hi[u], b_hi, acc_residual[u][j]);
          }
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
#if defined(LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC) && LIE_QWEN_Q2_COMPACT_CODE_STAGE_DIAGNOSTIC
    compute_stage(kb0);
#else
    compute_stage();
#endif
    __syncthreads();
  }

  if constexpr (kResidual) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u)
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j)
        acc[u][j] += acc_residual[u][j] * (1.0F / 4096.0F);
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows && r_block + r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
            float wide_values[2];
            std::uint32_t packed_values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float product = base[idx + v + 4 * plane] * base[idx + v];
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(base[idx + v]);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
              if constexpr (kIQ2 && kPacked) {
                const __half residual = __float2half_rn(
                    (value - __half2float(values[v])) * 4096.0F);
                packed_values[v] = __builtin_bit_cast(
                    std::uint32_t, __halves2half2(values[v], residual));
              } else if constexpr (kIQ2) {
                wide_values[v] = value;
              }
            }
            const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
            if constexpr (kIQ2 && kPacked) {
              auto* packed_out = reinterpret_cast<std::uint32_t*>(out);
              if (m % 2 == 0 && r_block + r + 1 < m_i)
                *reinterpret_cast<uint2*>(packed_out + offset) =
                    make_uint2(packed_values[0], packed_values[1]);
              else {
                packed_out[offset] = packed_values[0];
                if (r_block + r + 1 < m_i)
                  packed_out[offset + 1] = packed_values[1];
              }
            } else if constexpr (kIQ2) {
              if (m % 2 == 0 && r_block + r + 1 < m_i)
                *reinterpret_cast<float2*>(out + offset) =
                    make_float2(wide_values[0], wide_values[1]);
              else {
                out[offset] = wide_values[0];
                if (r_block + r + 1 < m_i)
                  out[offset + 1] = wide_values[1];
              }
            } else if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  if (out_half == nullptr) {
    // SPDX-License-Identifier: MIT
    // Wave-local register transpose of the already-rounded sixteen-value rows.
    // Each half-wave owns alternating output columns of the same sixteen
    // tokens. Two word exchanges supply the opposite parity without an LDS
    // round trip.
    if (m % 8 == 0 && reinterpret_cast<std::uintptr_t>(out) % 16 == 0) {
      auto* dst_half = reinterpret_cast<__half*>(out);
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int r0 = r_block + wave_id * 16 + u * 128;
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
          const int token = t_local + j * 16 + sub_lane;
          const int slot =
              token < bucket_rows ? rows_out[bucket_begin + token] : -1;
          std::uint32_t own[4] = {};
          if (slot >= 0) {
            const float inverse = static_cast<const float*>(w_up)[slot];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              float a = acc[u][j][2 * p] * inverse;
              float b = acc[u][j][2 * p + 1] * inverse;
              asm("" : "+v"(a), "+v"(b));
              const __half ha = __float2half_rn(a);
              const __half hb = __float2half_rn(b);
              own[p] =
                  __builtin_bit_cast(std::uint32_t, __halves2half2(ha, hb));
            }
          }
          // All lanes execute the exchange, including poisoned/padded slots.
          // The original slot guard remains the only permission to store.
          // Each half-wave sends the two words needed by its partner,
          // while retaining its own two words for the contiguous output.
          const std::uint32_t send0 = half_id ? own[0] : own[2];
          const std::uint32_t send1 = half_id ? own[1] : own[3];
          const std::uint32_t peer0 = __builtin_amdgcn_permlanex16(
              send0, send0, 0x76543210u, 0xfedcba98u, false, false);
          const std::uint32_t peer1 = __builtin_amdgcn_permlanex16(
              send1, send1, 0x76543210u, 0xfedcba98u, false, false);
          const std::uint32_t even0 = half_id ? peer0 : own[0];
          const std::uint32_t odd0 = half_id ? own[2] : peer0;
          const std::uint32_t even1 = half_id ? peer1 : own[1];
          const std::uint32_t odd1 = half_id ? own[3] : peer1;
          const uint4 packed = make_uint4((even0 & 0xffffu) | (odd0 << 16),
                                          (even0 >> 16) | (odd0 & 0xffff0000u),
                                          (even1 & 0xffffu) | (odd1 << 16),
                                          (even1 >> 16) | (odd1 & 0xffff0000u));
          const int row = r0 + half_id * 8;
          if (slot >= 0 && row < m_i) {
            const std::size_t o = std::size_t(slot) * m + std::size_t(row);
            *reinterpret_cast<uint4*>(dst_half + o) = packed;
          }
        }
      }
      return;
    }
    // Each original accumulator owner restores and rounds its eight values
    // using one slot scale. Transpose the already-rounded half bytes through
    // wave-private scratch, then issue one aligned word per adjacent pair.
    // No block-wide synchronization or additional rounding is introduced.
    __half* half_tile = reinterpret_cast<__half*>(lds) + wave_id * 256;
    __half* dst_half = reinterpret_cast<__half*>(out);
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int r0 = r_block + wave_id * 16 + u * 128;
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int t0 = t_local + j * 16;
        const int token = t0 + sub_lane;
        const int slot =
            token < bucket_rows ? rows_out[bucket_begin + token] : -1;
        if (slot >= 0) {
          const float inverse = static_cast<const float*>(w_up)[slot];
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            float restored = acc[u][j][l] * inverse;
            asm("" : "+v"(restored));
            half_tile[sub_lane * 16 + 2 * l + half_id] =
                __float2half_rn(restored);
          }
        }
        __builtin_amdgcn_wave_barrier();
        if (m % 8 == 0 &&
            reinterpret_cast<std::uintptr_t>(dst_half) % 16 == 0) {
          // Two lanes cover one complete token row of the 16x16 half tile.
          // Both addresses are 16-byte aligned; m and r are multiples of 8,
          // so r<m implies all eight output halves are valid.
          const int flat = lane_id * 8;
          const int t = t0 + (flat >> 4);
          const int r = r0 + (flat & 15);
          if (t < bucket_rows && r < m_i) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              const std::size_t o = std::size_t(dst) * m + std::size_t(r);
              *reinterpret_cast<uint4*>(dst_half + o) =
                  *reinterpret_cast<const uint4*>(half_tile + flat);
            }
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int flat = (s * 32 + lane_id) * 2;
            const int t = t0 + (flat >> 4);
            const int r = r0 + (flat & 15);
            if (t < bucket_rows && r < m_i) {
              const int dst = rows_out[bucket_begin + t];
              if (dst >= 0) {
                const std::size_t o = std::size_t(dst) * m + std::size_t(r);
                const __half2 packed =
                    *reinterpret_cast<const __half2*>(half_tile + flat);
                if (m % 2 == 0 && r + 1 < m_i) {
                  *reinterpret_cast<__half2*>(dst_half + o) = packed;
                } else {
                  dst_half[o] = __low2half(packed);
                  if (r + 1 < m_i)
                    dst_half[o + 1] = __high2half(packed);
                }
              }
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
    return;
  }

  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              // Preserve the original F32 inverse-scale product,
              // then introduce one explicit storage rounding.
              float restored = v * static_cast<const float*>(w_up)[dst];
              asm("" : "+v"(restored));
              reinterpret_cast<__half*>(out)[o] = __float2half_rn(restored);
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// SPDX-License-Identifier: MIT
// Experimental activation representation; original encoded weights stay intact.
#if !defined(LIE_QWEN_ROUTED_TEMPLATE_ONLY)
template<bool WaveMax>
__device__ __forceinline__ void PackQ2ScaledWaveRows(const float* x, __half* out,
                                                  float* inverse, std::uint32_t rows) {
  constexpr unsigned cols = 640;
  const unsigned lane = threadIdx.x & 31;
  const std::size_t row = std::size_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
  // Entire waves return together. There are no cross-wave readers/barriers.
  if (row >= rows)
    return;
  const float* src = x + row * cols;
  __half* dst = out + row * cols;
  float4 values[5];
  float local = 0.0F;
#pragma unroll
  for (unsigned i = 0; i < 5; ++i) {
    const unsigned c = (i * 32 + lane) * 4;
    float4 v;
    if (reinterpret_cast<std::uintptr_t>(src) % 16 == 0) {
      v = *reinterpret_cast<const float4*>(src + c);
    } else {
      v = float4{src[c], src[c + 1], src[c + 2], src[c + 3]};
    }
    values[i] = v;
    local = fmaxf(local, fabsf(v.x));
    local = fmaxf(local, fabsf(v.y));
    local = fmaxf(local, fabsf(v.z));
    local = fmaxf(local, fabsf(v.w));
  }
  const auto scale_shift = [](float maximum) {
    const unsigned bits = __builtin_bit_cast(unsigned, maximum);
    const int exponent = int((bits >> 23) & 255U) - 127;
    const int shift = maximum == 0.0F ? 0 : 13 - exponent;
    return shift < -120 ? -120 : shift > 120 ? 120 : shift;
  };
  float multiplier;
#if LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED
  if constexpr (WaveMax) {
    // Each lane receives the full row maximum in the original reduction order.
    // Only the inverse scale store is lane-owned.
    using lie::qwen_hip::vector::native_q8::xor_lane;
    local = fmaxf(local, xor_lane<16>(local));
    local = fmaxf(local, xor_lane<8>(local));
    local = fmaxf(local, xor_lane<4>(local));
    local = fmaxf(local, xor_lane<2>(local));
    local = fmaxf(local, xor_lane<1>(local));
    const int shift = scale_shift(local);
    multiplier = __builtin_bit_cast(float, unsigned(127 + shift) << 23);
    if (lane == 0)
      inverse[row] = __builtin_bit_cast(float, unsigned(127 - shift) << 23);
  } else
#endif
  {
    for (unsigned offset = 16; offset; offset >>= 1)
      local = fmaxf(local, __shfl_down(local, offset, 32));
    multiplier = 1.0F;
    if (lane == 0) {
      const int shift = scale_shift(local);
      multiplier = __builtin_bit_cast(float, unsigned(127 + shift) << 23);
      inverse[row] = __builtin_bit_cast(float, unsigned(127 - shift) << 23);
    }
    multiplier = __shfl(multiplier, 0, 32);
  }
#pragma unroll
  for (unsigned i = 0; i < 5; ++i) {
    const unsigned c = (i * 32 + lane) * 4;
    const float4 v = values[i];
    const __half2 lo = __floats2half2_rn(v.x * multiplier, v.y * multiplier);
    const __half2 hi = __floats2half2_rn(v.z * multiplier, v.w * multiplier);
    if (reinterpret_cast<std::uintptr_t>(dst) % 8 == 0) {
      *reinterpret_cast<uint2*>(dst + c) = make_uint2(
          __builtin_bit_cast(unsigned, lo), __builtin_bit_cast(unsigned, hi));
    } else {
      dst[c] = __low2half(lo);
      dst[c + 1] = __high2half(lo);
      dst[c + 2] = __low2half(hi);
      dst[c + 3] = __high2half(hi);
    }
  }
}

__global__ void PackQ2ScaledWaveRowsKernel(const float* x, __half* out,
                                          float* inverse, std::uint32_t rows) {
  PackQ2ScaledWaveRows<false>(x, out, inverse, rows);
}
#if LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED
__global__ void PackQ2ScaledWaveMaxKernel(const float* x, __half* out,
                                         float* inverse, std::uint32_t rows) {
  PackQ2ScaledWaveRows<true>(x, out, inverse, rows);
}
#endif

#include "q2_wave.hpp"
#endif // Header-defined common kernels.
}
#endif
