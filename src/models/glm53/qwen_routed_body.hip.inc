// SPDX-License-Identifier: MIT
// Derived from the qualified owned LIE-Q2 RoutedF16GEMMKernel.
// See config/glm53-qwen-routed-port.json and THIRD_PARTY_GLM.md.
// Only IQ2 paired and scaled Q2 specializations are instantiated.
// Adaptations: bounded-list sentinel guard and original GLM clamp/SwiGLU.
#ifndef LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE
#define LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE 0
#endif
#ifndef LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128
#define LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128 0
#endif
#ifndef LIE_GLM53_IQ2_ACT_XOR
#define LIE_GLM53_IQ2_ACT_XOR 0
#endif
#ifndef LIE_GLM53_IQ2_UNIFORM_TILES
#define LIE_GLM53_IQ2_UNIFORM_TILES 0
#endif
#ifndef LIE_GLM53_IQ2_ARITH_SIGNS
#define LIE_GLM53_IQ2_ARITH_SIGNS 0
#endif
#ifndef LIE_GLM53_IQ2_LIVE_TILES_BODY
#define LIE_GLM53_IQ2_LIVE_TILES_BODY 0
#endif
#define LIE_GLM53_IQ2_PREFETCH_RING \
  (LIE_GLM53_IQ2_PREFETCH_DEPTH2 || LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128)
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
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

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
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

#if LIE_GLM53_IQ2_COMPACT_PREFETCH
#include "iq2_half_high.inc"

// Original IQ2 stores seven signs; the eighth closes even parity. Spread
// each nibble into byte sign bits, retaining the exact ggml ksigns64 mask.
// This trades one irregular table fetch per code for integer instructions.
__device__ __forceinline__ uint2 Iq2ArithmeticSignMask(unsigned code) {
  const unsigned signs = code | ((__popc(code) & 1U) << 7U);
  const unsigned low =
      (__umul24(signs & 15U, 0x00204081U) & 0x01010101U) << 7U;
  const unsigned high =
      (__umul24((signs >> 4U) & 15U, 0x00204081U) & 0x01010101U) << 7U;
  return make_uint2(low, high);
}

// The original IQ2 decoder produces signed magnitudes 8, 25 and 43. Their
// F16 bits are exact; reconstruct the low byte after compact LDS staging and
// keep the original rounded scale, half FMA and ordered WMMA accumulation.
__device__ __forceinline__ void Iq2HalfBytesToHalves(
    std::uint32_t high, __half2 scale2, __half2 bias2, __half2& lo,
    __half2& hi) {
  const std::uint32_t selectors = high & 0x03030303U;
  const std::uint32_t low =
      __builtin_amdgcn_perm(0x00406000U, 0x00406000U, selectors);
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(low, high, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(low, high, 0x03070206U);
  lo = __hfma2(__builtin_bit_cast(__half2, p0), scale2, bias2);
  hi = __hfma2(__builtin_bit_cast(__half2, p1), scale2, bias2);
}
#endif

template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kPacked = false, bool kScaled = false, bool kStoreHalf = false,
         int kWaves = 8, bool kSortedInput = false>
__launch_bounds__(kWaves * 32) __global__ void RoutedF16GEMMKernel(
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
  static_assert(BM == 128 || BM == 256, "16-row wave tiles");
  static_assert(kWaves == 8 ||
                    (kWaves == 4 && kType == WeightType::kQ2_K &&
                     BM == 128 && BN == 64 && kScaled),
                "four-wave ownership is isolated to Q2 down BN64");
  static_assert(!kPair || BM == 128 || BM == 256);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kThreads = kWaves * 32;
  constexpr int kRowStride = kWaves * 16;
  constexpr int kWaveRowTiles = BM / kRowStride;
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kQ2 = kType == WeightType::kQ2_K;
  constexpr bool kResidual = kQ2 && !kScaled;
  static_assert(!kScaled || (kQ2 && !kPacked && !kPair));
  // The Q2 half-output instantiation has no F32 epilogue or pointer branch.
  static_assert(!kStoreHalf || kScaled ||
                (kType == WeightType::kIQ2_XXS && kPair && !kPacked));
  constexpr bool kIQ2 = kType == WeightType::kIQ2_XXS;
  static_assert(!kSortedInput || (kIQ2 && kPair && BM == 128 && BN == 128));
  constexpr bool kPairWaveLocal =
      LIE_GLM53_IQ2_PAIR_WAVE_EPILOGUE && kIQ2 && kPair && !kStoreHalf &&
      BM == 128 && BN == 128;
  [[maybe_unused]] constexpr bool kIq2LdsTable =
      LIE_GLM53_IQ2_LDS_TABLE && kIQ2 && kPair && BM == 128 && BN == 128;
  constexpr bool kIq2ActXor =
      LIE_GLM53_IQ2_ACT_XOR && kIQ2 && kPair && BM == 128 && BN == 128;
  constexpr bool kIq2UniformTiles =
      LIE_GLM53_IQ2_UNIFORM_TILES && kIQ2 && kPair && BM == 128 && BN == 128;
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
  constexpr bool kIq2LiveTiles = kIQ2 && kPair && BM == 128 && BN == 128;
#endif
  constexpr bool kIQ2PrefetchDepth2 =
      kIQ2 && kPair &&
      ((LIE_GLM53_IQ2_PREFETCH_DEPTH2 && BM == 256 &&
        (BN == 64 || BN == 80)) ||
       (LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128 && BM == 128 && BN == 128));
  constexpr int kIQ2PrefetchSlots = kIQ2PrefetchDepth2 ? 2 : 1;
  constexpr bool kIQ2ActFragmentPipeline =
      LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE && kIQ2 && kPair &&
      BM == 256 && BN == 64;
  // Kyojin's grouped MoE pipeline keeps each wave's weights private and
  // ping-pongs only the shared activation tile. The Q2 down extension also
  // keeps its original two-bit codes packed until the consuming wave reads
  // them, offsetting most of the second activation bank's LDS footprint.
  constexpr bool kPackedQ2Stage =
      LIE_GLM53_Q2_DOWN_PACKED_PIPELINE && kQ2 && kScaled &&
      (BN == 48 || (LIE_GLM53_Q2_DOWN_BN64_PACKED && BN == 64));
  constexpr bool kWavePipeline =
      (kIQ2 && (kPair || (LIE_GLM53_IQ2_SPLIT_PROJECTIONS && BN == 128)) &&
       (BN == 64 || BN == 80 || BN == 128)) ||
      kPackedQ2Stage;
  constexpr bool kSigned = kQ8 || kIQ2;
  [[maybe_unused]] constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = kPackedQ2Stage ? BK : (kSigned || kQ2) ? 2 * BK : BK;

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
  // Kyojin's swizzle makes the four 16-byte chunks of one K block land in
  // different LDS banks across adjacent token rows without a padded pitch.
  // Restrict this layout to the reached paired IQ2 tile: all other kernels
  // keep their established padded layout and address calculations.
  constexpr int kActStride = BN + (kIq2ActXor ? 0 : 1);
  constexpr int kActPlaneBytes = BK * 4 * kActStride * 16;
  constexpr int kActBytes = (kResidual || kWavePipeline ? 2 : 1) * kActPlaneBytes;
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
  if (tile < 0) return;  // Bounded device-built list; no host count transfer.
  constexpr bool kAdaptivePair =
      LIE_GLM53_IQ2_PAIR_ADAPTIVE && kIQ2 && BN == 80;
  const bool use_wide_task = kAdaptivePair && (tile & 0x8000);
  const int task_rows = kAdaptivePair ? (use_wide_task ? 80 : 64) : BN;
  const int expert = tile & (kAdaptivePair ? 0x7FFF : 0xFFFF);
  const int t_local = (tile >> 16) * task_rows;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  if constexpr (kAdaptivePair)
    live_tok_tiles = std::min(live_tok_tiles, task_rows / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
#if LIE_GLM53_IQ2_LDS_TABLE
  // Kyojin's wave-private weight stage keeps table reuse local to a CTA.
  // Preserve the original IQ2_XXS bytes and compact half-high decoder:
  // each lane publishes one grid word; the first 128 publish sign high bits.
  // This replaces the per-stage code/sign global gathers only for prefill.
  __shared__ uint2 iq2_tables[384];
  if constexpr (kIq2LdsTable) {
    iq2_tables[tid] =
        reinterpret_cast<const uint2*>(glm_iq2_half_high_grid)[tid];
    if (tid < 128) {
      const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[tid];
      iq2_tables[256 + tid] =
          make_uint2(mask.x & 0x80808080U, mask.y & 0x80808080U);
    }
    __syncthreads();
  }
#endif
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
    const int flat_row = (tid >> 1) + (u * kRowStride);
    // The selected BN128 pair normally gives four waves to gate and four to
    // up. The opt-in layout gives each wave eight matching gate/up rows, so
    // its SwiGLU epilogue needs no cross-wave handoff.
    const int pair_row = kPairWaveLocal
        ? ((flat_row / 16) * 8 + flat_row % 8)
        : (kPair ? flat_row % kRows : flat_row);
    const int r = r_block + pair_row;
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if (kPairWaveLocal ? (flat_row % 16 >= 8) : (flat_row >= kRows)) {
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
#if LIE_GLM53_IQ2_COMPACT_PREFETCH
#if LIE_GLM53_IQ2_PREFETCH_RING
  // Keep each stage in a separate per-thread array. Runtime indexing into a
  // combined [slot][row] array makes ROCm materialize an 8 KiB LDS frame for
  // this 256-thread specialization.
  uint2 f_iq2_group0[kWaveRowTiles];
  uint2 f_iq2_group1[kWaveRowTiles];
#if !LIE_GLM53_IQ2_SCALE_REUSE
  __half f_iq2_d0[kWaveRowTiles];
  __half f_iq2_d1[kWaveRowTiles];
#endif
#else
  uint2 f_iq2_group[kIQ2PrefetchSlots][kWaveRowTiles];
#if !LIE_GLM53_IQ2_SCALE_REUSE
  __half f_iq2_d[kIQ2PrefetchSlots][kWaveRowTiles];
#endif
#endif
#endif
#if LIE_GLM53_IQ2_SCALE_REUSE
  // IQ2's F16 superblock scale is unchanged across four BK=2 stages.
  float iq2_block_scale[kWaveRowTiles] = {};
#if LIE_GLM53_IQ2_PREFETCH_RING
  float iq2_stage_scale0[kWaveRowTiles];
  float iq2_stage_scale1[kWaveRowTiles];
#else
  float iq2_stage_scale[kIQ2PrefetchSlots][kWaveRowTiles] = {};
#endif
#endif
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = kWaves == 4 ? 4 : (BN <= 64 ? 2 : 4);
  uint4 a_data[kActFetch];
  uint4 a_residual[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive block-wide
  // strides, up to four for the selected 128-token or four-wave 64-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * kThreads);
  using Activation = std::conditional_t<kResidual, float, __half>;
  const Activation* a_src[kWaves == 4 ? 1 : kActFetch];
  std::int32_t a_index[kWaves == 4 ? kActFetch : 1];
  int a_slot[kWaves == 4 ? 1 : kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * kThreads);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && t < task_rows &&
                              c_row < bucket_rows)
                                 ? (kSortedInput ? bucket_begin + c_row
                                                 : rows_in[bucket_begin + c_row])
                                 : -1;
    if constexpr (kWaves == 4)
      a_index[i] = src;
    else
      a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                          : nullptr;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    // Paired IQ2 and scaled Q2 skip complete 16-row tail tiles in the WMMA
    // loop. Their zero activations are never read, so the optional prefill
    // experiment avoids writing them into LDS on every K stage.
#if LIE_GLM53_ROUTED_SKIP_PADDED_ACT
    if constexpr (kWaves == 4) {
      // The slot follows from the lane and the uniform tile bound. Recreate
      // it at commit instead of carrying four live per-thread slots.
    } else if constexpr ((kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) &&
                  kTokTiles > 1) {
      a_slot[i] = (chunk < kActChunks &&
                   (kIq2UniformTiles || c_row < bucket_rows))
                      ? ((kIq2ActXor ? (sub ^ ((t >> 1) & 3)) : sub) * kActStride) + t
                      : -1;
    } else {
      // The separate IQ2 specialization still reads its complete tile.
      a_slot[i] = chunk < kActChunks
                      ? ((kIq2ActXor ? (sub ^ ((t >> 1) & 3)) : sub) * kActStride) + t
                      : -1;
    }
#else
    if constexpr (kWaves != 4)
      a_slot[i] = chunk < kActChunks
                      ? ((kIq2ActXor ? (sub ^ ((t >> 1) & 3)) : sub) * kActStride) + t
                      : -1;
#endif
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_weights = [&](int kb0) {
    [[maybe_unused]] const int iq2_slot =
        kIQ2PrefetchDepth2 ? ((kb0 / BK) & (kIQ2PrefetchSlots - 1)) : 0;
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
#if LIE_GLM53_IQ2_COMPACT_PREFETCH
        // Prefetch only the original ten encoded bytes. Expansion waits until
        // LDS commit, after current-stage WMMA has consumed its operands.
        uint2 encoded_group;
        __builtin_memcpy(&encoded_group, block + 2 + (sb32 % 8) * 8, 8);
#if LIE_GLM53_IQ2_PREFETCH_RING
        if (iq2_slot == 0)
          f_iq2_group0[u] = encoded_group;
        else
          f_iq2_group1[u] = encoded_group;
#else
        f_iq2_group[0][u] = encoded_group;
#endif
#if LIE_GLM53_IQ2_SCALE_REUSE
        // The F16 superblock scale covers four BK=2 stages. Load it once,
        // alongside the first compact group, and reuse its exact widened
        // value while each encoded group is expanded at LDS commit.
        if (kb0 % 8 == 0) {
          __half d;
          __builtin_memcpy(&d, block, 2);
          iq2_block_scale[u] = __half2float(d);
        }
#if LIE_GLM53_IQ2_PREFETCH_RING
        if (iq2_slot == 0)
          iq2_stage_scale0[u] = iq2_block_scale[u];
        else
          iq2_stage_scale1[u] = iq2_block_scale[u];
#else
        iq2_stage_scale[0][u] = iq2_block_scale[u];
#endif
#else
        __half d;
        __builtin_memcpy(&d, block, 2);
#if LIE_GLM53_IQ2_PREFETCH_RING
        if (iq2_slot == 0)
          f_iq2_d0[u] = d;
        else
          f_iq2_d1[u] = d;
#else
        f_iq2_d[0][u] = d;
#endif
#endif
#else
        uint2 group;
        __builtin_memcpy(&group, block + 2 + (sb32 % 8) * 8, 8);
#if LIE_GLM53_IQ2_SCALE_REUSE
        if (kb0 % 8 == 0) {
          __half d;
          __builtin_memcpy(&d, block, 2);
          iq2_block_scale[u] = __half2float(d);
        }
#else
        __half d;
        __builtin_memcpy(&d, block, 2);
#endif
        // One packed group: four grid indices, four parity-completed sign
        // masks and a four-bit scale. All codebook magnitudes are 8/25/43;
        // packed xor-plus-one negation therefore cannot carry across bytes.
        uint2 signed_codes[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
          const unsigned code = (group.x >> (8 * part)) & 255U;
          const unsigned sign = (group.y >> (7 * part)) & 127U;
          const uint2 magnitude =
              reinterpret_cast<const uint2*>(iq2xxs_grid)[code];
          const uint2 mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          signed_codes[part] =
              make_uint2((magnitude.x ^ mask.x) + (mask.x & 0x01010101U),
                         (magnitude.y ^ mask.y) + (mask.y & 0x01010101U));
        }
        f_codes[u] = make_uint4(signed_codes[0].x, signed_codes[0].y,
                                signed_codes[1].x, signed_codes[1].y);
        f_codes_hi[u] = make_uint4(signed_codes[2].x, signed_codes[2].y,
                                   signed_codes[3].x, signed_codes[3].y);
        const float scale =
#if LIE_GLM53_IQ2_SCALE_REUSE
            iq2_block_scale[u]
#else
            __half2float(d)
#endif
            * float(2 * (group.y >> 28) + 1) * 0.125F;
        f_dm[u] = __builtin_bit_cast(std::uint16_t, __float2half_rn(scale));
#endif
      } else if constexpr (kQ2) {
        // Each Q2_K superblock stores 256 codes with independent affine
        // scales every 16 elements. The input's logical K may end halfway
        // through the last block; row storage remains padded to 256.
        const int sb32 = kb0 + f_c;
        const auto* blk = f_ptr[u] + ((sb32 / 8) * 84);
        const auto* codes = blk + 16 + ((sb32 % 8) / 4) * 32;
        if constexpr (kPackedQ2Stage) {
          // The two row-loader lanes own different 16-byte halves, rather
          // than each reloading all32 bytes for a different two-bit shift.
          // One raw code plane serves two BK=2 stages. Its superblock scale
          // is unchanged across all four stages and remains in a register.
          if (kb0 % 4 == 0)
            __builtin_memcpy(&f_codes[u], codes + 16 * f_c, 16);
          if (kb0 % 8 == 0)
            __builtin_memcpy(&f_dm[u], blk + 80, 4);
        } else {
          __builtin_memcpy(&f_codes[u], codes, 16);
          __builtin_memcpy(&f_codes_hi[u], codes + 16, 16);
          __builtin_memcpy(&f_dm[u], blk + 80, 4);
        }
        f_high[u] = blk[2 * (sb32 % 8)] |
                    (std::uint32_t(blk[2 * (sb32 % 8) + 1]) << 8U);
        if constexpr (!kPackedQ2Stage) {
          const unsigned shift = 2U * unsigned(sb32 % 4);
          const auto unpack = [shift](uint4 v) {
            return make_uint4(
                (v.x >> shift) & 0x03030303U, (v.y >> shift) & 0x03030303U,
                (v.z >> shift) & 0x03030303U, (v.w >> shift) & 0x03030303U);
          };
          f_codes[u] = unpack(f_codes[u]);
          f_codes_hi[u] = unpack(f_codes_hi[u]);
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
  };
  const auto fetch_activations = [&](int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      const Activation* source;
      if constexpr (kWaves == 4) {
        const int sub = (tid + i * kThreads) % (BK * 4);
        source = a_index[i] >= 0
                     ? x + static_cast<std::size_t>(a_index[i]) * k + sub * 8
                     : nullptr;
      } else {
        source = a_src[i];
      }
      if constexpr (kResidual && kPacked) {
        // Eight existing 32-bit slots hold (half high, scaled half residual).
        // Read each slot once; extracting halves replaces repeated conversion
        // of the same F32 activation in every output-row block.
        const auto* packed = reinterpret_cast<const uint4*>(
            source != nullptr ? source + kb0 * 32 : nullptr);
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
              source != nullptr ? source[kb0 * 32 + v] : 0.0F;
          hi[v] = __float2half_rn(value);
          // Scale the residual to retain small/subnormal activations.
          lo[v] = __float2half_rn((value - __half2float(hi[v])) * 4096.0F);
        }
        __builtin_memcpy(&a_data[i], hi, 16);
        __builtin_memcpy(&a_residual[i], lo, 16);
      } else {
        a_data[i] = source != nullptr
                        ? *reinterpret_cast<const uint4*>(source + (kb0 * 32))
                        : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto commit_weights = [&](int kb0) {
    [[maybe_unused]] const int iq2_slot =
        kIQ2PrefetchDepth2 ? ((kb0 / BK) & (kIQ2PrefetchSlots - 1)) : 0;
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * kRowStride);
      std::uint32_t scale_bias = 0;
#if LIE_GLM53_IQ2_COMPACT_PREFETCH
      if constexpr (kIQ2) {
#if LIE_GLM53_IQ2_PREFETCH_RING
        const uint2 group = iq2_slot == 0 ? f_iq2_group0[u]
                                          : f_iq2_group1[u];
#else
        const uint2 group = f_iq2_group[0][u];
#endif
#if LIE_GLM53_IQ2_SCALE_REUSE
#if LIE_GLM53_IQ2_PREFETCH_RING
        const float block_scale = iq2_slot == 0 ? iq2_stage_scale0[u]
                                                : iq2_stage_scale1[u];
#else
        const float block_scale = iq2_stage_scale[0][u];
#endif
#else
#if LIE_GLM53_IQ2_PREFETCH_RING
        const __half d = iq2_slot == 0 ? f_iq2_d0[u] : f_iq2_d1[u];
#else
        const __half d = f_iq2_d[0][u];
#endif
#endif
        uint2 signed_codes[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) {
          const unsigned code = (group.x >> (8 * part)) & 255U;
          const unsigned sign = (group.y >> (7 * part)) & 127U;
          uint2 magnitude, mask;
#if LIE_GLM53_IQ2_LDS_TABLE
          if constexpr (kIq2LdsTable) {
            magnitude = iq2_tables[code];
            mask = iq2_tables[256 + sign];
          } else
#endif
          {
            magnitude =
                reinterpret_cast<const uint2*>(glm_iq2_half_high_grid)[code];
            if constexpr (LIE_GLM53_IQ2_ARITH_SIGNS && kPair &&
                          BM == 128 && BN == 128)
              mask = Iq2ArithmeticSignMask(sign);
            else
              mask = reinterpret_cast<const uint2*>(ksigns64)[sign];
          }
          signed_codes[part] =
              make_uint2(magnitude.x ^ (mask.x & 0x80808080U),
                         magnitude.y ^ (mask.y & 0x80808080U));
        }
        f_codes[u] = make_uint4(signed_codes[0].x, signed_codes[0].y,
                                signed_codes[1].x, signed_codes[1].y);
        f_codes_hi[u] = make_uint4(signed_codes[2].x, signed_codes[2].y,
                                   signed_codes[3].x, signed_codes[3].y);
#if LIE_GLM53_IQ2_SCALE_REUSE
        const float scale =
            block_scale * float(2 * (group.y >> 28) + 1) * 0.125F;
#else
        const float scale =
            __half2float(d) * float(2 * (group.y >> 28) + 1) * 0.125F;
#endif
        const std::uint32_t dm =
            __builtin_bit_cast(std::uint16_t, __float2half_rn(scale));
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? dm : 0U;
      } else
#endif
      if constexpr (kPackedQ2Stage) {
        s_codes[swizzle(row, f_c)] = f_codes[u];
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
  };
  const auto commit_activations = [&](int bank) {
    auto *target = s_act + bank * (kActPlaneBytes / 16);
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      int slot;
      if constexpr (kWaves == 4) {
        const int chunk = tid + i * kThreads;
        const int t = chunk / (BK * 4);
        const int sub = chunk % (BK * 4);
        slot = chunk < kActChunks && t_local + t < bucket_rows
                   ? sub * kActStride + t : -1;
      } else {
        slot = a_slot[i];
      }
      if (slot >= 0) {
        target[slot] = a_data[i];
        if constexpr (kResidual)
          target[kActPlaneBytes / 16 + slot] = a_residual[i];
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
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
  const auto compute_stage = [&](int bank, int kb0, auto live_count) {
    constexpr int kKnownLive = decltype(live_count)::value;
#else
  const auto compute_stage = [&](int bank, int kb0) {
#endif
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kSigned && !kQ2) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * kRowStride) + sub_lane;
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
        const int row = (wave_id * 16) + (u * kRowStride) + sub_lane;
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
          const uint4 c0 = s_codes[swizzle(row, kPackedQ2Stage ? 0 : 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, kPackedQ2Stage ? 1 : (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if constexpr (kPackedQ2Stage) {
              const unsigned shift = 2U * unsigned((kb0 + kb) % 4);
              nib[i] = (words[i] >> shift) & 0x03030303U;
            } else {
#if LIE_GLM53_IQ2_COMPACT_PREFETCH
              nib[i] = (kSigned && !kIQ2) ? words[i] ^ 0x80808080U : words[i];
#else
              nib[i] = kSigned ? words[i] ^ 0x80808080U : words[i];
#endif
            }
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
          }
#if LIE_GLM53_IQ2_COMPACT_PREFETCH
          else if constexpr (kIQ2) {
            Iq2HalfBytesToHalves(nib[i], scale2, bias2,
                                 h[2 * i], h[2 * i + 1]);
          }
#endif
          else {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
      if constexpr (kIQ2ActFragmentPipeline) {
        // Kyojin mpw2x OPT16/128: load one LDS activation fragment before
        // consuming the current one. One guarded WMMA chain covers both full
        // and partial original-IQ2 buckets, avoiding duplicate accumulators.
        // Only committed LDS fragments are read, including short buckets.
        const auto load_fragment = [&](int q) {
          const uint4* frag = s_act + bank * (kActPlaneBytes / 16) +
              (kb * 4 + 2 * (q & 1)) * kActStride +
              (q / 2) * 16 + sub_lane;
          const uint4 parts[2] = {frag[0], frag[kActStride]};
          v16h value;
          __builtin_memcpy(&value, parts, sizeof(value));
          return value;
        };
        v16h current = {};
        if (live_tok_tiles > 0) current = load_fragment(0);
#pragma unroll
        for (int q = 0; q < 2 * kTokTiles; ++q) {
          v16h next = current;
          if (q + 1 < 2 * kTokTiles && (q + 1) / 2 < live_tok_tiles)
            next = load_fragment(q + 1);
          if (q / 2 < live_tok_tiles) {
#pragma unroll
            for (int u = 0; u < kWaveRowTiles; ++u)
              acc[u][q / 2] = Wmma((q & 1) ? a_hi[u] : a_lo[u],
                                    current, acc[u][q / 2]);
          }
          current = next;
          // Keep only the current and next fragments live during each step.
          __builtin_amdgcn_sched_barrier(0);
        }
      } else {
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // Uniform IQ2 tiles consume zero-padded activation rows in short
        // buckets. This removes the repeated per-stage tail branch without
        // duplicating the WMMA chain or changing any live output row.
        if constexpr ((kPair || ((kQ5 || kQ8 || kQ2) && BN >= 48)) &&
                      kTokTiles > 1 && !kIq2UniformTiles) {
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
          if constexpr (kIq2LiveTiles && kKnownLive != 0) {
            if (j >= kKnownLive) continue;
          } else {
            if (j >= live_tok_tiles) continue;
          }
#else
          if (j >= live_tok_tiles)
            continue;
#endif
        }
        const uint4* frag =
            s_act + bank * (kActPlaneBytes / 16) +
            ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          if constexpr (kIq2ActXor) {
            const int t = j * 16 + sub_lane;
            const int sub = kb * 4 + q;
            b[q] = s_act[bank * (kActPlaneBytes / 16) +
                         (sub ^ ((t >> 1) & 3)) * kActStride + t];
          } else {
            b[q] = frag[q * kActStride];
          }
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
    }
  };

  fetch_weights(0);
  if constexpr (kIQ2PrefetchDepth2) {
    if (BK < num_kb) fetch_weights(BK);
  }
  fetch_activations(0);
  if constexpr (kWavePipeline) {
    commit_activations(0);
    if (BK < num_kb) fetch_activations(BK);
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
    const auto process_wave_stage = [&](int kb0, auto live_count) {
#else
    const auto process_wave_stage = [&](int kb0) {
#endif
      // The previous iteration has finished with the other activation bank.
      // The two lanes loading each weight row and all lanes consuming it
      // belong to the same wave; only activations need a block barrier.
      // Keep future global prefetches in flight. Every current-stage load
      // is consumed through an ordinary data dependency before its store.
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
      commit_weights(kb0);
      __builtin_amdgcn_wave_barrier();
      const int bank = (kb0 / BK) & 1;
      if constexpr (kIQ2PrefetchDepth2) {
        if (kb0 + 2 * BK < num_kb)
          fetch_weights(kb0 + 2 * BK);
      } else if (kb0 + BK < num_kb) {
        fetch_weights(kb0 + BK);
      }
      if (kb0 + BK < num_kb) commit_activations(bank ^ 1);
      if (kb0 + 2 * BK < num_kb) fetch_activations(kb0 + 2 * BK);
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
      compute_stage(bank, kb0, live_count);
#else
      compute_stage(bank, kb0);
#endif
    };
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
    const auto run_wave_stages = [&](auto live_count) __attribute__((always_inline)) {
      for (int kb0 = 0; kb0 < num_kb; kb0 += BK)
        process_wave_stage(kb0, live_count);
    };
    if constexpr (kIq2LiveTiles) {
      // Kyojin mpw2x OPT32: branch once per expert tile, outside the K loop.
      // Only the common 6/7/8 live-tile counts duplicate the numerical chain.
      switch (live_tok_tiles) {
        case 6: run_wave_stages(std::integral_constant<int, 6>{}); break;
        case 7: run_wave_stages(std::integral_constant<int, 7>{}); break;
        case 8: run_wave_stages(std::integral_constant<int, 8>{}); break;
        default: run_wave_stages(std::integral_constant<int, 0>{}); break;
      }
    } else {
      run_wave_stages(std::integral_constant<int, 0>{});
    }
#else
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK)
      process_wave_stage(kb0);
#endif
    // The epilogue reuses both activation banks and the weight stage.
    __syncthreads();
  } else {
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_weights(kb0);
      commit_activations(0);
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_weights(kb0 + BK);
        fetch_activations(kb0 + BK);
      }
#if LIE_GLM53_IQ2_LIVE_TILES_BODY
      compute_stage(0, kb0, std::integral_constant<int, 0>{});
#else
      compute_stage(0, kb0);
#endif
      __syncthreads();
    }
  }

  if constexpr (kResidual) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u)
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j)
        acc[u][j] += acc_residual[u][j] * (1.0F / 4096.0F);
  }

  if constexpr (kPairWaveLocal) {
    // One wave has all 16 rows (eight gate, eight up) for its 8 logical
    // outputs. Transpose only within that wave, then apply the same F32
    // clamp/SwiGLU expression as the original paired epilogue. The shared
    // region is wave-private and the previous compute loop has already
    // finished with the activation/weight stage.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(kLdsBytes >= kWaves * plane * sizeof(float));
    float* scratch = reinterpret_cast<float*>(lds) + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) continue;
#pragma unroll
      for (int l = 0; l < 8; ++l)
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int unit = 0; unit < 4; ++unit) {
        const int flat = unit * 32 + lane_id;
        const int t = t_local + j * 16 + (flat >> 3);
        const int r = r_block + wave_id * 8 + (flat & 7);
        if (t < bucket_rows && r < m_i) {
          const int dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int offset = (flat >> 3) * stride + (flat & 7);
            const float gate = fminf(scratch[offset], 10.0F);
            const float up = fmaxf(-10.0F, fminf(scratch[offset + 8], 10.0F));
#if LIE_GLM53_ROUTED_FAST_SWIGLU
            const float exponent = __expf(-gate);
#else
            const float exponent = expf(-gate);
#endif
            float value = (gate / (1.0F + exponent)) * up;
            asm volatile("" : "+v"(value));
            out[static_cast<std::size_t>(dst) * m + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
    return;
  }

  if constexpr (kPair) {
    // Keep matching gate/up accumulators in one launch. BM256 assigns two
    // adjacent 128-row projection tiles to each block; BM128 keeps the
    // original 64-row gate/up pair.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    constexpr unsigned projection_row_tiles = kRows / 16;
    static_assert(2 * projection_row_tiles * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) continue;
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        float* scratch = base + (u * kWaves + wave_id) * plane;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          scratch[sub_lane * stride + 2 * l + half_id] = acc[u][j][l];
        }
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 16 * kRows / (kThreads * 2); ++unit) {
        const int flat = (unit * kThreads + tid) * 2;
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
              // Flash retains its original asymmetric gate and symmetric up
              // clamps, then the same F32 (gate / (1 + exp(-gate))) * up.
              const float gate = fminf(base[idx + v], 10.0F);
              const float up = fmaxf(-10.0F, fminf(base[idx + v + projection_row_tiles * plane], 10.0F));
#if LIE_GLM53_ROUTED_FAST_SWIGLU
              const float exponent = __expf(-gate);
#else
              const float exponent = expf(-gate);
#endif
              float value = (gate / (1.0F + exponent)) * up;
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value);
              if constexpr (kIQ2 && kPacked) {
                const __half residual = __float2half_rn(
                    (value - __half2float(values[v])) * 4096.0F);
                packed_values[v] = __builtin_bit_cast(
                    std::uint32_t, __halves2half2(values[v], residual));
              } else if constexpr (kIQ2 && !kStoreHalf) {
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
            } else if constexpr (kIQ2 && !kStoreHalf) {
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
    if (kStoreHalf || out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * kRowStride + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (kThreads * 2); ++round) {
          const unsigned flat = (round * kThreads + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              if constexpr (kStoreHalf) {
                const float inverse = static_cast<const float*>(w_up)[dst];
                v.x *= inverse;
                v.y *= inverse;
              }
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
    const int r0 = r_block + (wave_id * 16) + (u * kRowStride);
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
            if (kStoreHalf || out_half != nullptr) {
              if constexpr (kStoreHalf)
                v *= static_cast<const float*>(w_up)[dst];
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
