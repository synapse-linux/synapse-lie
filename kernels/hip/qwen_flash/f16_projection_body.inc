// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared numerical body; includer binds LIE_QWEN_SSM_PLANAR to0 or1.
#ifndef LIE_QWEN_SSM_LDS_SLOT
#define LIE_QWEN_SSM_LDS_SLOT(k32,row,word) swizzle(row,word)
#define LIE_QWEN_SSM_LDS_SLOT_DEFAULT 1
#endif
#if defined(LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER) && LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER
#if !defined(LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER || \
    !defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) || !LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER || \
    !defined(LIE_QWEN_SSM_TOKEN_REUSE) || !LIE_QWEN_SSM_TOKEN_REUSE
#error "SSM Q8 token reuse requires the private buffer and token ownership qualifiers"
#endif
  static_assert(AddressMode==2 && BM==256 && BN==256 && BK==2 && WM==8 && WN==2);
#endif
#if defined(LIE_QWEN_SSM_TAP_CACHE_QUALIFIER) && LIE_QWEN_SSM_TAP_CACHE_QUALIFIER
#if !defined(LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER || \
    !defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) || !LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#error "SSM tap caching requires the private original-Q8 buffer qualifier"
#endif
  static_assert(AddressMode==2 && BM==256 && BN==128 && BK==2 && WM==8 && WN==1);
#endif
#if defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#if !defined(LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#error "SSM Q8 addressing requires the private numerical qualifier"
#endif
#if (defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG) || \
    (defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B) || \
    (defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE) || \
    (defined(LIE_QWEN_SSM_A_ROW_SERIAL) && LIE_QWEN_SSM_A_ROW_SERIAL) || \
    (defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) && LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) || \
    (defined(LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER) && LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER) || \
    defined(LIE_QWEN_SSM_STAGE_MARK)
#error "SSM Q8 addressing preserves native operand/stage/matrix ownership"
#endif
#if defined(LIE_QWEN_SSM_Q8_TILE128_QUALIFIER) && LIE_QWEN_SSM_Q8_TILE128_QUALIFIER
  // Private aspect experiment: retain the accepted buffer loads and K order.
  // Two row fragments per wave preserve the paired-row convolution epilogue.
  static_assert(AddressMode==2 && BM==128 && BN==128 && BK==2 && WM==4 && WN==2);
  static_assert(kSsmConv && kRowGroup==1 && !kHcMix &&
#elif defined(LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER) && LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER
  // Explicit private ownership:512 lanes each load one original Q8 block.
  // The unchanged token-reuse epilogue retires both complete-wave cohorts.
  static_assert(kSsmConv && kRowGroup==1 && !kHcMix &&
#else
  static_assert(AddressMode>=0 && AddressMode<=2 && kSsmConv && BM==256 &&
    BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1 && !kHcMix &&
#endif
    !kAttention && !kHalfWeights && !kHcUpChains && !kSsmScratchReuse &&
    !kPreparedSsmWeights && !kSsmSlidingEpilogue && LIE_QWEN_SSM_PLANAR==0);
#endif
#if defined(LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER
#if !defined(LIE_OUTPUT_Q8_PRIVATE_QUALIFICATION) || !LIE_OUTPUT_Q8_PRIVATE_QUALIFICATION
#error "Q8 output addressing requires the private numerical qualifier"
#endif
#if defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) || \
    defined(LIE_QWEN_SSM_B_PINGPONG) || defined(LIE_QWEN_SSM_STRIPED_B) || \
    defined(LIE_QWEN_SSM_INPUT_LATE) || defined(LIE_QWEN_SSM_A_ROW_SERIAL) || \
    defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) || defined(LIE_QWEN_SSM_STAGE_MARK)
#error "Q8 output addressing preserves the original operand and stage ownership"
#endif
  static_assert(AddressMode >= 0 && AddressMode <= 1 && BM == 256 && BN == 128 &&
    BK == 2 && WM == 8 && WN == 1 && kRowGroup == 1 && !kHcMix && !kSsmConv &&
    !kAttention && !kHalfWeights && !kHcUpChains && !kSsmScratchReuse &&
    !kPreparedSsmWeights && !kSsmSlidingEpilogue && LIE_QWEN_SSM_PLANAR == 0);
#endif
#if defined(LIE_QWEN_SSM_FULL_TOKENS) && LIE_QWEN_SSM_FULL_TOKENS
  constexpr bool kFullTokenTile = true;
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    LIE_QWEN_SSM_PLANAR==0);
  static_assert(batch==2048);
#else
  constexpr bool kFullTokenTile = false;
#endif
#if defined(LIE_QWEN_SSM_SMALL_TILE) && LIE_QWEN_SSM_SMALL_TILE
  constexpr bool kQualifiedSsmSmallTile = true;
  static_assert(kSsmConv && BM==128 && BN==64 && (BK==2 || BK==4) &&
    WM==4 && WN==2 && kRowGroup==1 && !kHcMix && !kAttention &&
    !kHalfWeights && !kHcUpChains && !kSsmScratchReuse &&
    !kPreparedSsmWeights && !kSsmSlidingEpilogue && LIE_QWEN_SSM_PLANAR==0);
#else
  constexpr bool kQualifiedSsmSmallTile = false;
#endif
#if defined(LIE_QWEN_SSM_REGISTER_B) && LIE_QWEN_SSM_REGISTER_B
  constexpr bool kRegisterB = true;
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    LIE_QWEN_SSM_PLANAR==0);
#else
  constexpr bool kRegisterB = false;
#endif
#if defined(LIE_QWEN_SSM_REGISTER_SCALE_A) && LIE_QWEN_SSM_REGISTER_SCALE_A
  // Private native-tile qualification. Keep original codes in LDS and the
  // original half-scale bits with their consuming wave, freeing the scale
  // arena so BK4 fits the compiler's 64 KiB allocation envelope.
  constexpr bool kRegisterScaleA = true;
  constexpr bool kCompactA = true;
  static_assert(kSsmConv && BM==256 && BN==128 && (BK==2 || BK==4) &&
    WM==8 && WN==1 && kRowGroup==1 && !kHcMix && !kAttention &&
    !kHalfWeights && !kHcUpChains && !kSsmScratchReuse &&
    !kPreparedSsmWeights && !kSsmSlidingEpilogue && LIE_QWEN_SSM_PLANAR==0);
#elif defined(LIE_QWEN_SSM_COMPACT_A) && LIE_QWEN_SSM_COMPACT_A
  // Private qualification only: retain original Q8 codes/scales in LDS and
  // reconstruct the identical half operands at the matrix-fragment consumer.
  // Global fetch ownership, K order, B staging and the epilogue stay native.
  constexpr bool kCompactA = true;
  constexpr bool kRegisterScaleA = false;
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    LIE_QWEN_SSM_PLANAR==0);
#else
  constexpr bool kCompactA = false;
  constexpr bool kRegisterScaleA = false;
#endif
#if defined(LIE_QWEN_SSM_REGISTER_A) && LIE_QWEN_SSM_REGISTER_A
  constexpr bool kRegisterA = true;
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    LIE_QWEN_SSM_PLANAR==0);
#else
  constexpr bool kRegisterA = false;
#endif
  static_assert(!kCompactA || !kRegisterA);
  static_assert(!kRegisterScaleA || (!kRegisterB && !kQualifiedSsmSmallTile));
#if defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG
#if !defined(LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#error "SSM B ping-pong is an isolated numerical qualification only"
#endif
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    !kCompactA && !kRegisterA && !kRegisterB && !kFullTokenTile &&
    !kQualifiedSsmSmallTile && LIE_QWEN_SSM_PLANAR==0);
#if (defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B) || \
    (defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE) || \
    (defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) && LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) || \
    (defined(LIE_QWEN_SSM_A_ROW_SERIAL) && LIE_QWEN_SSM_A_ROW_SERIAL)
#error "SSM B ping-pong retains native fetch and matrix ownership"
#endif
#endif
#if defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
    !kCompactA && !kRegisterA && !kRegisterB && LIE_QWEN_SSM_PLANAR==0);
#if (defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE) || \
    (defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) && LIE_QWEN_SSM_K16_FRAGMENT_SERIAL)
#error "The cooperative B owner is a separate qualification axis"
#endif
#endif
#if defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
#endif
  // DenseF16SsmGemm already requires this M/K shape before launch.
  // Keep batch dynamic, including ragged token tiles and history tails.
  const std::size_t m = kSsmConv ? 16384 : runtime_m;
  const std::size_t k = kSsmConv ? 2560 : runtime_k;
  // Prepared Q8 operands affect only weight loading. kHalfWeights also
  // selects a different HC/input accumulation contract and must stay false.
  static_assert(!kPreparedSsmWeights || (kSsmConv && !kHalfWeights &&
    !kHcMix && !kAttention && !kHcUpChains && !kSsmScratchReuse &&
    BM==256 && BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1));
  constexpr bool kStoredHalf = kHalfWeights || kPreparedSsmWeights;
  static_assert(!kSsmSlidingEpilogue || (kSsmConv && !kStoredHalf &&
    !kHcMix && !kAttention && !kHcUpChains && !kSsmScratchReuse &&
    BM==256 && BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1));
#if defined(LIE_QWEN_SSM_TOKEN_REUSE) && LIE_QWEN_SSM_TOKEN_REUSE
  // A wider token tile shares each original Q8 load across two native-size
  // token cohorts. Keep two row fragments and eight token fragments per wave;
  // the existing eight transpose slices retire before the second cohort.
  constexpr bool kWave16 = true;
  static_assert(kSsmConv && BM==256 && BN==256 && BK==2 && WM==8 && WN==2 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
#elif defined(LIE_QWEN_SSM_FEATURE_REUSE) && LIE_QWEN_SSM_FEATURE_REUSE
  constexpr bool kWave16 = true;
  static_assert(kSsmConv && BM==512 && BN==128 && BK==1 && WM==16 && WN==1 &&
    kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
#elif defined(LIE_QWEN_SSM_WAVE16) && LIE_QWEN_SSM_WAVE16
  constexpr bool kWave16 = true;
  static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==2 &&
    !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
    !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue);
#else
  constexpr bool kWave16 = false;
#endif
  static_assert(WM * WN == (kWave16 ? 16 : 8), "qualified wave ownership");
#if defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
  static_assert(!kCompactA && !kRegisterA && !kRegisterB && !kFullTokenTile &&
                !kQualifiedSsmSmallTile);
#if defined(LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER) && LIE_QWEN_SSM_Q8_TOKEN256_QUALIFIER
  static_assert(kWave16 && BM==256 && BN==256 && BK==2 && WM==8 && WN==2);
#else
  static_assert(!kWave16);
#endif
#endif
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  static_assert(!kHcUpChains ||
                (kHalfWeights && kHcMix && BM == 256 && BN == 128));
  constexpr int kBlockThreads = (kHcUpChains || kWave16) ? 512 : 256;
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + kBlockThreads - 1) / kBlockThreads;
  constexpr int kBPer = (kBUnits + kBlockThreads - 1) / kBlockThreads;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  static_assert(!kSsmScratchReuse || (kSsmConv && !kHcMix && !kAttention &&
                !kHalfWeights && !kHcUpChains && BM == 256 && BN == 64 &&
                BK == 1 && WM == 8 && WN == 1 && kRowGroup == 1));
  constexpr int kSsmScratchSlices = kSsmScratchReuse ? 4 : 8;
  constexpr int kAChunks = BK * (kRegisterA ? 0 : BM) * (kCompactA ? 2 : 4);
  constexpr int kAScaleChunks = kCompactA && !kRegisterScaleA
      ? (BK * BM * sizeof(std::uint16_t) + 15) / 16 : 0;
#if defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG
  constexpr int kLdsChunks = kAChunks + kAScaleChunks + 2 * BK * BN * 4;
#else
  constexpr int kLdsChunks = kAChunks + kAScaleChunks + (kRegisterB ? 0 : BK * BN * 4);
#endif
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kComputeStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  // The smaller SSM feature tile retains the original per-wave 32-token
  // convolution transpose; its compute panels alone are not large enough.
  constexpr int kSsmTransposeChunks =
      kSsmConv ? kSsmScratchSlices * kSsmProjectionTileTokens * 36 * sizeof(float) / sizeof(uint4) : 0;
  constexpr int kNativeLdsStorage = kComputeStorage < kSsmTransposeChunks
                                ? kSsmTransposeChunks : kComputeStorage;
#if defined(LIE_QWEN_HC_PARALLEL_EPILOGUE) && LIE_QWEN_HC_PARALLEL_EPILOGUE
  static_assert(kHcMix && kHcUpChains && BM == 256 && BN == 128 && BK == 1);
  constexpr int kParallelGateChunks = 2 * 4 * 16 * (BM / 4 + 1) / 4;
  constexpr int kLdsStorage = kNativeLdsStorage < kParallelGateChunks
                                ? kParallelGateChunks : kNativeLdsStorage;
#else
  constexpr int kLdsStorage = kNativeLdsStorage;
#endif
  static_assert(kLdsStorage * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + kAChunks + kAScaleChunks);
  auto* s_codes = reinterpret_cast<uint4(*)[BM][2]>(s_lds);
  auto* s_scales = reinterpret_cast<std::uint16_t*>(s_lds + kAChunks);
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };
  const auto code_swizzle = [](int row, int c) { return c ^ ((row >> 1) & 1); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = (tid >> 5) / (kHcUpChains ? 2 : 1);
  const int chain = (tid >> 5) & 1;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
#ifdef LIE_QWEN_Q4_FINAL_QKV_TILES
  // Preserve the original logical coordinates for 48 Q/gate tiles
  // (token tile 15) and four K/V tiles (all 16 token tiles).
  const unsigned id = final_tile_id;
  const bool is_query = id < 48;
  const unsigned kv_slot = is_query ? 0 : id - 48;
  const int r_block = (is_query ? id : 48 + kv_slot / 16) * BM;
  const int t_block = (is_query ? 15 : kv_slot % 16) * BN;
#else
  const unsigned row_group = blockIdx.y / kRowGroup;
  const unsigned within = (blockIdx.y % kRowGroup) * gridDim.x + blockIdx.x;
  const int r_block = (row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block = (within / kRowGroup) * BN;
#endif

  // Weight fetch unit p of a thread: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * kBlockThreads) + tid;
    const int r = r_block + (kRegisterA ? tid : idx / BK);
    // Both SSM geometries cover full feature tiles and full K32 blocks.
    a_live[p] = kSsmConv || (idx < kAUnits && r < m_i);
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) *
                   (kStoredHalf ? 64 : (LIE_QWEN_SSM_PLANAR ? 32 : 34));
  }
#if defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
  std::uint32_t q8_row_offset[kAPer];
  if constexpr(AddressMode!=0) {
#pragma unroll
    for(int p=0;p<kAPer;++p)
      q8_row_offset[p]=lie_ssm_q8_native_row_offset(r_block,tid,p);
  }
  // The compiler's resource type is opaque, not a nullable C++ pointer.
  // Nonbuffer arms never consume it; the full native ISA audit checks DCE.
  const auto q8_resource=lie_ssm_q8_buffer(w);
#endif
#if defined(LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER
  std::uint32_t output_q8_row_offset[kAPer];
  if constexpr (AddressMode == 1) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p)
      output_q8_row_offset[p] = lie_output_q8_row_offset(r_block, tid, p);
  }
  const auto output_q8_resource = lie_output_q8_buffer(w);
#endif
#if defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B
  static_assert(kBPer==1 && kBlockThreads==256);
  const __half* b_word_ptr[4];
#pragma unroll
  for(unsigned p=0;p<4;++p) {
    uint64_t offset=0;
    const bool live=lie_ssm_b_striped_offset(t_block,tid,p,0,batch,&offset);
    b_word_ptr[p]=live?x+offset:nullptr;
  }
#else
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * kBlockThreads) + tid;
    const int t = t_block + (idx / BK);
#if defined(LIE_QWEN_PACKED_SSM_GRID4)
    static_assert(kBPer == 1);
    constexpr std::size_t stage_half = BN * BK * 32;
    b_ptr[p] = kFullTokenTile || (idx < kBUnits && t < static_cast<int>(batch))
        ? x + static_cast<std::size_t>(tile.token) * (k / (BK * 32)) * stage_half
            + (t - t_block) * (BK * 32) + (idx % BK) * 32
        : nullptr;
#elif defined(LIE_QWEN_GDN_PANEL16_INPUT)
    b_ptr[p] = kFullTokenTile || (idx < kBUnits && t < static_cast<int>(batch))
        ? x + (static_cast<std::size_t>(t) / 16u) * (16u * k) + (t % 16u) * 32
        : nullptr;
#else
    b_ptr[p] = kFullTokenTile || (idx < kBUnits && t < static_cast<int>(batch))
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
#endif
  }
#endif
  uint4 a_codes[kAPer][2];
  uint4 a_half[kStoredHalf ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  // The compact instance owns exactly two original blocks per thread. Scalar
  // vector members avoid an addressable lookahead array across the K loop.
  uint4 compact_a00, compact_a01, compact_a10, compact_a11;
  uint4 compact_a20, compact_a21, compact_a30, compact_a31;
  std::uint32_t compact_d0, compact_d1;
  uint2 next_scale_bits, current_scale_bits;
#if !defined(LIE_QWEN_SSM_B_PINGPONG) || !LIE_QWEN_SSM_B_PINGPONG
  uint4 b_data[kBPer][4];
#endif
  // The private full-token instance removes the conditional B load. Without
  // named register values the compiler promotes its addressable lookahead
  // array into another16 KiB of LDS. Preserve the native register staging,
  // including the exact four word fetches and later swizzled stores.
  uint4 full_b0, full_b1, full_b2, full_b3;
  // Register-A owns one complete feature row, both K32 blocks, per thread.
  // It retires these exact decoded values after the matrix loop's K64 stage.
  uint4 current_a[kRegisterA ? BK : 1][4];

  const auto fetch_stage = [&](int kb0) {
    if constexpr (kRegisterScaleA) {
      // Scalar vector members keep the prefetch live in registers across
      // WMMA; an addressable a_codes[p] array creates scratch traffic here.
      const auto* blk0=a_ptr[0]+static_cast<std::size_t>(kb0+tid%BK)*34;
      const auto* blk1=a_ptr[1]+static_cast<std::size_t>(kb0+tid%BK)*34;
      __builtin_memcpy(&compact_a00,blk0+2,16);
      __builtin_memcpy(&compact_a01,blk0+18,16);
      __builtin_memcpy(&compact_a10,blk1+2,16);
      __builtin_memcpy(&compact_a11,blk1+18,16);
      if constexpr(BK==4) {
        const auto* blk2=a_ptr[2]+static_cast<std::size_t>(kb0+tid%BK)*34;
        const auto* blk3=a_ptr[3]+static_cast<std::size_t>(kb0+tid%BK)*34;
        __builtin_memcpy(&compact_a20,blk2+2,16);
        __builtin_memcpy(&compact_a21,blk2+18,16);
        __builtin_memcpy(&compact_a30,blk3+2,16);
        __builtin_memcpy(&compact_a31,blk3+18,16);
      }
    } else if constexpr (kCompactA) {
      static_assert(kAPer == 2 && BK == 2 && kBlockThreads == 256);
      const auto* blk0 = a_ptr[0] + static_cast<std::size_t>(kb0 + tid % 2) * 34;
      const auto* blk1 = a_ptr[1] + static_cast<std::size_t>(kb0 + tid % 2) * 34;
      compact_d0 = *reinterpret_cast<const std::uint16_t*>(blk0);
      compact_d1 = *reinterpret_cast<const std::uint16_t*>(blk1);
      __builtin_memcpy(&compact_a00, blk0 + 2, 16);
      __builtin_memcpy(&compact_a01, blk0 + 18, 16);
      __builtin_memcpy(&compact_a10, blk1 + 2, 16);
      __builtin_memcpy(&compact_a11, blk1 + 18, 16);
    } else {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (kRegisterA ? p : ((p * kBlockThreads) + tid) % BK);
      const bool live = kSsmConv || (a_live[p] && kb < num_kb);
      if constexpr (kStoredHalf) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(kb) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      }
#if LIE_QWEN_SSM_PLANAR
      else {
        const std::size_t row=r_block+((p*kBlockThreads+tid)/BK);
#if LIE_QWEN_SSM_PLANAR == 2
        const std::size_t block=row*static_cast<std::size_t>(num_kb)+kb;
        const auto* panel=w_bytes+(block/8)*272;
        const auto* codes=reinterpret_cast<const uint4*>(panel+16+(block%8)*32);
        a_d[p]=reinterpret_cast<const std::uint16_t*>(panel)[block%8];
#else
        const auto* scales=reinterpret_cast<const std::uint16_t*>(
            w_bytes+static_cast<std::size_t>(m)*k);
        const auto* codes=reinterpret_cast<const uint4*>(
            a_ptr[p]+static_cast<std::size_t>(kb)*32);
        a_d[p]=scales[row*static_cast<std::size_t>(num_kb)+kb];
#endif
        a_codes[p][0]=codes[0];
        a_codes[p][1]=codes[1];
      }
#else
#if defined(LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
      else if constexpr(AddressMode!=0) {
        const std::uint32_t offset=lie_ssm_q8_native_stage_offset(
            q8_row_offset[p],static_cast<std::uint32_t>(kb0),tid);
        if constexpr(AddressMode==2) {
          a_d[p]=lie_ssm_q8_buffer_scale(q8_resource,offset);
          a_codes[p][0]=lie_ssm_q8_buffer_codes(q8_resource,offset+2);
          a_codes[p][1]=lie_ssm_q8_buffer_codes(q8_resource,offset+18);
        } else {
          const std::uint8_t *blk=w_bytes+offset;
          a_d[p]=*reinterpret_cast<const std::uint16_t *>(blk);
          __builtin_memcpy(&a_codes[p][0],blk+2,16);
          __builtin_memcpy(&a_codes[p][1],blk+18,16);
        }
      }
#endif
#if defined(LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER) && LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER
      else if constexpr (AddressMode == 1) {
        const std::uint32_t offset = lie_output_q8_stage_offset(
            output_q8_row_offset[p], static_cast<std::uint32_t>(kb0), tid);
        a_d[p] = lie_output_q8_buffer_scale(output_q8_resource, offset);
        a_codes[p][0] = lie_output_q8_buffer_codes(output_q8_resource, offset + 2);
        a_codes[p][1] = lie_output_q8_buffer_codes(output_q8_resource, offset + 18);
      }
#endif
      else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        if constexpr (!kRegisterScaleA)
          a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
#endif
    }
    }
    if constexpr (kRegisterScaleA) {
      // One original feature row per lane; WM8/WN1 gives every wave exactly
      // its own 32 rows. Current bits survive the next-stage prefetch.
#if defined(LIE_QWEN_SSM_REGISTER_SCALE_A) && LIE_QWEN_SSM_REGISTER_SCALE_A
      const auto load_scale=[&](unsigned kb) {
        const std::uint64_t block=lie_ssm_scale_source_block(r_block,tid,kb0,kb);
        return static_cast<std::uint32_t>(
            *reinterpret_cast<const std::uint16_t*>(w_bytes+block*34));
      };
      next_scale_bits=make_uint2(
          lie_ssm_scale_pack_pair(load_scale(0),load_scale(1)),
          BK==4?lie_ssm_scale_pack_pair(load_scale(2),load_scale(3)):0U);
#endif
    }
#if (!defined(LIE_QWEN_SSM_INPUT_LATE) || !LIE_QWEN_SSM_INPUT_LATE) && \
    (!defined(LIE_QWEN_SSM_REGISTER_B) || !LIE_QWEN_SSM_REGISTER_B)
#if defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG
    // Publish the next original B panel into a different arena before matrix
    // work. The native end/entry barriers retire the old panel and publish the
    // next one. Global-load completion before these stores is a charged cost;
    // this is not a direct global-to-LDS asynchronous instruction.
    static_assert(kBPer==1 && kBlockThreads==256);
    const unsigned token=tid/BK, kk=tid%BK;
    const unsigned slot=lie_ssm_b_pingpong_slot(kb0,kk);
    const auto* src=b_ptr[0]?reinterpret_cast<const uint4*>(
        b_ptr[0]+(kb0+kk)*32):nullptr;
#pragma unroll
    for(unsigned c=0;c<4;++c)
      s_b[slot][token][swizzle(token,c)]=src?src[c]:make_uint4(0u,0u,0u,0u);
#elif defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B
#pragma unroll
    for(unsigned p=0;p<4;++p) {
      const auto* ptr=b_word_ptr[p];
      b_data[0][p]=ptr?*reinterpret_cast<const uint4*>(ptr+kb0*32):make_uint4(0u,0u,0u,0u);
    }
#else
    if constexpr (kFullTokenTile) {
      static_assert(kBPer==1 && kBlockThreads==256 && BK==2);
      const auto* src = reinterpret_cast<const uint4*>(b_ptr[0] +
                                                      (kb0 + tid % BK) * 32);
      full_b0=src[0];full_b1=src[1];full_b2=src[2];full_b3=src[3];
      asm volatile("" : "+v"(full_b0.x), "+v"(full_b0.y),
        "+v"(full_b0.z), "+v"(full_b0.w), "+v"(full_b1.x),
        "+v"(full_b1.y), "+v"(full_b1.z), "+v"(full_b1.w),
        "+v"(full_b2.x), "+v"(full_b2.y), "+v"(full_b2.z),
        "+v"(full_b2.w), "+v"(full_b3.x), "+v"(full_b3.y),
        "+v"(full_b3.z), "+v"(full_b3.w));
    } else {
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      if (kFullTokenTile || (b_ptr[p] != nullptr && (kSsmConv || kb < num_kb))) {
#if defined(LIE_QWEN_PACKED_SSM_GRID4)
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] +
            (kb0 / BK) * (BN * BK * 32));
#elif defined(LIE_QWEN_PACKED_SSM_ALPHA)
        const int token = t_block + ((p * kBlockThreads + tid) / BK);
        const std::size_t panel =
            static_cast<std::size_t>(token / 128) * (k / 64) + kb / 2;
        const auto* src = reinterpret_cast<const uint4*>(x +
            lie_ssm_packed_panel_offset(panel, token % 128, (kb % 2) * 32));
#elif defined(LIE_QWEN_GDN_PANEL16_INPUT)
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 16u * 32));
#else
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#endif
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    }
#endif
#endif
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  const auto commit_stage = [&](int kb0) {
    if constexpr (kRegisterScaleA) {
      const int row0=tid/BK, row1=row0+256/BK, kk=tid%BK;
      s_codes[kk][row0][code_swizzle(row0,0)]=compact_a00;
      s_codes[kk][row0][code_swizzle(row0,1)]=compact_a01;
      s_codes[kk][row1][code_swizzle(row1,0)]=compact_a10;
      s_codes[kk][row1][code_swizzle(row1,1)]=compact_a11;
      if constexpr(BK==4) {
        const int row2=row0+128, row3=row0+192;
        s_codes[kk][row2][code_swizzle(row2,0)]=compact_a20;
        s_codes[kk][row2][code_swizzle(row2,1)]=compact_a21;
        s_codes[kk][row3][code_swizzle(row3,0)]=compact_a30;
        s_codes[kk][row3][code_swizzle(row3,1)]=compact_a31;
      }
      current_scale_bits=next_scale_bits;
    } else if constexpr (kCompactA) {
      const int row0 = tid / 2;
      const int row1 = row0 + 128;
      const int kk = tid % 2;
      s_codes[kk][row0][code_swizzle(row0, 0)] = compact_a00;
      s_codes[kk][row0][code_swizzle(row0, 1)] = compact_a01;
      s_codes[kk][row1][code_swizzle(row1, 0)] = compact_a10;
      s_codes[kk][row1][code_swizzle(row1, 1)] = compact_a11;
      s_scales[kk * BM + row0] = static_cast<std::uint16_t>(compact_d0);
      s_scales[kk * BM + row1] = static_cast<std::uint16_t>(compact_d1);
    } else {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * kBlockThreads) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kStoredHalf) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          if constexpr (kRegisterA) current_a[p][c] = v;
          else s_a[kk][row][LIE_QWEN_SSM_LDS_SLOT(kk,row,c)] = v;
        }
      }
    }
    }
#if !defined(LIE_QWEN_SSM_REGISTER_B) || !LIE_QWEN_SSM_REGISTER_B
#if defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG
    // B was published by fetch_stage; no VGPR lookahead copy survives here.
#elif defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B
#pragma unroll
    for(unsigned p=0;p<4;++p) {
      const lie_ssm_b_word_task task=lie_ssm_b_striped_task(tid,p);
      s_b[task.k32][task.token][swizzle(task.token,task.word)]=b_data[0][p];
    }
#else
    if constexpr (kFullTokenTile) {
      const int t=tid/BK,kk=tid%BK;
      s_b[kk][t][swizzle(t,0)]=full_b0;
      s_b[kk][t][swizzle(t,1)]=full_b1;
      s_b[kk][t][swizzle(t,2)]=full_b2;
      s_b[kk][t][swizzle(t,3)]=full_b3;
    } else {
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * kBlockThreads) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#if defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE
        // Load only the current input stage, never retain the next B panel
        // across the WMMA accumulators. Weight lookahead stays unchanged.
        const auto* src = b_ptr[p] ? reinterpret_cast<const uint4*>(
            b_ptr[p] + (kb0 + kk) * 32) : nullptr;
        s_b[kk][t][swizzle(t, c)] = src ? src[c] : make_uint4(0u,0u,0u,0u);
#else
        s_b[kk][t][LIE_QWEN_SSM_LDS_SLOT(kk,t,c)] = b_data[p][c];
#endif
      }
    }
    }
#endif
#endif
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[(kHalfWeights && !kHcUpChains) ? kWaveRowTiles : 1]
              [(kHalfWeights && !kHcUpChains) ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

#ifdef LIE_QWEN_SSM_STAGE_MARK
  LIE_QWEN_SSM_STAGE_MARK(0);
#endif
  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage(kb0);
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
#if defined(LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER) && LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER
    // Private matched compiler-scheduling experiment only. The two CTA
    // barriers, loads/stores, arithmetic and their memory lifetime stay.
#if !defined(LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER) || !LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#error "SSM prefetch fence comparison requires the private qualifier"
#endif
#if (defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG) || \
    (defined(LIE_QWEN_SSM_STRIPED_B) && LIE_QWEN_SSM_STRIPED_B) || \
    (defined(LIE_QWEN_SSM_INPUT_LATE) && LIE_QWEN_SSM_INPUT_LATE) || \
    (defined(LIE_QWEN_SSM_A_ROW_SERIAL) && LIE_QWEN_SSM_A_ROW_SERIAL) || \
    (defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) && LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) || \
    defined(LIE_QWEN_SSM_STAGE_MARK)
#error "SSM prefetch fence comparison preserves native stage/fragment ownership"
#endif
    static_assert(kSsmConv && BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
      kRowGroup==1 && !kHcMix && !kAttention && !kHalfWeights && !kHcUpChains &&
      !kSsmScratchReuse && !kPreparedSsmWeights && !kSsmSlidingEpilogue &&
      !kCompactA && !kRegisterA && !kRegisterB && !kFullTokenTile &&
      !kQualifiedSsmSmallTile && !kWave16 && LIE_QWEN_SSM_PLANAR==0);
    if constexpr (!RelaxPrefetchFence) __builtin_amdgcn_sched_barrier(0);
#else
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
#if defined(LIE_QWEN_SSM_K16_FRAGMENT_SERIAL) && LIE_QWEN_SSM_K16_FRAGMENT_SERIAL
      // Visit low then high K16 for every accumulator, as in the native body,
      // while retiring one half of both operand panels before loading the next.
      // No global fetch, cooperative staging or LDS request is duplicated.
      static_assert(kSsmConv && !kHalfWeights && !kHcUpChains &&
                    !kCompactA && !kRegisterA && !kRegisterB &&
                    BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
                    kRowGroup==1 && !kHcMix && !kAttention &&
                    !kSsmScratchReuse && !kPreparedSsmWeights &&
                    !kSsmSlidingEpilogue && LIE_QWEN_SSM_PLANAR==0);
#pragma unroll
      for(int slice=0;slice<2;++slice) {
        v16h a_fragment[kWaveRowTiles];
#pragma unroll
        for(int i=0;i<kWaveRowTiles;++i) {
          const int row=(((wave_row*kWaveRowTiles)+i)*16)+sub_lane;
          uint4 words[2];
#pragma unroll
          for(int q=0;q<2;++q)words[q]=s_a[kb][row][swizzle(row,q+slice*2)];
          __builtin_memcpy(&a_fragment[i],words,32);
        }
#pragma unroll
        for(int j=0;j<kWaveTokTiles;++j) {
          const int t=(((wave_tok*kWaveTokTiles)+j)*16)+sub_lane;
          uint4 words[2];
#pragma unroll
          for(int q=0;q<2;++q)words[q]=s_b[kb][t][swizzle(t,q+slice*2)];
          v16h b_fragment;
          __builtin_memcpy(&b_fragment,words,32);
#pragma unroll
          for(int i=0;i<kWaveRowTiles;++i)
            acc[i][j]=Wmma(a_fragment[i],b_fragment,acc[i][j]);
        }
        // Compiler lifetime boundary only; no device or CTA synchronization.
        __builtin_amdgcn_sched_barrier(0);
      }
#elif defined(LIE_QWEN_SSM_A_ROW_SERIAL) && LIE_QWEN_SSM_A_ROW_SERIAL
      // Private qualification instance only. Keep one output-row fragment
      // live while visiting its token tiles. This rereads B from LDS for the
      // second row tile; global A/B lookahead and each accumulator's K order
      // are unchanged. The tradeoff must be measured as a complete operator.
      static_assert(kSsmConv && !kHalfWeights && !kHcUpChains &&
                    BM == 256 && BN == 128 && BK == 2 && WM == 8 && WN == 1);
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        uint4 a[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) a[q] = s_a[kb][row][swizzle(row, q)];
        v16h a_lo, a_hi;
        __builtin_memcpy(&a_lo, &a[0], 32);
        __builtin_memcpy(&a_hi, &a[2], 32);
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
          uint4 b[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) b[q] = s_b[kb][t][swizzle(t, q)];
          v16h b_lo, b_hi;
          __builtin_memcpy(&b_lo, &b[0], 32);
          __builtin_memcpy(&b_hi, &b[2], 32);
          acc[i][j] = Wmma(a_lo, b_lo, acc[i][j]);
          acc[i][j] = Wmma(a_hi, b_hi, acc[i][j]);
        }
        // Compiler anchor: keep the next A row out of this fragment lifetime.
        // This does not add a GPU barrier or change cross-wave ownership.
        __builtin_amdgcn_sched_barrier(0);
      }
#else
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        if constexpr (kCompactA) {
          const uint4 codes0 = s_codes[kb][row][code_swizzle(row, 0)];
          const uint4 codes1 = s_codes[kb][row][code_swizzle(row, 1)];
          const std::uint32_t words[8] = {
              codes0.x, codes0.y, codes0.z, codes0.w,
              codes1.x, codes1.y, codes1.z, codes1.w};
          std::uint16_t scale_bits;
          if constexpr (kRegisterScaleA) {
            // Both lane halves execute the exchange before reconstructing
            // the unchanged native half operand. No cross-wave exchange.
#if defined(LIE_QWEN_SSM_REGISTER_SCALE_A) && LIE_QWEN_SSM_REGISTER_SCALE_A
            const std::uint32_t pair=kb<2?current_scale_bits.x:current_scale_bits.y;
            const std::uint32_t own_scale=lie_ssm_scale_unpack_pair(pair,kb&1);
            scale_bits=static_cast<std::uint16_t>(__shfl(own_scale,
                lie_ssm_scale_source_lane(i,sub_lane),32));
#endif
          } else {
            scale_bits=s_scales[kb * BM + row];
          }
          const __half2 scale2 = __half2half2(
              __builtin_bit_cast(__half, scale_bits));
          __half2 h[16];
#pragma unroll
          for (int q = 0; q < 8; ++q)
            CodesToHalves(words[q] ^ 0x80808080U, magic, scale2, zero2,
                          h[2 * q], h[2 * q + 1]);
          __builtin_memcpy(&a_lo[i], &h[0], 32);
          __builtin_memcpy(&a_hi[i], &h[8], 32);
          continue;
        }
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < (kHcUpChains ? 2 : 4); ++q) {
          if constexpr (kRegisterA) {
            // Each lane owns feature wave*32+lane. Both lane halves need
            // the same sixteen-row fragment for WMMA. Every lane executes
            // every exchange; no inactive-lane value or new rounding is used.
            const uint4 own=current_a[kb][q];
            const int source=sub_lane+i*16;
            c[q]=make_uint4(__shfl(own.x,source,32),__shfl(own.y,source,32),
                           __shfl(own.z,source,32),__shfl(own.w,source,32));
          } else {
            c[q] = s_a[kb][row][LIE_QWEN_SSM_LDS_SLOT(kb,row,q + (kHcUpChains ? chain * 2 : 0))];
          }
        }
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        if constexpr (!kHcUpChains)
          __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
#if defined(LIE_QWEN_SSM_REGISTER_B) && LIE_QWEN_SSM_REGISTER_B
        // An inactive token reads the valid first input vector, then selects
        // all-zero operand bits. The source offset stays in bounds without
        // placing the full live accumulator set across a divergent load path.
        std::uint64_t input_offset = 0;
        const bool input_live = lie_ssm_register_b_offset(t_block, j, sub_lane,
            kb0, kb, batch, &input_offset);
#endif
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < (kHcUpChains ? 2 : 4); ++q) {
#if defined(LIE_QWEN_SSM_REGISTER_B) && LIE_QWEN_SSM_REGISTER_B
          // Same existing F16 values, now delivered at the actual B-fragment
          // consumer. Both lane halves execute each read; inactive token rows
          // are zeroed exactly as in the native cooperative B staging.
          uint4 raw = reinterpret_cast<const uint4*>(x + input_offset)[q];
          asm volatile("" : "+v"(raw.x), "+v"(raw.y), "+v"(raw.z), "+v"(raw.w));
          c[q] = input_live ? raw : make_uint4(0u,0u,0u,0u);
#else
#if defined(LIE_QWEN_SSM_B_PINGPONG) && LIE_QWEN_SSM_B_PINGPONG
          c[q] = s_b[lie_ssm_b_pingpong_slot(kb0,kb)][t][swizzle(t,q)];
#else
          c[q] = s_b[kb][t][LIE_QWEN_SSM_LDS_SLOT(kb,t,q + (kHcUpChains ? chain * 2 : 0))];
#endif
#endif
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        if constexpr (!kHcUpChains)
          __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          if constexpr (kHalfWeights && !kHcUpChains)
            acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
          else if constexpr (!kHcUpChains)
            acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
#if defined(LIE_QWEN_SSM_REGISTER_B) && LIE_QWEN_SSM_REGISTER_B
        // Bound the direct B-fragment lifetime. This compiler anchor adds no
        // device or CTA barrier and preserves every accumulator's K16 order.
        __builtin_amdgcn_sched_barrier(0);
#endif
#if (defined(LIE_QWEN_SSM_FEATURE_REUSE) && LIE_QWEN_SSM_FEATURE_REUSE) || \
    (defined(LIE_QWEN_SSM_TOKEN_REUSE) && LIE_QWEN_SSM_TOKEN_REUSE)
        // Bound B-fragment lifetime across useful-output tiles. This is a
        // compiler scheduling anchor, not an extra device/CTA barrier.
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
#endif
    }
    __syncthreads();
  }

#ifdef LIE_QWEN_SSM_STAGE_MARK
  LIE_QWEN_SSM_STAGE_MARK(1);
#endif
  if constexpr (kHalfWeights && !kHcUpChains) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv && kRowGroup == 1);
    constexpr unsigned stride = 36, dim = 256, width = 6144, kvwidth = 512;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query = projection_head < 48 && (projection_head % 2) == 0;
    const bool key = projection_head >= 48 && projection_head < 50;
    const bool gate = projection_head < 48 && (projection_head % 2) == 1;
    const unsigned head =
        projection_head < 48 ? projection_head / 2 : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            const float freq = rope::LieRopeFrequency(attention.rope, attention.theta, lane_id, 64);
            float sn = 0.0F, cs = 0.0F;
            sincosf(rope::RopePosition(
                        attention.rope, *attention.position + tok, lane_id) *
                        freq,
                    &sn, &cs);
            rope::LieRopeScale(attention.rope, &sn, &cs);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
#if defined(LIE_QWEN_HC_PARALLEL_EPILOGUE) && LIE_QWEN_HC_PARALLEL_EPILOGUE
#include "hc_mix_parallel_epilogue.inc"
#else
    static_assert((BM == 128 || BM == 256) && (BN == 64 || BN == 128) &&
                  BK == 1 && WM == 4 && WN == 2);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group && (!kHcUpChains || chain == 0)) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        if constexpr (kHcUpChains) {
          // Each wave pair owns the original low/high K16 sums. Publish low,
          // then add high in F32 in the same order before any sigmoid/mix.
          if (chain == 1 && wave_tok == token_group) {
#pragma unroll
            for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
              for (int l = 0; l < 8; ++l) {
                const unsigned row =
                    (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
                const unsigned pos =
                    (row % 4) * kPlane + sub_lane * kStreamStride + row / 4;
                gates[pos] = gates[pos] + acc[i][j][l];
              }
            }
          }
          __syncthreads();
        }
        // A half-wave writes all 64 hidden values of one token. The stream
        // planes are padded to avoid the gate transpose's LDS bank conflicts.
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        // Smaller hidden tiles use only the lanes of 16 token rows.
        // All threads still reach both surrounding block barriers.
        if (token_in_tile < 16 && token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
#if defined(LIE_HC_Q4_DEFER_RESIDUAL_PANEL)
            const auto r = Load4(xn + token * m + stream * hidden + h);
            const auto prior = Load4(prior_out + token * hidden + h);
            const auto residual = ApplyResidual4(r,prior,prior_weight[token * 4 + stream]);
            const float4 v = NormViewNormalize4(residual,norm_gamma + stream * hidden + h,
                                               norm_scales[token * 4 + stream]);
#elif defined(LIE_HC_Q8_NORM_VIEW) && LIE_HC_Q8_NORM_VIEW
            const float4 v = NormViewLoad4(xn + token * m + stream * hidden + h,
                norm_gamma + stream * hidden + h, norm_scales[token * 4 + stream]);
#else
            const float4 v = Load4(xn + token * m + stream * hidden + h);
#endif
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
#if defined(LIE_QWEN_PACKED_SSM_HC)
          auto* packed = static_cast<__half*>(mixed_q8) +
              lie_ssm_packed_input_offset(token, h, hidden);
          *reinterpret_cast<__half2*>(packed) = __floats2half2_rn(value.x, value.y);
          *reinterpret_cast<__half2*>(packed + 2) = __floats2half2_rn(value.z, value.w);
#else
#if defined(LIE_HC_Q4_DEFER_RESIDUAL_PANEL)
          if constexpr (kPublishMixedF32)
#endif
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h + 2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
#endif
        }
        __syncthreads();
      }
    }
    return;
#endif
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(kSsmScratchSlices * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
#if defined(LIE_QWEN_SSM_TAP_CACHE_QUALIFIER) && LIE_QWEN_SSM_TAP_CACHE_QUALIFIER
  // The GEMM's final CTA barrier has retired its A/B panels. Each wave keeps
  // its own32 immutable coefficient vectors beyond the original36KiB output
  // transpose. This fits the existing48KiB allocation; no new CTA barrier.
  constexpr unsigned kTapCacheOffset =
      8 * kSsmProjectionTileTokens * kOutputStride * sizeof(float) / sizeof(uint4);
  static_assert(kSsmConv && kSsmScratchSlices==8 && kWaveRowTiles==2 &&
                !kSsmScratchReuse && !kWave16 && !kSsmSlidingEpilogue);
  static_assert(kTapCacheOffset + 8 * 32 <= kLdsStorage);
  float4* const tap_cache = reinterpret_cast<float4*>(s_lds + kTapCacheOffset);
  const unsigned tap_row = r_block + wave_row * kWaveRowTiles * 16 + lane_id;
  tap_cache[wave_id * 32 + lane_id] = tap_row < 10240
      ? *reinterpret_cast<const float4*>(conv_w + static_cast<std::size_t>(tap_row) * 4)
      : make_float4(0.0F,0.0F,0.0F,0.0F);
  __builtin_amdgcn_wave_barrier();
#endif
  constexpr unsigned kCohortWaves = kSsmScratchReuse ? 4 : 8;
  constexpr unsigned kCohorts = (kSsmScratchReuse || kWave16) ? 2 : 1;
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) +
      (kCohorts == 2 ? wave_id % kCohortWaves : wave_id) *
          kOutputTokens * kOutputStride;
  // The GEMM's final block barrier above retires all A/B readers. The private
  // scratch slices can now be reused by two complete-wave cohorts. Every
  // thread reaches the cohort barrier, including inactive cohort waves.
#pragma unroll
  for (unsigned cohort = 0; cohort < kCohorts; ++cohort) {
    if (kCohorts == 1 || static_cast<unsigned>(wave_id / kCohortWaves) == cohort) {
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; i += 2) {
        // Diagnostic feature ownership: one lane retains one channel's four
        // taps across all token tiles. The original matrix loop and transpose
        // above are unchanged; no persistent layout or precision changes.
        const unsigned sliding_row = r_block +
            ((wave_row * kWaveRowTiles + i) * 16) + lane_id;
        float4 sliding_taps{};
        if constexpr (kSsmSlidingEpilogue) {
          if (sliding_row < 10240)
            sliding_taps = *reinterpret_cast<const float4*>(
                conv_w + static_cast<std::size_t>(sliding_row) * 4);
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
          for (unsigned group = 0; group < kOutputGroups; ++group) {
            // scratch[token][row], with 32 output rows per token.
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                           half_id] = acc[i][j + group][l];
              tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                           (2 * l) + half_id] = acc[i + 1][j + group][l];
            }
          }
          __builtin_amdgcn_wave_barrier();
          const std::size_t r0 =
              static_cast<std::size_t>(r_block) +
              static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
          const std::size_t t0 =
              static_cast<std::size_t>(t_block) +
              static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
#if defined(LIE_QWEN_PACKED_SSM_GRID4)
#include "ssm_packed_rolling_epilogue.inc"
#else
          if constexpr (kSsmSlidingEpilogue) {
            // Neighbor lanes cover consecutive channels. A 32-token tile is
            // read once per feature, carrying the previous three exact F32
            // values instead of reloading overlapping four-tap windows.
            // The first three outputs still belong to SsmConvBoundaryKernel.
            float x0 = 0.0F, x1 = 0.0F, x2 = 0.0F;
#pragma unroll
            for (unsigned tok_l = 0; tok_l < kOutputTokens; ++tok_l) {
              const std::size_t tok = t0 + tok_l;
              if (tok < batch) {
                const float current = tile_scratch[tok_l * kOutputStride + lane_id];
                if (sliding_row >= 10240 || tok_l < 3 ||
                    tok_l >= kOutputTokens - 3 || tok + 3 >= batch)
                  y[tok * m + sliding_row] = current;
                if (sliding_row < 10240 && tok_l >= 3)
                  conv_out[tok * 10240 + sliding_row] =
                      SsmConv4Value(sliding_taps, x0, x1, x2, current);
                x0 = x1;
                x1 = x2;
                x2 = current;
              }
            }
          } else {
#pragma unroll
          for (unsigned group = 0; group < kOutputGroups; ++group) {
            // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
            const int tok_l = (lane_id >> 1) + group * 16;
            const int row_l = (lane_id & 1) * 16;
            const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
            const auto* src = reinterpret_cast<const float4*>(
                tile_scratch + (tok_l * kOutputStride) + row_l);
            if constexpr (kSsmConv) {
              static_assert(kRegisterScaleA || kQualifiedSsmSmallTile || kWave16 || (BN == 128 && BK == 2 &&
                             ((BM == 256 && WM == 8 && WN == 1) ||
                              (BM == 256 && WM == 4 && WN == 2) ||
                              (BM == 128 && WM == 4 && WN == 2))) ||
                            (BM == 256 && BN == 64 && BK == 1 && WM == 8 && WN == 1) ||
                            (BM == 128 && BN == 256 && BK == 2 && WM == 4 && WN == 2));
              static_assert(!kHcMix && (kRowGroup == 1 || kRowGroup == 4));
              constexpr std::uint32_t channels = 10240;
              if (kFullTokenTile || tok < batch) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  const unsigned row = r0 + row_l + v * 4;
                  // Every float4 row fits the SSM M16384 grid.
                  const float4 current = src[v];
                  if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                      (!kFullTokenTile && tok + 3 >= batch)) {
                    *reinterpret_cast<float4*>(y + tok * m + row) = current;
                  }
                  if (row < channels && tok_l >= 3) {
                    const float4 x0 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                    const float4 x1 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                    const float4 x2 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
#if defined(LIE_QWEN_SSM_TAP_CACHE_QUALIFIER) && LIE_QWEN_SSM_TAP_CACHE_QUALIFIER
                    const unsigned tap = wave_id * 32 + row_l + v * 4;
                    const float4 w0 = tap_cache[tap + 0];
                    const float4 w1 = tap_cache[tap + 1];
                    const float4 w2 = tap_cache[tap + 2];
                    const float4 w3 = tap_cache[tap + 3];
#else
                    const float4 w0 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                    const float4 w1 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                    const float4 w2 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                    const float4 w3 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
#endif
                    const float4 value{
                        SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                        SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                        SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                        SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                    *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                        value;
                  }
                }
              }
            } else {
              if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
                auto* dst = reinterpret_cast<float4*>(
                    y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  dst[q] = src[q];
                }
              } else if (tok < batch) {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                  const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
                  if (r < m) {
                    y[(tok * m) + r] =
                        tile_scratch[(tok_l * kOutputStride) + row_l + q];
                  }
                }
              }
            }
          }
          }
#endif
          __builtin_amdgcn_wave_barrier();
        }
      }
    } // Active complete-wave cohort; no block barrier inside this predicate.
    if constexpr (kSsmScratchReuse || kWave16) {
      if (cohort == 0) __syncthreads(); // Every scratch slice retires before reuse.
    }
  }
#ifdef LIE_QWEN_SSM_STAGE_MARK
  LIE_QWEN_SSM_STAGE_MARK(2);
#endif
#ifdef LIE_QWEN_SSM_LDS_SLOT_DEFAULT
#undef LIE_QWEN_SSM_LDS_SLOT_DEFAULT
#undef LIE_QWEN_SSM_LDS_SLOT
#endif
