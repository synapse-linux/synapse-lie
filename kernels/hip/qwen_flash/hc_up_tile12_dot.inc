// SPDX-License-Identifier: MIT
// Native wave32 mixing dot and reduction, shared by both row publishers.
  const uint4 row_words = directory[__builtin_amdgcn_readfirstlane(h)];
  const uint32_t descriptors[4] = {row_words.x, row_words.y, row_words.z, row_words.w};
  float acc[kStreams]{};
#pragma unroll
  for (unsigned step = 0; step < 3; ++step) {
    if (step == 2 && lane >= 16)
      continue;
    const unsigned i = step * 128 + lane * 4;
    const float4 x = *reinterpret_cast<const float4*>(lo + i);
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      const uint32_t descriptor = descriptors[s];
      const uint32_t start = (descriptor & HC_UP_TILE12_OFFSET_MASK) << 6;
      const uint32_t tag0 = (descriptor >> HC_UP_TILE12_FIRST_SHIFT) & HC_UP_TILE12_TAG_MASK;
      const uint32_t tag1 = descriptor >> HC_UP_TILE12_SECOND_SHIFT;
      const uint32_t size0 = (tag0 & HC_TILE_COMPACT_FLAG) ? HC_TILE_PACKED_BYTES : HC_TILE_RAW_BYTES;
      const uint32_t size1 = (tag1 & HC_TILE_COMPACT_FLAG) ? HC_TILE_PACKED_BYTES : HC_TILE_RAW_BYTES;
      const uint32_t offset = step == 0 ? start : start + size0 + (step == 2 ? size1 : 0);
      const auto* tile = w + offset;
      const uint32_t tag = step == 0 ? tag0 : tag1;
      uint2 packed;
      if (step < 2 && (tag & HC_TILE_COMPACT_FLAG)) {
        const uint32_t lo = reinterpret_cast<const uint32_t*>(tile)[lane];
        const uint16_t hi = reinterpret_cast<const uint16_t*>(tile + 128)[lane];
        uint32_t pairs[2];
        hc_tile_decode_lane(lo, hi, tag, pairs);
        packed = {pairs[0], pairs[1]};
      } else {
        packed = reinterpret_cast<const uint2*>(tile)[lane];
      }
      const __half2 a = __builtin_bit_cast(__half2, packed.x);
      const __half2 b = __builtin_bit_cast(__half2, packed.y);
      acc[s] = __fmaf_rn(__half2float(__low2half(a)), x.x, acc[s]);
      acc[s] = __fmaf_rn(__half2float(__high2half(a)), x.y, acc[s]);
      acc[s] = __fmaf_rn(__half2float(__low2half(b)), x.z, acc[s]);
      acc[s] = __fmaf_rn(__half2float(__high2half(b)), x.w, acc[s]);
    }
  }
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s)
    acc[s] = WaveSum(acc[s]);
