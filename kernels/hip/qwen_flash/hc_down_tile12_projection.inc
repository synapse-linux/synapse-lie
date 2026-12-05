// SPDX-License-Identifier: MIT
// Included in the native and fused HC-down kernels.
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x % 32;
    const unsigned wave = threadIdx.x / 32;
    constexpr unsigned tiles_per_row = K / HC_TILE_WORDS;
    static_assert(tiles_per_row == waves * 5);
    uint32_t wave_offsets[5];
    // Store the first four offsets together for each of the 16 waves.
    // The last 16 words are the fifth offset for each wave.
    const unsigned uniform_wave = __builtin_amdgcn_readfirstlane(wave);
    const auto *directory = offsets + row * tiles_per_row;
    const uint4 first = reinterpret_cast<const uint4 *>(directory)[uniform_wave];
    wave_offsets[0] = first.x;
    wave_offsets[1] = first.y;
    wave_offsets[2] = first.z;
    wave_offsets[3] = first.w;
    wave_offsets[4] = directory[waves * 4 + uniform_wave];
    float sum = 0.0f;
#pragma unroll
    for (unsigned part = 0; part < 5; ++part) {
        const unsigned tile = part * waves + wave;
        const unsigned i = tile * HC_TILE_WORDS + lane * 4;
        uint2 packed;
        const uint32_t tile_offset = wave_offsets[part];
        const auto *tile_data = weights + (tile_offset & ~uint32_t{HC_TILE_OFFSET_MASK});
        if (tile_offset & HC_TILE_COMPACT_FLAG) {
            const uint32_t lo = reinterpret_cast<const uint32_t *>(tile_data)[lane];
            const uint16_t hi = reinterpret_cast<const uint16_t *>(tile_data + 128)[lane];
            uint32_t pairs[2];
            hc_tile_decode_lane(lo, hi, tile_offset, pairs);
            packed = {pairs[0], pairs[1]};
        } else {
            packed = reinterpret_cast<const uint2 *>(tile_data)[lane];
        }

        const __half2 lo = __builtin_bit_cast(__half2, packed.x);
        const __half2 hi = __builtin_bit_cast(__half2, packed.y);
        const float4 x = *reinterpret_cast<const float4 *>(input + i);
        sum = __fmaf_rn(__half2float(__high2half(hi)), x.w, sum);
        sum = __fmaf_rn(__half2float(__high2half(lo)), x.y, sum);
        sum = __fmaf_rn(__half2float(__low2half(hi)), x.z, sum);
        sum = __fmaf_rn(__half2float(__low2half(lo)), x.x, sum);
    }
    __shared__ float partial[waves];
    sum = WaveSum(sum);
    if (lane == 0) partial[wave] = sum;
    __syncthreads();
    if (wave == 0) {
        const float total = WaveSum(lane < waves ? partial[lane] : 0.0f);
        if (lane == 0) output[row] = LIE_HC_DOWN_TILE12_EPILOGUE(total);
    }
