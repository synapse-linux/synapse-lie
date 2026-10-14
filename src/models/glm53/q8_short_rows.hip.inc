/* SPDX-License-Identifier: MIT */
/* Original GGUF Q8_0 short-row projection candidate. Kyojin's multi-row
 * decode scheduling motivates sharing one encoded weight block across the
 * two or three MTP input rows; EXL3 trellis/Hadamard arithmetic is absent.
 * The existing Q8 tiled activation quantizer and F32 output ABI stay intact. */
#if LIE_GLM53_Q8_SHORT_ROWS
template<unsigned Rows>
__launch_bounds__(32, 1) __global__ void Q8ShortRowsKernel(
    const void *__restrict__ weights, const void *__restrict__ activations,
    float *__restrict__ output, std::size_t m, std::size_t k) {
  static_assert(Rows == 2 || Rows == 3);
  const std::size_t row = blockIdx.x;
  if (row >= m) return;
  const unsigned lane = threadIdx.x;
  const unsigned part = lane & 7u;
  const std::size_t blocks = k / 32;
  const auto *w = static_cast<const Q8_0Block *>(weights) + row * blocks;
  const auto *a = static_cast<const std::uint8_t *>(activations);
  float sum[Rows] = {};
  for (std::size_t kb = lane >> 3u; kb < blocks; kb += 4) {
    const Q8_0Block &block = w[kb];
    std::uint32_t wc;
    __builtin_memcpy(&wc, block.qs + 4 * part, sizeof(wc));
    const float wd = __half2float(block.d);
    const auto *tile = a + kb * kQ8ActTileBytes;
    const auto *scale = reinterpret_cast<const float *>(tile + kQ8ActScaleOffset);
#pragma unroll
    for (unsigned token = 0; token < Rows; ++token) {
      std::uint32_t xc;
      __builtin_memcpy(&xc, tile + (part >> 2u) * 256u + token * 16u +
                            (part & 3u) * 4u, sizeof(xc));
      const int product = __builtin_amdgcn_sudot4(
          true, static_cast<int>(wc), true, static_cast<int>(xc), 0, false);
      sum[token] = fmaf(wd * scale[token], static_cast<float>(product), sum[token]);
    }
  }
#pragma unroll
  for (unsigned token = 0; token < Rows; ++token) {
    float value = sum[token];
    for (unsigned offset = 16; offset; offset >>= 1u)
      value += __shfl_down(value, offset);
    if (!lane) output[static_cast<std::size_t>(token) * m + row] = value;
  }
}
#endif
