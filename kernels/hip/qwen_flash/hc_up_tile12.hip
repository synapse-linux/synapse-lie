// SPDX-License-Identifier: MIT
// Scalar FMA, mix and injection from q2_hc_scalar_up_mix.inc (MIT Gufo port).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hc_up_tile12_layout.h"
#include "hc_down_tile12_layout.h"
#include "scalar.hpp"
#include "vector_math.hpp"
#include "lie/qwen_hc_up_tile12.h"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#error "HC-up tile12 requires gfx1151 wave32"
#endif

namespace {
using lie::qwen_hip::scalar::SigmoidF;
using lie::qwen_hip::scalar::WaveSum;
__global__ void HcUpTile12(
    const uint8_t* w, const uint4* directory, const float* lo, const float* xn, const float* inject_w,
    float* mixed, float* inject) {
  constexpr unsigned kHidden = HC_UP_TILE12_HIDDEN, kStreams = HC_UP_TILE12_STREAMS;
  constexpr unsigned kWaves = 8, kParts = kHidden / 256;
  const unsigned lane = threadIdx.x & 31;
  const unsigned wave = threadIdx.x >> 5;
  const unsigned h = blockIdx.x * kWaves + wave;
#include "hc_up_tile12_dot.inc"
  if (lane == 0) {
    float value = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      value = __fmaf_rn(xn[s * kHidden + h], SigmoidF(acc[s]), value);
    }
    mixed[h] = value / static_cast<float>(kStreams);
  }
  // Ten designated blocks own exactly the original 256-hidden-element
  // injection slices. All threads in those blocks execute the old wave and
  // increasing-wave reductions. No gate or mixed result feeds this branch.
  if (inject_w == nullptr || blockIdx.x >= kParts)
    return;
  const unsigned i = blockIdx.x * 256 + threadIdx.x;
  float v[kStreams];
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s)
    v[s] = xn[s * kHidden + i];
  __shared__ float partial[kStreams][kWaves];
#pragma unroll
  for (unsigned o = 0; o < kStreams; ++o) {
    float dot = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      dot = __fmaf_rn(inject_w[(o * kStreams + s) * kHidden + i], v[s], dot);
    dot = WaveSum(dot);
    if (lane == 0)
      partial[o][wave] = dot;
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0f;
#pragma unroll
    for (unsigned wv = 0; wv < kWaves; ++wv)
      total = __fadd_rn(total, partial[threadIdx.x][wv]);
    inject[threadIdx.x * kParts + blockIdx.x] = total;
  }
}

using lie::qwen_hip::vector_math::block_q8_1;
using lie::qwen_hip::vector_math::warp_reduce_max;
using lie::qwen_hip::vector_math::warp_reduce_sum;
__launch_bounds__(1024, 1) __global__ void HcUpTile12PackQ8_1(
    const uint8_t* w, const uint4* directory, const float* lo, const float* xn, const float* inject_w,
    float* mixed, float* inject, block_q8_1* packed_input) {
  constexpr unsigned kHidden = HC_UP_TILE12_HIDDEN, kStreams = HC_UP_TILE12_STREAMS;
  constexpr unsigned kWaves = 32, kInjectWaves = 8, kParts = kHidden / 256;
  static_assert(kHidden % kWaves == 0);
  const unsigned lane = threadIdx.x & 31;
  const unsigned wave = threadIdx.x >> 5;
  const unsigned h = blockIdx.x * kWaves + wave;
#include "hc_up_tile12_dot.inc"
  __shared__ float mixed_block[kWaves];
  if (lane == 0) {
    float value = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s) {
      value = __fmaf_rn(xn[s * kHidden + h], SigmoidF(acc[s]), value);
    }
    const float output = value / static_cast<float>(kStreams);
    mixed[h] = output;
    mixed_block[wave] = output;
  }
  __syncthreads();
  if (wave == 0) {
    // Same wave tree, scale, rounded code and header as quantize_q8_1<false>.
    const float x = mixed_block[lane];
    const float amax = warp_reduce_max<kWaves>(fabsf(x));
    const float sum = warp_reduce_sum<kWaves>(x);
    const float scale = amax / 127.0f;
    auto& block = packed_input[blockIdx.x];
    block.qs[lane] = amax == 0.0f ? 0 : roundf(x / scale);
    if (lane == 0) block.ds = make_half2(scale, sum);
  }
  // Ten designated blocks own exactly the original 256-hidden-element
  // injection slices. All threads in those blocks execute the old wave and
  // increasing-wave reductions. No gate or mixed result feeds this branch.
  if (inject_w == nullptr || blockIdx.x >= kParts)
    return;
  __shared__ float partial[kStreams][kInjectWaves];
  if (wave < kInjectWaves) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    float v[kStreams];
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      v[s] = xn[s * kHidden + i];
#pragma unroll
    for (unsigned o = 0; o < kStreams; ++o) {
      float dot = 0.0f;
#pragma unroll
      for (unsigned s = 0; s < kStreams; ++s)
        dot = __fmaf_rn(inject_w[(o * kStreams + s) * kHidden + i], v[s], dot);
      dot = WaveSum(dot);
      if (lane == 0)
        partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0f;
#pragma unroll
    for (unsigned wv = 0; wv < kInjectWaves; ++wv)
      total = __fadd_rn(total, partial[threadIdx.x][wv]);
    inject[threadIdx.x * kParts + blockIdx.x] = total;
  }
}


constexpr unsigned pack_threads = 256;
constexpr unsigned pack_waves = pack_threads / HC_TILE_LANES;
constexpr unsigned rows_per_scan_lane = HC_UP_TILE12_ROWS / pack_threads;
constexpr unsigned row_vectors = HC_UP_TILE12_RANK / 4;
constexpr unsigned tag_bits = 2 * 5;
static_assert(HC_UP_TILE12_ROWS % pack_threads == 0);
static_assert(HC_UP_TILE12_ROWS % pack_waves == 0);
static_assert(unsigned(HC_UP_TILE12_ARENA) == unsigned(LIE_HC_UP_TILE12_RAW_BYTES));
static_assert(unsigned(HC_UP_TILE12_ROWS) == unsigned(LIE_HC_UP_TILE12_ROWS));
static_assert(unsigned(HC_UP_TILE12_RANK) == unsigned(LIE_HC_UP_TILE12_K));

__device__ __forceinline__ unsigned raw_row(unsigned directory_index) {
    return (directory_index % HC_UP_TILE12_STREAMS) * HC_UP_TILE12_HIDDEN +
            directory_index / HC_UP_TILE12_STREAMS;
}

__global__ void HcUpClassifyTiles(const uint2 *raw, uint32_t *directory) {
    constexpr uint32_t mask = HC_TILE_CONSTANT_BITS | (HC_TILE_CONSTANT_BITS << 16);
    const unsigned lane = threadIdx.x % HC_TILE_LANES;
    const unsigned index = blockIdx.x * pack_waves + threadIdx.x / HC_TILE_LANES;
    const uint2 *row = raw + raw_row(index) * row_vectors;
    uint32_t tags = 0;
#pragma unroll
    for (unsigned tile = 0; tile < 2; ++tile) {
        const uint2 words = row[tile * HC_TILE_LANES + lane];
        const uint32_t fixed = __shfl(words.x & HC_TILE_CONSTANT_BITS, 0, HC_TILE_LANES);
        const uint32_t both = fixed | (fixed << 16);
        const bool compact = __all((words.x & mask) == both && (words.y & mask) == both);
        const uint32_t tag = compact ? HC_TILE_COMPACT_FLAG | (fixed & 7) | ((fixed >> 11) & 8) : 0;
        tags |= tag << (tile * 5);
    }
    if (lane == 0) directory[index] = tags;
}

__device__ __forceinline__ uint32_t row_units(uint32_t tags) {
    return 2 + ((tags & HC_TILE_COMPACT_FLAG) ? 3 : 4) + ((tags & (HC_TILE_COMPACT_FLAG << 5)) ? 3 : 4);
}

__global__ void HcUpAssignRowOffsets(uint32_t *directory) {
    // All offsets are in 64-byte units. The maximum row start fits the low
    // 22 bits, so the two tag fields can stay in the directory in place.
    const unsigned first = threadIdx.x * rows_per_scan_lane;
    const unsigned lane = threadIdx.x % HC_TILE_LANES;
    const unsigned wave = threadIdx.x / HC_TILE_LANES;
    uint32_t total = 0;
    for (unsigned i = 0; i < rows_per_scan_lane; ++i) total += row_units(directory[first+i]);
    uint32_t inclusive = total;
    for (unsigned distance = 1; distance < HC_TILE_LANES; distance *= 2) {
        const uint32_t earlier = __shfl_up(inclusive, distance, HC_TILE_LANES);
        if (lane >= distance) inclusive += earlier;
    }
    __shared__ uint32_t totals[pack_waves];
    if (lane == HC_TILE_LANES - 1) totals[wave] = inclusive;
    __syncthreads();
    uint32_t start = inclusive - total;
    for (unsigned w = 0; w < wave; ++w) start += totals[w];
    for (unsigned i = 0; i < rows_per_scan_lane; ++i) {
        const uint32_t tags = directory[first+i];
        directory[first+i] = start | (tags << HC_UP_TILE12_FIRST_SHIFT);
        start += row_units(tags);
    }
}
static_assert(tag_bits + HC_UP_TILE12_FIRST_SHIFT == 32);

__global__ void HcUpPackRows(const uint2 *raw, uint8_t *packed, const uint32_t *directory) {
    const unsigned lane = threadIdx.x % HC_TILE_LANES;
    const unsigned index = blockIdx.x * pack_waves + threadIdx.x / HC_TILE_LANES;
    const uint32_t descriptor = directory[__builtin_amdgcn_readfirstlane(index)];
    unsigned offset = (descriptor & HC_UP_TILE12_OFFSET_MASK) << 6;
    const uint2 *row = raw + raw_row(index) * row_vectors;
#pragma unroll
    for (unsigned tile = 0; tile < 2; ++tile) {
        const uint32_t tag = (descriptor >> (HC_UP_TILE12_FIRST_SHIFT + tile * 5)) & HC_UP_TILE12_TAG_MASK;
        const uint2 words = row[tile * HC_TILE_LANES + lane];
        auto *destination = packed + offset;
        if (tag & HC_TILE_COMPACT_FLAG) {
            const uint32_t ab = ((words.x >> 3) & 0x07ff07ffu) | ((words.x >> 4) & 0x08000800u);
            const uint32_t cd = ((words.y >> 3) & 0x07ff07ffu) | ((words.y >> 4) & 0x08000800u);
            reinterpret_cast<uint32_t *>(destination)[lane] =
                (ab & 0xfffu) | ((ab & 0x0fff0000u) >> 4) | (cd << 24);
            reinterpret_cast<uint16_t *>(destination + 128)[lane] =
                uint16_t(((cd & 0xfffu) >> 8) | ((cd & 0x0fff0000u) >> 12));
            offset += HC_TILE_PACKED_BYTES;
        } else {
            reinterpret_cast<uint2 *>(destination)[lane] = words;
            offset += HC_TILE_RAW_BYTES;
        }
    }
    if (lane < HC_UP_TILE12_TAIL_BYTES / sizeof(uint2)) {
        reinterpret_cast<uint2 *>(packed + offset)[lane] = row[2 * HC_TILE_LANES + lane];
    }
}

bool valid(const void *p, size_t bytes, size_t alignment) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return address && address % alignment == 0 && address <= UINTPTR_MAX - bytes;
}

bool disjoint(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const auto u = reinterpret_cast<uintptr_t>(a), v = reinterpret_cast<uintptr_t>(b);
    return u + a_bytes <= v || v + b_bytes <= u;
}
}

extern "C" bool lie_hip_qwen_hc_up_tile12_pack(
    const lie_gpu_weight_mirror_source *source, void *mirror, void *stream) {
    constexpr size_t raw_bytes = LIE_HC_UP_TILE12_RAW_BYTES;
    constexpr size_t mirror_bytes = LIE_HC_UP_TILE12_MIRROR_BYTES;
    if (!source || source->layout != LIE_HC_UP_TILE12_LAYOUT || source->alignment != 64 ||
        source->source_bytes != raw_bytes || source->mirror_bytes != mirror_bytes ||
        !valid(source->source, raw_bytes, 64) || !valid(mirror, mirror_bytes, 64) ||
        !disjoint(source->source, raw_bytes, mirror, mirror_bytes)) return false;
    const auto *raw = static_cast<const uint2 *>(source->source);
    auto *packed = static_cast<uint8_t *>(mirror);
    auto *directory = reinterpret_cast<uint32_t *>(packed + raw_bytes);
    const auto s = static_cast<hipStream_t>(stream);
    constexpr unsigned grid = HC_UP_TILE12_ROWS / pack_waves;
    HcUpClassifyTiles<<<grid, pack_threads, 0, s>>>(raw, directory);
    if (hipGetLastError() != hipSuccess) return false;
    HcUpAssignRowOffsets<<<1, pack_threads, 0, s>>>(directory);
    if (hipGetLastError() != hipSuccess) return false;
    HcUpPackRows<<<grid, pack_threads, 0, s>>>(raw, packed, directory);
    return hipGetLastError() == hipSuccess;
}

namespace {
bool launch_mix(const lie_gpu_weight_mirror_view *view, const float *low,
    const float *normalized, const float *inject_weights, float *mixed, float *injection,
    block_q8_1 *packed_input, hipStream_t stream) {
    constexpr size_t bytes = LIE_HC_UP_TILE12_MIRROR_BYTES;
    constexpr size_t low_bytes = HC_UP_TILE12_RANK * sizeof(float);
    constexpr size_t norm_bytes = HC_UP_TILE12_ROWS * sizeof(float);
    constexpr size_t mixed_bytes = HC_UP_TILE12_HIDDEN * sizeof(float);
    constexpr size_t injection_bytes = HC_UP_TILE12_STREAMS * (HC_UP_TILE12_HIDDEN / 256) * sizeof(float);
    constexpr size_t injection_weight_bytes = HC_UP_TILE12_STREAMS * norm_bytes;
    if (!view || view->layout != LIE_HC_UP_TILE12_LAYOUT || view->alignment != 64 ||
        view->mirror_bytes != bytes || !valid(view->mirror, bytes, 64) ||
        !valid(low, low_bytes, 16) || !valid(normalized, norm_bytes, 4) || !valid(mixed, mixed_bytes, 4) ||
        !disjoint(mixed, mixed_bytes, view->mirror, bytes) ||
        !disjoint(mixed, mixed_bytes, low, low_bytes) ||
        !disjoint(mixed, mixed_bytes, normalized, norm_bytes)) return false;
    if (inject_weights &&
        (!valid(inject_weights, injection_weight_bytes, 4) || !valid(injection, injection_bytes, 4) ||
         !disjoint(mixed, mixed_bytes, inject_weights, injection_weight_bytes) ||
         !disjoint(injection, injection_bytes, view->mirror, bytes) ||
         !disjoint(injection, injection_bytes, low, low_bytes) ||
         !disjoint(injection, injection_bytes, normalized, norm_bytes) ||
         !disjoint(injection, injection_bytes, inject_weights, injection_weight_bytes) ||
         !disjoint(injection, injection_bytes, mixed, mixed_bytes))) return false;
    constexpr size_t packed_bytes = HC_UP_TILE12_HIDDEN / 32 * sizeof(block_q8_1);
    if (packed_input &&
        (!valid(packed_input, packed_bytes, alignof(block_q8_1)) ||
         !disjoint(packed_input, packed_bytes, view->mirror, bytes) ||
         !disjoint(packed_input, packed_bytes, low, low_bytes) ||
         !disjoint(packed_input, packed_bytes, normalized, norm_bytes) ||
         !disjoint(packed_input, packed_bytes, mixed, mixed_bytes) ||
         (inject_weights &&
          (!disjoint(packed_input, packed_bytes, inject_weights, injection_weight_bytes) ||
           !disjoint(packed_input, packed_bytes, injection, injection_bytes))))) return false;
    const auto *packed = static_cast<const uint8_t *>(view->mirror);
    const auto *directory = reinterpret_cast<const uint4 *>(packed + LIE_HC_UP_TILE12_RAW_BYTES);
    if (packed_input) {
        HcUpTile12PackQ8_1<<<HC_UP_TILE12_HIDDEN / 32, 1024, 0, stream>>>(
            packed, directory, low, normalized, inject_weights, mixed, injection, packed_input);
    } else {
        HcUpTile12<<<HC_UP_TILE12_HIDDEN / 8, 256, 0, stream>>>(
            packed, directory, low, normalized, inject_weights, mixed, injection);
    }
    return hipGetLastError() == hipSuccess;
}
}

extern "C" bool lie_hip_qwen_hc_up_tile12(const lie_gpu_weight_mirror_view *view, const float *low,
    const float *normalized, const float *inject_weights, float *mixed, float *injection, void *stream) {
    return launch_mix(view, low, normalized, inject_weights, mixed, injection, nullptr,
        static_cast<hipStream_t>(stream));
}

extern "C" bool lie_hip_qwen_hc_up_tile12_publish_q8(const lie_gpu_weight_mirror_view *view,
    const float *low, const float *normalized, const float *inject_weights, float *mixed,
    float *injection, void *packed_input, void *stream) {
    return packed_input && launch_mix(view, low, normalized, inject_weights, mixed, injection,
        static_cast<block_q8_1 *>(packed_input), static_cast<hipStream_t>(stream));
}
