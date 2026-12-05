// SPDX-License-Identifier: MIT
// The scalar FMA and reduction order follows the existing MIT Gufo port in
// small.hip. The reversible layout and GPU pack passed the r3 gfx1151 gate
// (see docs/PROGRESS.md, Dense lossless HC-down).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "lie/qwen_hc_down_tile12.h"
#include "hc_down_tile12_layout.h"
#include "scalar.hpp"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1151__)
#error "HC-down tile12 requires gfx1151 wave32"
#endif

namespace {
constexpr unsigned K = LIE_HC_DOWN_TILE12_K;
constexpr unsigned waves = 16;
using lie::qwen_hip::scalar::WaveSum;

__global__ __launch_bounds__(512) void HcDownTile12(
    const uint8_t *weights, const uint32_t *offsets, const float *input, float *output) {
#define LIE_HC_DOWN_TILE12_EPILOGUE(value) (value)
#include "hc_down_tile12_projection.inc"
#undef LIE_HC_DOWN_TILE12_EPILOGUE
}

__global__ __launch_bounds__(512) void HcDownTile12Silu(
    const uint8_t *weights, const uint32_t *offsets, const float *input, float *output) {
#define LIE_HC_DOWN_TILE12_EPILOGUE(value) lie::qwen_hip::scalar::SiluF((value) * 0.25f)
#include "hc_down_tile12_projection.inc"
#undef LIE_HC_DOWN_TILE12_EPILOGUE
}
}

namespace lie::qwen_hip::hc_tile12_dense {
constexpr unsigned K = LIE_HC_DOWN_TILE12_K, M = LIE_HC_DOWN_TILE12_ROWS, waves = 16, parts = 5;
constexpr unsigned row_tiles = waves * parts;
constexpr unsigned row_bytes = K * sizeof(uint16_t);
static_assert(row_tiles * HC_TILE_WORDS == K && row_bytes % 64 == 0);

__global__ __launch_bounds__(waves * HC_TILE_LANES) void ClassifyRows(
    const uint2 *__restrict__ raw, uint32_t *__restrict__ directory,
    uint32_t *__restrict__ row_starts) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x % HC_TILE_LANES;
    const unsigned wave = threadIdx.x / HC_TILE_LANES;
    constexpr uint32_t mask = HC_TILE_CONSTANT_BITS | (HC_TILE_CONSTANT_BITS << 16);
    __shared__ uint32_t wave_bytes[waves];
    uint32_t bytes = 0;
#pragma unroll
    for (unsigned part = 0; part < parts; ++part) {
        const unsigned tile = part * waves + wave;
        const uint2 words = raw[(row * row_tiles + tile) * HC_TILE_LANES + lane];
        const uint32_t constant = __shfl(words.x & HC_TILE_CONSTANT_BITS, 0, HC_TILE_LANES);
        const uint32_t replicated = constant | (constant << 16);
        const bool packable = __all((words.x & mask) == replicated && (words.y & mask) == replicated);
        if (lane == 0) {
            const unsigned index = part < 4 ? 4 * wave + part : waves * 4 + wave;
            directory[row * row_tiles + index] =
                packable ? HC_TILE_COMPACT_FLAG | (constant & 7u) | ((constant >> 11) & 8u) : 0;
            bytes += packable ? HC_TILE_PACKED_BYTES : HC_TILE_RAW_BYTES;
        }
    }
    if (lane == 0) wave_bytes[wave] = bytes;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t total = 0;
        for (unsigned w = 0; w < waves; ++w) total += wave_bytes[w];
        row_starts[row] = total;
    }
}

__global__ void AssignOffsets(uint32_t *row_starts) {
    // One bounded matrix scan at model load. After assigning row starts,
    // the same temporary words can be recycled for the next projection.
    uint32_t end = 0;
    for (unsigned row = 0; row < M; ++row) {
        const uint32_t bytes = row_starts[row];
        row_starts[row] = end;
        end += bytes;
    }
}

__global__ __launch_bounds__(waves * HC_TILE_LANES) void PackRows(
    const uint2 *__restrict__ raw, uint8_t *__restrict__ packed,
    uint32_t *__restrict__ directory, const uint32_t *__restrict__ row_starts) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x % HC_TILE_LANES;
    const unsigned wave = threadIdx.x / HC_TILE_LANES;
    __shared__ uint32_t offsets[row_tiles];
    if (threadIdx.x == 0) {
        uint32_t offset = row_starts[row];
        for (unsigned tile = 0; tile < row_tiles; ++tile) {
            const unsigned tile_wave = tile % waves;
            const unsigned part = tile / waves;
            const unsigned index = part < 4 ? 4 * tile_wave + part : waves * 4 + tile_wave;
            const uint32_t tag = directory[row * row_tiles + index];
            offsets[tile] = offset | tag;
            offset += (tag & HC_TILE_COMPACT_FLAG) ? HC_TILE_PACKED_BYTES : HC_TILE_RAW_BYTES;
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned part = 0; part < parts; ++part) {
        const unsigned tile = part * waves + wave;
        const uint32_t descriptor = offsets[tile];
        const uint2 words = raw[(row * row_tiles + tile) * HC_TILE_LANES + lane];
        if (lane == 0) {
            const unsigned index = part < 4 ? 4 * wave + part : waves * 4 + wave;
            directory[row * row_tiles + index] = descriptor;
        }
        auto *tile_data = packed + (descriptor & ~uint32_t{HC_TILE_OFFSET_MASK});
        if (descriptor & HC_TILE_COMPACT_FLAG) {
            const uint32_t ab = ((words.x >> 3) & 0x07ff07ffu) | ((words.x >> 4) & 0x08000800u);
            const uint32_t cd = ((words.y >> 3) & 0x07ff07ffu) | ((words.y >> 4) & 0x08000800u);
            reinterpret_cast<uint32_t *>(tile_data)[lane] =
                (ab & 0xfffu) | ((ab & 0x0fff0000u) >> 4) | (cd << 24);
            reinterpret_cast<uint16_t *>(tile_data + 128)[lane] =
                uint16_t(((cd & 0xfffu) >> 8) | ((cd & 0x0fff0000u) >> 12));
        } else {
            reinterpret_cast<uint2 *>(tile_data)[lane] = words;
        }
    }
}

}

namespace {
bool valid(const void *p, size_t bytes, size_t alignment) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return address && address % alignment == 0 && address <= UINTPTR_MAX - bytes;
}

bool disjoint(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const auto u = reinterpret_cast<uintptr_t>(a), v = reinterpret_cast<uintptr_t>(b);
    return u + a_bytes <= v || v + b_bytes <= u;
}
}

extern "C" bool lie_hip_qwen_hc_down_tile12_pack(
    const lie_gpu_weight_mirror_source *source, void *mirror, void *stream) {
    constexpr size_t raw_bytes = LIE_HC_DOWN_TILE12_RAW_BYTES;
    constexpr size_t bytes = LIE_HC_DOWN_TILE12_MIRROR_BYTES;
    if (!source || source->layout != LIE_HC_DOWN_TILE12_LAYOUT || source->alignment != 64 ||
        source->source_bytes != raw_bytes || source->mirror_bytes != bytes ||
        !valid(source->source, raw_bytes, 64) || !valid(mirror, bytes, 64) ||
        !disjoint(source->source, raw_bytes, mirror, bytes)) return false;
    const auto *raw = static_cast<const uint2 *>(source->source);
    auto *packed = static_cast<uint8_t *>(mirror);
    auto *directory = reinterpret_cast<uint32_t *>(packed + raw_bytes);
    auto *starts = directory + LIE_HC_DOWN_TILE12_DIRECTORY_BYTES / sizeof(uint32_t);
    const auto device_stream = static_cast<hipStream_t>(stream);
    namespace pack = lie::qwen_hip::hc_tile12_dense;
    constexpr unsigned threads = pack::waves * HC_TILE_LANES;
    pack::ClassifyRows<<<pack::M, threads, 0, device_stream>>>(raw, directory, starts);
    if (hipGetLastError() != hipSuccess) return false;
    pack::AssignOffsets<<<1, 1, 0, device_stream>>>(starts);
    if (hipGetLastError() != hipSuccess) return false;
    pack::PackRows<<<pack::M, threads, 0, device_stream>>>(raw, packed, directory, starts);
    return hipGetLastError() == hipSuccess;
}

namespace {
bool launch_hc_down_tile12(const lie_gpu_weight_mirror_view *view,
    const float *input, float *output, void *stream, bool activate) {
    constexpr size_t input_bytes = LIE_HC_DOWN_TILE12_K * sizeof(float);
    constexpr size_t output_bytes = LIE_HC_DOWN_TILE12_ROWS * sizeof(float);
    constexpr size_t bytes = LIE_HC_DOWN_TILE12_MIRROR_BYTES;
    if (!view || view->layout != LIE_HC_DOWN_TILE12_LAYOUT || view->alignment != 64 ||
        view->mirror_bytes != bytes || !valid(view->mirror, bytes, 64) ||
        !valid(input, input_bytes, 16) || !valid(output, output_bytes, 4) ||
        !disjoint(view->mirror, bytes, input, input_bytes) ||
        !disjoint(view->mirror, bytes, output, output_bytes) ||
        !disjoint(input, input_bytes, output, output_bytes)) return false;
    const auto *packed = static_cast<const uint8_t *>(view->mirror);
    const auto *directory = reinterpret_cast<const uint32_t *>(packed + LIE_HC_DOWN_TILE12_RAW_BYTES);
    const auto device_stream = static_cast<hipStream_t>(stream);
    if (activate)
        HcDownTile12Silu<<<LIE_HC_DOWN_TILE12_ROWS, 512, 0, device_stream>>>(
            packed, directory, input, output);
    else
        HcDownTile12<<<LIE_HC_DOWN_TILE12_ROWS, 512, 0, device_stream>>>(
            packed, directory, input, output);
    return hipGetLastError() == hipSuccess;
}
}

extern "C" bool lie_hip_qwen_hc_down_tile12(const lie_gpu_weight_mirror_view *view,
    const float *input, float *output, void *stream) {
    return launch_hc_down_tile12(view, input, output, stream, false);
}

extern "C" bool lie_hip_qwen_hc_down_tile12_silu(const lie_gpu_weight_mirror_view *view,
    const float *input, float *output, void *stream) {
    return launch_hc_down_tile12(view, input, output, stream, true);
}
