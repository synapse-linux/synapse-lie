// SPDX-License-Identifier: MIT
#include "moe_vector.hpp"
#include "probe.hpp"
namespace lie::qwen_hip::moe_vector {
hipError_t q2_down_direct_probe(const block_q2_K* weights, const block_q8_1* packed,
                               const int32_t* ids, float* out, unsigned width, hipStream_t stream) {
    if (width < 1 || width > 8)
        return hipErrorInvalidValue;
    const unsigned slots = width * 10;
    hipLaunchKernelGGL((Q2DownRowsKernel<QuantType::Q2_K, 4>), dim3(640, 1, (slots + 7) / 8),
                       dim3(32, 8), 0, stream, weights, packed, ids, out, 768, 2560, 3,
                       32, 2560, 7680, 2560, slots, 1, nullptr);
    return hipGetLastError();
}

// Q2_K and Q8_1 layout, affine correction and reduction order follow
// kernels/hip/{quantized_dot,packed_dot}.hpp (ggml via Gufo, MIT).
// Each 4-lane group needs alternating bytes of one eight-byte scale span.
// The Q2_K stride is 84 bytes. Never assume eight-byte alignment.
template<bool Packed, bool Shared>
static __device__ __forceinline__ float dot(const block_q2_K& w, const block_q8_1* x,
                                            unsigned iqs) {
    const unsigned half_offset = iqs & 8u;
    const unsigned parity = (iqs >> 2) & 1u;
    const uint8_t* scales = w.scales + half_offset;
    unsigned words[2];
    if constexpr (Packed)
        __builtin_memcpy(words, scales, sizeof(words));

    const int bits = get_int_b4(w.qs, iqs);
    float d = 0.0f, m = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto& a = x[half_offset / 2 + i];
        const int u = get_int_b4(a.qs, iqs % 8);
        const float factor = __low2float(a.ds);
        int sc;
        if constexpr (Packed)
            sc = (words[i / 2] >> (16 * (i % 2) + 8 * parity)) & 255u;
        else
            sc = scales[2 * i + parity];
        const int vi = (bits >> (2 * i)) & 0x03030303;
        d += factor * (ggml_hip_dp4a(vi, u, 0) * (sc & 15));
        // A signed four-byte sum fits [-512, 508]. Multiplication by
        // the unsigned high nibble is exact before conversion to float.
        const int high = sc >> 4;
        if constexpr (Shared)
            m += factor * (ggml_hip_dp4a(0x01010101, u, 0) * high);
        else
            m += factor * ggml_hip_dp4a(0x01010101 * high, u, 0);
    }
    const float2 dm = __half22float2(w.dm);
    return dm.x * d - dm.y * m;
}

template<unsigned Mode>
__launch_bounds__(256, 1) static __global__ void Q2DownDot(
    const block_q2_K* __restrict__ w, const block_q8_1* __restrict__ x,
    const int32_t* __restrict__ ids, float* __restrict__ dst, unsigned slots) {
    const unsigned slot = blockIdx.z * 8 + threadIdx.y;
    if (slot >= slots) return;
    const unsigned lane = threadIdx.x, row = blockIdx.x * 4;
    const int expert = ids[slot];
    const unsigned offset = (unsigned(expert) * 2560 + row) * 3;
    const block_q8_1* y = x + slot * 32;
    float a[4] = {};
    if (expert >= 0) {
        #pragma unroll 1
        for (unsigned blk = lane / 16; blk < 3; blk += 2) {
            #pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                const unsigned k = offset + r * 3 + blk;
                if constexpr (!Mode)
                    a[r] += vec_dot_q2_K_q8_1(w, y + blk * 8, k, lane % 16);
                else
                    a[r] += dot<(Mode & 1) != 0, (Mode & 2) != 0>(w[k], y + blk * 8, lane % 16);
            }
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < 4; ++r)
        a[r] = warp_reduce_sum<32>(a[r]);
    if (lane < 4)
        dst[slot * 2560 + row + lane] = isfinite(a[lane]) ? a[lane] : 0.f;
}

hipError_t q2_down_dot_probe(const block_q2_K* w, const block_q8_1* x, const int32_t* ids,
                             float* dst, unsigned width, unsigned variant, hipStream_t stream) {
    if (!width || width > 8) return hipErrorInvalidValue;
    const unsigned slots = width * 10;
    const dim3 grid(640, 1, (slots + 7) / 8), group(32, 8);
#define LAUNCH(M) hipLaunchKernelGGL((Q2DownDot<M>), grid, group, 0, stream, w, x, ids, dst, slots)
    switch (variant) {
        case 1: LAUNCH(0); break;
        case 2: LAUNCH(1); break;
#ifdef LIE_Q2_DOWN_REPLAY_REJECTED
        case 3: LAUNCH(2); break;
        case 4: LAUNCH(3); break;
#endif
        default: return hipErrorInvalidValue;
    }
#undef LAUNCH
    return hipGetLastError();
}
} // namespace lie::qwen_hip::moe_vector
