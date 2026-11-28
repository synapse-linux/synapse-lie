// SPDX-License-Identifier: MIT
// Derived from the LIE ordered F32 MoE retirement and injection bodies.
constexpr unsigned streams = 4;
constexpr unsigned parts = 3;
constexpr unsigned width = 2560;
constexpr unsigned waves = 8;
const unsigned token = blockIdx.x;
const unsigned tid = threadIdx.x;
const unsigned lane = tid & 31u;
const unsigned wave = tid >> 5u;
const std::size_t row = static_cast<std::size_t>(token) * streams * hidden;
const std::size_t token_dim = static_cast<std::size_t>(token) * hidden;
__shared__ float square_partial[streams][waves];
__shared__ float inject_partial[parts][streams][waves];

float stream_weight[streams];
#pragma unroll
for (unsigned s = 0; s < streams; ++s) {
    float logit = 0.0f;
    for (unsigned p = 0; p < inject_parts; ++p)
        logit += inject[(static_cast<std::size_t>(token) * streams + s) * inject_parts + p];
    stream_weight[s] = 2.0f * SigmoidF(logit / static_cast<float>(streams));
}
const float g = SigmoidF(gate[static_cast<std::size_t>(token) * gate_stride]);
float4 value[parts][streams]{};
float square[streams]{};
#pragma unroll
for (unsigned p = 0; p < parts; ++p) {
    const unsigned i = (p * kThreads + tid) * 4;
    if (i < width) {
        const float* expert_row = expert_out + static_cast<std::size_t>(token) * used * hidden + i;
        float4 acc{};
        for (unsigned s = 0; s < used; ++s) {
            const auto* src = expert_row + static_cast<std::size_t>(s) * hidden;
            if constexpr (kStreamExpertLoads) {
                using ExpertWords = std::uint32_t __attribute__((ext_vector_type(4), may_alias));
                const auto words = __builtin_nontemporal_load(reinterpret_cast<const ExpertWords*>(src));
                Accumulate4(acc, weights[token * used + s], __builtin_bit_cast(float4, words));
            } else {
                Accumulate4(acc, weights[token * used + s], Load4(src));
            }
        }
        Accumulate4(acc, g, Load4(shared_out + token_dim + i));
        const auto prior = Load4(prior_out + token_dim + i);
#pragma unroll
        for (unsigned s = 0; s < streams; ++s) {
            const unsigned e = s * width + i;
            const auto r = ApplyResidual4(Load4(res + row + e), prior,
                                         prior_weight[static_cast<std::size_t>(token) * streams + s]);
            const float ws = stream_weight[s];
            const float4 out{r.x + acc.x * ws, r.y + acc.y * ws,
                             r.z + acc.z * ws, r.w + acc.w * ws};
            value[p][s] = out;
            *reinterpret_cast<float4*>(res + row + e) = out;
            // The reference gfx1151 image evaluates w, y, z, x.
            float ss = __fmul_rn(out.w, out.w);
            asm("" : "+v"(ss));
            ss = __fmaf_rn(out.y, out.y, ss);
            asm("" : "+v"(ss));
            ss = __fmaf_rn(out.z, out.z, ss);
            asm("" : "+v"(ss));
            ss = __fmaf_rn(out.x, out.x, ss);
            asm("" : "+v"(ss));
            square[s] = __fadd_rn(square[s], ss);
            asm("" : "+v"(square[s]));
        }
    }
}
// A 2,560-element stream starts at lane offset 128 for odd streams.
// Threads keep their dimensions through all four streams, so the odd
// wave writes to the original odd stream's logical wave index.
#pragma unroll
for (unsigned s = 0; s < streams; ++s) {
    const float sum = WaveSum(square[s]);
    if (lane == 0)
        square_partial[s][wave ^ ((s & 1u) * 4)] = sum;
}
__syncthreads();
float scales[streams];
#pragma unroll
for (unsigned s = 0; s < streams; ++s) {
    float sum = 0.0f;
    for (unsigned other = 0; other < waves; ++other)
        sum += square_partial[s][other];
    scales[s] = rsqrtf(sum / static_cast<float>(hidden) + eps);
}
if (tid == 0)
    *reinterpret_cast<float4*>(norm_scales + static_cast<std::size_t>(token) * streams) =
        float4{scales[0], scales[1], scales[2], scales[3]};

#pragma unroll
for (unsigned p = 0; p < parts; ++p) {
    const unsigned i = (p * kThreads + tid) * 4;
    if (i < width) {
#pragma unroll
        for (unsigned s = 0; s < streams; ++s) {
            const unsigned e = s * width + i;
            const auto v = value[p][s];
            const auto gm = Load4(gamma + e);
            const float scale = scales[s];
            // Preserve the selected compiler's scale*gamma tree.
            float4 factor{__fmul_rn(scale,gm.x),__fmul_rn(scale,gm.y),
                          __fmul_rn(scale,gm.z),__fmul_rn(scale,gm.w)};
            asm("" : "+v"(factor.x), "+v"(factor.y), "+v"(factor.z), "+v"(factor.w));
            float4 n{__fmul_rn(v.x,factor.x),__fmul_rn(v.y,factor.y),
                     __fmul_rn(v.z,factor.z),__fmul_rn(v.w,factor.w)};
            asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
            value[p][s] = n;
            __half* output = norm_half + row + e;
            *reinterpret_cast<__half2*>(output) = __floats2half2_rn(n.x, n.y);
            *reinterpret_cast<__half2*>(output + 2) = __floats2half2_rn(n.z, n.w);
        }
    }
#pragma unroll
    for (unsigned s = 0; s < streams; ++s) {
        float dot = 0.0f;
        if (i < width) {
            const float* weight = next_w + static_cast<std::size_t>(s) * streams * hidden + i;
            dot = lie::qwen_hip::hc_mix::HcInjectParentOrderedDot(
                value[p][0], value[p][1], value[p][2], value[p][3],
                Load4(weight), Load4(weight + width), Load4(weight + 2 * width),
                Load4(weight + 3 * width), s);
        }
        dot = WaveSum(dot);
        if (lane == 0)
            inject_partial[p][s][wave] = dot;
    }
}
__syncthreads();
if (tid < streams) {
#pragma unroll
    for (unsigned p = 0; p < parts; ++p) {
        float total = 0.0f;
        for (unsigned other = 0; other < waves; ++other)
            total += inject_partial[p][tid][other];
        next_inject[(static_cast<std::size_t>(token) * streams + tid) * parts + p] = total;
    }
}
