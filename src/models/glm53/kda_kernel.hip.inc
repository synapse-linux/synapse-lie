/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The ds4.c authors
 * Copyright (c) 2023-2026 The ggml authors
 * Selected KDA decode kernel, unchanged arithmetic. See THIRD_PARTY_GLM.md
 * and config/glm53-kda-port.json. This is not a delegated model executor.
 */
enum {
    GLM53_ROCM_KDA_DIM = 128,
    GLM53_ROCM_KDA_HISTORY = 3,
};

__device__ __forceinline__ static float glm53_rocm_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ static float glm53_rocm_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ static float glm53_rocm_lane0(float x) {
    return __shfl(x, 0, 32);
}

__global__ static void glm53_rocm_kda_decode_kernel(
        float *out,
        float *conv_state,
        float *state,
        const float *q_in,
        const float *k_in,
        const float *v_in,
        const float *raw_gate,
        const float *raw_beta,
        const float *output_gate,
        const float *q_conv,
        const float *k_conv,
        const float *v_conv,
        const float *a_log,
        const float *dt_bias,
        const float *output_norm,
        uint32_t n_heads,
        uint32_t n_rows,
        float lower_bound,
        float norm_eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (row >= n_rows || head >= n_heads || tid >= GLM53_ROCM_KDA_DIM) {
        return;
    }

    __shared__ float scratch[656];
    float *sq = scratch;
    float *sk = sq + GLM53_ROCM_KDA_DIM;
    float *sd = sk + GLM53_ROCM_KDA_DIM;
    float *sv = sd + GLM53_ROCM_KDA_DIM;
    float *so = sv + GLM53_ROCM_KDA_DIM;
    float *reduce_q = so + GLM53_ROCM_KDA_DIM;
    float *reduce_k = reduce_q + 4;
    float *reduce_o = reduce_k + 4;
    float *beta_shared = reduce_o + 4;

    const uint32_t projection = n_heads * GLM53_ROCM_KDA_DIM;
    const uint32_t channel = head * GLM53_ROCM_KDA_DIM + tid;
    const uint64_t input_base =
        (uint64_t)row * projection + head * GLM53_ROCM_KDA_DIM;
    const uint64_t conv_row_stride =
        (uint64_t)3 * GLM53_ROCM_KDA_HISTORY * projection;
    float *q_state = conv_state + (uint64_t)row * conv_row_stride;
    float *k_state = q_state + GLM53_ROCM_KDA_HISTORY * projection;
    float *v_state = k_state + GLM53_ROCM_KDA_HISTORY * projection;

    float q_acc = 0.0f;
    float k_acc = 0.0f;
    float v_acc = 0.0f;
    for (uint32_t w = 0; w < GLM53_ROCM_KDA_HISTORY; w++) {
        q_acc = fmaf(q_state[(uint64_t)w * projection + channel],
                     q_conv[(uint64_t)channel * 4u + w], q_acc);
        k_acc = fmaf(k_state[(uint64_t)w * projection + channel],
                     k_conv[(uint64_t)channel * 4u + w], k_acc);
        v_acc = fmaf(v_state[(uint64_t)w * projection + channel],
                     v_conv[(uint64_t)channel * 4u + w], v_acc);
    }
    const float q_new = q_in[input_base + tid];
    const float k_new = k_in[input_base + tid];
    const float v_new = v_in[input_base + tid];
    q_acc = fmaf(q_new, q_conv[(uint64_t)channel * 4u + 3u], q_acc);
    k_acc = fmaf(k_new, k_conv[(uint64_t)channel * 4u + 3u], k_acc);
    v_acc = fmaf(v_new, v_conv[(uint64_t)channel * 4u + 3u], v_acc);

    q_state[channel] = q_state[projection + channel];
    q_state[projection + channel] = q_state[2ull * projection + channel];
    q_state[2ull * projection + channel] = q_new;
    k_state[channel] = k_state[projection + channel];
    k_state[projection + channel] = k_state[2ull * projection + channel];
    k_state[2ull * projection + channel] = k_new;
    v_state[channel] = v_state[projection + channel];
    v_state[projection + channel] = v_state[2ull * projection + channel];
    v_state[2ull * projection + channel] = v_new;

    sq[tid] = glm53_rocm_silu(q_acc);
    sk[tid] = glm53_rocm_silu(k_acc);
    sv[tid] = glm53_rocm_silu(v_acc);
    const float gate = raw_gate[input_base + tid] + dt_bias[channel];
    sd[tid] = expf(lower_bound *
        glm53_rocm_sigmoid(expf(a_log[head]) * gate));
    if (tid == 0u) {
        beta_shared[0] = glm53_rocm_sigmoid(
            raw_beta[(uint64_t)row * n_heads + head]);
    }
    __syncthreads();

    float q_sumsq = warp_sum_f32(sq[tid] * sq[tid]);
    float k_sumsq = warp_sum_f32(sk[tid] * sk[tid]);
    if (lane == 0u) {
        reduce_q[warp] = q_sumsq;
        reduce_k[warp] = k_sumsq;
    }
    __syncthreads();
    float q_total = lane < 4u ? reduce_q[lane] : 0.0f;
    float k_total = lane < 4u ? reduce_k[lane] : 0.0f;
    q_total = glm53_rocm_lane0(warp_sum_f32(q_total));
    k_total = glm53_rocm_lane0(warp_sum_f32(k_total));
    sq[tid] *= rsqrtf(q_total + 1.0e-6f) * 0.08838834764831845f;
    sk[tid] *= rsqrtf(k_total + 1.0e-6f);
    __syncthreads();

    const uint32_t k0 = lane * 4u;
    const float4 q4 = *(const float4 *)(sq + k0);
    const float4 k4 = *(const float4 *)(sk + k0);
    const float4 decay4 = *(const float4 *)(sd + k0);
    const uint64_t state_head =
        ((uint64_t)row * n_heads + head) *
        GLM53_ROCM_KDA_DIM * GLM53_ROCM_KDA_DIM;

    for (uint32_t value = warp; value < GLM53_ROCM_KDA_DIM; value += 4u) {
        float4 *hptr = (float4 *)(state + state_head +
            (uint64_t)value * GLM53_ROCM_KDA_DIM + k0);
        float4 h = *hptr;
        h.x *= decay4.x;
        h.y *= decay4.y;
        h.z *= decay4.z;
        h.w *= decay4.w;
        const float hk = glm53_rocm_lane0(warp_sum_f32(dot4_f32(h, k4)));
        const float delta_v = (sv[value] - hk) * beta_shared[0];
        h.x = fmaf(k4.x, delta_v, h.x);
        h.y = fmaf(k4.y, delta_v, h.y);
        h.z = fmaf(k4.z, delta_v, h.z);
        h.w = fmaf(k4.w, delta_v, h.w);
        *hptr = h;
        const float hq = glm53_rocm_lane0(warp_sum_f32(dot4_f32(h, q4)));
        if (lane == 0u) so[value] = hq;
    }
    __syncthreads();

    float o_sumsq = warp_sum_f32(so[tid] * so[tid]);
    if (lane == 0u) reduce_o[warp] = o_sumsq;
    __syncthreads();
    float o_total = lane < 4u ? reduce_o[lane] : 0.0f;
    o_total = glm53_rocm_lane0(warp_sum_f32(o_total));
    const float o_scale =
        rsqrtf(o_total / (float)GLM53_ROCM_KDA_DIM + norm_eps);
    const float out_gate = glm53_rocm_sigmoid(output_gate[input_base + tid]);
    out[input_base + tid] =
        so[tid] * o_scale * output_norm[tid] * out_gate;
}

