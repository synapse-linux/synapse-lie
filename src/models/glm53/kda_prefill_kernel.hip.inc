/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The ds4.c authors
 * Copyright (c) 2023-2026 The ggml authors
 * Flash-only prefill numerical kernels, kyuz0 pin4738e702, with Q
 * normalization association aligned to the retained original decode body.
 * See config/glm53-kda-prefill-port.json and THIRD_PARTY_GLM.md.
 */
__global__ static void glm53_rocm_kda_prefill_prepare_kernel(
        float *q,
        float *k,
        float *v,
        float *raw_gate,
        float *conv_state,
        float *conv_history,
        const float *q_conv,
        const float *k_conv,
        const float *v_conv,
        const float *a_log,
        const float *dt_bias,
        uint32_t n_heads,
        uint32_t n_tokens,
        float lower_bound) {
    const uint32_t head = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (head >= n_heads || tid >= GLM53_ROCM_KDA_DIM) return;

    __shared__ float sq[GLM53_ROCM_KDA_DIM];
    __shared__ float sk[GLM53_ROCM_KDA_DIM];
    __shared__ float reduce_q[4];
    __shared__ float reduce_k[4];
    const uint32_t projection = n_heads * GLM53_ROCM_KDA_DIM;
    const uint32_t channel = head * GLM53_ROCM_KDA_DIM + tid;
    float *q_state = conv_state;
    float *k_state = q_state + GLM53_ROCM_KDA_HISTORY * projection;
    float *v_state = k_state + GLM53_ROCM_KDA_HISTORY * projection;

    for (uint32_t token = 0; token < n_tokens; token++) {
        const uint64_t index = (uint64_t)token * projection + channel;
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
        const float q_new = q[index];
        const float k_new = k[index];
        const float v_new = v[index];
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

        if (conv_history) {
            float *snapshot=conv_history+(uint64_t)token*9ull*projection;
            for(uint32_t w=0;w<GLM53_ROCM_KDA_HISTORY;++w) {
                snapshot[(uint64_t)w*projection+channel]=q_state[(uint64_t)w*projection+channel];
                snapshot[((uint64_t)3+w)*projection+channel]=k_state[(uint64_t)w*projection+channel];
                snapshot[((uint64_t)6+w)*projection+channel]=v_state[(uint64_t)w*projection+channel];
            }
        }

        sq[tid] = glm53_rocm_silu(q_acc);
        sk[tid] = glm53_rocm_silu(k_acc);
        v[index] = glm53_rocm_silu(v_acc);
        raw_gate[index] = expf(lower_bound * glm53_rocm_sigmoid(
            expf(a_log[head]) * (raw_gate[index] + dt_bias[channel])));
        __syncthreads();

        float q_total = warp_sum_f32(sq[tid] * sq[tid]);
        float k_total = warp_sum_f32(sk[tid] * sk[tid]);
        if (lane == 0u) {
            reduce_q[warp] = q_total;
            reduce_k[warp] = k_total;
        }
        __syncthreads();
        q_total = lane < 4u ? reduce_q[lane] : 0.0f;
        k_total = lane < 4u ? reduce_k[lane] : 0.0f;
        q_total = glm53_rocm_lane0(warp_sum_f32(q_total));
        k_total = glm53_rocm_lane0(warp_sum_f32(k_total));
        q[index] = sq[tid] * (rsqrtf(q_total + 1.0e-6f) *
                             0.08838834764831845f);
        k[index] = sk[tid] * rsqrtf(k_total + 1.0e-6f);
        __syncthreads();
    }
}

template<uint32_t WAVES>
__global__ static void glm53_rocm_kda_prefill_recurrence_kernel(
        float *out,
        float *state,
        const float *q,
        const float *k,
        const float *v,
        const float *decay,
        const float *raw_beta,
        float *state_history,
        uint32_t n_heads,
        uint32_t n_tokens) {
    const uint32_t head = blockIdx.x;
    const uint32_t value = blockIdx.y * WAVES + (threadIdx.x >> 5u);
    const uint32_t lane = threadIdx.x & 31u;
    if (head >= n_heads || value >= GLM53_ROCM_KDA_DIM) return;
    const uint32_t projection = n_heads * GLM53_ROCM_KDA_DIM;
    const uint32_t k0 = lane * 4u;
    float4 *state_ptr = (float4 *)(state +
        ((uint64_t)head * GLM53_ROCM_KDA_DIM + value) *
        GLM53_ROCM_KDA_DIM + k0);
    float4 h = *state_ptr;

    for (uint32_t token = 0; token < n_tokens; token++) {
        const uint64_t base =
            (uint64_t)token * projection + head * GLM53_ROCM_KDA_DIM;
        const float4 q4 = *(const float4 *)(q + base + k0);
        const float4 k4 = *(const float4 *)(k + base + k0);
        const float4 d4 = *(const float4 *)(decay + base + k0);
        h.x *= d4.x;
        h.y *= d4.y;
        h.z *= d4.z;
        h.w *= d4.w;
        const float hk = glm53_rocm_lane0(warp_sum_f32(dot4_f32(h, k4)));
        const float beta = glm53_rocm_sigmoid(
            raw_beta[(uint64_t)token * n_heads + head]);
        const float delta_v = (v[base + value] - hk) * beta;
        h.x = fmaf(k4.x, delta_v, h.x);
        h.y = fmaf(k4.y, delta_v, h.y);
        h.z = fmaf(k4.z, delta_v, h.z);
        h.w = fmaf(k4.w, delta_v, h.w);
        const float result =
            glm53_rocm_lane0(warp_sum_f32(dot4_f32(h, q4)));
        if (lane == 0u) out[base + value] = result;
        if (state_history) {
            float4 *snapshot=(float4 *)(state_history+(uint64_t)token*n_heads*
                GLM53_ROCM_KDA_DIM*GLM53_ROCM_KDA_DIM+
                ((uint64_t)head*GLM53_ROCM_KDA_DIM+value)*GLM53_ROCM_KDA_DIM+k0);
            *snapshot=h;
        }
    }
    *state_ptr = h;
}

__global__ static void glm53_rocm_kda_prefill_output_kernel(
        float *out,
        const float *output_gate,
        const float *output_norm,
        uint32_t n_heads,
        uint32_t n_tokens,
        float norm_eps) {
    const uint32_t token = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    if (token >= n_tokens || head >= n_heads || tid >= GLM53_ROCM_KDA_DIM) {
        return;
    }
    __shared__ float partial[4];
    const uint32_t projection = n_heads * GLM53_ROCM_KDA_DIM;
    const uint64_t index = (uint64_t)token * projection +
        head * GLM53_ROCM_KDA_DIM + tid;
    const float raw = out[index];
    float total = warp_sum_f32(raw * raw);
    if (lane == 0u) partial[warp] = total;
    __syncthreads();
    total = lane < 4u ? partial[lane] : 0.0f;
    total = glm53_rocm_lane0(warp_sum_f32(total));
    const float scale =
        rsqrtf(total / (float)GLM53_ROCM_KDA_DIM + norm_eps);
    out[index] = raw * scale * output_norm[tid] *
        glm53_rocm_sigmoid(output_gate[index]);
}
