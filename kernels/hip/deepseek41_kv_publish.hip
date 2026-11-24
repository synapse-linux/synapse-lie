// SPDX-License-Identifier: MIT
// Compressed KV publication from antirez/ds4 b3f50180, ds4.c and
// rocm/ds4_rocm_{common,norm_rope}.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_activation.h"
#include "lie/deepseek41_kv_publish.h"
#include "lie/deepseek41_dense.h"
#include <hip/hip_runtime.h>

namespace {
constexpr uint32_t latent_width = LIE_DEEPSEEK41_HEAD_WIDTH;
constexpr uint32_t index_width = LIE_DEEPSEEK41_INDEX_WIDTH;
bool copy_to(lie_deepseek41_device_span destination, size_t offset,
             lie_deepseek41_device_span source, size_t bytes, hipStream_t stream) {
    auto *out = static_cast<unsigned char *>(destination.data) + offset;
    return hipMemcpyAsync(out, source.data, bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
}

bool finish_key(lie_deepseek41_device_span data, uint32_t width,
    const lie_deepseek41_kv_publish_plan &plan, uint32_t ratio,
    lie_deepseek41_activation_format format, void *stream) {
    const lie_deepseek41_rope_request rope = {
        width, 1, plan.rows, plan.first * ratio, ratio, true, false, false
    };
    const lie_deepseek41_activation_request quantize = {width, plan.rows, format};
    return lie_hip_deepseek41_rope(&rope, data, stream) &&
           lie_hip_deepseek41_quantize(&quantize, data, stream);
}
}

extern "C" bool lie_hip_deepseek41_kv_publish(const lie_deepseek41_kv_publish_request *r,
    const lie_deepseek41_kv_publish_buffers *b, void *opaque) {
    lie_deepseek41_kv_publish_plan plan;
    if (!lie_deepseek41_kv_publish_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    if (r->ratio == 2u) {
        const lie_deepseek41_pool2_request request = {latent_width, r->start, r->rows};
        const lie_deepseek41_pool2_buffers buffers = {
            b->projected_kv, b->projected_scores, b->previous_kv, b->previous_scores, b->latent
        };
        if (!lie_hip_deepseek41_pool2(&request, &buffers, opaque))
            return false;
        if (!plan.rows)
            return true;
    } else {
        const lie_deepseek41_activation_request round = {latent_width, plan.rows, LIE_DEEPSEEK41_BF16};
        if (!copy_to(b->latent, 0, b->projected_kv, plan.latent_bytes, stream) ||
            !lie_hip_deepseek41_quantize(&round, b->latent, opaque))
            return false;
    }

    const lie_deepseek41_rms_request normalize_latent = {latent_width, plan.rows, true, true};
    const lie_deepseek41_rms_request normalize_index = {index_width, plan.rows, true, true};
    const lie_deepseek41_dense_request project = {
        latent_width, index_width, plan.rows, 1, LIE_GGUF_F16, true
    };
    const lie_deepseek41_dense_buffers latent_norm = {b->latent, b->latent_norm, b->latent};
    const lie_deepseek41_dense_buffers projected_index = {b->latent, b->index_projection, b->index_keys};
    const lie_deepseek41_dense_buffers index_norm = {b->index_keys, b->index_norm, b->index_keys};
    if (!lie_hip_deepseek41_rms(&normalize_latent, &latent_norm, opaque) ||
        !lie_hip_deepseek41_dense(&project, &projected_index, opaque) ||
        !lie_hip_deepseek41_rms(&normalize_index, &index_norm, opaque))
        return false;
    return finish_key(b->index_keys, index_width, plan, r->ratio, LIE_DEEPSEEK41_FP4_E8M0, opaque) &&
           copy_to(b->index_cache, plan.index_offset, b->index_keys, plan.index_bytes, stream) &&
           finish_key(b->latent, latent_width, plan, r->ratio, LIE_DEEPSEEK41_FP4_E4M3, opaque) &&
           copy_to(b->compressed_cache, plan.latent_offset, b->latent, plan.latent_bytes, stream);
}
