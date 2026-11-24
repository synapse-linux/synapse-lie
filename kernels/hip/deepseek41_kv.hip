// SPDX-License-Identifier: MIT
// Chronological raw KV staging from antirez/ds4 b3f50180, ds4.c.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_activation.h"
#include "lie/deepseek41_kv.h"
#include <hip/hip_runtime.h>

namespace {
bool submit_copy(lie_deepseek41_device_span destination, lie_deepseek41_device_span source,
                 const lie_deepseek41_kv_copy &copy, hipStream_t stream) {
    if (!copy.bytes)
        return true;
    auto *dst = static_cast<unsigned char *>(destination.data) + copy.destination;
    const auto *src = static_cast<const unsigned char *>(source.data) + copy.source;
    return hipMemcpyAsync(dst, src, copy.bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
}
}

extern "C" bool lie_hip_deepseek41_kv_raw_prepare(const lie_deepseek41_kv_raw_request *r,
    const lie_deepseek41_kv_raw_buffers *b, void *opaque) {
    lie_deepseek41_kv_raw_plan p;
    if (!lie_deepseek41_kv_raw_bind(r, b, &p))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    const lie_deepseek41_rope_request rope = {
        LIE_DEEPSEEK41_HEAD_WIDTH, 1, r->rows, r->start, 1,
        r->compressed_layer, false, false
    };
    const lie_deepseek41_activation_request quantize = {
        LIE_DEEPSEEK41_HEAD_WIDTH, r->rows, LIE_DEEPSEEK41_FP8_E8M0
    };
    if (!lie_hip_deepseek41_rope(&rope, b->projected, opaque) ||
        !lie_hip_deepseek41_quantize(&quantize, b->projected, opaque))
        return false;
    const auto view = r->prefill ? b->prefill : b->ring;
    return submit_copy(view, b->ring, p.read_ring[0], stream) &&
           submit_copy(view, b->ring, p.read_ring[1], stream) &&
           submit_copy(view, b->projected, p.publish_projected, stream);
}

extern "C" bool lie_hip_deepseek41_kv_raw_finish(const lie_deepseek41_kv_raw_request *r,
    const lie_deepseek41_kv_raw_buffers *b, void *opaque) {
    lie_deepseek41_kv_raw_plan p;
    if (!lie_deepseek41_kv_raw_bind(r, b, &p))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    return submit_copy(b->ring, b->prefill, p.write_ring[0], stream) &&
           submit_copy(b->ring, b->prefill, p.write_ring[1], stream);
}
