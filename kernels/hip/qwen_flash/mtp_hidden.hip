// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_token_ops.h"
#include "mtp_hidden.hpp"
namespace {
using namespace lie::qwen_hip::token_ops;
}
extern "C" bool lie_hip_qwen_mtp_hidden(const float *base, const float *alt, const int32_t *row,
                                        float *out, uint32_t rows, uint32_t width, void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.width = width;
    lie_qwen_token_plan p;
    const bool aligned = ((reinterpret_cast<uintptr_t>(base) |
                           reinterpret_cast<uintptr_t>(alt) |
                           reinterpret_cast<uintptr_t>(out)) % 16) == 0;
    if ((!base && !alt) || !row || !out ||
        !lie_qwen_token_plan_make(aligned ? LIE_QWEN_TOKEN_MTP_HIDDEN_VEC4
                                         : LIE_QWEN_TOKEN_MTP_HIDDEN, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    if (p.operation == LIE_QWEN_TOKEN_MTP_HIDDEN_VEC4) {
        hipLaunchKernelGGL(MtpHiddenVec4Kernel, dim3(p.grid.x, p.grid.y),
                           dim3(p.grid.threads), 0, stream,
                           reinterpret_cast<const float4 *>(base),
                           reinterpret_cast<const float4 *>(alt), row,
                           reinterpret_cast<float4 *>(out), width / 4);
        return true;
    }
    hipLaunchKernelGGL(MtpHiddenKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream, base, alt,
                       row, out, width);
    return true;
}
extern "C" bool lie_hip_qwen_mtp_embed(const float *embedding, float *residual, uint32_t rows,
                                       uint32_t hidden, uint32_t streams, void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.width = hidden;
    s.streams = streams;
    lie_qwen_token_plan p;
    const bool aligned = ((reinterpret_cast<uintptr_t>(embedding) |
                           reinterpret_cast<uintptr_t>(residual)) % 16) == 0;
    if (!embedding || !residual ||
        !lie_qwen_token_plan_make(aligned ? LIE_QWEN_TOKEN_MTP_EMBED_VEC4
                                         : LIE_QWEN_TOKEN_MTP_EMBED, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    if (p.operation == LIE_QWEN_TOKEN_MTP_EMBED_VEC4) {
        hipLaunchKernelGGL(MtpAddEmbeddingVec4Kernel, dim3(p.grid.x, p.grid.y),
                           dim3(p.grid.threads), 0, stream,
                           reinterpret_cast<const float4 *>(embedding),
                           reinterpret_cast<float4 *>(residual), hidden / 4, streams);
        return true;
    }
    hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream,
                       embedding, residual, hidden, streams);
    return true;
}
