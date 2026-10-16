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
    if ((!base && !alt) || !row || !out ||
        !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_MTP_HIDDEN, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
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
    if (!embedding || !residual || !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_MTP_EMBED, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream,
                       embedding, residual, hidden, streams);
    return true;
}
