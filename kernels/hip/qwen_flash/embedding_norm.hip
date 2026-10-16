// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_token_ops.h"
#include "embedding_norm.hpp"
namespace {
using namespace lie::qwen_hip::token_ops;
}
extern "C" bool lie_hip_qwen_embed(const void *table, uint32_t storage, const int32_t *tokens,
                                   float *out, uint32_t rows, uint32_t hidden, uint32_t streams,
                                   void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.width = hidden;
    s.streams = streams;
    s.storage_type = storage;
    lie_qwen_token_plan p;
    if (!table || !tokens || !out || !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_EMBED, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(EmbedKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream, table,
                       static_cast<WeightType>(storage), tokens, out, hidden, streams);
    return true;
}
extern "C" bool lie_hip_qwen_rms(const float *in, const float *gamma, float *out, uint32_t rows,
                                 uint32_t dim, uint32_t groups, float eps, void *opaque) {
    lie_qwen_token_shape s = {};
    s.rows = rows;
    s.width = dim;
    s.groups = groups;
    lie_qwen_token_plan p;
    if (!in || !out || !lie_qwen_token_plan_make(LIE_QWEN_TOKEN_RMS, &s, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(RmsNormKernel, dim3(p.grid.x), dim3(p.grid.threads), 0, stream, in, gamma,
                       out, p.group_dim, groups, eps);
    return true;
}
