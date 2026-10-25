/* SPDX-License-Identifier: MIT */
#include "lie/qwen_matrix.h"
#include <limits.h>
#include <stdio.h>

static lie_status invalid(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}

static uint32_t storage_block(uint32_t type) {
    if(type!=LIE_GGUF_F32&&type!=LIE_GGUF_F16&&type!=LIE_GGUF_BF16&&
       type!=LIE_GGUF_Q8_0&&type!=LIE_GGUF_Q6_K)return 0;
    uint32_t block=0,bytes=0;
    return lie_gguf_type_geometry(type,&block,&bytes,NULL)==LIE_OK?block:0;
}


lie_status lie_qwen_bind_output(const lie_gguf_catalog *catalog,
                               lie_qwen_output_binding *out, lie_error *error) {
    if (!out || !catalog) return invalid(error, "Invalid Qwen output binding input");
    return lie_qwen_bind_output_tensors(
        lie_gguf_tensor_find(catalog, "token_embd.weight"),
        lie_gguf_tensor_find(catalog, "output.weight"), out, error);
}

lie_status lie_qwen_bind_output_tensors(const lie_gguf_tensor *embedding,
    const lie_gguf_tensor *output, lie_qwen_output_binding *out, lie_error *error) {
    if (!out) return invalid(error, "Invalid Qwen output binding input");
    *out = (lie_qwen_output_binding){0};
    if (!embedding || embedding->rank != 2 || !embedding->ne[0] ||
        !embedding->ne[1] || embedding->ne[0] > UINT32_MAX ||
        embedding->ne[1] > UINT32_MAX)
        return invalid(error, "Invalid Qwen token embedding shape");
    const bool tied = output == NULL;
    if (tied) output = embedding;
    const uint32_t block = storage_block(output->type);
    if (output->rank != 2 || output->ne[0] != embedding->ne[0] ||
        output->ne[1] != embedding->ne[1] || !block ||
        output->ne[0] % block)
        return invalid(error, "Invalid Qwen output projection type or shape");
    *out = (lie_qwen_output_binding){output->type,
                                     (uint32_t)output->ne[0],
                                     (uint32_t)output->ne[1], tied};
    return LIE_OK;
}

lie_status lie_qwen_output_c1_route(const lie_qwen_output_binding *binding,
                                    lie_qwen_output_route *out, lie_error *error) {
    if (!binding || !out || !binding->k || !binding->m)
        return invalid(error, "Invalid Qwen output route input");
    *out = 0;
    switch (binding->storage_type) {
    case 8: *out=LIE_QWEN_OUTPUT_Q8_VEC; return LIE_OK;
    case 0: case 1: case 30:
        *out=LIE_QWEN_OUTPUT_SMALL_GEMM; return LIE_OK;
    default:
        if (error) snprintf(error->message,sizeof(error->message),
                            "Qwen output storage has no one-row GPU launcher");
        return LIE_UNSUPPORTED;
    }
}
