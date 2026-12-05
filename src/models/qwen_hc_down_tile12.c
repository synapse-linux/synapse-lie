/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_down_tile12.h"
#include "lie/gguf.h"
#include <string.h>

bool lie_qwen_hc_down_tile12_mode_parse(const char *text, lie_qwen_hc_down_tile12_mode *out) {
    if (!out) return false;
    lie_qwen_hc_down_tile12_mode mode = LIE_HC_DOWN_TILE12_PREPARED_PACKED;
    if (text && !strcmp(text, "0"))
        mode = LIE_HC_DOWN_TILE12_DISABLED;
    else if (text && !strcmp(text, "prepared-native"))
        mode = LIE_HC_DOWN_TILE12_PREPARED_NATIVE;
    else if (text && strcmp(text, "1"))
        return false;
    *out = mode;
    return true;
}

bool lie_qwen_hc_down_tile12_model_eligible(uint32_t sessions, bool mtp, bool vision) {
    return sessions == 1 && !mtp && !vision;
}

unsigned lie_qwen_hc_down_tile12_routed_profile(uint32_t gate, uint32_t up, uint32_t down) {
    if (gate != up) return 0;
    if (gate == LIE_GGUF_IQ2_XXS && down == LIE_GGUF_Q2_K) return 2;
    if (gate == LIE_GGUF_Q4_K && down == LIE_GGUF_MXFP4) return 4;
    return 0;
}

bool lie_qwen_hc_down_tile12_source(uint32_t type, uint32_t original_type, uint32_t rows,
    uint32_t k, uint32_t experts, const void *source, uint64_t generation, lie_gpu_weight_mirror_source *out) {
    const uintptr_t address = (uintptr_t)source;
    if (!out || type != LIE_GGUF_F16 || original_type != LIE_GGUF_F16 || experts != 1 ||
        rows != LIE_HC_DOWN_TILE12_ROWS || k != LIE_HC_DOWN_TILE12_K ||
        !address || address % 64 || address > UINTPTR_MAX - LIE_HC_DOWN_TILE12_RAW_BYTES || !generation)
        return false;
    *out = (lie_gpu_weight_mirror_source){source, LIE_HC_DOWN_TILE12_RAW_BYTES,
        LIE_HC_DOWN_TILE12_MIRROR_BYTES, generation, LIE_HC_DOWN_TILE12_LAYOUT, 64};
    return true;
}

bool lie_qwen_hc_down_tile12_eligible(const lie_qwen_dense_request *request,
                                     lie_qwen_dense_route route, bool ordinary_decode) {
    return request && ordinary_decode && route == LIE_QWEN_DENSE_SMALL &&
        !request->prefill && request->storage_type == LIE_GGUF_F16 && request->rows == 1 &&
        request->m == LIE_HC_DOWN_TILE12_ROWS && request->k == LIE_HC_DOWN_TILE12_K;
}
