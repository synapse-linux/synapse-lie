/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_up_tile12.h"
#include "lie/gguf.h"
#include <string.h>

bool lie_qwen_hc_up_tile12_source(uint32_t type, uint32_t original_type, uint32_t rows,
    uint32_t k, uint32_t experts, const void *source, uint64_t generation, lie_gpu_weight_mirror_source *out) {
    const uintptr_t address = (uintptr_t)source;
    if (!out || type != LIE_GGUF_F16 || original_type != LIE_GGUF_F16 || experts != 1 ||
        rows != LIE_HC_UP_TILE12_ROWS || k != LIE_HC_UP_TILE12_K ||
        !address || address % 64 || address > UINTPTR_MAX - LIE_HC_UP_TILE12_RAW_BYTES || !generation)
        return false;
    *out = (lie_gpu_weight_mirror_source){source, LIE_HC_UP_TILE12_RAW_BYTES,
        LIE_HC_UP_TILE12_MIRROR_BYTES, generation, LIE_HC_UP_TILE12_LAYOUT, 64};
    return true;
}

bool lie_qwen_hc_up_tile12_pack_q8_select(const lie_qwen_dense_request *request, bool ordinary_decode,
    bool linear) {
    return ordinary_decode && request && !request->prefill && request->rows == 1 &&
        request->storage_type == LIE_GGUF_Q8_0 && request->k == LIE_HC_UP_TILE12_HIDDEN &&
        request->m == (linear ? 16384u : 13312u);
}

lie_qwen_hc_up_pack_mode lie_qwen_hc_up_pack_mode_make(const char *override) {
    if (lie_kernel_variant_enabled(false, override)) return LIE_QWEN_HC_UP_PACK_ALL;
    if (override && strcmp(override, "q4-6k") == 0) return LIE_QWEN_HC_UP_PACK_Q4_6K;
    return LIE_QWEN_HC_UP_PACK_OFF;
}

bool lie_qwen_hc_up_pack_decode_select(lie_qwen_hc_up_pack_mode mode, bool ordinary_decode,
    bool antirez_q4, uint32_t first_position) {
    return ordinary_decode &&
        (mode == LIE_QWEN_HC_UP_PACK_ALL ||
         (mode == LIE_QWEN_HC_UP_PACK_Q4_6K && antirez_q4 &&
          first_position >= 6144u && first_position < 6272u));
}
