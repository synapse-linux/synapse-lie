/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_UP_TILE12_H
#define LIE_QWEN_HC_UP_TILE12_H
#include "lie/gpu_weight_mirror_owner.h"
#include "lie/qwen_matrix.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LIE_HC_UP_TILE12_HIDDEN = 2560,
    LIE_HC_UP_TILE12_STREAMS = 4,
    LIE_HC_UP_TILE12_ROWS = LIE_HC_UP_TILE12_HIDDEN * LIE_HC_UP_TILE12_STREAMS,
    LIE_HC_UP_TILE12_K = 320,
    LIE_HC_UP_TILE12_RAW_BYTES = 2 * LIE_HC_UP_TILE12_ROWS * LIE_HC_UP_TILE12_K,
    LIE_HC_UP_TILE12_DIRECTORY_BYTES = 4 * LIE_HC_UP_TILE12_ROWS,
    LIE_HC_UP_TILE12_MIRROR_BYTES =
        LIE_HC_UP_TILE12_RAW_BYTES + LIE_HC_UP_TILE12_DIRECTORY_BYTES,
    LIE_HC_UP_TILE12_LAYOUT = 0x48435531u,
};

bool lie_qwen_hc_up_tile12_source(uint32_t type, uint32_t original_type, uint32_t rows,
    uint32_t k, uint32_t experts, const void *source, uint64_t generation, lie_gpu_weight_mirror_source *);
/* The next projection must use the exact one-row Q8_1 layout. */
bool lie_qwen_hc_up_tile12_pack_q8_select(const lie_qwen_dense_request *, bool ordinary_decode,
    bool linear);
typedef enum {
    LIE_QWEN_HC_UP_PACK_OFF,
    LIE_QWEN_HC_UP_PACK_ALL,
    LIE_QWEN_HC_UP_PACK_Q4_6K,
} lie_qwen_hc_up_pack_mode;

lie_qwen_hc_up_pack_mode lie_qwen_hc_up_pack_mode_make(const char *override);
bool lie_qwen_hc_up_pack_decode_select(lie_qwen_hc_up_pack_mode, bool ordinary_decode,
    bool antirez_q4, uint32_t first_position);
/* Trunk graph bit 38 records which mixer enqueues the packed row. */
static inline uint64_t lie_qwen_hc_up_pack_graph_key(uint64_t trunk, bool enabled) {
    const uint64_t packed_hc = UINT64_C(1) << 38;
    return (trunk & ~packed_hc) | (enabled ? packed_hc : UINT64_C(0));
}

/* These functions enqueue on the supplied stream. The injection pointers are
 * either both present or the weights are null, in which case output is untouched. */
bool lie_hip_qwen_hc_up_tile12_pack(const lie_gpu_weight_mirror_source *, void *, void *stream);
bool lie_hip_qwen_hc_up_tile12(const lie_gpu_weight_mirror_view *, const float *low, const float *normalized,
    const float *inject_weights, float *mixed, float *injection, void *stream);
bool lie_hip_qwen_hc_up_tile12_publish_q8(const lie_gpu_weight_mirror_view *, const float *low,
    const float *normalized, const float *inject_weights, float *mixed, float *injection,
    void *packed_input, void *stream);

#ifdef __cplusplus
}
#endif
#endif
