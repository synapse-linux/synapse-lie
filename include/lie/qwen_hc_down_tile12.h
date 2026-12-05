/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_DOWN_TILE12_H
#define LIE_QWEN_HC_DOWN_TILE12_H
#include "lie/gpu_weight_mirror_owner.h"
#include "lie/qwen_matrix.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    LIE_HC_DOWN_TILE12_ROWS = 320,
    LIE_HC_DOWN_TILE12_K = 10240,
    LIE_HC_DOWN_TILE12_RAW_BYTES = 2 * LIE_HC_DOWN_TILE12_ROWS * LIE_HC_DOWN_TILE12_K,
    LIE_HC_DOWN_TILE12_DIRECTORY_BYTES = 4 * LIE_HC_DOWN_TILE12_ROWS * (LIE_HC_DOWN_TILE12_K / 128),
    LIE_HC_DOWN_TILE12_MIRROR_BYTES =
        LIE_HC_DOWN_TILE12_RAW_BYTES + LIE_HC_DOWN_TILE12_DIRECTORY_BYTES + 4 * LIE_HC_DOWN_TILE12_ROWS,
    LIE_HC_DOWN_TILE12_LAYOUT = 0x48434431u,
};

typedef enum {
    LIE_HC_DOWN_TILE12_DISABLED = 0,
    LIE_HC_DOWN_TILE12_PREPARED_NATIVE,
    LIE_HC_DOWN_TILE12_PREPARED_PACKED,
} lie_qwen_hc_down_tile12_mode;

bool lie_qwen_hc_down_tile12_mode_parse(const char *, lie_qwen_hc_down_tile12_mode *);
bool lie_qwen_hc_down_tile12_model_eligible(uint32_t sessions, bool mtp, bool vision);
/* Returns 2 or 4 for the original routed tensor formats covered by this layout. */
unsigned lie_qwen_hc_down_tile12_routed_profile(uint32_t gate, uint32_t up, uint32_t down);
bool lie_qwen_hc_down_tile12_source(uint32_t type, uint32_t original_type, uint32_t rows,
    uint32_t k, uint32_t experts, const void *source, uint64_t generation, lie_gpu_weight_mirror_source *);
bool lie_qwen_hc_down_tile12_eligible(const lie_qwen_dense_request *, lie_qwen_dense_route,
                                     bool ordinary_decode);
/* Both launchers use immutable, nonoverlapping device spans on the caller's
 * stream. Pack completes before the owner publishes the view. */
bool lie_hip_qwen_hc_down_tile12_pack(const lie_gpu_weight_mirror_source *, void *, void *stream);
bool lie_hip_qwen_hc_down_tile12(const lie_gpu_weight_mirror_view *, const float *, float *, void *stream);
/* Four-stream HC projection followed by the native SiLU at scale 1/4. */
bool lie_hip_qwen_hc_down_tile12_silu(const lie_gpu_weight_mirror_view *, const float *, float *, void *stream);

#ifdef __cplusplus
}
#endif
#endif
