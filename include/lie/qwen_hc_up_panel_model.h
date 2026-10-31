/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_UP_PANEL_MODEL_H
#define LIE_QWEN_HC_UP_PANEL_MODEL_H
#include "lie/gpu_weight_mirror_owner.h"
#include "lie/gpu_weight_mirror_budget.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_HC_UP_PANEL_MAX_SLOTS 96u
#define LIE_QWEN_HC_UP_PANEL_LAYOUT_V1 2u
typedef enum {
    LIE_QWEN_HC_UP_PANEL_DISABLED,
    LIE_QWEN_HC_UP_PANEL_RESIDENT_NATIVE,
    LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL
} lie_qwen_hc_up_panel_mode;
/* Diagnostic load-once choice; normal builds remain disabled. Invalid values
 * are errors, not silently different comparison arms. */
lie_status lie_qwen_hc_up_panel_mode_parse(const char *,lie_qwen_hc_up_panel_mode *,lie_error *);
/* Both uploaded and original GGUF types must be F16. This is a raw permutation
 * of the actual M10240/K320 tensor, not F32/BF16 narrowing. No config-derived
 * slot count or byte estimate establishes the presence of an eligible tensor. */
bool lie_qwen_hc_up_panel_source_plan(uint32_t storage_type,uint32_t original_type,
    size_t m,size_t k,uint32_t experts,const void *source,size_t source_bytes,
    uint64_t generation,lie_gpu_weight_mirror_source *);
lie_status lie_qwen_hc_up_panel_budget_make(const lie_gpu_weight_mirror_memory *,
    uint32_t actual_slots,lie_gpu_weight_mirror_budget *,lie_error *);
/* Only the two R644 consumers in ordinary PP2048 are model candidates. The
 * numerical fixture's wider corner-case coverage is not model admission. */
lie_status lie_qwen_hc_up_panel_lookup(lie_gpu_weight_mirror_owner *,
    const lie_gpu_weight_mirror_borrow *,uint32_t,const void *source,
    uint32_t rows,uint32_t kind,bool ordinary_prefill,bool gfx1151_wave32,
    lie_gpu_weight_mirror_view *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
