/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_GREEDY_VOCABULARY_H
#define LIE_HIP_QWEN_GREEDY_VOCABULARY_H
#include "lie/gpu_selection.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { LIE_QWEN_PREVIEW_ACTIVATION_WORDS = 720 };
typedef struct {
    lie_gpu_argmax_candidate best;
    uint32_t fallback;
} lie_qwen_preview_result;

typedef struct {
    uint32_t position;
    lie_qwen_preview_result result;
    uint32_t activation[LIE_QWEN_PREVIEW_ACTIVATION_WORDS];
} lie_qwen_preview_frontier;

/* gfx1151, Q8_0 output with 2560 inputs and 248320 rows.
 * The executor owns workspace and the pinned mailbox. The mailbox copies
 * retire on the model stream before the session commits its host frontier. */
size_t lie_hip_qwen_preview_workspace_bytes(void);
int lie_hip_qwen_preview_pack(void *workspace,const void *codes,void *stream);
int lie_hip_qwen_preview_launch(void *workspace,const void *mirror,size_t scales_offset,
    const void *input,lie_qwen_preview_frontier *mailbox,void *stream);

/* The caller binds the original Q8_0 248320x2560 vocabulary and owns
 * its lifetime until packing, execution and mailbox copies retire. */
size_t lie_hip_qwen_preview_raw_workspace_bytes(void);
int lie_hip_qwen_preview_raw_pack(void *workspace, size_t workspace_bytes,
    const void *raw, size_t raw_bytes, void *stream);
int lie_hip_qwen_preview_raw_launch(void *workspace, size_t workspace_bytes,
    const void *raw, size_t raw_bytes, const void *input, size_t input_bytes,
    lie_qwen_preview_frontier *mailbox, void *stream);

#ifdef __cplusplus
}
#endif
#endif
