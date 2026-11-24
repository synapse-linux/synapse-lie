/* SPDX-License-Identifier: MIT */
/* Preserve the selected C17 implementation; replace only its private automatic
 * entry. The model executor, numerical bodies and normal source stay intact. */
#define lie_qwen_attention_tagged_model_submit_automatic lie_qwen_attention_tagged_model_retained_automatic
#include "../../src/models/qwen_attention_tagged_submit.c"
#undef lie_qwen_attention_tagged_model_submit_automatic
#include "attention-chunk2048-model.h"
#include "attention-chunk2048.h"
#include "lie/kernel_plan.h"
#include <stdlib.h>

bool lie_qwen_attention_chunk2048_model_submit(
        const lie_qwen_attention_model_request *r,
        const lie_qwen_attention_view *v,bool candidate,void *stream) {
    lie_qwen_attention_view_plan plan;
    if (!lie_qwen_attention_model_view_plan(r,v,&plan)) return false;
    /* Materialize the same two exact images in both comparison arms.
     * No allocation, device readback, event or synchronization is introduced. */
    if (!lie_hip_qwen_attention_tagged_resident(plan.native.late_v) ||
        !lie_hip_qwen_attention_chunk2048_resident(plan.native.late_v)) return false;
    return candidate ? lie_diag_attention_chunk2048_submit(v,stream)==0 :
                       lie_diag_attention_qk_tagged_submit(v,stream)==0;
}

bool lie_qwen_attention_tagged_model_submit_automatic(
        const lie_qwen_attention_model_request *r,
        const lie_qwen_attention_view *v,void *stream) {
    const bool candidate=lie_kernel_variant_enabled(false,
        getenv("LIE_DIAG_ATTENTION_CHUNK2048"));
    return lie_qwen_attention_chunk2048_model_submit(r,v,candidate,stream);
}
