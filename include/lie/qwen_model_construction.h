/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MODEL_CONSTRUCTION_H
#define LIE_QWEN_MODEL_CONSTRUCTION_H
#include "lie/status.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The model family's construction order is core policy. Leaves retain their
 * current reader, codec and device behavior until those resources are owned
 * by C17. Every callback is synchronous, owner-only, and must not throw across
 * this C boundary. The first failed step stops construction without cleanup;
 * the published partial model remains available for checked retirement. */
typedef enum {
    LIE_QWEN_BUILD_OPTIONS,
    LIE_QWEN_BUILD_READER,
    LIE_QWEN_BUILD_WEIGHTS,
    LIE_QWEN_BUILD_GEOMETRY,
    LIE_QWEN_BUILD_VISION,
    LIE_QWEN_BUILD_TOKENIZER,
    LIE_QWEN_BUILD_NGRAM,
    LIE_QWEN_BUILD_PREDICTOR,
    LIE_QWEN_BUILD_CONTEXT,
    LIE_QWEN_BUILD_DEVICE,
    LIE_QWEN_BUILD_EXECUTOR,
    LIE_QWEN_BUILD_FINISH,
    LIE_QWEN_BUILD_STAGE_COUNT
} lie_qwen_build_stage;
typedef lie_status (*lie_qwen_build_step)(void *,lie_qwen_build_stage);
lie_status lie_qwen_model_construct(lie_qwen_build_step,void *,
                                    lie_qwen_build_stage *failed_stage);
#ifdef __cplusplus
}
#endif
#endif
