/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODEL_OPEN_H
#define LIE_MODEL_OPEN_H
#include "lie/status.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Shared model-load order. A provider may borrow metadata and numerical
 * leaves, but cannot construct a device model before host admission or
 * publish a ready handle before the admitted file set is sealed. Each step
 * is synchronous and owner-only; callbacks must not throw across C. */
typedef enum {
    LIE_MODEL_OPEN_METADATA,
    LIE_MODEL_OPEN_FILE_WITNESS,
    LIE_MODEL_OPEN_CATALOG,
    LIE_MODEL_OPEN_DEVICE,
    LIE_MODEL_OPEN_PUBLISH,
    LIE_MODEL_OPEN_CONSTRUCT,
    LIE_MODEL_OPEN_BIND,
    LIE_MODEL_OPEN_SEAL,
    LIE_MODEL_OPEN_STAGE_COUNT
} lie_model_open_stage;
typedef lie_status (*lie_model_open_step)(void *,lie_model_open_stage);
lie_status lie_model_open_run(lie_model_open_step,void *,
                              lie_model_open_stage *failed_stage);

#ifdef __cplusplus
}
#endif
#endif
