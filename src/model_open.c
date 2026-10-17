/* SPDX-License-Identifier: MIT */
#include "lie/model_open.h"

lie_status lie_model_open_run(lie_model_open_step step,void *context,
                              lie_model_open_stage *failed_stage) {
    if(failed_stage)*failed_stage=LIE_MODEL_OPEN_STAGE_COUNT;
    if(!step)return LIE_INVALID;
    for(int stage=LIE_MODEL_OPEN_METADATA;stage<LIE_MODEL_OPEN_STAGE_COUNT;++stage) {
        lie_status status=step(context,(lie_model_open_stage)stage);
        if(status!=LIE_OK) {
            if(failed_stage)*failed_stage=(lie_model_open_stage)stage;
            return status;
        }
    }
    return LIE_OK;
}
