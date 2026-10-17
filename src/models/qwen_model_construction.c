/* SPDX-License-Identifier: MIT */
#include "lie/qwen_model_construction.h"
lie_status lie_qwen_model_construct(lie_qwen_build_step step,void *context,
                                    lie_qwen_build_stage *failed_stage) {
    if(failed_stage)*failed_stage=LIE_QWEN_BUILD_STAGE_COUNT;
    if(!step)return LIE_INVALID;
    for(int stage=LIE_QWEN_BUILD_OPTIONS;stage<LIE_QWEN_BUILD_STAGE_COUNT;++stage) {
        lie_status status=step(context,(lie_qwen_build_stage)stage);
        if(status!=LIE_OK) {
            if(failed_stage)*failed_stage=(lie_qwen_build_stage)stage;
            return status;
        }
    }
    return LIE_OK;
}
