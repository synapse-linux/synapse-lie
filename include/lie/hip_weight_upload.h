/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_WEIGHT_UPLOAD_H
#define LIE_HIP_WEIGHT_UPLOAD_H
#include "lie/weight_upload.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_hip_weight_upload_open(const lie_weight_upload_region *,size_t,
    lie_weight_upload **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
