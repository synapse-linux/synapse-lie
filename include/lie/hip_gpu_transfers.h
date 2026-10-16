/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_GPU_TRANSFERS_H
#define LIE_HIP_GPU_TRANSFERS_H
#include "lie/gpu_transfers.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_hip_gpu_transfers_open(void *, lie_gpu_transfers **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
