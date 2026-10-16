// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
using hipblasHandle_t=void*;
using hipblasStatus_t=int;
inline constexpr int HIPBLAS_STATUS_SUCCESS=0;
hipblasStatus_t hipblasCreate(hipblasHandle_t*);
hipblasStatus_t hipblasSetStream(hipblasHandle_t,hipStream_t);
hipblasStatus_t hipblasDestroy(hipblasHandle_t);
