// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
using hipStream_t=void*;
using hipError_t=int;
inline constexpr int hipSuccess=0,hipStreamNonBlocking=1;
struct hipDeviceProp_t {int warpSize;};
const char* hipGetErrorString(hipError_t);
hipError_t hipGetDeviceProperties(hipDeviceProp_t*,int);
hipError_t hipSetDevice(int);
hipError_t hipStreamCreateWithFlags(hipStream_t*,unsigned);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipHostUnregister(void*);
hipError_t hipFree(void*);
