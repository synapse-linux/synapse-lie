// SPDX-License-Identifier: MIT
// CPU-only test declarations; never linked to HIP or a GPU driver.
#pragma once
#include <cstddef>
using hipStream_t=void*;
using hipEvent_t=void*;
using hipError_t=int;
constexpr hipError_t hipSuccess=0;
constexpr unsigned hipStreamNonBlocking=1,hipHostMallocMapped=2,hipHostMallocDefault=0;
constexpr unsigned hipEventDisableTiming=2,hipEventDefault=0;
enum hipMemcpyKind {hipMemcpyHostToDevice,hipMemcpyDeviceToHost};
const char *hipGetErrorString(hipError_t);
hipError_t hipGetDevice(int *);
hipError_t hipMalloc(void **,std::size_t);
hipError_t hipHostMalloc(void **,std::size_t,unsigned);
hipError_t hipStreamCreate(hipStream_t *);
hipError_t hipStreamCreateWithFlags(hipStream_t *,unsigned);
hipError_t hipEventCreateWithFlags(hipEvent_t *,unsigned);
hipError_t hipMemset(void *,int,std::size_t);
hipError_t hipMemsetAsync(void *,int,std::size_t,hipStream_t);
hipError_t hipFree(void *);
hipError_t hipHostFree(void *);
hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipStreamSynchronize(hipStream_t);
hipError_t hipDeviceSynchronize();
hipError_t hipMemcpyAsync(void *,const void *,std::size_t,hipMemcpyKind,hipStream_t);
