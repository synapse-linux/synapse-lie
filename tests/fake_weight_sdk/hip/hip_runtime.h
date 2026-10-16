// SPDX-License-Identifier: MIT
// CPU test declarations only; no GPU driver is linked.
#pragma once
#include <cstddef>
using hipStream_t=void*;
using hipError_t=int;
constexpr int hipSuccess=0,hipStreamNonBlocking=1;
enum hipMemcpyKind {hipMemcpyHostToDevice};
const char* hipGetErrorString(int);
int hipHostMalloc(void**,std::size_t,unsigned=0);
int hipHostFree(void*);
int hipStreamCreateWithFlags(void**,unsigned);
int hipStreamDestroy(void*);
int hipStreamSynchronize(void*);
int hipMemcpyAsync(void*,const void*,std::size_t,hipMemcpyKind,void*);
