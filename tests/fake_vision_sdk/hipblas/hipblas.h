// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
using hipblasStatus_t=int;
constexpr int HIPBLAS_STATUS_SUCCESS=0,HIPBLAS_STATUS_INTERNAL_ERROR=7;
enum hipblasOperation_t {HIPBLAS_OP_N=0,HIPBLAS_OP_T=1};
enum hipDataType {HIP_R_16BF=30,HIP_R_32F=0};
enum hipblasComputeType_t {HIPBLAS_COMPUTE_32F=0};
enum hipblasGemmAlgo_t {HIPBLAS_GEMM_DEFAULT=0};
struct FakeBlas;using hipblasHandle_t=FakeBlas*;
hipblasStatus_t hipblasCreate(hipblasHandle_t *);
hipblasStatus_t hipblasDestroy(hipblasHandle_t);
hipblasStatus_t hipblasSetStream(hipblasHandle_t,void *);
hipblasStatus_t hipblasGemmEx(hipblasHandle_t,hipblasOperation_t,hipblasOperation_t,
 int,int,int,const void*,const void*,hipDataType,int,const void*,hipDataType,int,
 const void*,void*,hipDataType,int,hipblasComputeType_t,hipblasGemmAlgo_t);
hipblasStatus_t hipblasGemmStridedBatchedEx(hipblasHandle_t,hipblasOperation_t,hipblasOperation_t,
 int,int,int,const void*,const void*,hipDataType,int,int64_t,const void*,hipDataType,int,int64_t,
 const void*,void*,hipDataType,int,int64_t,int,hipblasComputeType_t,hipblasGemmAlgo_t);
