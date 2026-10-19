// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstddef>
struct FakeHandle{};struct FakeOperation{hipblasOperation_t transpose=HIPBLAS_OP_N;};
struct FakeLayout{hipDataType type;uint64_t rows,cols;int64_t leading;};
struct FakePreference{size_t workspace=0;};
using hipblasLtHandle_t=FakeHandle*;using hipblasLtMatmulDesc_t=FakeOperation*;
using hipblasLtMatrixLayout_t=FakeLayout*;using hipblasLtMatmulPreference_t=FakePreference*;
struct hipblasLtMatmulAlgo_t{int index=0;};
struct hipblasLtMatmulHeuristicResult_t{hipblasLtMatmulAlgo_t algo;size_t workspaceSize=0;hipblasStatus_t state=0;};
constexpr int HIPBLASLT_MATMUL_DESC_TRANSA=1,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES=2;
hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t*);
hipblasStatus_t hipblasLtDestroy(hipblasLtHandle_t);
hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t*,hipblasComputeType_t,hipDataType);
hipblasStatus_t hipblasLtMatmulDescSetAttribute(hipblasLtMatmulDesc_t,int,const void*,size_t);
hipblasStatus_t hipblasLtMatmulDescDestroy(hipblasLtMatmulDesc_t);
hipblasStatus_t hipblasLtMatrixLayoutCreate(hipblasLtMatrixLayout_t*,hipDataType,uint64_t,uint64_t,int64_t);
hipblasStatus_t hipblasLtMatrixLayoutDestroy(hipblasLtMatrixLayout_t);
hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t*);
hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(hipblasLtMatmulPreference_t,int,const void*,size_t);
hipblasStatus_t hipblasLtMatmulPreferenceDestroy(hipblasLtMatmulPreference_t);
hipblasStatus_t hipblasLtMatmulAlgoGetHeuristic(hipblasLtHandle_t,hipblasLtMatmulDesc_t,
 hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,
 hipblasLtMatmulPreference_t,int,hipblasLtMatmulHeuristicResult_t*,int*);
hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t,hipblasLtMatmulDesc_t,const void*,const void*,
 hipblasLtMatrixLayout_t,const void*,hipblasLtMatrixLayout_t,const void*,const void*,hipblasLtMatrixLayout_t,
 void*,hipblasLtMatrixLayout_t,const hipblasLtMatmulAlgo_t*,void*,size_t,hipStream_t);
