// SPDX-License-Identifier: MIT
#pragma once
#include <hipblaslt/hipblaslt.h>
#include <string>
namespace hipblaslt_ext {
inline int getIndexFromAlgo(const hipblasLtMatmulAlgo_t& a){return a.index;}
inline std::string getSolutionNameFromAlgo(hipblasLtHandle_t,const hipblasLtMatmulAlgo_t& a){return "solution"+std::to_string(a.index);}
inline std::string getKernelNameFromAlgo(hipblasLtHandle_t,const hipblasLtMatmulAlgo_t& a){return "kernel"+std::to_string(a.index);}
}
