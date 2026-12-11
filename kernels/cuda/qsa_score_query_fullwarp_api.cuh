// SPDX-License-Identifier: MIT
// Private CUDA entry points; no installed ABI or upstream type ownership.
#ifndef LIE_QSA_SCORE_QUERY_FULLWARP_API_CUH
#define LIE_QSA_SCORE_QUERY_FULLWARP_API_CUH
#include "lie/cuda_qsa_score.h"
#include <cuda_runtime.h>
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_score(
    const lie_cuda_qsa_score_args *,unsigned,unsigned,const unsigned *,unsigned);
/* Private retained control; no installed ABI or numerical implementation copy. */
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_force_score(
    const lie_cuda_qsa_score_args *,unsigned,unsigned,const unsigned *,unsigned);
extern "C" cudaError_t lie_cuda_qsa_query_fullwarp_attributes(
    unsigned,cudaFuncAttributes *);
#endif
