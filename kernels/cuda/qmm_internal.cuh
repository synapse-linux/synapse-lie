// SPDX-License-Identifier: MIT
#pragma once
#include "lie/cuda_qmm.h"
#include <cuda_runtime.h>
cudaError_t lie_qmm_decode_launch(const lie_cuda_qmm_args&, const lie_cuda_qmm_sizes&);
cudaError_t lie_qmm_prefill_launch(const lie_cuda_qmm_args&, const lie_cuda_qmm_sizes&);
cudaError_t lie_qmm_partials_launch(const lie_cuda_qmm_args&, const lie_cuda_qmm_sizes&);
cudaError_t lie_qmm_decode_guarded_launch(const lie_cuda_qmm_args&, const lie_cuda_qmm_sizes&,const unsigned *);
cudaError_t lie_qmm_prefill_guarded_launch(const lie_cuda_qmm_args&, const lie_cuda_qmm_sizes&,const unsigned *);

cudaError_t lie_qmm_partials_guarded_launch(const lie_cuda_qmm_args&,const lie_cuda_qmm_sizes&,const unsigned*);
