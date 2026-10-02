// SPDX-License-Identifier: MIT
#pragma once
#include "lie/cuda_experts.h"
#include <cuda_runtime.h>
cudaError_t lie_expert_decode_prepare(int,lie_cuda_expert_launch *);
cudaError_t lie_expert_prefill_prepare();
cudaError_t lie_expert_route(const lie_cuda_expert_plan&,const lie_cuda_expert_plan_sizes&);
cudaError_t lie_expert_decode(const lie_cuda_expert_args&,const lie_cuda_expert_plan_sizes&);
cudaError_t lie_expert_prefill(const lie_cuda_expert_args&,const lie_cuda_expert_plan_sizes&);
