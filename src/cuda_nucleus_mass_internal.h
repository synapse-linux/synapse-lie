/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_MASS_INTERNAL_H
#define LIE_CUDA_NUCLEUS_MASS_INTERNAL_H
#include "lie/cuda_nucleus_mass.h"
void lie_cuda_nucleus_mass_pointwise_args(const lie_cuda_nucleus_mass_args *,double,lie_cuda_pointwise_args [8]);
void lie_cuda_nucleus_mass_reduce_args(const lie_cuda_nucleus_mass_args *,const lie_cuda_nucleus_mass_sizes *,lie_cuda_reduce_args [2]);
#endif
