/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_SHARES_INTERNAL_H
#define LIE_CUDA_NUCLEUS_SHARES_INTERNAL_H
#include "lie/cuda_nucleus_shares.h"
typedef struct {
    lie_cuda_pointwise_args points[4];
    lie_cuda_gather_args gather;
    lie_cuda_reduce_args sum;
    lie_cuda_cat_args cats[4];
    lie_cuda_cat_input inputs[4][5];
} lie_cuda_nucleus_shares_parts;
void lie_cuda_nucleus_shares_parts_init(const lie_cuda_nucleus_shares_args *,const lie_cuda_nucleus_shares_sizes *,lie_cuda_nucleus_shares_parts *);
#define LIE_NUCLEUS_SHARES_LOANS 26u
void lie_cuda_nucleus_shares_loans(const lie_cuda_nucleus_shares_args *,const lie_cuda_nucleus_shares_sizes *,lie_cuda_span [26],uint64_t [26]);
#endif
