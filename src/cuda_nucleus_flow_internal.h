/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_FLOW_INTERNAL_H
#define LIE_CUDA_NUCLEUS_FLOW_INTERNAL_H
#include "lie/cuda_nucleus_flow.h"
#include "cuda_nucleus_shares_internal.h"
#include <pthread.h>
struct lie_cuda_nucleus_flow {
    lie_cuda_nucleus_flow_options options;
    lie_cuda_nucleus_flow_sizes sizes;
    lie_cuda_nucleus_flow_sizes admitted;
    pthread_t owner;
    int device;
    lie_cuda_nucleus_flow_status status;
    lie_cuda_completion_ticket completion_ticket;
    lie_nucleus *draw;
    lie_nucleus_pick *picks;
    const uint64_t *positions;
    lie_sampling sampling;
    double min_p;
};
int lie_nucleus_flow_overlap(lie_cuda_span,uint64_t,lie_cuda_span,uint64_t);
void lie_nucleus_flow_mass_loans(const lie_cuda_nucleus_mass_args *,const lie_cuda_nucleus_mass_sizes *,lie_cuda_span [11],uint64_t [11]);
int lie_nucleus_flow_aliases(const lie_cuda_nucleus_flow_options *,const lie_cuda_nucleus_flow_sizes *,const void *,uint64_t);
#endif
