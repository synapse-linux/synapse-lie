/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_FAULTS_H
#define LIE_CUDA_MODELOPT_FAULTS_H
#include "lie/cuda_modelopt_compute.h"
#include "lie/cuda_status_collect.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Build a pinned descriptor list for the complete ModelOpt TP1 text forward.
 * This is a HOST-only preflight, before any stage/compute/commit submission.
 * It includes embedding, every PLE, attention branch and per-layer MoE cell,
 * plus the optional multi-end gather. Prompt tiles use their sticky U32,
 * which retains errors from earlier tiles after row scratch is reused.
 * Retained producer status spans must be disjoint across decoder layers;
 * row/plan scratch cannot be reused between layers without a retained final
 * status. The PLE upstream alias of the preceding MoE cell is read through
 * that MoE entry only.
 * Caller allocates/retains the collector's pinned and device workspaces. */
/* Upper bound for descriptor arrays before a compute descriptor exists.
 * Includes one embedding, one optional gather, all PLE and decoder faults,
 * and the larger untiled attention diagnostic set. */
lie_status lie_cuda_modelopt_faults_capacity(const lie_qwen_modelopt_text_weights *,
    uint32_t *,lie_error *);
lie_status lie_cuda_modelopt_faults_prepare(const lie_cuda_modelopt_compute_args *,
    lie_cuda_status_collect_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
