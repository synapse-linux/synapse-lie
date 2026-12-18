/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_DECODE_PLAN_H
#define LIE_CUDA_QWEN4EXP_DECODE_PLAN_H
#include "lie/cuda_gdn_cycle.h"
#include "lie/row_tables.h"

/* Only the decode cohort shares these tables and the paired GDN cycle.
 * The per-state prefill and shared graph keep their own row capacities. */
typedef struct {
    lie_pending_rows_options pending;
    lie_cuda_gdn_cycle_sizes gdn;
    lie_row_tables_info qsa;
    uint64_t device_bytes;
    uint64_t qsa_host_bytes;
} lie_qwen4exp_decode_plan;

lie_status lie_qwen4exp_plan_decode_cohort(uint32_t slots, uint32_t recurrent,
    uint32_t attention, uint64_t metadata_budget, lie_qwen4exp_decode_plan *, lie_error *);
#endif
