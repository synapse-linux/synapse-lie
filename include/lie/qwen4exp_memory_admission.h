/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_MEMORY_ADMISSION_H
#define LIE_QWEN4EXP_MEMORY_ADMISSION_H
#include "lie/executor.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t device_bytes;
    uint64_t host_bytes;
    uint64_t device_budget_bytes;
    uint64_t host_budget_bytes;
    uint32_t integrated;
} lie_qwen4exp_memory_admission;

/* Check the model's complete known resident/staging plan. Discrete GPUs have
 * independent device and host domains; an integrated GPU consumes both plans
 * from the same physical-memory budget. */
lie_status lie_qwen4exp_memory_admission_check(
    const lie_qwen4exp_memory_admission *,uint64_t *combined_bytes,lie_error *);

/* Admit the mandatory plan, then charge a single optional device allocation
 * if it fits both domains and leaves positive device workspace headroom.
 * The selected and combined extents are unchanged on mandatory refusal. */
lie_status lie_qwen4exp_memory_admission_optional_device(
    const lie_qwen4exp_memory_admission *,uint64_t requested_bytes,
    uint64_t *selected_bytes,uint64_t *combined_bytes,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
