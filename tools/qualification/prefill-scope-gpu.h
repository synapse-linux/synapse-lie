/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_PREFILL_SCOPE_GPU_H
#define LIE_QUALIFY_PREFILL_SCOPE_GPU_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int lie_diag_scope_gpu_open(void);
int lie_diag_scope_gpu_step(uint32_t, bool);
int lie_diag_scope_gpu_close(void);
#ifdef __cplusplus
}
#endif
#endif
