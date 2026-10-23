/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HIP_LAUNCH_HOST_LOG_H
#define LIE_QUALIFY_HIP_LAUNCH_HOST_LOG_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { LIE_DIAG_HIP_LAUNCH = 1, LIE_DIAG_HIP_STREAM_SYNC = 2 };
/* The main owner starts/finishes while callers are quiescent. Concurrent
 * begin/end pairs own distinct slots; no synchronization is added to HIP. */
bool lie_diag_hip_host_start(const char *path, uintptr_t image_base);
uint32_t lie_diag_hip_host_begin(unsigned kind, uintptr_t function,
                               const unsigned grid[3], const unsigned block[3]);
void lie_diag_hip_host_end(uint32_t token, int actual_result);
bool lie_diag_hip_host_finish(int actual_main_exit);
#ifdef __cplusplus
}
#endif
#endif
