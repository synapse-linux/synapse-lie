/* SPDX-License-Identifier: MIT */
#ifndef LIE_RELEASE_PLAN_H
#define LIE_RELEASE_PLAN_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <pthread.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Embedded creator-thread retirement owner. Zero-initialize before init.
 * Bind immutable, lifetime-long
 * callbacks once. No allocation, inference, automatic retry or global registry.
 * A callback must retain its still-live handles on failure and must not throw.
 * Successful steps never run again. The caller destroys its containing object
 * only after run succeeds. Do not copy/move an initialized plan. */
typedef lie_status (*lie_release_step)(void *,lie_error *);
typedef struct {
    pthread_t creator;
    const lie_release_step *steps;
    void *context;
    size_t count,next;
    bool initialized,busy,closing,failed,complete;
    lie_status first_status;
    lie_error first_error;
} lie_release_plan;
lie_status lie_release_plan_init(lie_release_plan *,const lie_release_step *,
    size_t,void *,lie_error *);
lie_status lie_release_plan_run(lie_release_plan *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
