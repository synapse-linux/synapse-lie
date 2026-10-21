/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_MIX_PARALLEL_H
#define LIE_QUALIFICATION_HC_MIX_PARALLEL_H
#include "lie/qwen_hc_mix_parallel.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_mix_parallel(const lie_qwen_hmp_binding* b,bool candidate,
    void* stream_handle);
/* Host stub identity for captured-node verification; no GPU work enqueued. */
void* lie_qualify_hc_mix_function(bool candidate,bool deferred);
#ifdef __cplusplus
}
#endif
#endif
