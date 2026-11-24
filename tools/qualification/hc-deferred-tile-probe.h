/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_DEFERRED_TILE_H
#define LIE_QUALIFICATION_HC_DEFERRED_TILE_H
#include "hc-deferred-surface-probe.h"
/* Same exact2048-row borrowed-span envelope; geometry is the only new axis. */
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_deferred_tile(const lie_qwen_hmp_binding *,bool candidate,
                                void *stream);
void *lie_qualify_hc_deferred_tile_function(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
