/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_LOCAL_OWNER_PROBE_H
#define LIE_QUALIFY_Q8_LOCAL_OWNER_PROBE_H
/* The existing one-row borrowed-span ABI is independent of scale transport. */
#include "q8-compact-scales-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_local_owner(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);
#ifdef __cplusplus
}
#endif
#endif
