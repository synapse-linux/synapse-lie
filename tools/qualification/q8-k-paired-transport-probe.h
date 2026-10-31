/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PAIRED_TRANSPORT_PROBE_H
#define LIE_QUALIFY_Q8_K_PAIRED_TRANSPORT_PROBE_H
#include "q8-compact-scales-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Exact original-Q8 singleton K2560/M16384-or13312; borrowed, disjoint spans.
 * No allocation, stream synchronization, selector or retry after enqueue. */
int lie_qualify_q8_k_paired_transport(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);
#ifdef __cplusplus
}
#endif
#endif
