/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_WAVE_STAGING_H
#define LIE_QUALIFY_ATTENTION_WAVE_STAGING_H
#include "attention-query-group.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private qualification entry. Both arms retain the native four-query C17
 * plan and borrowed-stream/loan contract. This entry changes K packet writers
 * and one loop-entry synchronization only; it is not a production selector. */
int lie_diag_attention_wave_staging_submit(
    const lie_diag_attention_query_group_view*, void *stream);
#ifdef __cplusplus
}
#endif
#endif
