/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAG_ATTENTION_QK_PRUNE_H
#define LIE_DIAG_ATTENTION_QK_PRUNE_H
#include "attention-query-group.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Same borrowed view and four-query admission as the native sparse control.
 * No allocation/synchronization/model registration; private enqueue only. */
int lie_diag_attention_qk_prune_submit(const lie_diag_attention_query_group_view *,void *);
#ifdef __cplusplus
}
#endif
#endif
