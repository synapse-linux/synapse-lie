/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAG_ATTENTION_QK_TAGGED_H
#define LIE_DIAG_ATTENTION_QK_TAGGED_H
#include "attention-query-group.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Same shared borrowed-view bounds; one private four-query enqueue only. */
int lie_diag_attention_qk_tagged_submit(const lie_diag_attention_query_group_view *,void *);
#ifdef __cplusplus
}
#endif
#endif
