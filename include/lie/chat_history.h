/* SPDX-License-Identifier: MIT */
#ifndef LIE_CHAT_HISTORY_H
#define LIE_CHAT_HISTORY_H
#include "lie/executor.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Build a rendering view for templates that correlate results by call order.
 * Only complete, contiguous tool-result groups are reordered. All other
 * messages retain their positions. Input storage and result contents remain
 * caller-owned and untouched; IDs are borrowed NUL-terminated strings.
 * No JSON, model, transport, allocation, thread or GPU operation is involved.
 * The output buffer must not overlap input storage. On invalid history or
 * insufficient capacity, order remains untouched. */
bool lie_chat_tool_result_order(const lie_chat_template *input,
                                size_t *order, size_t capacity);
typedef enum {
    LIE_CHAT_ORDER_TOOL_RESULTS = 0,
    LIE_CHAT_ORDER_LEADING_SYSTEM = 1
} lie_chat_order_policy;
/* Model-selected rendering policy. LEADING_SYSTEM stably moves system messages
 * to the front before correlating tool groups; developer roles are normalized
 * to system by the request parser. Other models retain chronological order.
 * Every returned index addresses the ORIGINAL messages/details/media arrays.
 * Ownership, non-overlap and atomic refusal rules above also apply here. */
bool lie_chat_render_order(const lie_chat_template *input,
                           lie_chat_order_policy policy,
                           size_t *order, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
