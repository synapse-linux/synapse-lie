/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROMPT_MESSAGES_INTERNAL_H
#define LIE_PROMPT_MESSAGES_INTERNAL_H
#include "lie/prompt_messages.h"
#include "json_document_internal.h"
/* Native template consumer borrows the normalized value graph directly.
 * No JSON serialization/reparse phase is inserted into original rendering.
 * Graph and primitive/input loans stay immutable through creator close. */
lie_status lie_prompt_messages_document(lie_prompt_messages *,const jp_tree **,uint32_t *,lie_error *);
#endif
