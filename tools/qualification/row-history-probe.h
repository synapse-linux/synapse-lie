/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_ROW_HISTORY_PROBE_H
#define LIE_QUALIFICATION_ROW_HISTORY_PROBE_H
#include "lie/row_reader.h"

/* Private cold-create capacity experiment. Not a production resource policy,
 * KV cache, context-dependent selector or new numerical representation. */
#define LIE_ROW_HISTORY_ENV "LIE_DIAG_ROW_HISTORY_1M"
#define LIE_ROW_HISTORY_SLOTS ((size_t)1048576)
#define LIE_ROW_HISTORY_PAYLOAD (LIE_ROW_HISTORY_SLOTS * (size_t)320)
#define LIE_ROW_HISTORY_OWNED_LIMIT ((size_t)512 * 1024 * 1024)

/* Other formats/geometries/custom budgets retain the original options.
 * An invalid private selection on the eligible path refuses before allocation.
 * Refusal preserves output arguments. Values are latched by create only. */
lie_row_status lie_row_history_prepare(const lie_row_reader_options *input,
                                      const char *selection,
                                      lie_row_reader_options *output,
                                      bool *candidate);
#endif
