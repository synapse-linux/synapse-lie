/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOKEN_IDS_H
#define LIE_TOKEN_IDS_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Model-independent metadata admission, not CPU neural forward.
 * Counted ASCII integer tables: whitespace-separated signed int64 columns,
 * # comments and equal-width nonempty rows, matching the admitted loadtxt
 * integer-table subset. No file I/O, allocation, locale or worker.
 * NULL output reports required items, returning BUFFER_SMALL for nonempty
 * tables and OK for empty tables. BUFFER_SMALL/invalid inputs do not mutate
 * output. The caller keeps input immutable throughout both passes. */
lie_status lie_token_ids_text(const char *,size_t,int64_t *,size_t,size_t *,lie_error *);
/* Original ids[ids < vocabulary], then unique ascending IDs. Negatives are
 * explicitly unsupported at the physical-token ABI. Output capacity >=input
 * count; input/output/count loans must be disjoint. No allocation. */
lie_status lie_token_ids_unique(const int64_t *,size_t,uint32_t,uint32_t *,size_t,size_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
