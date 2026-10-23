/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_PHASE_ADMISSION_H
#define LIE_ROW_PHASE_ADMISSION_H
#include "lie/row_reader.h"

/* Private qualification API. Build only with
 * LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC=1; normal reader ABI/defaults are unchanged.
 * Matching large gathers may use cached rows of every ID, but publish newly
 * read rows only below row_end. Small and nonmatching requests publish normally.
 * This controls retention of original encoded bytes, never their decoding. */
typedef struct {
    size_t request_rows;
    uint64_t row_end;
} lie_row_phase_admission_policy;
typedef struct {
    bool enabled;
    lie_row_phase_admission_policy policy;
    uint64_t published_rows, bypassed_rows;
} lie_row_phase_admission_info;

#if defined(LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC) && LIE_ROW_PHASE_ADMISSION_DIAGNOSTIC
#ifdef __cplusplus
extern "C" {
#endif
/* Cold-only: refuses after any submit, including collected/cancelled work.
 * Copies values under the existing mutex, allocates nothing and never changes
 * a live request. Refusal preserves the policy, tickets and borrowed buffers. */
lie_row_status lie_row_reader_phase_admission_configure(
    lie_row_reader *, const lie_row_phase_admission_policy *);
lie_row_status lie_row_reader_phase_admission_describe(
    lie_row_reader *, lie_row_phase_admission_info *);
#ifdef __cplusplus
}
#endif
#endif
#endif
