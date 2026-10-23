/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_ROW_PHASE_ADMISSION_PROBE_H
#define LIE_QUALIFICATION_ROW_PHASE_ADMISSION_PROBE_H
#include "lie/row_phase_admission.h"
#define LIE_ROW_PHASE_ADMISSION_ENV "LIE_DIAG_ROW_PHASE_ADMISSION"
/* Original frozen metadata: sixteen BF16/160 heads; head8 starts the 3-grams.
 * This private hypothesis is not an automatic policy for other models. */
#define LIE_ROW_PHASE_ADMISSION_ROWS UINT64_C(320001536)
#define LIE_ROW_PHASE_ADMISSION_CUT UINT64_C(160000374)
lie_row_status lie_row_phase_admission_choose(const lie_row_reader_options *,
    const char *, lie_row_phase_admission_policy *, bool *);
#endif
