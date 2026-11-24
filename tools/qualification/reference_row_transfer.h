/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_ROW_TRANSFER_H
#define LIE_QUAL_REFERENCE_ROW_TRANSFER_H
#include "reference_activation_trace.h"

/* One original replay per process. Observe the unmodified row before replacing it. */
bool lie_qual_row_transfer_load(const char *block, const char *expected, const char *donor);
bool lie_qual_row_transfer_observe(struct ggml_tensor *tensor, bool ask, void *trace);
int lie_qual_row_transfer_result(int original_status);
#endif
