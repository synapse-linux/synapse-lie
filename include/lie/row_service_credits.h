/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_SERVICE_CREDITS_H
#define LIE_ROW_SERVICE_CREDITS_H
#include "lie/row_reader.h"
/* Private qualification API, built only with
 * LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC=1. The normal reader ABI is unchanged.
 * A copied policy owns a resident, bounded pool; request_rows is an exact
 * work-shape envelope, not a context-length threshold. Small/nonmatching
 * requests retain initial_readers credits and do not sample service clocks. */
typedef struct {
    uint32_t initial_readers, maximum_readers;
    size_t request_rows;
    uint64_t slow_batch_ns;
} lie_row_service_credit_policy;
typedef struct {
    bool enabled;
    uint32_t initial_readers, maximum_readers, issued_readers, peak_issued_readers;
    uint64_t qualifying_requests, sampled_batches, slow_batches, expansions, clock_failures;
} lie_row_service_credit_info;
#if defined(LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC) && LIE_ROW_SERVICE_CREDITS_DIAGNOSTIC
#ifdef __cplusplus
extern "C" {
#endif
lie_row_status lie_row_reader_create_service_credits(
    const lie_row_reader_options *, const lie_row_service_credit_policy *, lie_row_reader **);
/* Copies under the existing reader mutex. A disabled policy has no service
 * samples or measured issued-worker peak. No pointer into the reader escapes. */
lie_row_status lie_row_reader_service_credit_describe(lie_row_reader *,
                                                     lie_row_service_credit_info *);
#ifdef __cplusplus
}
#endif
#endif
#endif
