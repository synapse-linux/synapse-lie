/* SPDX-License-Identifier: MIT */
/* Separate instrumented build only: associate policy counters with each
 * existing completion. Never link this observer into throughput clients. */
#define __wrap_lie_row_reader_wait lie_credits_dependency_wait
#include "row-dependency-probe.c"
#undef __wrap_lie_row_reader_wait
#include "lie/row_service_credits.h"

lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r, lie_row_ticket ticket,
                                         lie_row_completion *out) {
    lie_row_status rc = lie_credits_dependency_wait(r, ticket, out);
    if (rc == LIE_ROW_OK && out && out->rows >= 512) {
        lie_row_service_credit_info i = {0};
        lie_row_status described = lie_row_reader_service_credit_describe(r, &i);
        fprintf(stderr, "{\"row_service_credits_snapshot\":true,\"instance\":%" PRIu64
            ",\"generation\":%" PRIu64 ",\"slot\":%u,\"info_status\":%d,\"enabled\":%s,"
            "\"issued_readers\":%u,\"peak_issued_readers\":%u,"
            "\"qualifying_requests\":%" PRIu64 ",\"sampled_batches\":%" PRIu64
            ",\"slow_batches\":%" PRIu64 ",\"expansions\":%" PRIu64
            ",\"clock_failures\":%" PRIu64 "}\n", ticket.instance, ticket.generation,
            ticket.slot, (int)described, i.enabled ? "true" : "false", i.issued_readers,
            i.peak_issued_readers, i.qualifying_requests, i.sampled_batches, i.slow_batches,
            i.expansions, i.clock_failures);
    }
    return rc;
}
