/* SPDX-License-Identifier: MIT */
/* Qualification-only cold retirement observations. No request/phase callback,
 * setting, math, GPU synchronization or model execution is inserted. */
#include "lie/qwen_row_retention.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>

void __real_lie_qwen_preparation_destroy(lie_qwen_preparation *);
lie_row_status __real_lie_row_reader_close(lie_row_reader **, int *);

void __wrap_lie_qwen_preparation_destroy(lie_qwen_preparation *p) {
    int entry = errno;
    lie_qwen_row_retention_info i = {0};
    bool described = p && lie_qwen_preparation_retention_describe(p, &i) == LIE_OK;
    errno = entry;
    __real_lie_qwen_preparation_destroy(p);
    int saved = errno;
    if (described) fprintf(stderr,
        "LIE_QWEN_ROW_OWNER_CLOSE {\"configured\":%s,\"supported\":%s,\"enabled\":%s,"
        "\"chunk\":%u,\"min_end\":%u,\"max_end\":%u,\"row_end\":%"PRIu64","
        "\"minimum_unique_rows\":%zu,\"limited_plans\":%"PRIu64",\"native_plans\":%"PRIu64","
        "\"limited_contexts\":[%"PRIu64",%"PRIu64"],\"native_contexts\":[%"PRIu64",%"PRIu64"]}\n",
        i.configured ? "true" : "false", i.policy.supported ? "true" : "false",
        i.policy.enabled ? "true" : "false", i.policy.chunk, i.policy.min_end, i.policy.max_end,
        i.policy.row_end, i.policy.minimum_unique_rows, i.limited_plans, i.native_plans,
        i.limited_contexts[0], i.limited_contexts[1], i.native_contexts[0], i.native_contexts[1]);
    errno = saved;
}

lie_row_status __wrap_lie_row_reader_close(lie_row_reader **p, int *detail) {
    int entry = errno;
    lie_row_reader_info i = {0};
    lie_row_retention_geometry g = {0};
    lie_row_request_retention_info a = {0};
    bool described = p && *p && lie_row_reader_describe(*p, &i) == LIE_ROW_OK &&
        lie_row_reader_retention_geometry(*p, &g) == LIE_ROW_OK &&
        lie_row_reader_retention_describe(*p, &a) == LIE_ROW_OK;
    errno = entry;
    lie_row_status rc = __real_lie_row_reader_close(p, detail);
    int saved = errno;
    if (described) fprintf(stderr,
        "LIE_QWEN_ROW_READER_CLOSE {\"status\":%u,\"retired\":%s,\"rows\":%"PRIu64","
        "\"elements\":%u,\"configured_readers\":%u,\"readers\":%u,\"requests\":%u,"
        "\"cache_slots\":%zu,\"cache_payload_bytes\":%zu,\"active\":%u,\"ready\":%u,"
        "\"output_bytes\":%zu,\"owned_bytes\":%zu,\"peak_owned_bytes\":%zu,"
        "\"submitted\":%"PRIu64",\"bounded_requests\":%"PRIu64",\"published_rows\":%"PRIu64","
        "\"bypassed_rows\":%"PRIu64",\"unique_rows\":%"PRIu64",\"cache_hits\":%"PRIu64","
        "\"read_calls\":%"PRIu64",\"read_bytes\":%"PRIu64",\"cancelled\":%"PRIu64","
        "\"io_failures\":%"PRIu64"}\n",
        (unsigned)rc, p && !*p ? "true" : "false", g.rows, g.elements, g.configured_readers,
        g.readers, g.requests, g.cache_slots, g.cache_payload_bytes, i.active, i.ready,
        i.output_bytes, i.owned_bytes, i.peak_owned_bytes, i.submitted, a.bounded_requests,
        a.published_rows, a.bypassed_rows, i.unique_rows, i.cache_hits, i.read_calls, i.read_bytes,
        i.cancelled, i.io_failures);
    errno = saved;
    return rc;
}
