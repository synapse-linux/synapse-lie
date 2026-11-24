/* SPDX-License-Identifier: MIT */
/* Link-only capacity comparison over the unchanged C17 encoded-row reader. */
#define _POSIX_C_SOURCE 200809L
#include "row-history-probe.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static bool eligible(const lie_row_reader_options *o) {
    return o && o->abi_version == LIE_ROW_READER_ABI && o->struct_bytes == sizeof(*o) &&
           o->encoding == LIE_WEIGHT_ENCODING_BF16 && o->elements == 160 &&
           o->io == LIE_ROW_BUFFERED && o->cache_bytes == (size_t)8 * 1024 * 1024 &&
           o->max_owned_bytes == (size_t)64 * 1024 * 1024;
}

lie_row_status lie_row_history_prepare(const lie_row_reader_options *in,
                                      const char *selection,
                                      lie_row_reader_options *out,
                                      bool *candidate) {
    if (!in || !out || !candidate) return LIE_ROW_INVALID;
    bool enabled = false;
    if (eligible(in) && selection) {
        if (strcmp(selection, "0") && strcmp(selection, "1")) return LIE_ROW_INVALID;
        enabled = !strcmp(selection, "1");
    }
    *out = *in;
    *candidate = enabled;
    if (enabled) {
        out->cache_bytes = LIE_ROW_HISTORY_PAYLOAD;
        /* Includes actual native cache metadata, pool and transient ID plans.
         * The real reader computes/charges those sizes; no private sizeof is
         * duplicated here and no nondefault caller quota is overridden. */
        out->max_owned_bytes = LIE_ROW_HISTORY_OWNED_LIMIT;
    }
    return LIE_ROW_OK;
}

static uint64_t stamp(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
        (UINT64_MAX - (uint64_t)t.tv_nsec) / UINT64_C(1000000000)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *in, lie_row_reader **out) {
    if (!eligible(in) || !out) return __real_lie_row_reader_create(in, out);
    lie_row_reader_options selected;
    bool candidate;
    lie_row_status rc = lie_row_history_prepare(in, getenv(LIE_ROW_HISTORY_ENV), &selected, &candidate);
    if (rc != LIE_ROW_OK) return rc;
    int before_errno = errno;
    uint64_t begin = stamp();
    errno = before_errno;
    rc = __real_lie_row_reader_create(&selected, out);
    int saved_errno = errno;
    uint64_t end = stamp();
    lie_row_reader_info info = {0};
    bool described = rc == LIE_ROW_OK && *out &&
                     lie_row_reader_describe(*out, &info) == LIE_ROW_OK;
    fprintf(stderr, "LIE_ROW_HISTORY_CREATE {\"candidate\":%s,\"status\":%u,"
        "\"described\":%s,\"row_bytes\":%zu,\"readers\":%u,\"direct\":%s,"
        "\"requested_cache_bytes\":%zu,\"max_owned_bytes\":%zu,\"owned_bytes\":%zu,"
        "\"create_ns\":%" PRIu64 ",\"clock_valid\":%s}\n",
        candidate ? "true" : "false", (unsigned)rc, described ? "true" : "false",
        info.row_bytes, info.readers, info.direct ? "true" : "false", selected.cache_bytes,
        selected.max_owned_bytes, info.owned_bytes, end >= begin ? end - begin : 0,
        begin && end >= begin ? "true" : "false");
    errno = saved_errno;
    return rc;
}

lie_row_status __real_lie_row_reader_close(lie_row_reader **, int *);
lie_row_status __wrap_lie_row_reader_close(lie_row_reader **owner, int *io_errno) {
    int entry_errno = errno;
    lie_row_reader_info info = {0};
    bool described = owner && *owner && lie_row_reader_describe(*owner, &info) == LIE_ROW_OK;
    errno = entry_errno;
    lie_row_status rc = __real_lie_row_reader_close(owner, io_errno);
    int saved_errno = errno;
    if (described && info.row_bytes == 320) {
        /* Native counters, sampled before close. A valid completed benchmark
         * requires active==ready==output_bytes==0 here; cancellation/error
         * cleanup is still forwarded unchanged and is not timing evidence. */
        fprintf(stderr, "LIE_ROW_HISTORY_CLOSE {\"status\":%u,\"active\":%u,"
            "\"ready\":%u,\"output_bytes\":%zu,\"owned_bytes\":%zu,"
            "\"peak_owned_bytes\":%zu,\"unique_rows\":%" PRIu64 ","
            "\"cache_hits\":%" PRIu64 ",\"read_calls\":%" PRIu64 ","
            "\"read_bytes\":%" PRIu64 ",\"io_failures\":%" PRIu64 ","
            "\"cancelled\":%" PRIu64 "}\n",
            (unsigned)rc, info.active, info.ready, info.output_bytes, info.owned_bytes,
            info.peak_owned_bytes, info.unique_rows, info.cache_hits,
            info.read_calls, info.read_bytes, info.io_failures, info.cancelled);
    }
    errno = saved_errno;
    return rc;
}
