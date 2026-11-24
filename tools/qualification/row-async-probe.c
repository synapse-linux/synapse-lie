/* SPDX-License-Identifier: MIT */
/* Private cold-boundary telemetry. No callback or logging in PP/TG. */
#include "lie/row_async_diagnostic.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>

extern lie_row_status lie_row_reader_async_describe(lie_row_reader *,
    lie_row_async_diagnostic *) __attribute__((weak));
lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __real_lie_row_reader_close(lie_row_reader **, int *);

static void report(const char *event, lie_row_status status, bool described,
                   const lie_row_reader_info *i, const lie_row_async_diagnostic *a) {
    fprintf(stderr, "LIE_ROW_ASYNC_%s {\"status\":%u,\"described\":%s,"
        "\"private_API_present\":%s,\"readers\":%u,\"row_bytes\":%zu,"
        "\"direct\":%s,\"rings\":%u,\"width\":%u,\"bounded_workers_per_ring\":%u,"
        "\"extra_owned_bytes\":%zu,\"owned_bytes\":%zu,\"peak_owned_bytes\":%zu,"
        "\"active\":%u,\"ready\":%u,\"output_bytes\":%zu,"
        "\"batches\":%" PRIu64 ",\"rows\":%" PRIu64 ",\"async_failures\":%" PRIu64 ","
        "\"unique_rows\":%" PRIu64 ",\"cache_hits\":%" PRIu64 ",\"read_calls\":%" PRIu64 ","
        "\"read_bytes\":%" PRIu64 ",\"cancelled\":%" PRIu64 ",\"io_failures\":%" PRIu64 "}\n",
        event, (unsigned)status, described ? "true" : "false",
        lie_row_reader_async_describe ? "true" : "false", i->readers, i->row_bytes,
        i->direct ? "true" : "false", a->rings, a->width, a->bounded_workers_per_ring,
        a->owned_bytes, i->owned_bytes, i->peak_owned_bytes, i->active, i->ready, i->output_bytes,
        a->batches, a->rows, a->failures, i->unique_rows, i->cache_hits, i->read_calls,
        i->read_bytes, i->cancelled, i->io_failures);
}

static bool describe(lie_row_reader *r, lie_row_reader_info *i, lie_row_async_diagnostic *a) {
    return r && lie_row_reader_describe(r, i) == LIE_ROW_OK &&
        (!lie_row_reader_async_describe || lie_row_reader_async_describe(r, a) == LIE_ROW_OK);
}

lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    lie_row_status rc = __real_lie_row_reader_create(o, out);
    int saved = errno;
    lie_row_reader_info i = {0};
    lie_row_async_diagnostic a = {0};
    bool described = rc == LIE_ROW_OK && out && describe(*out, &i, &a);
    report("CREATE", rc, described, &i, &a);
    errno = saved;
    return rc;
}

lie_row_status __wrap_lie_row_reader_close(lie_row_reader **owner, int *detail) {
    int entry = errno;
    lie_row_reader_info i = {0};
    lie_row_async_diagnostic a = {0};
    bool described = owner && describe(*owner, &i, &a);
    errno = entry;
    lie_row_status rc = __real_lie_row_reader_close(owner, detail);
    int saved = errno;
    if (described)
        report("CLOSE", rc, true, &i, &a);
    errno = saved;
    return rc;
}
