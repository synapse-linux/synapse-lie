/* SPDX-License-Identifier: MIT */
/* Link-only qualification selector. No hot observer, model math or cache policy.
 * The C17 reader owns service decisions and all threads/borrows/retirement. */
#define _GNU_SOURCE 1
#include "lie/row_service_credits.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __real_lie_row_reader_close(lie_row_reader **, int *);

lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    const char *value = getenv("LIE_DIAG_PLE_SERVICE_CREDITS");
    if (!value || !o || o->abi_version != LIE_ROW_READER_ABI ||
        o->struct_bytes != sizeof(*o) || o->readers ||
        o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160 ||
        o->io != LIE_ROW_BUFFERED)
        return __real_lie_row_reader_create(o, out);
    bool enabled = !strcmp(value, "1");
    if (!enabled && strcmp(value, "0")) return LIE_ROW_INVALID;
    int entry_errno = errno;
    struct stat s = {0};
    bool valid = !fstat(o->descriptor, &s);
    const lie_row_service_credit_policy policy = {32, 64, 32768, UINT64_C(1000000)};
    errno = entry_errno;
    lie_row_status rc = enabled ? lie_row_reader_create_service_credits(o, &policy, out)
                                : __real_lie_row_reader_create(o, out);
    int saved = errno;
    lie_row_reader_info i = {0};
    int described = rc == LIE_ROW_OK ? (int)lie_row_reader_describe(*out, &i) : -1;
    fprintf(stderr, "{\"row_service_credits_create\":true,\"enabled\":%s,"
        "\"valid\":%s,\"status\":%d,\"info_status\":%d,\"direct\":%s,"
        "\"resident_readers\":%u,\"row_bytes\":%zu,\"owned_bytes\":%zu,"
        "\"max_owned_bytes\":%zu,\"device\":%" PRIu64 ",\"inode\":%" PRIu64 "}\n",
        enabled ? "true" : "false", valid ? "true" : "false", (int)rc, described,
        i.direct ? "true" : "false", i.readers, i.row_bytes, i.owned_bytes,
        o->max_owned_bytes, (uint64_t)s.st_dev, (uint64_t)s.st_ino);
    errno = saved;
    return rc;
}

lie_row_status __wrap_lie_row_reader_close(lie_row_reader **owner, int *detail) {
    int entry_errno = errno;
    if (getenv("LIE_DIAG_PLE_SERVICE_CREDITS") && owner && *owner) {
        lie_row_service_credit_info i = {0};
        lie_row_status rc = lie_row_reader_service_credit_describe(*owner, &i);
        bool measured = rc == LIE_ROW_OK && i.enabled;
        fprintf(stderr, "{\"row_service_credits_close\":true,\"info_status\":%d,"
            "\"measured\":%s,\"enabled\":%s,\"initial_readers\":%u,\"maximum_readers\":%u,"
            "\"issued_readers\":%u,\"peak_issued_readers\":",
            (int)rc, measured ? "true" : "false", i.enabled ? "true" : "false",
            i.initial_readers, i.maximum_readers, i.issued_readers);
        if (measured) fprintf(stderr, "%u", i.peak_issued_readers);
        else fputs("null", stderr); /* Disabled is unobserved, not zero reads. */
        fprintf(stderr, ",\"qualifying_requests\":%" PRIu64 ",\"sampled_batches\":%" PRIu64
            ",\"slow_batches\":%" PRIu64 ",\"expansions\":%" PRIu64
            ",\"clock_failures\":%" PRIu64 "}\n", i.qualifying_requests, i.sampled_batches,
            i.slow_batches, i.expansions, i.clock_failures);
    }
    errno = entry_errno;
    return __real_lie_row_reader_close(owner, detail);
}
