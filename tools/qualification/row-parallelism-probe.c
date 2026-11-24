/* SPDX-License-Identifier: MIT */
/* Private qualification of bounded PLE delivery parallelism. The existing C17
 * reader owns every worker, allocation, request and retirement. No hot-path
 * observer and no model/encoding/cache/kernel change. Not a production switch. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    const char *value = getenv("LIE_DIAG_PLE_READERS");
    if (!value || !o || o->abi_version != LIE_ROW_READER_ABI ||
        o->struct_bytes != sizeof(*o) || o->readers ||
        o->encoding != LIE_WEIGHT_ENCODING_BF16 || o->elements != 160 ||
        o->io != LIE_ROW_BUFFERED)
        return __real_lie_row_reader_create(o, out);
    unsigned readers;
    if (!strcmp(value, "32")) readers = 32;
    else if (!strcmp(value, "64")) readers = 64;
    else return LIE_ROW_INVALID;
    const int entry_errno = errno;
    struct stat s = {0};
    bool valid = !fstat(o->descriptor, &s);
    lie_row_reader_options selected = *o;
    selected.readers = readers;
    errno = entry_errno;
    lie_row_status status = __real_lie_row_reader_create(&selected, out);
    int saved = errno;
    lie_row_reader_info info = {0};
    int info_status = status == LIE_ROW_OK ? (int)lie_row_reader_describe(*out, &info) : -1;
    fprintf(stderr, "{\"row_parallelism_probe\":true,\"valid\":%s,\"status\":%d,"
        "\"info_status\":%d,\"direct\":%s,\"readers\":%u,\"requested_readers\":%u,"
        "\"row_bytes\":%zu,\"owned_bytes\":%zu,\"max_owned_bytes\":%zu,"
        "\"device\":%" PRIu64 ",\"inode\":%" PRIu64 "}\n",
        valid ? "true" : "false", (int)status, info_status, info.direct ? "true" : "false",
        info.readers, readers, info.row_bytes, info.owned_bytes, o->max_owned_bytes,
        (uint64_t)s.st_dev, (uint64_t)s.st_ino);
    errno = saved;
    return status;
}
