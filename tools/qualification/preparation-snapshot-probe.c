/* SPDX-License-Identifier: MIT */
/* Qualification-only observation at the bench's existing post-job snapshot.
 * No new clock, row read, forward, GPU diagnostic, synchronization or thread. */
#include "lie/core.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>

lie_status __real_lie_core_preparation_snapshot(lie_core *, lie_preparation_info *, lie_error *);

lie_status __wrap_lie_core_preparation_snapshot(lie_core *core,
    lie_preparation_info *out, lie_error *error) {
    lie_status rc = __real_lie_core_preparation_snapshot(core, out, error);
    int saved = errno;
    if (rc == LIE_OK && out && out->abi_version == LIE_PREPARATION_INFO_ABI &&
        out->struct_bytes == sizeof(*out)) {
        fprintf(stderr,
            "LIE_PREPARATION_SNAPSHOT {\"available\":%s,\"timing_valid\":%s,"
            "\"submitted\":%"PRIu64",\"bound\":%"PRIu64",\"consumed\":%"PRIu64","
            "\"discarded\":%"PRIu64",\"tickets\":%u,\"io_outstanding\":%u,"
            "\"reader_output_bytes\":%"PRIu64",\"observed_wait_ns\":%"PRIu64","
            "\"reader_active_ns\":%"PRIu64",\"owner_resume_ns\":%"PRIu64","
            "\"timed_reads\":%"PRIu64",\"read_calls\":%"PRIu64","
            "\"read_bytes\":%"PRIu64",\"cache_hits\":%"PRIu64"}\n",
            out->available ? "true" : "false", out->timing_valid ? "true" : "false",
            out->submitted, out->bound, out->consumed, out->discarded, out->tickets,
            out->io_outstanding, out->reader_output_bytes, out->observed_wait_ns,
            out->reader_active_ns, out->owner_resume_ns, out->timed_reads,
            out->read_calls, out->read_bytes, out->cache_hits);
    }
    errno = saved;
    return rc;
}
