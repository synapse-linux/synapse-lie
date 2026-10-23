/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
/* CPU contract fixture. The real snapshot is a stub; no model is executed. */
#include "lie/core.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct lie_core { unsigned fixture; };
static lie_core *wanted_core;
static lie_preparation_info *wanted_out, supplied;
static lie_error *wanted_error;
static lie_status supplied_status;
static unsigned calls;

lie_status __wrap_lie_core_preparation_snapshot(lie_core *, lie_preparation_info *, lie_error *);
lie_status __real_lie_core_preparation_snapshot(lie_core *core,
    lie_preparation_info *out, lie_error *error) {
    assert(core == wanted_core && out == wanted_out && error == wanted_error);
    assert(errno == EDOM);
    ++calls;
    if (supplied_status == LIE_OK) memcpy(out, &supplied, sizeof(*out));
    else if (error) snprintf(error->message, sizeof(error->message), "fixture rejected");
    errno = ENOTTY;
    return supplied_status;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *mode = argv[1];
    const char *modes[] = {"normal","large","unavailable","invalid-time","untimed",
                          "error","null-output","null-core","abi","short-info","closed-stderr"};
    bool known = false;
    for (size_t i = 0; i < sizeof(modes)/sizeof(*modes); ++i)
        if (!strcmp(mode, modes[i])) known = true;
    assert(known);
    lie_core core = {1};
    lie_preparation_info out, before;
    memset(&out, 0xa5, sizeof(out)); memcpy(&before, &out, sizeof(before));
    lie_error error = {0};
    strcpy(error.message, "unchanged");
    lie_preparation_info_init(&supplied);
    supplied.available = supplied.timing_valid = true;
    supplied.submitted = supplied.bound = supplied.consumed = 128;
    supplied.observed_wait_ns = 999;
    supplied.reader_active_ns = 555;
    supplied.owner_resume_ns = 222;
    supplied.timed_reads = 128;
    supplied.read_calls = 31757;
    supplied.read_bytes = 10162240;
    supplied.cache_hits = 2099;
    if (!strcmp(mode, "large")) {
        supplied.observed_wait_ns = UINT64_MAX-1000;
        supplied.reader_active_ns = UINT64_C(9007199254740993);
        supplied.owner_resume_ns = UINT64_C(9223372036854775825);
        supplied.read_calls = UINT64_C(9223372036854775813);
        supplied.read_bytes = UINT64_MAX-7;
    } else if (!strcmp(mode, "unavailable")) supplied.available = false;
    else if (!strcmp(mode, "invalid-time")) supplied.timing_valid = false;
    else if (!strcmp(mode, "untimed"))
        supplied.reader_active_ns = supplied.owner_resume_ns = supplied.timed_reads = 0;
    else if (!strcmp(mode, "abi")) supplied.abi_version = 0;
    else if (!strcmp(mode, "short-info")) supplied.struct_bytes = 8;
    supplied_status = (!strcmp(mode, "error")) ? LIE_BACKEND_FAILED :
        (!strcmp(mode, "null-output") || !strcmp(mode, "null-core")) ? LIE_INVALID : LIE_OK;
    wanted_core = !strcmp(mode, "null-core") ? NULL : &core;
    wanted_out = !strcmp(mode, "null-output") ? NULL : &out;
    wanted_error = &error;
    FILE *capture = tmpfile(); assert(capture);
    assert(!fflush(stderr));
    int original = dup(STDERR_FILENO); assert(original >= 0);
    assert(dup2(fileno(capture), STDERR_FILENO) >= 0);
    if (!strcmp(mode, "closed-stderr")) assert(!close(STDERR_FILENO));
    errno = EDOM;
    lie_status rc = __wrap_lie_core_preparation_snapshot(wanted_core, wanted_out, &error);
    assert(rc == supplied_status && errno == ENOTTY && calls == 1);
    assert(!memcmp(&out, supplied_status == LIE_OK ? &supplied : &before, sizeof(out)));
    assert(!strcmp(error.message, supplied_status == LIE_OK ? "unchanged" : "fixture rejected"));
    (void)fflush(stderr);
    assert(dup2(original, STDERR_FILENO) >= 0);
    assert(!close(original));
    clearerr(stderr);
    assert(!fseek(capture, 0, SEEK_SET));
    char packet[2048];
    size_t bytes = fread(packet, 1, sizeof(packet)-1, capture);
    assert(!ferror(capture) && bytes < sizeof(packet)-1);
    packet[bytes] = '\0';
    assert(!fclose(capture));
    bool logged = supplied_status == LIE_OK && supplied.abi_version == LIE_PREPARATION_INFO_ABI &&
                  supplied.struct_bytes == sizeof(supplied) && strcmp(mode, "closed-stderr");
    assert((bytes != 0) == logged);
    if (logged) {
        assert(!strncmp(packet, "LIE_PREPARATION_SNAPSHOT ", 25));
        assert(packet[bytes-1] == '\n' && !strchr(packet, '\r'));
        fputs(packet, stdout);
    }
    puts("preparation snapshot observer CPU contract passed");
    return 0;
}
