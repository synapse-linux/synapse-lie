/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "q8-generic-cu-archive.h"
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

/* inflate(), unlike gzread(), does not silently accept concatenated members or
 * trailing garbage. Exact EOF after one gzip member is required. */
typedef struct { FILE *file; z_stream z; unsigned char input[32768]; bool ended; } reader;
static bool refill(reader *r) {
    if (r->z.avail_in) return true;
    size_t n = fread(r->input, 1, sizeof r->input, r->file);
    r->z.next_in = r->input; r->z.avail_in = (unsigned)n;
    return n != 0;
}
static bool take(void *context, void *out, size_t size) {
    reader *r = context;
    if (size > UINT_MAX) return false;
    if (!size) return true;
    r->z.next_out = out; r->z.avail_out = (unsigned)size;
    while (r->z.avail_out) {
        if (r->ended || !refill(r)) return false;
        uInt before = r->z.avail_in, output = r->z.avail_out;
        int status = inflate(&r->z, Z_NO_FLUSH);
        if (status == Z_STREAM_END) r->ended = true;
        else if (status != Z_OK) return false;
        if (before == r->z.avail_in && output == r->z.avail_out) return false;
    }
    return true;
}
static bool finish(reader *r) {
    while (!r->ended) {
        unsigned char extra;
        r->z.next_out = &extra; r->z.avail_out = 1;
        if (!refill(r)) return false;
        uInt before = r->z.avail_in;
        int status = inflate(&r->z, Z_NO_FLUSH);
        if (!r->z.avail_out) return false;
        if (status == Z_STREAM_END) r->ended = true;
        else if (status != Z_OK || before == r->z.avail_in) return false;
    }
    return !r->z.avail_in && fgetc(r->file) == EOF && !ferror(r->file);
}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const uint16_t endian = 1;
    if (*(const unsigned char *)&endian != 1) return 1;
    int fd = open(argv[1], O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat st;
    if (fd < 0) return 1;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        st.st_size > 1024LL * 1024 * 1024) { close(fd); return 1; }
    reader r = {0}; r.file = fdopen(fd, "rb");
    if (!r.file) { close(fd); return 1; }
    if (inflateInit2(&r.z, 15 + 16) != Z_OK) { fclose(r.file); return 1; }
    lie_q8_cu_archive_result result; const char *error;
    bool passed = lie_q8_cu_archive(take, &r, &result, &error);
    if (passed && !finish(&r)) { passed = false; error = "Missing trailer or trailing gzip data"; }
    if (inflateEnd(&r.z) != Z_OK) passed = false;
    if (fclose(r.file)) passed = false;
    if (!passed) fprintf(stderr, "Generic Q8 archive review failed: %s\n", error ? error : "Stream close failed");
    printf("{\"passed\":%s,\"records\":%zu,\"numerical_pairs\":%zu,\"full_FP64_rows\":%zu,"
        "\"timed_pairs\":%zu,\"GPU_origin_verified\":false,\"model_inference\":false}\n",
        passed ? "true" : "false", result.records, result.numerical_pairs, result.fp64_rows, result.timed_pairs);
    return passed ? 0 : 1;
}
