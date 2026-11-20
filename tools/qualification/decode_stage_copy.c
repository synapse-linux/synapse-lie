/* SPDX-License-Identifier: MIT */
/* Retain the existing executor's completed diagnostic readback for one
 * teacher-forced token. Match its printed position, width and FNV fingerprint
 * before publishing a row. Neither host nor device pointers escape the copy. */
#define _POSIX_C_SOURCE 200809L
#include "decode_stage_copy.h"
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { width = 2560, streams = 4, device_to_host = 2 };
static _Thread_local float snapshot[width * streams];
static _Thread_local size_t captured;
static _Thread_local lie_qual_activation_trace *active;
extern unsigned __real_hipMemcpyAsync(void *, const void *, size_t, int, void *);
extern unsigned hipStreamSynchronize(void *);

bool lie_qual_decode_stages_begin(lie_qual_activation_trace *trace) {
    if (active || !trace || !trace->initialized || trace->failed || trace->sealed ||
        trace->geometry.width != width || trace->geometry.ffn_branches != streams ||
        trace->geometry.position >= UINT32_MAX || getenv("LIE_QWEN_MTP_TRACE_POS"))
        return false;
    char pos[24];
    snprintf(pos, sizeof(pos), "%" PRIu64, trace->geometry.position);
    if (setenv("LIE_QWEN_MTP_TRACE_POS", pos, 0)) return false;
    active = trace;
    captured = 0;
    return true;
}

bool lie_qual_decode_stages_end(void) {
    if (!active) return false;
    lie_qual_activation_trace *trace = active;
    active = NULL;
    captured = 0;
    return unsetenv("LIE_QWEN_MTP_TRACE_POS") == 0 && lie_qual_activation_finish(trace);
}

unsigned __wrap_hipMemcpyAsync(void *dst, const void *src, size_t bytes, int kind, void *stream) {
    const unsigned status = __real_hipMemcpyAsync(dst, src, bytes, kind, stream);
    if (active) {
        captured = 0;
        if (!status && kind == device_to_host &&
            (bytes == width*sizeof(float) || bytes == sizeof(snapshot))) {
            if (hipStreamSynchronize(stream)) active->failed = true;
            else {
                memcpy(snapshot, dst, bytes);
                captured = bytes;
            }
        }
    }
    return status;
}

static void retain(va_list args) {
    const unsigned pos = va_arg(args, unsigned);
    const unsigned layer = va_arg(args, unsigned);
    const char *phase = va_arg(args, const char *);
    const unsigned tokens = va_arg(args, unsigned);
    const unsigned long long fingerprint = va_arg(args, unsigned long long);
    if (layer >= active->geometry.layers) return; /* Other stock diagnostic stages. */
    const bool ffn = !strcmp(phase, "ffn");
    const size_t count = ffn ? width * streams : width;
    if ((!ffn && strcmp(phase, "attention")) || tokens != 1 ||
        pos != active->geometry.position || captured != count*sizeof(float)) {
        active->failed = true;
        return;
    }
    uint64_t hash = UINT64_C(14695981039346656037);
    const unsigned char *raw = (const unsigned char *)snapshot;
    for (size_t i = 0; i < captured; ++i)
        hash = (hash ^ raw[i]) * UINT64_C(1099511628211);
    if (hash != fingerprint) active->failed = true;
    else (void)lie_qual_activation_add(active, layer, ffn ? LIE_QUAL_FFN : LIE_QUAL_ATTN,
                                       pos, snapshot, count);
}

int __wrap_fprintf(FILE *file, const char *format, ...) {
    va_list args;
    va_start(args, format);
    if (active && file == stderr &&
        !strcmp(format, "LIE_MTP_STAGE pos=%u layer=%u phase=%s rows=%u hash=%016llx\n")) {
        va_list copy;
        va_copy(copy, args);
        retain(copy);
        va_end(copy);
        captured = 0;
    }
    const int result = vfprintf(file, format, args);
    va_end(args);
    return result;
}
