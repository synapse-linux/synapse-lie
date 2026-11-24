/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_GDN_OUTPUT_TRACE_H
#define LIE_QUAL_GDN_OUTPUT_TRACE_H
#include "lie/qwen_recurrent.h"
#include <stddef.h>
/* Private, first-block output-projection observation. Fixed Q8_0 M2560 K6144,
 * 2048 prompt rows; retain only the last four operand/output rows and weights.
 * No CPU numerical evaluation. The native return never becomes capture status. */
enum lie_qual_go_role { LIE_QUAL_GO_WEIGHT, LIE_QUAL_GO_INPUT,
    LIE_QUAL_GO_OUTPUT, LIE_QUAL_GO_COUNT };
typedef uint32_t (*lie_qual_go_copy)(void *, void *, const void *, size_t, void *);
typedef uint32_t (*lie_qual_go_drain)(void *, void *);
typedef bool (*lie_qual_go_write)(void *, enum lie_qual_go_role, const void *, size_t);
typedef struct {
    lie_qual_go_copy copy; lie_qual_go_drain drain; lie_qual_go_write write;
    void *context, *stream, *pending_stream;
    const void *input;
    unsigned char *scratch;
    size_t bytes_written;
    unsigned records;
    bool armed, sealed, failed, busy, pending;
} lie_qual_go_trace;
size_t lie_qual_go_bytes(enum lie_qual_go_role);
const char *lie_qual_go_filename(enum lie_qual_go_role);
bool lie_qual_go_init(lie_qual_go_trace *, lie_qual_go_copy, lie_qual_go_drain,
                     lie_qual_go_write, void *);
bool lie_qual_go_arm(lie_qual_go_trace *, const lie_qwen_gdn_bindings *,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, void *, bool);
bool lie_qual_go_capture(lie_qual_go_trace *, bool, const void *, const void *,
                         float *, size_t, size_t, size_t, void *, bool);
bool lie_qual_go_retire(lie_qual_go_trace *);
bool lie_qual_go_destroy(lie_qual_go_trace *);
void lie_qual_go_wrap_bind(lie_qual_go_trace *);
uint32_t lie_qual_go_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_go_hip_drain(void *,void *);
#endif
