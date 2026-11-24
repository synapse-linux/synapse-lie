/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_HC_COMBINE_TRACE_H
#define LIE_QUAL_HC_COMBINE_TRACE_H
#include "lie/qwen_recurrent.h"
#include <stddef.h>
/* Private passive first-GDN -> dense-output -> HC combine observation.
 * No neural arithmetic on the host. Native return values remain authoritative.
 * The owner must retire pending copies before freeing device or host storage. */
enum lie_qual_hc_role { LIE_QUAL_HC_BEFORE, LIE_QUAL_HC_BLOCK,
    LIE_QUAL_HC_INJECT, LIE_QUAL_HC_GAMMA, LIE_QUAL_HC_AFTER,
    LIE_QUAL_HC_NORMAL, LIE_QUAL_HC_HALF, LIE_QUAL_HC_COUNT };
typedef uint32_t (*lie_qual_hc_copy)(void *,void *,const void *,size_t,void *);
typedef uint32_t (*lie_qual_hc_drain)(void *,void *);
typedef bool (*lie_qual_hc_write)(void *,enum lie_qual_hc_role,const void *,size_t);
typedef struct {
    lie_qual_hc_copy copy; lie_qual_hc_drain drain; lie_qual_hc_write write;
    void *context, *stream, *pending_stream;
    const void *input, *block, *after[3];
    unsigned char *scratch;
    size_t bytes_written;
    unsigned phase, records;
    bool sealed, failed, busy, pending;
} lie_qual_hc_trace;
size_t lie_qual_hc_bytes(enum lie_qual_hc_role);
const char *lie_qual_hc_filename(enum lie_qual_hc_role);
bool lie_qual_hc_init(lie_qual_hc_trace *,lie_qual_hc_copy,lie_qual_hc_drain,
                      lie_qual_hc_write,void *);
bool lie_qual_hc_gdn(lie_qual_hc_trace *,const lie_qwen_gdn_bindings *,
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *,bool);
bool lie_qual_hc_dense(lie_qual_hc_trace *,bool,const void *,float *,
    size_t,size_t,size_t,void *,bool);
bool lie_qual_hc_before(lie_qual_hc_trace *,float *,const float *,const float *,
    uint32_t,const float *,float *,void *,uint32_t,uint32_t,uint32_t,float,void *);
bool lie_qual_hc_after(lie_qual_hc_trace *,bool);
bool lie_qual_hc_retire(lie_qual_hc_trace *);
bool lie_qual_hc_destroy(lie_qual_hc_trace *);
void lie_qual_hc_wrap_bind(lie_qual_hc_trace *);
uint32_t lie_qual_hc_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_hc_hip_drain(void *,void *);
#endif
