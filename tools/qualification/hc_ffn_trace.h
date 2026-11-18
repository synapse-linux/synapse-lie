/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_HC_FFN_TRACE_H
#define LIE_QUAL_HC_FFN_TRACE_H
#include "hc_combine_trace.h"
#include "lie/qwen_f16_projection.h"
/* Passive, private first post-GDN FFN HC observation. Fixed sixteen-row
 * cohort covers one complete Q8 activation tile. No host neural arithmetic. */
enum lie_qual_ffn_role { LIE_QUAL_FFN_DOWN_W, LIE_QUAL_FFN_DOWN_X,
    LIE_QUAL_FFN_DOWN_Y, LIE_QUAL_FFN_SILU, LIE_QUAL_FFN_LOW,
    LIE_QUAL_FFN_UP_W, LIE_QUAL_FFN_XN, LIE_QUAL_FFN_INJECT_W,
    LIE_QUAL_FFN_MIXED, LIE_QUAL_FFN_HALF, LIE_QUAL_FFN_Q8,
    LIE_QUAL_FFN_INJECT, LIE_QUAL_FFN_COUNT };
typedef bool (*lie_qual_ffn_write)(void *,enum lie_qual_ffn_role,const void *,size_t);
typedef struct {
    lie_qual_hc_trace anchor;
    lie_qual_hc_copy copy; lie_qual_hc_drain drain; lie_qual_ffn_write write;
    void *context,*stream,*pending_stream;
    const void *normal,*half,*low,*after[4];
    unsigned char *scratch;
    size_t bytes_written;
    unsigned phase,records,down_source;
    bool sealed,failed,busy,pending;
} lie_qual_ffn_trace;
size_t lie_qual_ffn_bytes(enum lie_qual_ffn_role);
const char *lie_qual_ffn_filename(enum lie_qual_ffn_role);
bool lie_qual_ffn_init(lie_qual_ffn_trace *,lie_qual_hc_copy,lie_qual_hc_drain,
    lie_qual_hc_write,lie_qual_ffn_write,void *);
bool lie_qual_ffn_arm(lie_qual_ffn_trace *,const void *,const void *,void *,bool);
bool lie_qual_ffn_down(lie_qual_ffn_trace *,unsigned,const void *,const void *,
    float *,size_t,size_t,size_t,void *,bool);
bool lie_qual_ffn_silu(lie_qual_ffn_trace *,float *,float,size_t,void *,bool);
bool lie_qual_ffn_before(lie_qual_ffn_trace *,lie_qwen_f16_projection_kind,
    const void *,const void *,const void *,const float *,float *,void *,void *,
    float *,uint32_t,uint32_t,uint32_t,void *);
bool lie_qual_ffn_after(lie_qual_ffn_trace *,bool);
bool lie_qual_ffn_retire(lie_qual_ffn_trace *);
bool lie_qual_ffn_destroy(lie_qual_ffn_trace *);
void lie_qual_ffn_wrap_bind(lie_qual_ffn_trace *);
uint32_t lie_qual_ffn_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_ffn_hip_drain(void *,void *);
#endif
