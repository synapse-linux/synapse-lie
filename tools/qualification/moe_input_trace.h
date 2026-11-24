/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_MOE_INPUT_TRACE_H
#define LIE_QUAL_MOE_INPUT_TRACE_H
#include "hc_combine_trace.h"
#include "lie/matrix_runtime.h"
#include "lie/qwen_f16_projection.h"
/* Private passive first RAW_Q8 HC -> router/topk -> shared gate/up/down.
 * Last sixteen rows of the first 2048-token batch, not a generation frontier.
 * No CPU neural arithmetic; actual tensor formats are retained explicitly. */
enum lie_qual_mi_role { LIE_QUAL_MI_FLOAT, LIE_QUAL_MI_HALF, LIE_QUAL_MI_Q8,
    LIE_QUAL_MI_ROUTER_W, LIE_QUAL_MI_ROUTER_X, LIE_QUAL_MI_ROUTER_Y,
    LIE_QUAL_MI_IDS, LIE_QUAL_MI_WEIGHTS, LIE_QUAL_MI_GATE_W, LIE_QUAL_MI_UP_W,
    LIE_QUAL_MI_PAIR_X, LIE_QUAL_MI_PAIR_Y, LIE_QUAL_MI_DOWN_W,
    LIE_QUAL_MI_DOWN_X, LIE_QUAL_MI_DOWN_Y, LIE_QUAL_MI_COUNT };
typedef bool (*lie_qual_mi_write)(void *,enum lie_qual_mi_role,const void *,size_t);
typedef struct {
    lie_qual_hc_copy copy; lie_qual_hc_drain drain; lie_qual_mi_write write;
    void *context,*stream,*pending_stream;
    const void *mixed,*half,*q8,*router,*shared;
    unsigned char *scratch;
    lie_matrix_plan router_plan;
    size_t bytes_written;
    unsigned phase,records,used;
    bool sealed,failed,busy,pending;
} lie_qual_mi_trace;
size_t lie_qual_mi_bytes(const lie_qual_mi_trace *,enum lie_qual_mi_role);
const char *lie_qual_mi_filename(enum lie_qual_mi_role);
bool lie_qual_mi_init(lie_qual_mi_trace *,lie_qual_hc_copy,lie_qual_hc_drain,lie_qual_mi_write,void *);
bool lie_qual_mi_mix(lie_qual_mi_trace *,lie_qwen_f16_projection_kind,float *,void *,void *,uint32_t,uint32_t,uint32_t,void *,bool);
bool lie_qual_mi_matrix(lie_qual_mi_trace *,const lie_matrix_plan *,const void *,const void *,float *,lie_status);
bool lie_qual_mi_topk(lie_qual_mi_trace *,const float *,uint32_t,int32_t *,float *,uint32_t,uint32_t,uint32_t,void *,bool);
bool lie_qual_mi_pair(lie_qual_mi_trace *,const void *,const void *,const void *,void *,uint32_t,size_t,size_t,void *,bool);
bool lie_qual_mi_down(lie_qual_mi_trace *,const void *,const void *,float *,size_t,size_t,size_t,void *,bool);
bool lie_qual_mi_retire(lie_qual_mi_trace *);
bool lie_qual_mi_destroy(lie_qual_mi_trace *);
void lie_qual_mi_wrap_bind(lie_qual_mi_trace *);
uint32_t lie_qual_mi_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_mi_hip_drain(void *,void *);
#endif
