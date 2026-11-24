/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_MOE_ROUTED_TRACE_H
#define LIE_QUAL_MOE_ROUTED_TRACE_H
#include "moe_input_trace.h"
#include "lie/qwen_routed.h"
/* Passive first MoE continuation, last four token rows. CPU work only copies
 * representations and checks offsets; it never evaluates a neural operator. */
typedef bool (*lie_qual_mr_write)(void *,const char *,const void *,size_t);
typedef struct {
    lie_qual_mi_trace *anchor;
    lie_qual_hc_copy copy; lie_qual_hc_drain drain; lie_qual_mr_write write;
    void *context,*stream,*pending_stream;
    const void *bounds,*rows_token,*rows_slot,*input,*gate_w,*up_w,*pair,*scaled,*inverse,*down;
    unsigned char *scratch;
    int32_t selected[40];
    size_t bytes_written;
    unsigned phase,records,pair_calls,down_calls,down_half,final_kind,parts;
    bool sealed,failed,busy,pending;
} lie_qual_mr_trace;
bool lie_qual_mr_init(lie_qual_mr_trace *,lie_qual_mi_trace *,lie_qual_hc_copy,lie_qual_hc_drain,lie_qual_mr_write,void *);
bool lie_qual_mr_compact(lie_qual_mr_trace *,const int32_t *,const uint32_t *,int32_t *,int32_t *,int32_t *,uint32_t,uint32_t,uint32_t,void *,bool);
bool lie_qual_mr_routed(lie_qual_mr_trace *,const lie_qwen_routed_request *,const lie_qwen_routed_bindings *,void *,bool);
bool lie_qual_mr_pack(lie_qual_mr_trace *,const float *,void *,float *,uint32_t,uint32_t,void *,bool);
/* final_kind: 1=separate epilogue, 2=HC F32, 3=HC F32+half,
 * 4=HC deferred F32, 5=HC deferred half, 6=HC F16. */
bool lie_qual_mr_final(lie_qual_mr_trace *,unsigned,bool,const void *,const float *,const float *,const float *,uint32_t,
    float *,const float *,uint32_t,const float *,void *,void *,uint32_t,uint32_t,uint32_t,uint32_t,void *,bool);
bool lie_qual_mr_retire(lie_qual_mr_trace *);
bool lie_qual_mr_destroy(lie_qual_mr_trace *);
void lie_qual_mr_wrap_bind(lie_qual_mr_trace *);
#endif
