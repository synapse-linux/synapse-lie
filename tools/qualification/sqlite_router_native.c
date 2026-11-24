/* SPDX-License-Identifier: MIT */
#include "sqlite_router_row.h"
#include "activation_frontier_trace.h"
#include "lie/hip_qwen_token_ops.h"
#include "lie/matrix_runtime.h"

extern bool __real_lie_qual_activation_add(lie_qual_activation_trace *,uint32_t,
    enum lie_qual_activation_component,uint64_t,const float *,size_t);
extern lie_status __real_lie_matrix_runtime_execute(lie_matrix_runtime *,const lie_matrix_plan *,
    const void *,const void *,float *,lie_error *);
extern bool __real_lie_hip_qwen_router(const float *,uint32_t,int32_t *,float *,uint32_t,uint32_t,uint32_t,void *);
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);

static bool between_attention_and_ffn;
static const float *matrix_input,*matrix_output;

bool __wrap_lie_qual_activation_add(lie_qual_activation_trace *t,uint32_t layer,
    enum lie_qual_activation_component role,uint64_t pos,const float *values,size_t count) {
    bool ok=__real_lie_qual_activation_add(t,layer,role,pos,values,count);
    if (pos==ROUTE_POSITION && layer==ROUTE_BLOCK) {
        if (role==LIE_QUAL_ATTN) {
            if (between_attention_and_ffn || route_row.projected) route_row.failed=true;
            between_attention_and_ffn=ok;
        } else if (role==LIE_QUAL_FFN) {
            if (!between_attention_and_ffn || !route_row.weighted) route_row.failed=true;
            between_attention_and_ffn=false;
        }
    }
    return ok;
}

lie_status __wrap_lie_matrix_runtime_execute(lie_matrix_runtime *runtime,const lie_matrix_plan *p,
    const void *w,const void *x,float *out,lie_error *error) {
    lie_status s=__real_lie_matrix_runtime_execute(runtime,p,w,x,out,error);
    if (between_attention_and_ffn && p && p->m==ROUTE_EXPERTS+1 && p->k==ROUTE_WIDTH) {
        if (s!=LIE_OK || p->n!=ROUTE_BATCH || p->storage!=0 || !x || !out || matrix_input) {
            route_row.failed=true;
        } else {
            matrix_input=x;
            matrix_output=out;
        }
    }
    return s;
}

bool __wrap_lie_hip_qwen_router(const float *logits,uint32_t stride,int32_t *ids,float *weights,
        uint32_t rows,uint32_t experts,uint32_t used,void *stream) {
    if (!between_attention_and_ffn)
        return __real_lie_hip_qwen_router(logits,stride,ids,weights,rows,experts,used,stream);
    bool valid=!route_row.failed && !route_row.projected && matrix_input && matrix_output==logits &&
        rows==ROUTE_BATCH && stride==ROUTE_EXPERTS+1 && experts==ROUTE_EXPERTS && used==ROUTE_USED && ids && weights;
    size_t last=ROUTE_BATCH-1;
    if (valid) {
        bool x=hipMemcpyDtoHAsync(route_row.input,(void *)(matrix_input+last*ROUTE_WIDTH),sizeof route_row.input,stream)==0;
        bool y=hipMemcpyDtoHAsync(route_row.logits,(void *)(logits+last*stride),sizeof route_row.logits,stream)==0;
        bool complete=hipStreamSynchronize(stream)==0;
        route_row.projected=x && y && complete;
    }
    bool ok=__real_lie_hip_qwen_router(logits,stride,ids,weights,rows,experts,used,stream);
    if (route_row.projected && ok && valid) {
        bool i=hipMemcpyDtoHAsync(route_row.ids,ids+last*used,sizeof route_row.ids,stream)==0;
        bool w=hipMemcpyDtoHAsync(route_row.weights,weights+last*used,sizeof route_row.weights,stream)==0;
        bool complete=hipStreamSynchronize(stream)==0;
        route_row.selected=i && complete;
        route_row.weighted=w && complete;
    }
    if (!valid || !route_row.projected || !route_row.selected || !route_row.weighted) route_row.failed=true;
    return ok;
}
