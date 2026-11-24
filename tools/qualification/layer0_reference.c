/* SPDX-License-Identifier: MIT */
/* Source-bound to qwen4exp.cpp at3691444dfbfe3e18. No graph arithmetic change. */
#include "layer0_reference.h"
#include <string.h>
enum lie_qual_layer0_selection lie_qual_layer0_reference_select(
    const struct ggml_tensor *t,const lie_qual_layer0_trace *s,lie_qual_layer0_reference_slice *out) {
    if(!t||!s||!out||!memchr(t->name,0,sizeof(t->name)))return LIE_QUAL_L0_INVALID;
    enum lie_qual_layer0_role role;
    if(!strcmp(t->name,"hc_init"))role=LIE_QUAL_L0_EMBED;
    else if(!strcmp(t->name,"hc_norm-0"))role=LIE_QUAL_L0_NORM;
    else if(!strcmp(t->name,"hc_mixed-0"))role=LIE_QUAL_L0_MIX;
    else {
        /* The first HC low-rank activation has no canonical callback name.
         * Select the actual completed SiLU(scale(matmul,1/4)) node, never read
         * a dead input after its final matmul consumer. Both its exact shape
         * and producer chain are fixed by the pinned first-HC graph. */
        if(s->rows!=LIE_QUAL_L0_LOW||t->op!=GGML_OP_UNARY||
            ggml_get_unary_op(t)!=GGML_UNARY_OP_SILU||
            t->ne[0]!=320||t->ne[1]!=2048||t->ne[2]!=1||t->ne[3]!=1)
            return LIE_QUAL_L0_IGNORE;
        const struct ggml_tensor *scale=t->src[0];float factor=0;
        if(!scale||scale->op!=GGML_OP_SCALE||!scale->src[0]||
            scale->src[0]->op!=GGML_OP_MUL_MAT)return LIE_QUAL_L0_INVALID;
        memcpy(&factor,scale->op_params,sizeof(factor));
        if(factor!=.25f)return LIE_QUAL_L0_INVALID;
        role=LIE_QUAL_L0_LOW;
    }
    if(s->seen[role])return LIE_QUAL_L0_IGNORE;
    if(s->rows!=(unsigned)role)return LIE_QUAL_L0_INVALID;
    const bool embedded=role==LIE_QUAL_L0_EMBED;
    const size_t count=lie_qual_layer0_width(role),first=embedded?2560:count;
    const unsigned axis=embedded?2u:1u;
    if(t->type!=GGML_TYPE_F32||t->ne[0]!=(int64_t)first||t->nb[0]!=sizeof(float)||
        t->ne[axis]!=2048||t->ne[3]!=1||
        (embedded?(t->ne[1]!=4||t->nb[1]!=first*sizeof(float)):t->ne[2]!=1)||
        t->nb[axis]<count*sizeof(float)||t->nb[axis]>SIZE_MAX/2047)
        return LIE_QUAL_L0_INVALID;
    size_t offset=t->nb[axis]*2047;
    if(offset>SIZE_MAX-count*sizeof(float)||offset+count*sizeof(float)>ggml_nbytes(t))
        return LIE_QUAL_L0_INVALID;
    *out=(lie_qual_layer0_reference_slice){t,role,offset,count};return LIE_QUAL_L0_SELECT;
}
bool lie_qual_layer0_reference_callback(struct ggml_tensor *t,bool ask,void *data) {
    lie_qual_layer0_reference *r=data;
    if(!r||!r->sink||r->failed)return false;
    if(!r->active)return !ask;
    lie_qual_layer0_reference_slice row;
    enum lie_qual_layer0_selection selected=lie_qual_layer0_reference_select(t,r->sink,&row);
    if(selected==LIE_QUAL_L0_IGNORE)return !ask;
    if(selected==LIE_QUAL_L0_INVALID){r->failed=true;r->reason=1;return false;}
    if(ask)return true;
    const struct ggml_tensor *storage=t;
    for(unsigned i=0;!storage->buffer&&storage->view_src&&i<16;++i)storage=storage->view_src;
    if(!storage->buffer||ggml_backend_buffer_is_host(storage->buffer)||!t->data) {
        r->failed=true;r->reason=2;return false;
    }
    ggml_backend_tensor_get(t,r->sink->scratch,row.offset,row.count*sizeof(float));
    if(!lie_qual_layer0_add(r->sink,row.role,r->sink->scratch,row.count,100u+row.role)) {
        r->failed=true;r->reason=3;return false;
    }
    return true;
}
