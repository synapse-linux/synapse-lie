/* SPDX-License-Identifier: MIT */
/* Pinned graph: qwen4exp.cpp::build_hc_mix at3691444dfbfe3e18. No new arithmetic. */
#include "reference_hc_precision.h"
#include <math.h>
#include <string.h>
const char *lie_qual_reference_hc_filename(enum lie_qual_reference_hc_role role){
    return role==LIE_QUAL_REF_HC_RAW?"reference-hc-raw.f32":
        role==LIE_QUAL_REF_HC_SCALED?"reference-hc-scaled.f32":NULL;
}
static bool shape(const struct ggml_tensor *t,int64_t k,int64_t n){
    return t&&t->ne[0]==k&&t->ne[1]==n&&t->ne[2]==1&&t->ne[3]==1;
}
int lie_qual_reference_hc_select(const struct ggml_tensor *t,const lie_qual_reference_hc *p){
    if(!t||!p||!p->base||!p->base->sink||!memchr(t->name,0,sizeof(t->name)))return -1;
    if(!p->base->active||p->rows==2||p->base->sink->rows!=LIE_QUAL_L0_LOW||
       !shape(t,320,2048))return 0;
    if(p->rows==0&&t->op==GGML_OP_MUL_MAT){
        const struct ggml_tensor *w=t->src[0],*x=t->src[1];
        if(!shape(w,10240,320)||!shape(x,10240,2048)||
           !memchr(w->name,0,sizeof(w->name))||!memchr(x->name,0,sizeof(x->name))||
           strcmp(w->name,"blk.0.hc_attn_down.weight")||strcmp(x->name,"hc_norm-0")||
           w->type!=GGML_TYPE_F16||x->type!=GGML_TYPE_F32)return -1;
    }else if(p->rows==1&&t->op==GGML_OP_SCALE){
        float factor=0;memcpy(&factor,t->op_params,sizeof(factor));
        if(t->src[0]!=p->raw_tensor||factor!=.25f)return -1;
    }else return 0;
    if(t->type!=GGML_TYPE_F32||t->nb[0]!=4||t->nb[1]!=320*4||
       ggml_nbytes(t)<2048u*320*4)return -1;
    return p->rows==0?1:2;
}
static bool fail(lie_qual_reference_hc *p){
    p->failed=true;if(p->base){p->base->failed=true;p->base->reason=4;}
    lie_qual_hc_blas_cancel();return false;
}
bool lie_qual_reference_hc_add(lie_qual_reference_hc *p,enum lie_qual_reference_hc_role role,
    const float *row,size_t n){
    if(!p||p->failed)return false;
    if(!row||!p->write||p->busy||n!=320||p->rows!=(unsigned)role||p->rows>=2)return fail(p);
    for(size_t i=0;i<n;++i)if(!isfinite(row[i]))return fail(p);
    p->busy=true;bool ok=p->write(p->context,role,row,n);p->busy=false;
    if(!ok||p->failed)return fail(p);
    ++p->rows;return true;
}
bool lie_qual_reference_hc_callback(struct ggml_tensor *t,bool ask,void *data){
    lie_qual_reference_hc *p=data;
    if(!p||!p->base||p->failed||p->base->failed)return false;
    int selected=lie_qual_reference_hc_select(t,p);
    if(selected<0)return fail(p);
    if(!selected)return lie_qual_layer0_reference_callback(t,ask,p->base);
    if(ask){
        if(selected==1){
            if(p->armed)return p->raw_tensor==t?true:fail(p);
            if(!lie_qual_hc_blas_begin())return fail(p);
            p->armed=true;p->raw_tensor=t;p->requested_precision=t->op_params[0];
            p->weight_storage=t->src[0]->type;p->input_storage=t->src[1]->type;p->output_storage=t->type;
        }
        return true;
    }
    const struct ggml_tensor *storage=t;
    for(unsigned i=0;!storage->buffer&&storage->view_src&&i<16;++i)storage=storage->view_src;
    if(!storage->buffer||ggml_backend_buffer_is_host(storage->buffer)||!t->data)return fail(p);
    ggml_backend_tensor_get(t,p->scratch,2047u*320*4,sizeof(p->scratch));
    if(selected==1){
        if(!p->armed||!lie_qual_hc_blas_finish(&p->blas))return fail(p);
        p->armed=false;
    }
    return lie_qual_reference_hc_add(p,(enum lie_qual_reference_hc_role)(selected-1),p->scratch,320);
}
