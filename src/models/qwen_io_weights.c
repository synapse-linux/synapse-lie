/* SPDX-License-Identifier: MIT */
#include "lie/qwen_io_weights.h"
#include "qwen_weight_names.h"
#include <stdio.h>
#include <stdlib.h>
struct lie_qwen_io_weights { lie_affine4 *matrix[2];lie_qwen_io_weight_layout layout; };
const lie_affine4 *lie_qwen_io_weights_head(const lie_qwen_io_weights *w) { return w?w->matrix[1]:NULL; }
const lie_affine4 *lie_qwen_io_weights_embedding(const lie_qwen_io_weights *w) { return w?w->matrix[0]:NULL; }
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
void lie_qwen_io_weights_close(lie_qwen_io_weights **p) {
    if(p && *p) { lie_affine4_close(&(*p)->matrix[0]);lie_affine4_close(&(*p)->matrix[1]);free(*p);*p=NULL; }
}
lie_status lie_qwen_io_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_io_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || !c->hidden || c->hidden>65536 || c->hidden%32 || !c->vocab || c->vocab>1048576 || c->bits!=4 || c->group_size!=32)
        return fail(e,LIE_INVALID,"Invalid Qwen embedding/head configuration or handle");
    lie_qwen_io_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen embedding/head binding");
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    char stem[2][LIE_WEIGHT_NAME_LIMIT+1];
    /* The MLX embedding uses triple("model.embed_tokens") in the original;
     * mbase only selects layer/mixer names and the ModelOpt BF16 embedding. */
    snprintf(stem[0],sizeof(stem[0]),"%smodel.embed_tokens",names.outer);
    snprintf(stem[1],sizeof(stem[1]),"%slm_head",names.outer);
    lie_status s;
    for(unsigned i=0;i<2;++i) {
        s=lie_weight_index_affine4(idx,stem[i],&w->matrix[i],e);if(s!=LIE_OK)goto error;
        if(lie_affine4_rows(w->matrix[i])!=c->vocab || lie_affine4_columns(w->matrix[i])!=c->hidden) { s=fail(e,LIE_INVALID,"Qwen embedding/head shape differs from configuration");goto error; }
    }
    s=lie_affine4_plan(c->vocab,c->hidden,0,&w->layout.embedding_raw,e);if(s!=LIE_OK)goto error;
    w->layout.head_raw=w->layout.embedding_raw;
    s=lie_affine4_plan(c->vocab,c->hidden,1,&w->layout.head_frag,e);if(s!=LIE_OK)goto error;
    w->layout.payload_bytes=(uint64_t)w->layout.embedding_raw.bytes*2;*out=w;return LIE_OK;
error:lie_qwen_io_weights_close(&w);return s;
}
lie_status lie_qwen_io_weights_layout(const lie_qwen_io_weights *w,lie_qwen_io_weight_layout *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid embedding/head layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_io_weights_read(const lie_qwen_io_weights *w,unsigned head,uint32_t first,uint32_t count,void *out,size_t bytes,lie_error *e) {
    if(!w || head>1)return fail(e,LIE_INVALID,"Invalid embedding/head matrix selection");
    return lie_affine4_read_rows(w->matrix[head],first,count,out,bytes,e);
}
