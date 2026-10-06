/* SPDX-License-Identifier: MIT */
/* Default-row selection derived from TensorFold weight_types.py/weights.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026 TensorFold
 * contributors. See third_party/TensorFold-LICENSE. C17 ownership is Synapse. */
#include "lie/qwen_draft_weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qwen_draft_vocab.inc"
struct lie_qwen_draft_weights {
    const lie_affine4 *head;
    lie_affine4_row *rows;
    lie_qwen_draft_weight_view view;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int destination(const lie_qwen_draft_weights *w,const void *out,size_t bytes) {
    uintptr_t at=(uintptr_t)out;
    if(!at || bytes>UINTPTR_MAX-at)return 0;
    const void *ptrs[]={w,w->rows};const size_t sizes[]={sizeof(*w),(size_t)w->view.raw.rows*sizeof(*w->rows)};
    for(unsigned i=0;i<2;++i) {
        uintptr_t p=(uintptr_t)ptrs[i];
        if(at<p+sizes[i] && p<at+bytes)return 0;
    }
    return 1;
}
uint32_t lie_qwen_draft_default_count(uint32_t vocab) {
    if(!vocab || vocab>1048576)return 0;
    uint32_t lo=0,hi=DRAFT_TAIL;
    while(lo<hi) { uint32_t mid=lo+(hi-lo)/2;if(draft_tail[mid]<vocab)lo=mid+1;else hi=mid; }
    return (vocab<DRAFT_PREFIX?vocab:DRAFT_PREFIX)+lo;
}
lie_status lie_qwen_draft_default_id(uint32_t vocab,uint32_t row,uint32_t *out,lie_error *e) {
    if(!out || row>=lie_qwen_draft_default_count(vocab))return fail(e,LIE_INVALID,"Invalid original draft ID ordinal");
    *out=row<DRAFT_PREFIX?row:draft_tail[row-DRAFT_PREFIX];return LIE_OK;
}
void lie_qwen_draft_weights_close(lie_qwen_draft_weights **out) {
    if(out && *out) { free((*out)->rows);free(*out);*out=NULL; }
}
lie_status lie_qwen_draft_weights_open(const lie_qwen_io_weights *io,lie_qwen_draft_weights **out,lie_error *e) {
    if(!io || !out || *out)return fail(e,LIE_INVALID,"Invalid default draft weight binding");
    const lie_affine4 *head=lie_qwen_io_weights_head(io);
    uint32_t count=lie_qwen_draft_default_count(lie_affine4_rows(head));
    if(!count)return fail(e,LIE_INVALID,"Default draft vocabulary is empty or invalid");
    lie_qwen_draft_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft weight catalogue");
    w->head=head;lie_qwen_draft_weight_view *v=&w->view;
    lie_status s=lie_affine4_gather_layout(count,lie_affine4_columns(head),&v->raw,&v->scratch_bytes,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(count,v->raw.columns,1,&v->fragment,e);if(s!=LIE_OK)goto error;
    if(v->raw.bytes>SIZE_MAX-7u || v->fragment.bytes>SIZE_MAX-v->raw.bytes) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Draft staging plan overflows");goto error;
    }
    size_t raw_align=(v->raw.bytes+7u)&~(size_t)7u;
    if(v->scratch_bytes>SIZE_MAX-raw_align) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Draft staging plan overflows");goto error;
    }
    v->ids_bytes=(size_t)count*8u;v->metadata_bytes=sizeof(*w)+(size_t)count*sizeof(*w->rows);
    v->staging_bytes=v->raw.bytes+v->fragment.bytes;
    if(raw_align+v->scratch_bytes>v->staging_bytes)v->staging_bytes=raw_align+v->scratch_bytes;
    if(v->ids_bytes>v->staging_bytes)v->staging_bytes=v->ids_bytes;
    w->rows=calloc(count,sizeof(*w->rows));if(!w->rows) { s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate default draft row selection");goto error; }
    for(uint32_t i=0;i<count;++i)w->rows[i]=(lie_affine4_row){0,i<DRAFT_PREFIX?i:draft_tail[i-DRAFT_PREFIX]};
    *out=w;return LIE_OK;
error:lie_qwen_draft_weights_close(&w);return s;
}
lie_status lie_qwen_draft_weights_view(const lie_qwen_draft_weights *w,lie_qwen_draft_weight_view *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid default draft layout request");
    *out=w->view;return LIE_OK;
}
lie_status lie_qwen_draft_weights_read(const lie_qwen_draft_weights *w,void *out,size_t bytes,void *scratch,size_t scratch_bytes,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing default draft weights");
    if(bytes<w->view.raw.bytes || scratch_bytes<w->view.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"Draft gather storage is too small");
    if(!destination(w,out,w->view.raw.bytes) || !destination(w,scratch,w->view.scratch_bytes))
        return fail(e,LIE_INVALID,"Draft gather storage overlaps catalogue or overflows");
    return lie_affine4_gather(&w->head,1,w->rows,w->view.raw.rows,out,bytes,scratch,scratch_bytes,NULL,e);
}
lie_status lie_qwen_draft_weights_ids(const lie_qwen_draft_weights *w,void *out,size_t bytes,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid draft ID destination");
    if(bytes<w->view.ids_bytes)return fail(e,LIE_BUFFER_SMALL,"Draft ID destination is too small");
    if(!destination(w,out,w->view.ids_bytes))return fail(e,LIE_INVALID,"Draft ID destination overlaps catalogue or overflows");
    unsigned char *dst=out;
    for(uint32_t i=0;i<w->view.raw.rows;++i) {
        uint32_t id=w->rows[i].row;
        for(unsigned b=0;b<8;++b)dst[(size_t)i*8+b]=b<4?(unsigned char)(id>>(8*b)):0;
    }
    return LIE_OK;
}
