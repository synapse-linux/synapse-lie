/* SPDX-License-Identifier: MIT */
/* Default-row selection derived from TensorFold weight_types.py/weights.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026 TensorFold
 * contributors. See third_party/TensorFold-LICENSE. C17 ownership is Synapse. */
#include "lie/qwen_draft_weights.h"
#include "lie/token_ids.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qwen_draft_vocab.inc"
struct lie_qwen_draft_weights {
    const lie_affine4 *head;
    lie_affine4_row *rows;
    uint32_t *ids;
    size_t ids_capacity;
    lie_qwen_draft_weight_view view;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int destination(const lie_qwen_draft_weights *w,const void *out,size_t bytes) {
    uintptr_t at=(uintptr_t)out;
    if(!at || bytes>UINTPTR_MAX-at)return 0;
    const void *ptrs[]={w,w->rows,w->ids};const size_t sizes[]={sizeof(*w),(size_t)w->view.raw.rows*sizeof(*w->rows),w->ids_capacity*sizeof(*w->ids)};
    for(unsigned i=0;i<3;++i) {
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
    if(out && *out) { free((*out)->rows);free((*out)->ids);free(*out);*out=NULL; }
}
const lie_affine4 *lie_qwen_draft_weights_head(const lie_qwen_draft_weights *w) {return w?w->head:NULL;}
lie_status lie_qwen_draft_weights_open(const lie_qwen_io_weights *io,lie_qwen_draft_weights **out,lie_error *e) {
    const lie_qwen_draft_selection selected={1,sizeof(selected),LIE_QWEN_DRAFT_DEFAULT,0,NULL,0,SIZE_MAX};
    return lie_qwen_draft_weights_open_selected(io,&selected,out,e);
}
lie_status lie_qwen_draft_weights_open_selected(const lie_qwen_io_weights *io,const lie_qwen_draft_selection *selected,lie_qwen_draft_weights **out,lie_error *e) {
    if(!io || !out || *out)return fail(e,LIE_INVALID,"Invalid draft weight binding");
    if(!selected || selected->abi_version!=1 || selected->struct_bytes!=sizeof(*selected) ||
       (unsigned)selected->kind>LIE_QWEN_DRAFT_ALL ||
       selected->count>1048576 || (selected->kind==LIE_QWEN_DRAFT_IDS && (!selected->ids || !selected->count)))
        return fail(e,LIE_INVALID,"Invalid original draft vocabulary selection");
    if(selected->kind==LIE_QWEN_DRAFT_ALL || (selected->kind==LIE_QWEN_DRAFT_PREFIX && !selected->prefix))return LIE_OK;
    const lie_affine4 *head=lie_qwen_io_weights_head(io);
    uint32_t vocabulary=lie_affine4_rows(head);
    if(!vocabulary || vocabulary>1048576)return fail(e,LIE_INVALID,"Invalid original physical draft vocabulary");
    size_t capacity=selected->kind==LIE_QWEN_DRAFT_DEFAULT?lie_qwen_draft_default_count(vocabulary):
        (selected->kind==LIE_QWEN_DRAFT_PREFIX?(selected->prefix<vocabulary?selected->prefix:vocabulary):selected->count);
    if(!capacity || capacity>(SIZE_MAX-sizeof(lie_qwen_draft_weights))/(sizeof(uint32_t)+sizeof(lie_affine4_row)) ||
       sizeof(lie_qwen_draft_weights)+capacity*sizeof(uint32_t)>selected->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Draft vocabulary metadata exceeds its admission budget");
    lie_qwen_draft_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft weight catalogue");
    w->ids_capacity=capacity;w->ids=calloc(capacity,sizeof(*w->ids));
    lie_status s=LIE_OK;
    if(!w->ids){s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft vocabulary IDs");goto error;}
    size_t used=capacity;
    if(selected->kind==LIE_QWEN_DRAFT_IDS) {
        s=lie_token_ids_unique(selected->ids,selected->count,vocabulary,w->ids,capacity,&used,e);if(s!=LIE_OK)goto error;
    }
    else for(uint32_t i=0;i<capacity;++i) {
        if(selected->kind==LIE_QWEN_DRAFT_DEFAULT){s=lie_qwen_draft_default_id(vocabulary,i,w->ids+i,e);if(s!=LIE_OK)goto error;}
        else w->ids[i]=i;
    }
    if(!used){s=fail(e,LIE_INVALID,"Selected draft vocabulary is empty after physical-vocabulary clipping");goto error;}
    uint32_t count=(uint32_t)used;
    if(sizeof(*w)+capacity*sizeof(*w->ids)+used*sizeof(*w->rows)>selected->metadata_budget_bytes) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Selected draft row metadata exceeds its admission budget");goto error;
    }
    w->head=head;lie_qwen_draft_weight_view *v=&w->view;
    s=lie_affine4_gather_layout(count,lie_affine4_columns(head),&v->raw,&v->scratch_bytes,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(count,v->raw.columns,1,&v->fragment,e);if(s!=LIE_OK)goto error;
    if(v->raw.bytes>SIZE_MAX-7u || v->fragment.bytes>SIZE_MAX-v->raw.bytes) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Draft staging plan overflows");goto error;
    }
    size_t raw_align=(v->raw.bytes+7u)&~(size_t)7u;
    if(v->scratch_bytes>SIZE_MAX-raw_align) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Draft staging plan overflows");goto error;
    }
    v->ids_bytes=(size_t)count*8u;v->metadata_bytes=sizeof(*w)+(size_t)count*sizeof(*w->rows)+capacity*sizeof(*w->ids);
    v->staging_bytes=v->raw.bytes+v->fragment.bytes;
    if(raw_align+v->scratch_bytes>v->staging_bytes)v->staging_bytes=raw_align+v->scratch_bytes;
    if(v->ids_bytes>v->staging_bytes)v->staging_bytes=v->ids_bytes;
    w->rows=calloc(count,sizeof(*w->rows));if(!w->rows) { s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate selected draft rows");goto error; }
    for(uint32_t i=0;i<count;++i)w->rows[i]=(lie_affine4_row){0,w->ids[i]};
    *out=w;return LIE_OK;
error:lie_qwen_draft_weights_close(&w);return s;
}
lie_status lie_qwen_draft_weights_id(const lie_qwen_draft_weights *w,uint32_t ordinal,uint32_t *out,lie_error *e) {
    if(!w || ordinal>=w->view.raw.rows || !destination(w,out,sizeof(*out)) || (uintptr_t)out%_Alignof(uint32_t))
        return fail(e,LIE_INVALID,"Invalid selected draft ID ordinal");
    *out=w->ids[ordinal];return LIE_OK;
}
lie_status lie_qwen_draft_weights_map_host(const lie_qwen_draft_weights *w,const uint32_t **out,uint32_t *count,lie_error *e) {
    if(!w || !destination(w,out,sizeof(*out)) || !destination(w,count,sizeof(*count)) ||
       (uintptr_t)out%_Alignof(uint32_t *) || (uintptr_t)count%_Alignof(uint32_t))
        return fail(e,LIE_INVALID,"Invalid selected draft map loan");
    uintptr_t a=(uintptr_t)out,b=(uintptr_t)count;
    if(a<=b?b-a<sizeof(*out):a-b<sizeof(*count))return fail(e,LIE_INVALID,"Aliased selected draft map outputs");
    *out=w->ids;*count=w->view.raw.rows;return LIE_OK;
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
