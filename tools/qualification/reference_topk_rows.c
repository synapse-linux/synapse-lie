/* SPDX-License-Identifier: MIT */
#include "reference_topk_rows.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_COLS=32768, MAX_ROWS=2048, MAX_K=2051, MAX_RECORDS=192 };

bool lie_qual_topk_rows_init(lie_qual_topk_rows *s,const lie_qual_topk_rows_ops *ops) {
    if(!s||s->scores||s->ids||!ops||!ops->is_host||!ops->drain||!ops->copy||!ops->emit)return false;
    float *scores=malloc(MAX_COLS*sizeof(float));
    int32_t *ids=malloc(MAX_K*sizeof(int32_t));
    if(!scores||!ids){free(scores);free(ids);return false;}
    *s=(lie_qual_topk_rows){.ops=*ops,.scores=scores,.ids=ids};return true;
}

bool lie_qual_topk_rows_retire(lie_qual_topk_rows *s) {
    if(!s||!s->scores)return false;
    if(!s->pending)return true;
    if(s->ops.drain(s->ops.context)){s->failed=true;return false;}
    s->pending=false;return true;
}

static bool row_pointer(lie_qual_topk_rows *s,const struct ggml_tensor *t,
        unsigned width,unsigned rows,size_t *offset,const void **pointer) {
    ggml_backend_buffer_t buffer=t->view_src?t->view_src->buffer:t->buffer;
    const size_t bytes=(size_t)width*4;
    if(!buffer||s->ops.is_host(s->ops.context,buffer)||!t->data||t->nb[0]!=4||
       t->nb[1]<bytes||t->ne[2]!=1||t->ne[3]!=1||
       (rows>1&&t->nb[1]>SIZE_MAX/(rows-1)))return false;
    *offset=(rows-1)*t->nb[1];
    size_t total=ggml_nbytes(t);
    uintptr_t base=(uintptr_t)t->data;
    if(*offset>total||bytes>total-*offset||*offset>UINTPTR_MAX-base||
       bytes>UINTPTR_MAX-base-*offset)return false;
    *pointer=(const void *)(base+*offset);return true;
}

bool lie_qual_topk_rows_observe(lie_qual_topk_rows *s,const struct ggml_tensor *dst) {
    if(!s||!s->scores||s->failed||s->pending||!dst)return false;
    const struct ggml_tensor *src=dst->src[0];
    if(!src||!memchr(src->name,0,sizeof(src->name))){s->failed=true;return false;}
    const char prefix[]="indexer_score_tokens-";
    if(strncmp(src->name,prefix,sizeof(prefix)-1))return true;
    const char *suffix=src->name+sizeof(prefix)-1;
    char canonical[GGML_MAX_NAME];
    if(!*suffix||strlen(suffix)>2||strspn(suffix,"0123456789")!=strlen(suffix))goto invalid;
    unsigned layer=(unsigned)strtoul(suffix,NULL,10);
    snprintf(canonical,sizeof(canonical),"%s%u",prefix,layer);
    if(strcmp(src->name,canonical)||layer>=48||layer%4!=3||dst->op!=GGML_OP_TOP_K||
       src->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_I32||
       src->ne[0]<1||src->ne[0]>MAX_COLS||src->ne[1]<1||src->ne[1]>MAX_ROWS||
       dst->ne[1]!=src->ne[1]||dst->ne[0]!=(src->ne[0]<MAX_K?src->ne[0]:MAX_K)||
       s->records>=MAX_RECORDS)goto invalid;
    lie_qual_topk_row row={.ordinal=s->records,.layer=layer,.cols=(unsigned)src->ne[0],
        .rows=(unsigned)src->ne[1],.k=(unsigned)dst->ne[0]};
    const void *scores=NULL,*ids=NULL;
    if(!row_pointer(s,src,row.cols,row.rows,&row.score_offset,&scores)||
       !row_pointer(s,dst,row.k,row.rows,&row.id_offset,&ids))goto invalid;
    /* No host graph callback: original GPU graph submission remains intact.
     * The pinned backend is built with GGML_HIP_GRAPHS=OFF. */
    if(s->ops.drain(s->ops.context))goto invalid;
    s->pending=true;
    int a=s->ops.copy(s->ops.context,s->scores,scores,(size_t)row.cols*4);
    int b=a?0:s->ops.copy(s->ops.context,s->ids,ids,(size_t)row.k*4);
    bool retired=lie_qual_topk_rows_retire(s);
    if(a||b||!retired)goto invalid;
    if(!s->ops.emit(s->ops.context,&row,s->scores,s->ids))goto invalid;
    ++s->records;return true;
invalid:
    s->failed=true;return false;
}

bool lie_qual_topk_rows_close(lie_qual_topk_rows *s) {
    if(!s||s->pending)return false;
    free(s->scores);free(s->ids);*s=(lie_qual_topk_rows){0};return true;
}
