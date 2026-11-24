/* SPDX-License-Identifier: MIT */
#include "lie/inference.h"
#include "lie/sequence_policy.h"
#include <stdio.h>
#include <string.h>
static lie_status failure(lie_error *e,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return LIE_BACKEND_FAILED;
}
/* Both executor failure and invalid completed frontiers invalidate the whole
 * selected batch. Preserve the initiating diagnostic and unselected rows;
 * reservation retirement remains with the core owner. */
static lie_status fail_selected_rows(lie_inference_batch *batch,lie_error *e) {
    if(e&&!e->message[0])failure(e,"executor_batch_failed");
    for(size_t i=0;i<batch->count;++i)if(batch->rows[i].selected) {
        batch->rows[i].outcome=(lie_decode_outcome){.status=LIE_BACKEND_FAILED};
        batch->rows[i].burst=(lie_mtp_outcome){.status=LIE_BACKEND_FAILED};
    }
    return LIE_BACKEND_FAILED;
}
lie_status lie_inference_prepare(lie_inference_row *rows,size_t n,unsigned width,
                                 lie_inference_batch *batch,lie_error *e) {
    if(!rows||!batch||n>LIE_DECODE_MAX_ROWS||!width||width>LIE_DECODE_MAX_ROWS)return LIE_INVALID;
    *batch=(lie_inference_batch){rows,n,0};
    for(size_t i=0;i<n;++i){
        if(!rows[i].sequence||!rows[i].flow||!rows[i].vocab||rows[i].position>=rows[i].context||rows[i].step_tokens>LIE_MTP_MAX_OUTPUT)return LIE_INVALID;
        for(size_t j=0;j<i;++j)if(rows[i].sequence==rows[j].sequence||rows[i].flow==rows[j].flow)return LIE_INVALID;
        rows[i].selected=rows[i].reserved=rows[i].blocked=false;
        rows[i].outcome=(lie_decode_outcome){.status=LIE_OK};
        rows[i].burst=(lie_mtp_outcome){.status=LIE_OK};
    }
    for(size_t i=0;i<n&&batch->selected<width;++i){
        lie_inference_row *r=&rows[i];
        uint32_t limit=r->step_tokens?r->step_tokens:1;
        if(limit>r->context-r->position)limit=r->context-r->position;
        lie_flow_status f=lie_flow_reserve(r->flow,limit,&r->reservation);
        if(f==LIE_FLOW_WOULD_BLOCK){r->blocked=true;continue;}
        if(f==LIE_FLOW_CLOSED){r->outcome.status=LIE_CANCELLED;continue;}
        if(f!=LIE_FLOW_OK)return failure(e,"invalid inference credit state");
        r->reserved=true;
        f=lie_flow_begin(r->flow,r->reservation.ticket);
        if(f==LIE_FLOW_CLOSED){r->outcome.status=LIE_CANCELLED;continue;}
        if(f!=LIE_FLOW_OK)return failure(e,"invalid inference reservation");
        r->selected=true;++batch->selected;
    }
    return LIE_OK;
}
lie_status lie_inference_run(lie_inference_batch *batch,lie_error *e) {
    if(!batch||batch->count>LIE_DECODE_MAX_ROWS||batch->selected>batch->count||
       (batch->count&&!batch->rows))return LIE_INVALID;
    lie_sequence *seq[LIE_DECODE_MAX_ROWS];lie_decode_outcome out[LIE_DECODE_MAX_ROWS]={0};
    lie_mtp_outcome bursts[LIE_DECODE_MAX_ROWS]={0};uint32_t limits[LIE_DECODE_MAX_ROWS]={0};
    size_t n=0;bool mtp=false;
    for(size_t i=0;i<batch->count;++i)if(batch->rows[i].selected){
        lie_inference_row *r=&batch->rows[i];seq[n]=r->sequence;
        limits[n++]=(uint32_t)r->reservation.tokens;mtp|=r->step_tokens>1;
    }
    if(n!=batch->selected)return LIE_INVALID;
    if(!n)return LIE_OK;
    lie_status rc;
    if(mtp)rc=lie_sequences_decode_mtp(seq,limits,n,bursts,e);
    else {
        if(n==1){out[0].status=lie_sequence_decode(seq[0],&out[0].result,e);rc=out[0].status==LIE_CANCELLED?LIE_OK:out[0].status;}
        else rc=lie_sequences_decode(seq,n,out,e);
        for(size_t i=0;i<n;++i){lie_decode_result d=out[i].result;
            bursts[i]=(lie_mtp_outcome){.status=out[i].status,.tokens={d.token},.emitted=d.emitted,.stop=d.stop,.position=d.position};}
    }
    /* A failed executor call need not initialize any row. Do not validate
     * zero-filled outputs and overwrite the original backend error. */
    if(rc!=LIE_OK)return fail_selected_rows(batch,e);
    return lie_inference_complete(batch,bursts,n,e);
}
lie_status lie_inference_complete(lie_inference_batch *batch,const lie_mtp_outcome *bursts,size_t n,lie_error *e) {
    if(!batch || batch->count>LIE_DECODE_MAX_ROWS || batch->selected>batch->count ||
       n!=batch->selected || (batch->count&&!batch->rows) || (n&&!bursts))return LIE_INVALID;
    size_t selected=0;for(size_t i=0;i<batch->count;++i)selected+=batch->rows[i].selected;
    if(selected!=n)return LIE_INVALID;
    lie_status rc=LIE_OK;
    size_t k=0;
    for(size_t i=0;i<batch->count;++i)if(batch->rows[i].selected){
        lie_inference_row *r=&batch->rows[i];r->burst=bursts[k++];
        const lie_mtp_outcome *d=&r->burst;
        if(d->status==LIE_OK){
            const lie_sequence_frontier frontier={.position=r->position,
                .context=r->context,.vocab=r->vocab};
            if(d->emitted>LIE_MTP_MAX_OUTPUT || d->accepted>d->drafted ||
               lie_sequence_check_decode(&frontier,(uint32_t)r->reservation.tokens,
                 d->tokens,d->emitted,d->stop,d->position,e)!=LIE_OK) {
                rc=LIE_BACKEND_FAILED;
                if(e)snprintf(e->message,sizeof(e->message),
                    "invalid_decode_frontier row=%zu before=%u after=%u emitted=%u stop=%u token=%d vocab=%u context=%u limit=%llu accepted=%llu drafted=%llu",
                    i,r->position,d->position,d->emitted,d->stop,d->tokens[0],
                    r->vocab,r->context,(unsigned long long)r->reservation.tokens,
                    (unsigned long long)d->accepted,(unsigned long long)d->drafted);
            }
        }else if(d->status!=LIE_CANCELLED)rc=LIE_BACKEND_FAILED;
        r->outcome=(lie_decode_outcome){d->status,{d->emitted?d->tokens[0]:-1,d->emitted,d->stop,d->position}};
    }
    if(rc!=LIE_OK)return fail_selected_rows(batch,e);
    return LIE_OK;
}
