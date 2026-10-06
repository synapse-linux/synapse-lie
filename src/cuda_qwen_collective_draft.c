/* SPDX-License-Identifier: MIT */
/* Numerical binding of TensorFold17c73e18 MultiDecoder._draft_all.
 * Preserve literal keep row-index operands from gdn_multi.keep. Numerical
 * arithmetic stays in attributed GPU operators; no CPU model forward. */
#include "cuda_qwen_collective_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status completed(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_draft_chain_result *rows;uint32_t count;
    TRY(lie_draft_chain_results(p->draft_chain,&rows,&count,e));
    for(uint32_t i=0;i<count;++i) {
        p->mtp_positions[rows[i].slot]=rows[i].mtp_len;p->mtp_drafted[rows[i].slot]=rows[i].mtp_drafted;
    }
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->phase=LIE_QCOL_IDLE;p->draft_active=0;p->draft_valid=1;}
    else p->phase=LIE_QCOL_DRAFT_PICKS;
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_draft_request *requests,uint32_t n,double confidence,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || !p->draft_chain || !requests || !n || n>p->options.slots ||
       !isfinite(confidence) || confidence<0 || confidence>1 || !p->rounds || p->draft_round==p->rounds || !p->batch[0].rows)
        return fail(e,LIE_INVALID,"No retired main round is available for drafting");
    lie_draft_chain_stream streams[LIE_QCOL_SLOTS];uint32_t seen=0;
    for(uint32_t i=0;i<n;++i) {
        const lie_cuda_qwen_collective_draft_request *r=requests+i;lie_qcol_segment *segment=NULL;
        if(r->slot>=p->options.slots || (seen&(1u<<r->slot)) || r->remaining_outputs>p->output_limits[r->slot])
            return fail(e,LIE_INVALID,"Invalid or repeated draft request");
        seen|=1u<<r->slot;
        lie_cache_slot_status admitted;TRY(lie_cache_policy_slot(p->policy,r->slot,&admitted,e));
        if(admitted.phase!=LIE_CACHE_SLOT_LIVE || admitted.waiting || admitted.done || !p->pending_kept[r->slot])
            return fail(e,LIE_INVALID,"Draft request has no live kept rows");
        for(uint32_t j=0;j<p->batch[0].count;++j)if(p->batch[0].segments[j].slot==r->slot)segment=p->batch[0].segments+j;
        if(!segment || p->pending_kept[r->slot]>segment->rows)return fail(e,LIE_INVALID,"Kept draft rows do not belong to the retired window");
        uint32_t rows=p->pending_kept[r->slot];int32_t *keep=p->draft_keep+(size_t)r->slot*(p->options.depth+1);
        for(uint32_t j=0;j<rows;++j)keep[j]=(int32_t)(segment->at+j);
        streams[i]=(lie_draft_chain_stream){r->slot,rows,r->remaining_outputs,segment->at,p->capacities[r->slot],
            p->mtp_positions[r->slot],p->mtp_drafted[r->slot],p->positions[r->slot],keep,r->copy_count,r->copy_tokens};
    }
    TRY(lie_draft_chain_begin(p->draft_chain,streams,n,confidence,e));
    p->draft_round=p->rounds;p->draft_valid=0;
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->draft_valid=1;return LIE_OK;}
    /* All admission refusals precede submission. Retain original independent
     * cache frontiers privately until the checked completion has retired. */
    p->phase=LIE_QCOL_FAILED;p->draft_active=1;p->mtp.staged=0;
    const lie_draft_chain_result *frontiers;uint32_t count;
    TRY(lie_draft_chain_results(p->draft_chain,&frontiers,&count,e));
    for(uint32_t i=0;i<count;++i)p->draft_positions[frontiers[i].slot]=frontiers[i].mtp_len;
    TRY(lie_qcol_fill(lie_qcol_slice(p->mtp.flags[0],0,4),0,4,p->stream,e));
    const lie_draft_chain_window *windows;TRY(lie_draft_chain_next(p->draft_chain,&windows,&count,e));
    for(uint32_t i=0;i<count;++i)if(p->mtp_drafted[windows[i].slot])
        TRY(lie_qcol_fill(p->view.states[windows[i].slot].mtp_pos,p->draft_positions[windows[i].slot],4,p->stream,e));
    p->phase=LIE_QCOL_DRAFT_STAGE;return LIE_OK;
}
lie_status lie_qcol_draft_step(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->phase==LIE_QCOL_DRAFT_STAGE) {
        const lie_draft_chain_window *rows;uint32_t count;TRY(lie_draft_chain_next(p->draft_chain,&rows,&count,e));
        lie_qcol_mtp_window windows[LIE_QCOL_SLOTS];uint64_t wide=(uint64_t)p->c->hidden*p->c->hc_streams*2;
        for(uint32_t i=0;i<count;++i) {
            lie_cuda_span source=rows[i].source==LIE_DRAFT_MAIN_STREAMS?p->batch[0].b.tensors[LIE_QWB_STREAMS]:p->mtp.b.tensors[LIE_QWB_STREAMS];
            windows[i]=(lie_qcol_mtp_window){rows[i].slot,rows[i].rows,rows[i].tokens,
                lie_qcol_slice(source,(uint64_t)rows[i].source_row*wide,(uint64_t)rows[i].rows*wide)};
        }
        uint32_t ready;TRY(lie_qcol_mtp_stage(p,&p->mtp,windows,count,&ready,e));if(!ready)return LIE_OK;
        TRY(lie_qcol_mtp_tables(p,&p->mtp,e));TRY(lie_qcol_mtp_compute(p,&p->mtp,1,1,e));
        TRY(lie_draft_chain_computed(p->draft_chain,e));
        const lie_draft_chain_result *frontiers;uint32_t n;TRY(lie_draft_chain_results(p->draft_chain,&frontiers,&n,e));
        for(uint32_t i=0;i<n;++i)p->draft_positions[frontiers[i].slot]=frontiers[i].mtp_len;
        for(uint32_t i=0;i<count;++i)TRY(lie_qcol_fill(p->view.states[rows[i].slot].mtp_pos,p->draft_positions[rows[i].slot],4,p->stream,e));
        TRY(result(cudaMemcpyAsync(p->pinned.data,p->mtp.flags[0].data,4,cudaMemcpyDeviceToHost,p->stream),e));
        TRY(lie_cuda_completion_arm(p->completion,&p->completion_ticket,e));p->phase=LIE_QCOL_DRAFT_DEVICE;return LIE_OK;
    }
    if(p->phase==LIE_QCOL_DRAFT_DEVICE) {
        uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(!done)return LIE_OK;
        TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));p->completion_ticket=(lie_cuda_completion_ticket){0};
        if(*(uint32_t*)p->pinned.data)return fail(e,LIE_BACKEND_FAILED,"Draft numerical validation failed");
        TRY(lie_qcol_retire(p,&p->mtp_ints,e));TRY(lie_qcol_retire(p,&p->mtp_ptrs,e));TRY(lie_qcol_retire(p,&p->mtp_caps,e));
        return completed(p,e);
    }
    return fail(e,LIE_INVALID,"No draft stage is runnable");
}
lie_status lie_cuda_qwen_collective_draft_get(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_draft_view *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(!out || p->phase!=LIE_QCOL_DRAFT_PICKS)return fail(e,LIE_INVALID,"Draft candidate cohort is not ready");
    const lie_draft_chain_pick_row *rows;uint32_t count;TRY(lie_draft_chain_pick_rows(p->draft_chain,&rows,&count,e));
    const lie_cuda_qwen_draft_weights *head=lie_cuda_qwen_weights_draft(p->weights);if(!head)return fail(e,LIE_INVALID,"Draft head is unavailable");
    uint32_t vocab=head->head.layout.rows;lie_cuda_span logits=lie_qcol_slice(p->mtp.b.tensors[LIE_QWB_LOGITS],0,(uint64_t)p->mtp.count*vocab*2);
    if(!logits.data)return fail(e,LIE_INVALID,"Draft head logits exceed their admitted buffer");
    *out=(lie_cuda_qwen_collective_draft_view){count,vocab,rows,logits};return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_picked(lie_cuda_qwen_collective *p,const lie_draft_pick *picks,uint32_t n,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_DRAFT_PICKS)return fail(e,LIE_INVALID,"No draft candidate cohort is awaiting picks");
    TRY(lie_draft_chain_picked(p->draft_chain,picks,n,e));
    if(lie_draft_chain_state(p->draft_chain)==LIE_DRAFT_DONE) {p->phase=LIE_QCOL_IDLE;p->draft_active=0;p->draft_valid=1;}
    else {p->mtp.staged=0;p->phase=LIE_QCOL_DRAFT_STAGE;}
    return LIE_OK;
}
lie_status lie_cuda_qwen_collective_draft_results(lie_cuda_qwen_collective *p,const lie_draft_chain_result **out,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || !p->draft_valid)return fail(e,LIE_INVALID,"Draft proposals are not complete");
    return lie_draft_chain_results(p->draft_chain,out,count,e);
}
