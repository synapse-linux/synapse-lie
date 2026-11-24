/* SPDX-License-Identifier: MIT */
#include "core_decode_internal.h"
#include "core_expert_stream.h"
#include <string.h>

bool lie_core_stream_decode_begin(lie_core *w,lie_inference_row *rows,const size_t *indices,
    size_t n,lie_inference_batch *batch,const lie_core_owner_view *wi,lie_error *e) {
    (void)batch;
    /* Nonselected rows must not be retained across a wait: they have no
     * execution loan and may cancel/retire independently. Preserve row order
     * while moving selected credit reservations into the finite core slot. */
    w->execution_decode.count=0;
    for(size_t i=0;i<n;++i) {
        if(!rows[i].selected) {
            if(rows[i].outcome.status==LIE_CANCELLED) {
                bool forced=false;lie_inference_batch unused={rows+i,1,0};
                (void)lie_core_complete_decode_batch(w,rows+i,indices+i,1,&forced,&unused,LIE_OK,e);
            }
            continue;
        }
        size_t k=w->execution_decode.count++;
        w->execution_decode.rows[k]=rows[i];w->execution_decode.indices[k]=indices[i];
        w->execution_decode.forced[k]=false;
    }
    n=w->execution_decode.count;
    w->execution_decode.batch=(lie_inference_batch){w->execution_decode.rows,n,n};
    lie_status rc=lie_core_setup_decode_batch(w,w->execution_decode.rows,w->execution_decode.indices,
        n,wi,w->execution_decode.forced,e);
    if(rc==LIE_OK) {
        lie_region_call call={.phase=LIE_REGION_DECODE,.rows=(uint32_t)n};
        for(size_t i=0;i<n;++i)call.sequences[i]=w->execution_decode.rows[i].sequence;
        w->execution_decode.clock_valid=lie_worker_clock_ns(&w->execution_decode.started);
        rc=lie_core_execution_begin(w->execution,&call,&w->execution_decode.ticket,e);
    }
    if(rc!=LIE_OK && !w->execution_decode.ticket) {
        bool progress=lie_core_complete_decode_batch(w,w->execution_decode.rows,w->execution_decode.indices,
            n,w->execution_decode.forced,&w->execution_decode.batch,rc,e);
        memset(&w->execution_decode,0,sizeof(w->execution_decode));return progress;
    }
    lie_core_begin_decode_batch(w,w->execution_decode.rows,w->execution_decode.indices,n,&w->execution_decode.batch);
    if(rc!=LIE_OK)lie_worker_poison(w,e);
    return true;
}
bool lie_core_stream_decode_step(lie_core *w) {
    size_t n=w->execution_decode.count;
    lie_core_owner_view state=lie_core_owner_snapshot(w);
    if(state.state==LIE_FAILED)lie_core_expert_stream_collect(w);
    lie_error e={0};bool cancelled=atomic_load(&w->stop);
    if(!cancelled) {
        cancelled=true;
        for(size_t i=0;i<n;++i)cancelled&=atomic_load(&w->jobs[w->execution_decode.indices[i]]->cancel);
    }
    if(cancelled)(void)lie_core_execution_cancel(w->execution,w->execution_decode.ticket,&e);
    uint32_t complete=0,changed=0;lie_region_result result={0};
    lie_status rc=lie_core_execution_step(w->execution,w->execution_decode.ticket,&complete,&changed,&result,&e);
    if(rc!=LIE_OK)lie_worker_poison(w,&e);
    if(!complete)return changed!=0;
    if(rc==LIE_OK) {
        lie_mtp_outcome bursts[LIE_CORE_JOBS]={0};
        for(size_t i=0;i<n;++i) {
            const lie_decode_result *d=&result.decode[i].result;
            bursts[i]=(lie_mtp_outcome){.status=result.status==LIE_CANCELLED?LIE_CANCELLED:result.decode[i].status,
                .tokens={d->token},.emitted=d->emitted,.stop=d->stop,.position=d->position};
        }
        rc=lie_inference_complete(&w->execution_decode.batch,bursts,n,&e);
    }
    lie_core_end_decode_batch(w,w->execution_decode.rows,w->execution_decode.indices,n,rc,
        w->execution_decode.started,w->execution_decode.clock_valid);
    /* Numerical and operand loans are already retired. Only now may common
     * output validation/credit publication close a selected job/sequence. */
    w->execution_decode.ticket=0;
    lie_core_expert_stream_publish(w); /* Before observable output/retirement. */
    bool progress=lie_core_complete_decode_batch(w,w->execution_decode.rows,w->execution_decode.indices,n,
        w->execution_decode.forced,&w->execution_decode.batch,rc,&e);
    memset(&w->execution_decode,0,sizeof(w->execution_decode));
    return progress||changed;
}
