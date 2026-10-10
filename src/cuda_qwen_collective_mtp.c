/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 mtp_stage and MultiDecoder._absorb ordering in the C core.
 * Numerical computation stays in the attributed CUDA operators. */
#include "cuda_qwen_collective_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static int overlaps(const void *a,uint64_t n,const void *b,uint64_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
lie_status lie_qcol_mtp_stage(lie_cuda_qwen_collective *p,lie_qcol_batch *b,const lie_qcol_mtp_window *windows,uint32_t count,uint32_t *ready,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!b || !b->mtp || !b->b.layout || b->b.stream!=p->stream || !b->b.staged_event || !windows || !count || count>p->options.slots || !ready)
        return fail(e,LIE_INVALID,"Invalid MTP staging loans");
    uint32_t rows=0,seen=0;uint64_t wide=(uint64_t)p->c->hidden*p->c->hc_streams*2;
    for(uint32_t i=0;i<count;++i) {
        const lie_qcol_mtp_window *w=windows+i;
        if(w->slot>=p->options.slots || !w->rows || !w->tokens || !w->streams.data || (seen&(1u<<w->slot)) ||
           w->rows>b->b.layout->options.rows-rows || lie_qcol_mtp_first(p,b,w->slot)>p->capacities[w->slot] ||
           w->rows>p->capacities[w->slot]-lie_qcol_mtp_first(p,b,w->slot) || w->streams.bytes<(uint64_t)w->rows*wide)
            return fail(e,LIE_INVALID,"MTP staging exceeds its independent capacity");
        rows+=w->rows;seen|=1u<<w->slot;
        for(uint32_t j=0;j<w->rows;++j)if(w->tokens[j]<0 || (uint32_t)w->tokens[j]>=p->c->vocab)
            return fail(e,LIE_INVALID,"MTP next token is outside vocabulary");
    }
    lie_cuda_span ids=b->b.tensors[LIE_QWB_IDS],host=b->b.tensors[LIE_QWB_IDS_HOST],last=b->b.tensors[LIE_QWB_LAST],lh=b->b.tensors[LIE_QWB_LAST_HOST],input=b->b.tensors[LIE_QWB_MTP_IN];
    if(!lie_qcol_slice(ids,0,(uint64_t)rows*4).data || !lie_qcol_slice(host,0,(uint64_t)rows*4).data ||
       !lie_qcol_slice(last,0,(uint64_t)count*4).data || !lie_qcol_slice(lh,0,(uint64_t)count*4).data || !lie_qcol_slice(input,0,(uint64_t)rows*wide).data)
        return fail(e,LIE_INVALID,"MTP staging tensor extent differs from its plan");
    uint32_t at=0;
    for(uint32_t i=0;i<count;++i) {
        const lie_qcol_mtp_window *w=windows+i;void *dst=(char*)input.data+(uint64_t)at*wide;
        if((w->streams.data!=dst && overlaps(w->streams.data,(uint64_t)w->rows*wide,input.data,(uint64_t)rows*wide)) ||
           overlaps(w->tokens,(uint64_t)w->rows*4,host.data,host.bytes) || overlaps(w->tokens,(uint64_t)w->rows*4,lh.data,lh.bytes))
            return fail(e,LIE_INVALID,"MTP staging inputs alias overwritten storage");
        at+=w->rows;
    }
    /* Original staged.synchronize protects only reused HOST staging. Query
     * that same frontier: never wait for the enclosing numerical forward. */
    cudaError_t q=cudaEventQuery(b->b.staged_event);*ready=0;
    if(q==cudaErrorNotReady)return LIE_OK;
    if(q!=cudaSuccess) {p->phase=LIE_QCOL_FAILED;return result(q,e);}
    b->rows=rows;b->count=count;b->ends_count=b->pending_active=0;b->pending=(lie_cuda_hc_writeback_args){0};at=0;
    for(uint32_t i=0;i<count;++i) {const lie_qcol_mtp_window *w=windows+i;
        memcpy((int32_t*)host.data+at,w->tokens,(size_t)w->rows*4);
        b->segments[i]=(lie_qcol_segment){w->slot,at,w->rows,0};at+=w->rows;((int32_t*)lh.data)[i]=(int32_t)(at-1);
    }
    /* From the first copy onward, partial failure makes reuse uncertain. */
    lie_status r=result(cudaMemcpyAsync(ids.data,host.data,(size_t)rows*4,cudaMemcpyHostToDevice,p->stream),e);
    if(r==LIE_OK)r=result(cudaMemcpyAsync(last.data,lh.data,(size_t)count*4,cudaMemcpyHostToDevice,p->stream),e);
    for(uint32_t i=0;r==LIE_OK && i<count;++i) {const lie_qcol_mtp_window *w=windows+i;void *dst=(char*)input.data+(uint64_t)b->segments[i].at*wide;
        if(w->streams.data!=dst)r=result(cudaMemcpyAsync(dst,w->streams.data,(size_t)((uint64_t)w->rows*wide),cudaMemcpyDeviceToDevice,p->stream),e);
    }
    if(r==LIE_OK)r=result(cudaEventRecord(b->b.staged_event,p->stream),e);
    if(r!=LIE_OK) {p->phase=LIE_QCOL_FAILED;return r;}
    b->staged=1;*ready=1;return LIE_OK;
}
lie_status lie_qcol_absorb_validate(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,const lie_cuda_qwen_collective_absorb *absorb,uint32_t n,lie_error *e) {
    if(n>count || (n && (!absorb || !p->sizes.slots.state.has_mtp)))return fail(e,LIE_INVALID,"Invalid prompt MTP absorb selection");
    uint32_t after=0;
    for(uint32_t i=0;i<n;++i) {
        const lie_cuda_qwen_collective_absorb *a=absorb+i;uint32_t j=after;
        while(j<count && windows[j].slot!=a->slot)++j;
        if(j==count || !windows[j].prefill || !a->rows || !a->next_tokens || a->rows!=windows[j].rows-windows[j].logits ||
           p->mtp_positions[a->slot]>p->capacities[a->slot] || a->rows>p->capacities[a->slot]-p->mtp_positions[a->slot])
            return fail(e,LIE_INVALID,"MTP absorb must follow selected prompt pieces in order");
        for(uint32_t k=0;k<a->rows;++k)if(a->next_tokens[k]<0 || (uint32_t)a->next_tokens[k]>=p->c->vocab ||
            (k+1<windows[j].rows && a->next_tokens[k]!=windows[j].tokens[k+1]))
            return fail(e,LIE_INVALID,"MTP absorb must use the shifted prompt tokens");
        after=j+1;
    }
    return LIE_OK;
}
lie_status lie_qcol_absorb_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *windows,uint32_t count,const lie_cuda_qwen_collective_absorb *absorb,uint32_t n,lie_error *e) {
    for(uint32_t i=0;i<p->options.slots;++i)TRY(lie_qcol_retire(p,p->prompt_lasts+i,e));
    p->absorb=(lie_qcol_batch){.b=p->batch[1].b,.mtp=1};memcpy(p->absorb.flags,p->batch[1].flags,sizeof(p->absorb.flags));
    p->finished=p->absorb_saved=p->absorb_staged=p->absorb_complete=p->prompt_committed=p->prompt_published=p->decode_published=0;
    uint32_t source=0,a=0;
    for(uint32_t j=0;j<count;++j)if(windows[j].prefill) {
        if(n)memcpy(p->prompt_tokens+source,windows[j].tokens,(size_t)windows[j].rows*4);
        if(a<n && windows[j].slot==absorb[a].slot) {
            lie_qcol_batch *b=&p->absorb;b->segments[a]=(lie_qcol_segment){absorb[a].slot,b->rows,absorb[a].rows,0};
            memcpy(p->absorb_tokens+b->rows,absorb[a].next_tokens,(size_t)absorb[a].rows*4);
            p->absorb_source[a]=source;p->absorb_next[absorb[a].slot]=p->mtp_positions[absorb[a].slot]+absorb[a].rows;
            b->rows+=absorb[a].rows;++a;
        }
        source+=windows[j].rows;
    }
    p->absorb.count=n;return LIE_OK;
}
lie_status lie_qcol_absorb_finish(lie_cuda_qwen_collective *p,uint32_t *ready,lie_error *e) {
    *ready=0;if(!p->absorb_enabled || p->absorb_complete) {*ready=1;return LIE_OK;}
    lie_qcol_batch *main=p->batch+1,*b=&p->absorb;uint64_t wide=(uint64_t)p->c->hidden*p->c->hc_streams*2;
    if(!p->absorb_saved) {
        /* Original clones all selected prompts' last residuals before MTP
         * overwrites the shared prefill STREAMS, including non-drafting peers. */
        for(uint32_t i=0;i<main->count;++i) {lie_qcol_segment s=main->segments[i];
            TRY(lie_qcol_allocate(p,wide,p->prompt_lasts+s.slot,e));
            lie_cuda_span src=lie_qcol_slice(main->b.tensors[LIE_QWB_STREAMS],(uint64_t)(s.at+s.rows-1)*wide,wide);
            TRY(result(cudaMemcpyAsync(p->prompt_lasts[s.slot].data,src.data,(size_t)wide,cudaMemcpyDeviceToDevice,p->stream),e));
        }
        p->absorb_saved=1;
    }
    TRY(lie_qcol_checkpoints_prepare(p,e));
    /* A one-token ending has no shifted rows, but _joined still requires
     * its saved last residual for the first-token MTP absorption. */
    if(!b->count) {p->absorb_complete=1;*ready=1;return LIE_OK;}
    if(!p->absorb_staged) {
        lie_qcol_mtp_window windows[LIE_QCOL_SLOTS];
        for(uint32_t i=0;i<b->count;++i) {lie_qcol_segment s=b->segments[i];
            windows[i]=(lie_qcol_mtp_window){s.slot,s.rows,p->absorb_tokens+s.at,
                lie_qcol_slice(main->b.tensors[LIE_QWB_STREAMS],(uint64_t)p->absorb_source[i]*wide,(uint64_t)s.rows*wide)};
        }
        uint32_t staged;TRY(lie_qcol_mtp_stage(p,b,windows,b->count,&staged,e));if(!staged)return LIE_OK;p->absorb_staged=1;
    }
    TRY(lie_qcol_mtp_compute(p,b,1,0,e));
    /* Original set_mtp_len queues each device fill before the main commit.
     * The collective publishes its HOST counterpart at prompt commit enqueue. */
    for(uint32_t i=0;i<b->count;++i) {uint32_t slot=b->segments[i].slot;
        TRY(lie_qcol_fill(p->view.states[slot].mtp_pos,p->absorb_next[slot],4,p->stream,e));
    }
    if(p->batch[0].rows)TRY(lie_qcol_sticky(lie_qcol_slice(p->batch[0].flags[0],0,4),lie_qcol_slice(b->flags[0],0,4),1,p->stream,e));
    p->absorb_complete=1;*ready=1;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_last(lie_cuda_qwen_collective *p,uint32_t slot,lie_cuda_span *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!out || slot>=p->options.slots || (p->phase!=LIE_QCOL_READY && p->phase!=LIE_QCOL_IDLE) || !p->absorb_complete || !p->prompt_lasts[slot].data)
        return fail(e,LIE_INVALID,"Saved prompt residual is not ready");
    *out=p->prompt_lasts[slot];return LIE_OK;
}
lie_status lie_cuda_qwen_collective_mtp_position(lie_cuda_qwen_collective *p,uint32_t slot,uint32_t *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(!out || slot>=p->options.slots)return fail(e,LIE_INVALID,"Invalid MTP State position");
    *out=p->mtp_positions[slot];return LIE_OK;
}
