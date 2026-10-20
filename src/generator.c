/* SPDX-License-Identifier: MIT */
#include "lie/generation.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_generator {
    pthread_t owner;lie_execution execution;lie_generator_options options;
    lie_generator_state state;lie_sampler *sampler;lie_flow *flow;int32_t *prompt;
    lie_flow_reservation reservation;uint64_t ticket;uint32_t rows,prefill,cancelled,draining,device_sampling,committing,flow_started;
    int32_t resolved_token;
    lie_execution_prompt_window window;
    lie_execution_admission admission;uint32_t admitted;
};
static lie_status fail(lie_error *e,lie_status r,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r; }
static lie_status owner(lie_generator *g,lie_error *e) { if(!g)return fail(e,LIE_INVALID,"Missing generator");return pthread_equal(g->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"Generator belongs to another thread"); }
static lie_generator_phase phase(lie_execution_phase p) {
    return p==LIE_EXECUTION_WAIT_IO?LIE_GENERATOR_WAIT_IO:p==LIE_EXECUTION_WAIT_DEVICE?LIE_GENERATOR_WAIT_DEVICE:LIE_GENERATOR_RUNNABLE;
}
static void latch(lie_generator *g,lie_status r,const lie_error *e) {
    if(g->state.outcome==LIE_OK || (g->state.outcome==LIE_CANCELLED && r!=LIE_CANCELLED)) {
        g->state.outcome=r;g->state.error=e?*e:(lie_error){0};g->state.finish=r==LIE_CANCELLED?LIE_GENERATOR_CANCEL:LIE_GENERATOR_ERROR;
    }
}
static lie_status broken(lie_generator *g,lie_status r,lie_error *e,const char *s) {
    if(s)fail(e,r,s);
    latch(g,r,e);g->draining=1;g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK;
}
static lie_status finish_failed(lie_generator *g,lie_error *e) {
    if(g->state.outcome==LIE_CANCELLED)(void)lie_flow_cancel(g->flow);
    if(g->state.reserved) {
        if(lie_flow_abort(g->flow,g->reservation.ticket,(int)g->state.outcome)!=LIE_FLOW_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot retire generation reservation");
        g->state.reserved=0;g->flow_started=0;
    } else (void)lie_flow_fail(g->flow,(int)g->state.outcome);
    g->state.active=0;g->state.phase=LIE_GENERATOR_DONE;return LIE_OK;
}
lie_status lie_generator_create(const lie_execution *x,const int32_t *ids,uint32_t n,const lie_generator_options *o,lie_flow *flow,lie_generator **out,lie_error *e) {
    if(!x || x->abi_version!=LIE_EXECUTION_ABI || x->struct_bytes!=sizeof(*x) || !x->context || !x->vocab || x->vocab>INT32_MAX || !x->max_rows || x->max_rows>x->capacity ||
       !x->snapshot || !x->begin || !x->advance || !x->cancel || !x->logits || !x->resolve || !x->retire || !x->fd ||
       !ids || !n || n>x->capacity || !o || !o->max_tokens || o->max_tokens>x->capacity-n || o->stop_count>LIE_GENERATION_STOP_IDS || o->keep_prefill_logits>1 || !out || *out || !flow)
        return fail(e,LIE_INVALID,"Invalid generation request or execution binding");
    for(uint32_t i=0;i<n;++i)if(ids[i]<0 || (uint32_t)ids[i]>=x->vocab)return fail(e,LIE_INVALID,"Invalid generation input token");
    for(uint32_t i=0;i<o->stop_count;++i)if(o->stop_ids[i]<0 || (uint32_t)o->stop_ids[i]>=x->vocab)return fail(e,LIE_INVALID,"Invalid generation stop token");
    if(x->io && !lie_io_is_owner(x->io))return fail(e,LIE_WRONG_OWNER,"Generation I/O belongs to another thread");
    lie_flow_state fs;
    if(lie_flow_snapshot(flow,&fs)!=LIE_FLOW_OK || fs.end!=LIE_FLOW_ACTIVE || fs.published_tokens || fs.queued || fs.in_flight || fs.borrowed || fs.chunk_bytes<sizeof(lie_generator_token))return fail(e,LIE_INVALID,"Generation requires an empty compatible output flow");
    size_t sampler_bytes;lie_status r=lie_sampler_plan(x->vocab,&o->sampling,&sampler_bytes,e);if(r!=LIE_OK)return r;
    uint64_t own=sizeof(lie_generator)+(uint64_t)n*sizeof(*ids);
    if(own>SIZE_MAX || sampler_bytes>SIZE_MAX-(size_t)own)return fail(e,LIE_INVALID,"Generation storage size overflows");
    size_t total=(size_t)own+sampler_bytes;if(total>o->memory_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Generation exceeds host memory budget");
    lie_execution_state state;r=x->snapshot(x->context,&state,e);if(r!=LIE_OK)return r;
    if(state.phase!=LIE_EXECUTION_IDLE || state.position || state.rows)return fail(e,LIE_INVALID,"Generation requires an idle empty model session");
    lie_generator *g=calloc(1,(size_t)own);if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate generation input");
    r=lie_sampler_create(x->vocab,&o->sampling,sampler_bytes,&g->sampler,e);if(r!=LIE_OK) { free(g);return r; }
    if(x->sampling) {
        r=x->sampling(x->context,&o->sampling,&g->device_sampling,e);
        if(r!=LIE_OK || g->device_sampling>1) { lie_sampler_destroy(&g->sampler);free(g);return r!=LIE_OK?r:fail(e,LIE_BACKEND_FAILED,"Invalid execution sampling selection"); }
    }
    g->owner=pthread_self();g->execution=*x;g->options=*o;g->flow=flow;g->prompt=(int32_t*)(g+1);memcpy(g->prompt,ids,(size_t)n*sizeof(*ids));
    g->state=(lie_generator_state){.phase=LIE_GENERATOR_WAIT_CREDIT,.prompt_tokens=n,.pending_token=-1};*out=g;return LIE_OK;
}
lie_status lie_generator_create_window(const lie_execution *x,const lie_execution_prompt_window *w,const int32_t *ids,uint32_t n,const lie_generator_options *o,lie_flow *flow,lie_generator **out,lie_error *e) {
    if(!x || !w || w->abi_version!=LIE_EXECUTION_PROMPT_WINDOW_ABI || w->struct_bytes!=sizeof(*w) || w->context!=x->context || !w->begin || !w->read_wake)
        return fail(e,LIE_INVALID,"Invalid generation prompt-window provider");
    lie_status r=lie_generator_create(x,ids,n,o,flow,out,e);if(r==LIE_OK)(*out)->window=*w;
    return r;
}
lie_status lie_generator_create_admitted(const lie_execution *x,const lie_execution_prompt_window *w,const lie_execution_admission *a,
    const int32_t *ids,uint32_t n,const lie_generator_options *o,lie_flow *flow,lie_generator **out,lie_error *e) {
    if(!x || !a || a->abi_version!=LIE_EXECUTION_ADMISSION_ABI || a->struct_bytes!=sizeof(*a) || a->context!=x->context || !a->prepare)
        return fail(e,LIE_INVALID,"Invalid generation admission provider");
    lie_status r=w?lie_generator_create_window(x,w,ids,n,o,flow,out,e):lie_generator_create(x,ids,n,o,flow,out,e);
    if(r==LIE_OK)(*out)->admission=*a;
    return r;
}
static lie_status accepted(lie_generator *g,const lie_execution_state *s,lie_error *e) {
    if(s->phase!=LIE_EXECUTION_IDLE || s->rows || s->ticket!=g->ticket || s->position!=(uint64_t)g->state.position+g->rows)
        return broken(g,LIE_BACKEND_FAILED,e,"Invalid accepted generation frontier");
    int final_prompt=g->prefill && g->state.prefilled+g->rows==g->state.prompt_tokens;
    int32_t token=g->resolved_token;g->committing=0;
    g->state.active=0;g->state.position+=g->rows;
    if(g->prefill) { g->state.prefilled+=g->rows;++g->state.prefill_windows; }
    else { ++g->state.decode_windows;g->state.pending_token=-1; }
    if(s->outcome!=LIE_OK)latch(g,s->outcome,&s->error);
    if(g->state.outcome!=LIE_OK)return finish_failed(g,e);
    if(g->prefill && !final_prompt) { g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK; }
    ++g->state.sampled_tokens;unsigned stop=0;
    for(uint32_t i=0;i<g->options.stop_count;++i)stop|=token==g->options.stop_ids[i];
    unsigned finish=stop || g->state.output_tokens+1==g->options.max_tokens;
    lie_generator_token output={token,g->state.position,g->state.output_tokens};if(!stop)memcpy(g->reservation.data,&output,sizeof(output));
    lie_flow_status f=lie_flow_commit(g->flow,g->reservation.ticket,stop?0:sizeof(output),stop?0:1,(int)finish);
    if(f!=LIE_FLOW_OK && f!=LIE_FLOW_CLOSED)return broken(g,LIE_BACKEND_FAILED,e,"Cannot publish generation output");
    g->state.reserved=0;g->flow_started=0;
    if(f==LIE_FLOW_CLOSED) {
        lie_flow_state fs;lie_flow_snapshot(g->flow,&fs);lie_error ce={0};fail(&ce,fs.end==LIE_FLOW_CANCELLED?LIE_CANCELLED:LIE_BACKEND_FAILED,"Output closed before generation publication");
        latch(g,fs.end==LIE_FLOW_CANCELLED?LIE_CANCELLED:LIE_BACKEND_FAILED,&ce);g->state.phase=LIE_GENERATOR_DONE;return LIE_OK;
    }
    if(!stop) { ++g->state.output_tokens;g->state.pending_token=token; }
    g->state.finish=stop?LIE_GENERATOR_STOP:finish?LIE_GENERATOR_LENGTH:LIE_GENERATOR_NONE;
    g->state.phase=finish?LIE_GENERATOR_DONE:LIE_GENERATOR_WAIT_CREDIT;return LIE_OK;
}
static lie_status completed(lie_generator *g,const lie_execution_state *s,lie_error *e) {
    lie_execution *x=&g->execution;lie_status r;int32_t token=-1;
    if(s->ticket!=g->ticket || s->position!=g->state.position || s->rows!=g->rows)return broken(g,LIE_BACKEND_FAILED,e,"Invalid completed generation frontier");
    if(s->outcome!=LIE_OK)latch(g,s->outcome,&s->error);
    if(g->state.outcome!=LIE_OK) {
        r=x->resolve(x->context,g->ticket,0,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
        g->state.active=0;return finish_failed(g,e);
    }
    int final_prompt=g->prefill && g->state.prefilled+g->rows==g->state.prompt_tokens;
    if(!g->prefill || final_prompt) {
        lie_execution_logits logits;r=x->logits(x->context,g->ticket,&logits,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
        if(g->device_sampling) {
            if(logits.format!=LIE_LOGITS_TOKEN || logits.count!=1 || !logits.data || (uintptr_t)logits.data%_Alignof(int32_t))return broken(g,LIE_BACKEND_FAILED,e,"Invalid execution token loan");
            memcpy(&token,logits.data,sizeof(token));
            if(token<0 || (uint32_t)token>=x->vocab)return broken(g,LIE_BACKEND_FAILED,e,"Execution sampled an invalid token");
        } else {
            if(logits.count!=x->vocab || (logits.format!=LIE_LOGITS_BF16 && logits.format!=LIE_LOGITS_F32))return broken(g,LIE_BACKEND_FAILED,e,"Invalid generation logits format");
            uint64_t position=(uint64_t)s->position+s->rows;
            r=logits.format==LIE_LOGITS_BF16?lie_sampler_bf16(g->sampler,logits.data,logits.count,position,&token,e):lie_sampler_f32(g->sampler,logits.data,logits.count,position,&token,e);
            if(r!=LIE_OK)return broken(g,r,e,NULL);
        }
    }
    r=x->resolve(x->context,g->ticket,1,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
    g->committing=1;g->resolved_token=token;
    lie_execution_state st;r=x->snapshot(x->context,&st,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
    if(st.phase==LIE_EXECUTION_IDLE)return accepted(g,&st,e);
    if(st.ticket!=g->ticket || st.position!=g->state.position || st.rows!=g->rows ||
       (st.phase!=LIE_EXECUTION_RUNNABLE && st.phase!=LIE_EXECUTION_WAIT_IO && st.phase!=LIE_EXECUTION_WAIT_DEVICE))
        return broken(g,LIE_BACKEND_FAILED,e,"Invalid generation acceptance submission");
    g->state.phase=phase(st.phase);return LIE_OK;
}
lie_status lie_generator_advance(lie_generator *g,lie_error *e) {
    lie_status r=owner(g,e);if(r!=LIE_OK)return r;if(g->state.phase==LIE_GENERATOR_DONE)return LIE_OK;
    if(lie_flow_drain(g->flow,LIE_FLOW_WORK_READY)!=LIE_FLOW_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot drain generation demand notification");
    lie_execution *x=&g->execution;
    if(g->draining) {
        uint32_t done=0;lie_execution_phase wait=LIE_EXECUTION_RUNNABLE;r=x->retire(x->context,&done,&wait,e);
        if(r!=LIE_OK) { g->state.phase=LIE_GENERATOR_RETAINED;return r; }
        if(done>1) { g->state.phase=LIE_GENERATOR_RETAINED;return fail(e,LIE_BACKEND_FAILED,"Invalid generation retirement result"); }
        if(done) { g->draining=0;g->state.active=0;return finish_failed(g,e); }
        if(wait!=LIE_EXECUTION_RUNNABLE && wait!=LIE_EXECUTION_WAIT_IO && wait!=LIE_EXECUTION_WAIT_DEVICE) { g->state.phase=LIE_GENERATOR_RETAINED;return fail(e,LIE_BACKEND_FAILED,"Invalid generation retirement phase"); }
        g->state.phase=phase(wait);return LIE_OK;
    }
    lie_flow_state fs;if(lie_flow_snapshot(g->flow,&fs)!=LIE_FLOW_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot inspect generation output flow");
    if(fs.end!=LIE_FLOW_ACTIVE) {
        lie_error ce={0};lie_status status=fs.end==LIE_FLOW_CANCELLED?LIE_CANCELLED:LIE_BACKEND_FAILED;fail(&ce,status,"Generation output flow terminated");latch(g,status,&ce);
        if(!g->state.active) {
            if(g->admitted) { g->draining=1;g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK; }
            return finish_failed(g,e);
        }
        if(!g->cancelled) { r=x->cancel(x->context,g->ticket,e);if(r!=LIE_OK)return broken(g,r,e,NULL);g->cancelled=1; }
    }
    if(g->state.active) {
        lie_execution_state s;r=x->snapshot(x->context,&s,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
        if(g->committing && s.phase==LIE_EXECUTION_IDLE)return accepted(g,&s,e);
        if(!g->committing && s.phase==LIE_EXECUTION_READY)return completed(g,&s,e);
        if(s.ticket!=g->ticket || s.position!=g->state.position || s.rows!=g->rows || (s.phase!=LIE_EXECUTION_RUNNABLE && s.phase!=LIE_EXECUTION_WAIT_IO && s.phase!=LIE_EXECUTION_WAIT_DEVICE))return broken(g,LIE_BACKEND_FAILED,e,"Invalid active generation window");
        r=x->advance(x->context,g->ticket,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
        r=x->snapshot(x->context,&s,e);if(r!=LIE_OK)return broken(g,r,e,NULL);
        if(g->committing && s.phase==LIE_EXECUTION_IDLE)return accepted(g,&s,e);
        if(s.phase==LIE_EXECUTION_FAILED || s.phase==LIE_EXECUTION_RETIRED || s.phase==LIE_EXECUTION_IDLE)return broken(g,LIE_BACKEND_FAILED,e,"Generation execution failed before completion");
        g->state.phase=phase(s.phase);return LIE_OK;
    }
    if(!g->state.reserved) {
        lie_flow_status f=lie_flow_reserve(g->flow,1,&g->reservation);
        if(f==LIE_FLOW_WOULD_BLOCK) { g->state.phase=LIE_GENERATOR_WAIT_CREDIT;return LIE_OK; }
        if(f==LIE_FLOW_CLOSED) { g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK; }
        if(f!=LIE_FLOW_OK)return broken(g,LIE_BACKEND_FAILED,e,"Cannot reserve generation output");
        g->state.reserved=1;
    }
    if(g->admission.prepare && !g->admitted) {
        r=g->admission.prepare(x->context,g->state.prompt_tokens,g->options.max_tokens,e);
        if(r!=LIE_OK)return broken(g,r,e,NULL);
        g->admitted=1;
    }
    g->prefill=g->state.prefilled<g->state.prompt_tokens;g->rows=g->prefill?g->state.prompt_tokens-g->state.prefilled:1;if(g->rows>x->max_rows)g->rows=x->max_rows;
    const int32_t *ids=g->prefill?g->prompt+g->state.prefilled:&g->state.pending_token;
    uint32_t mode=g->prefill?LIE_EXECUTION_PREFILL:LIE_EXECUTION_DECODE;
    if(g->prefill && !g->options.keep_prefill_logits && g->state.prefilled+g->rows<g->state.prompt_tokens)mode=LIE_EXECUTION_PREFILL_STATE;
    /* Resource admission may allocate or synchronize. Keep cancellation able
     * to win the flow dispatch gate until that preparation has completed. */
    if(!g->flow_started) {
        lie_flow_status gate=lie_flow_begin(g->flow,g->reservation.ticket);
        if(gate==LIE_FLOW_CLOSED) { g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK; }
        if(gate!=LIE_FLOW_OK)return broken(g,LIE_BACKEND_FAILED,e,"Cannot begin reserved generation dispatch");
        g->flow_started=1;
    }
    uint32_t accepted=0;uint64_t ticket=0;
    if(g->window.begin) {
        uint32_t at=g->state.prefilled+g->rows;
        uint32_t next=g->prefill?g->state.prompt_tokens-at:0;if(next>x->max_rows)next=x->max_rows;
        r=g->window.begin(x->context,ids,g->rows,mode,next?g->prompt+at:NULL,next,&ticket,&accepted,e);
    } else r=x->begin(x->context,ids,g->rows,mode,&ticket,&accepted,e);
    if(r!=LIE_OK)return broken(g,r,e,NULL);
    if(!accepted) { if(!x->io)return broken(g,LIE_BACKEND_FAILED,e,"Generation retry has no I/O notifier");g->state.phase=LIE_GENERATOR_WAIT_IO;return LIE_OK; }
    if(accepted!=1 || !ticket || ticket<=g->ticket)return broken(g,LIE_BACKEND_FAILED,e,"Invalid generation submission ticket");
    g->ticket=ticket;g->cancelled=0;g->state.active=1;g->state.phase=LIE_GENERATOR_RUNNABLE;return LIE_OK;
}
lie_status lie_generator_snapshot(lie_generator *g,lie_generator_state *out,lie_error *e) { lie_status r=owner(g,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing generator snapshot");*out=g->state;return LIE_OK; }
lie_io *lie_generator_io(const lie_generator *g) { return g?g->execution.io:NULL; }
lie_wake *lie_generator_read_wake(const lie_generator *g) { return g?g->window.read_wake:NULL; }
int lie_generator_fd(const lie_generator *g,unsigned kind) {
    if(!g)return -1;
    if(kind==0)return lie_flow_fd(g->flow,LIE_FLOW_WORK_READY);
    if(kind==3)return g->state.phase==LIE_GENERATOR_WAIT_IO?(g->window.read_wake?lie_wake_fd(g->window.read_wake,LIE_WAKE_NOTICE):lie_io_fd(g->execution.io)):-1;
    return (kind==1 || kind==2) && g->state.phase==LIE_GENERATOR_WAIT_DEVICE?g->execution.fd(g->execution.context,kind-1):-1;
}
lie_status lie_generator_close(lie_generator **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing generator destination");
    lie_generator *g=*handle;if(!g)return LIE_OK;lie_status r=owner(g,e);if(r!=LIE_OK)return r;
    if(g->state.phase!=LIE_GENERATOR_DONE || g->state.active || g->state.reserved)return fail(e,LIE_INVALID,"Generator still owns active work");
    lie_sampler_destroy(&g->sampler);free(g);*handle=NULL;return LIE_OK;
}
