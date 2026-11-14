/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/inference.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool lie_job_cache_metadata(lie_job *j,lie_cache_metadata *out){
    if(!j||!out)return false;
    pthread_mutex_lock(&j->gate);bool ok=lie_cache_metadata_copy(out,&j->restored_metadata);pthread_mutex_unlock(&j->gate);return ok;
}
bool lie_core_cache_append_text(lie_job *j,const char *text,size_t n){
    if(n>LIE_CACHE_TEXT_MAX-j->rendered_bytes)return false;
    size_t want=j->rendered_bytes+n+1;
    if(want>j->rendered_capacity){size_t cap=j->rendered_capacity?j->rendered_capacity:4096;
        while(cap<want)cap*=2;
        if(cap>LIE_CACHE_TEXT_MAX+1)cap=LIE_CACHE_TEXT_MAX+1;
        char *p=realloc(j->rendered,cap);if(!p)return false;j->rendered=p;j->rendered_capacity=cap;}
    if(n)memcpy(j->rendered+j->rendered_bytes,text,n);
    j->rendered_bytes+=n;j->rendered[j->rendered_bytes]=0;return true;
}
bool lie_core_cache_render_prompt(lie_core *w,lie_job *j){
    j->text_offsets=calloc((size_t)w->options.context+1,sizeof(*j->text_offsets));
    if(!j->text_offsets)return false;
    for(size_t k=0;k<j->tokens;++k){char piece[LIE_CORE_TOKEN_BYTES];size_t n=0;lie_error e={0};
        lie_status rc=lie_model_token_text(w->model,j->prompt[k],piece,sizeof(piece),&n,&e);
        if(rc!=LIE_OK||n>sizeof(piece)||!lie_core_cache_append_text(j,piece,n)){
            free(j->text_offsets);j->text_offsets=NULL;
            free(j->rendered);j->rendered=NULL;j->rendered_bytes=j->rendered_capacity=0;return false;}
        j->text_offsets[k+1]=j->rendered_bytes;
    }
    return true;
}
/* Core policies choose a live capture frontier, never rewind recurrent state.
 */
void lie_core_cache_checkpoint_targets(lie_core *w,lie_job *j){
    const lie_cache_policy *p=&w->options.cache_policy;
    j->prompt_cache_frontier=0;
    if(j->explicit_checkpoint||(!w->options.prefix_cache_bytes&&!w->store)){j->checkpoint=j->next_continued=0;return;}
    if(!p->enabled){j->checkpoint=j->tokens>=j->prefill.chunk_tokens?j->tokens-j->tokens%j->prefill.chunk_tokens:j->tokens;return;}
    size_t anchor=0;
    uint32_t n=(uint32_t)j->tokens;
    j->prompt_cache_frontier=j->tokens;
    if(!j->request.image_count&&!j->request.cache.text_bytes&&
       (j->request.kind==LIE_INPUT_TEXT||j->request.kind==LIE_INPUT_MESSAGES)){
        /* A following turn can retokenize the generation suffix. Prefer the
         * configured earlier checkpoint only when ordinary prefill reaches
         * that frontier. Do not invent an unaligned cut: changing numerical
         * batch boundaries can change model state even with identical tokens.
         * Below the minimum aligned frontier, preserve the complete prompt. */
        j->prompt_cache_frontier=lie_cache_store_len(p,n);
    }
    if(!j->fed&&!j->request.image_count&&lie_cache_cold_checkpoint(p,n,0)&&
       j->request.kind==LIE_INPUT_MESSAGES){lie_error error={0};
        if(lie_model_chat_anchor(w->model,j->prompt,j->tokens,&anchor,&error)!=LIE_OK)anchor=0;
    }
    j->checkpoint=!j->fed&&!j->request.image_count?lie_cache_cold_checkpoint(p,n,anchor):0;
    uint32_t interval=lie_cache_continued_step(p);
    j->next_continued=interval?((j->position/interval)+1)*(size_t)interval:0;
}
const char *lie_core_cache_lookup_text(lie_job *j,size_t *bytes){
    *bytes=j->request.cache.text_bytes?j->request.cache.text_bytes:j->rendered_bytes;
    return j->request.cache.text_bytes?j->request.cache.text:j->rendered;
}
static bool cache_text_matches(const lie_job *j,const lie_state *state,
                               const lie_cache_metadata *m){
    const lie_state_layout *l=lie_state_description(state);
    size_t key_bytes=j->request.cache.text_bytes?j->request.cache.text_bytes:j->rendered_bytes;
    const char *key=j->request.cache.text_bytes?j->request.cache.text:j->rendered;
    if(!j->text_lookup||!m->text_bytes||m->text_bytes>key_bytes||
       (m->flags&6u)!=(j->request.cache.flags&6u)||
       !j->text_complete||!j->text_offsets||key_bytes!=j->rendered_bytes||
       l->token_count>j->tokens)return false;
    return !memcmp(m->text,key,m->text_bytes)&&
           !memcmp(key,j->rendered,key_bytes)&&
           j->text_offsets[l->token_count]==m->text_bytes&&
           !memcmp(lie_state_tokens(state),j->prompt,l->token_count*sizeof(*j->prompt));
}
size_t lie_core_cache_steering_restore_limit(const lie_job *j){
    uint64_t boundary=lie_core_steering_boundary(j);
    return boundary<j->tokens?(size_t)boundary:j->tokens;
}
lie_status lie_core_cache_step(lie_core *w,lie_job *j,bool restore,lie_cache_reason reason,lie_error *error) {
    if(!restore){lie_status checked=lie_core_steering_refresh(j,error);if(checked!=LIE_OK)return checked;}
    size_t frontier=restore?j->tokens:j->position;
    int32_t *owned=NULL;const int32_t *tokens=j->prompt;
    if(!restore&&frontier>j->tokens){
        if(frontier-j->tokens>j->info.output_tokens)return LIE_INVALID;
        owned=malloc(frontier*sizeof(*owned));if(!owned)return LIE_OK;
        memcpy(owned,j->prompt,j->tokens*sizeof(*owned));memcpy(owned+j->tokens,j->output_ids,(frontier-j->tokens)*sizeof(*owned));tokens=owned;
    }
    lie_cache_metadata metadata={.reason=reason,.flags=j->request.cache.flags&~6u,.trailer=j->request.cache.trailer,.trailer_bytes=j->request.cache.trailer_bytes};
    if(j->text_complete&&j->text_offsets&&frontier<=w->options.context){metadata.text=j->rendered;metadata.text_bytes=j->text_offsets[frontier];}
    if(frontier==j->tokens&&j->request.cache.text_bytes){metadata.text=j->request.cache.text;metadata.text_bytes=j->request.cache.text_bytes;metadata.flags=j->request.cache.flags;}
    size_t keep=w->options.cache_policy.enabled&&frontier>j->prompt_cache_frontier?
        j->prompt_cache_frontier:0;
    uint32_t keep_flags=j->request.cache.flags;
    if(j->prompt_cache_frontier<j->tokens)keep_flags&=~6u;
    size_t complete=keep&&keep<j->tokens&&frontier>j->tokens?j->tokens:0;
    uint32_t complete_flags=j->request.cache.text_bytes?j->request.cache.flags:
        j->request.cache.flags&~6u;
    pthread_mutex_lock(&w->gate);
    w->dispatch=j;j->executing=true;
    w->info.executor_phase=restore?LIE_EXECUTOR_RESTORE:LIE_EXECUTOR_CAPTURE;
    lie_worker_trace_job_locked(w,j,restore?LIE_TRACE_RESTORE_BEGIN:LIE_TRACE_CAPTURE_BEGIN,
                       LIE_OK,j->position,0,0,true);
    pthread_mutex_unlock(&w->gate);
    uint64_t start=0,end=0;bool a=lie_worker_clock_ns(&start);unsigned reused=0;
    lie_status rc=restore?lie_prefix_cache_restore_scope(&w->cache,j->sequence,j->prompt,lie_core_cache_steering_restore_limit(j),w->options.cache_policy.enabled?1:j->prefill.chunk_tokens,j->request.cache.flags,j->cache_scope,&reused,error):
        lie_prefix_cache_capture_anchors_scope(&w->cache,j->sequence,tokens,frontier,w->options.cache_policy.enabled?&metadata:NULL,
                                        keep,keep_flags,complete,complete_flags,j->cache_scope,error);
    if(!restore&&rc==LIE_OK&&w->store){
        lie_state *state=lie_prefix_cache_find_scope(&w->cache,tokens,frontier,j->cache_scope),*temporary=NULL;
        if(!state){lie_state_layout layout;uint64_t bytes=0;
            rc=lie_state_plan(j->sequence,&layout,&bytes,error);
            if(rc==LIE_OK&&layout.token_count!=frontier){rc=LIE_BACKEND_FAILED;snprintf(error->message,sizeof(error->message),"SSD capture token frontier mismatch");}
            if(rc==LIE_OK&&lie_store_can_write(w->store,bytes)){
                rc=lie_state_capture(j->sequence,&layout,w->options.ssd.staging_bytes,&temporary,error);
                if(rc==LIE_RESOURCE_LIMIT)rc=LIE_OK;
                if(temporary&&(!lie_state_scope_equal(temporary,j->cache_scope)||memcmp(lie_state_tokens(temporary),tokens,frontier*sizeof(*tokens)))){
                    lie_state_destroy(&temporary);rc=LIE_BACKEND_FAILED;snprintf(error->message,sizeof(error->message),"SSD capture token contents mismatch");}
                if(temporary)(void)lie_state_compress(&temporary,w->options.ssd.staging_bytes);
                state=temporary;
            }
        }
        if(state)(void)lie_store_write_anchors(w->store,state,&metadata,
                                             keep,keep_flags,complete,complete_flags);
        lie_state_destroy(&temporary);
    }
    bool b=lie_worker_clock_ns(&end);
    pthread_mutex_lock(&j->gate);
    if(!a||!b||end<start)j->info.timing_valid=false;
    else if(restore)j->info.cache_restore_ns=end-start;
    else j->info.cache_capture_ns+=end-start;
    if(restore&&rc==LIE_OK){j->fed=reused;j->position=reused;j->info.cached_tokens=reused;
        uint32_t interval=lie_cache_continued_step(&w->options.cache_policy);
        j->next_continued=interval?((reused/interval)+1)*(size_t)interval:0;
        lie_state *state=lie_prefix_cache_find_scope(&w->cache,j->prompt,reused,j->cache_scope);
        const lie_cache_metadata *m=lie_prefix_cache_record(&w->cache,state);
        if(m){lie_cache_metadata_clear(&j->restored_metadata);(void)lie_cache_metadata_copy(&j->restored_metadata,m);}
    }
    pthread_mutex_unlock(&j->gate);
    bool restored=restore&&rc==LIE_OK;
    if(restored)rc=lie_core_steering_refresh(j,error);
    pthread_mutex_lock(&w->gate);
    w->info.cache=w->cache.info;w->info.executor_phase=LIE_EXECUTOR_IDLE;
    if(restored)lie_throughput_cache(&w->throughput,reused);
    if(w->diagnostics.enabled){
        bool valid=a&&b&&end>=start;
        lie_throughput_record(restore?&w->diagnostics.restore:&w->diagnostics.capture,
            restore&&rc==LIE_OK?reused:0,valid?end-start:0,valid,rc!=LIE_OK);
        if(!valid)w->diagnostics.valid=false;
    }
    lie_worker_trace_job_locked(w,j,restore?LIE_TRACE_RESTORE_END:LIE_TRACE_CAPTURE_END,
                      rc,j->position,restore?reused:0,a&&b&&end>=start?end-start:0,
                      a&&b&&end>=start);
    j->executing=false;w->dispatch=NULL;
    pthread_mutex_unlock(&w->gate);
    if(!restore&&rc==LIE_OK)j->last_capture=frontier;
    free(owned);return rc;
}
bool lie_core_ssd_collect(lie_core *w){
    lie_store_result result={0};if(!lie_store_take(w->store,&result))return false;
    lie_job *j=NULL;
    if(result.read){pthread_mutex_lock(&w->gate);
        for(unsigned i=0;i<LIE_CORE_JOBS;++i)if(w->jobs[i]&&w->jobs[i]->ssd_ticket==result.ticket){j=w->jobs[i];break;}
        pthread_mutex_unlock(&w->gate);
    }
    if(j){j->ssd_ticket=0;j->ssd_checked=true;
        pthread_mutex_lock(&j->gate);j->info.ssd_read_ns=result.read_ns;pthread_mutex_unlock(&j->gate);
    }
    if(j&&result.state&&!atomic_load(&j->cancel)&&!atomic_load(&w->stop)){
        lie_core_info info;lie_core_snapshot(w,&info);lie_error error={0};lie_state_layout expected;
        const lie_state_layout *layout=lie_state_description(result.state);
        /* Complete file validation precedes this model geometry check. Both
         * are nonmutating; only a compatible admitted upload is fatal on error. */
        /* A text hit cannot change the prepared physical prompt. Verify
         * identity and steering bounds before describing or uploading state. */
        bool text_ok=lie_state_scope_equal(result.state,j->cache_scope)&&
            layout->token_count<=lie_core_cache_steering_restore_limit(j)&&
            !memcmp(lie_state_tokens(result.state),j->prompt,layout->token_count*sizeof(*j->prompt))&&
            (!j->text_lookup||cache_text_matches(j,result.state,&result.metadata));
        lie_status rc=info.state==LIE_READY&&text_ok?lie_sequence_state_describe(j->sequence,layout,&expected,&error):LIE_INVALID;
        if(rc==LIE_OK&&lie_state_layout_equal(layout,&expected)){
            pthread_mutex_lock(&w->gate);w->dispatch=j;j->executing=true;w->info.executor_phase=LIE_EXECUTOR_RESTORE;pthread_mutex_unlock(&w->gate);
            uint64_t start=0,end=0;bool a=lie_worker_clock_ns(&start);rc=lie_state_restore(j->sequence,result.state,&error);bool b=lie_worker_clock_ns(&end);
            pthread_mutex_lock(&j->gate);
            if(!a||!b||end<start||end-start>UINT64_MAX-j->info.cache_restore_ns)j->info.timing_valid=false;
            else j->info.cache_restore_ns+=end-start;
            if(rc==LIE_OK){j->fed=j->position=layout->token_count;j->info.cached_tokens=layout->token_count;
                j->info.ssd_cached_tokens=layout->token_count;
                uint32_t interval=lie_cache_continued_step(&w->options.cache_policy);
                j->next_continued=interval?((j->position/interval)+1)*(size_t)interval:0;
                lie_cache_metadata_clear(&j->restored_metadata);(void)lie_cache_metadata_copy(&j->restored_metadata,&result.metadata);
                if(j->fed>=j->checkpoint)j->capture_checked=true;}
            pthread_mutex_unlock(&j->gate);
            bool restored=rc==LIE_OK;
            if(restored)rc=lie_core_steering_refresh(j,&error);
            pthread_mutex_lock(&w->gate);
            if(restored)lie_throughput_cache(&w->throughput,layout->token_count);
            if(w->diagnostics.enabled){bool valid=a&&b&&end>=start;
                lie_throughput_record(&w->diagnostics.restore,restored?layout->token_count:0,
                    valid?end-start:0,valid,rc!=LIE_OK);
                if(!valid)w->diagnostics.valid=false;}
            w->dispatch=NULL;j->executing=false;w->info.executor_phase=LIE_EXECUTOR_IDLE;pthread_mutex_unlock(&w->gate);
            if(rc==LIE_OK){lie_prefix_cache_insert(&w->cache,result.state);
                (void)lie_prefix_cache_metadata(&w->cache,result.state,&result.metadata);}
            else if(rc!=LIE_CANCELLED)lie_worker_poison(w,&error);
        }else if(rc!=LIE_OK&&rc!=LIE_INVALID&&rc!=LIE_UNSUPPORTED&&rc!=LIE_CANCELLED)lie_worker_poison(w,&error);
    }
    lie_store_result_release(w->store,&result);return true;
}
/* Mutate only the independently owned admission arena. Remove an entire old
 * turn so function results cannot outlive the corresponding assistant calls. */
