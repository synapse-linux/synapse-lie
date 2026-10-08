/* SPDX-License-Identifier: MIT */
/* Client policy over the complete shared C17 serial engine. No model kernel,
 * State commit, draft policy, cache algorithm or inference worker lives here. */
typedef struct {
    const struct bench_options *options;
    lie_cuda_qwen_serial_engine *engine;
    lie_cuda_completion *completion;
    lie_cuda_memory *memory;
    uint32_t stream_pinned,result_borrowed,aborted,count,position;
    void *stream;
    int32_t *outputs,*committed;
    const int32_t *marker_openers,*marker_assistant;
    uint32_t *keeps,*widths,opener_count,assistant_count;
    uint64_t *times,start,deadline,setup_ns,end_ns,retirement_ns;
    lie_cuda_qwen_serial_request_result result;
    lie_grammar_compiler *compiler;
    lie_grammar *grammar;
    lie_grammar_request *fields;
    lie_grammar_spec typed_spec;
    const lie_grammar_spec *spec;
    const char *field;
    char *spec_text,*tokenizer;
    size_t spec_bytes,tokenizer_bytes;
    lie_probabilities *probabilities;
    lie_probability_row *probability_rows;
    int64_t *top_ids;
    float *top_values;
    uint32_t top_capacity,probability_count;
} lie_serial_bench;
static lie_status serial_error(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status serial_client_storage(const struct bench_options *o,const lie_qwen_mlx_config *c,uint64_t *out,lie_error *e) {
    uint64_t bytes=sizeof(lie_serial_bench)+(uint64_t)o->outputs*24+64;
    uint32_t top=o->logprob_top<c->vocab?o->logprob_top:c->vocab;
    if(!add(&bytes,((uint64_t)o->marker_opener_count+o->marker_assistant_count)*4) ||
       !add(&bytes,lie_cuda_completion_storage()) || !add(&bytes,lie_wake_storage()) ||
       (o->logprobs && !add(&bytes,(uint64_t)o->outputs*(sizeof(lie_probability_row)+(uint64_t)top*12))) || bytes>SIZE_MAX)
        return serial_error(e,LIE_RESOURCE_LIMIT,"Original serial client report storage exceeds HOST addressability");
    *out=bytes;return LIE_OK;
}
static lie_status serial_emit(void *arg,const int32_t *tokens,uint32_t count,uint32_t *halt,lie_error *e) {
    lie_serial_bench *b=arg;uint64_t at=now_ns();
    if(!at || at<b->start || !count || b->count>b->options->outputs || count>b->options->outputs-b->count)
        return serial_error(e,LIE_BACKEND_FAILED,"Original serial benchmark callback exceeded admitted output or clock bounds");
    for(uint32_t i=0;i<count;++i) {b->outputs[b->count+i]=tokens[i];b->times[b->count+i]=at-b->start;}
    b->count+=count;*halt=interrupted || at>=b->deadline;return LIE_OK;
}
static lie_status serial_wait(lie_serial_bench *b,lie_wake *notice,const lie_cuda_qwen_serial_engine_status *s,lie_error *e) {
    /* Future read-ahead can remain live while compute is RUNNABLE. Only actual
     * PLE dependency, stage deadline or consumer frontier parks the reactor. */
    if(!s->poll_required && !s->io_waiting && !s->completion_pending)return LIE_OK;
    struct pollfd fds[4];nfds_t count=0;
    for(uint32_t io=0;io<2;++io)for(uint32_t kind=0;kind<2;++kind) {
        int fd=lie_cuda_qwen_serial_engine_fd(b->engine,io,kind);if(fd>=0)fds[count++]=(struct pollfd){fd,POLLIN,0};
    }
    if(wait_for(fds,count,s->poll_required?1:10)<0)return serial_error(e,LIE_BACKEND_FAILED,"Original serial benchmark reactor wait failed");
    lie_wake_events events;return lie_wake_drain(notice,&events,e);
}
static lie_status serial_drive(lie_serial_bench *b,lie_wake *notice,uint32_t startup,lie_error *e) {
    for(;;) {
        uint64_t at=now_ns();if(!at)return serial_error(e,LIE_BACKEND_FAILED,"Original serial benchmark clock is unavailable");
        if(interrupted || at>=b->deadline)return LIE_CANCELLED;
        lie_status r=lie_cuda_qwen_serial_engine_step(b->engine,e);if(r!=LIE_OK)return r;
        lie_cuda_qwen_serial_engine_status s;r=lie_cuda_qwen_serial_engine_snapshot(b->engine,&s,e);if(r!=LIE_OK)return r;
        if(s.phase==LIE_QENGINE_FAILED || (!startup && s.reply.phase==LIE_QREQ_FAILED))return serial_error(e,LIE_BACKEND_FAILED,"Original serial benchmark retained a failed engine/request");
        if(startup?s.phase==LIE_QENGINE_READY:s.reply.phase==LIE_QREQ_DONE)return LIE_OK;
        r=serial_wait(b,notice,&s,e);if(r!=LIE_OK)return r;
    }
}
static lie_status serial_grammar_setup(lie_serial_bench *b,const lie_qwen_mlx_config *c,lie_error *e) {
    const struct bench_options *o=b->options;if(!o->grammar_enabled)return LIE_OK;
    size_t limit=o->budget<SIZE_MAX?(size_t)o->budget:SIZE_MAX;if(limit>(UINT64_C(64)<<20))limit=UINT64_C(64)<<20;
    lie_status r;
    if(o->grammar_fields_file) {
        size_t body_limit=limit;if(body_limit>(UINT64_C(16)<<20))body_limit=UINT64_C(16)<<20;
        r=original_grammar_read(o->grammar_fields_file,body_limit,&b->spec_text,&b->spec_bytes,e);if(r!=LIE_OK)return r;
        lie_grammar_request_options p={1,sizeof(p),65535,256,b->spec_bytes,UINT64_C(16)<<20,4300,(size_t)o->budget,UINT64_C(4)<<20};
        r=lie_grammar_request_parse(&p,b->spec_text,b->spec_bytes,&b->fields,e);if(r!=LIE_OK)return r;
        r=lie_grammar_request_get(b->fields,&b->spec,&b->field,e);if(r!=LIE_OK)return r;
        free(b->spec_text);b->spec_text=NULL;b->spec_bytes=0;
    } else {
        if(o->grammar_kind) {size_t maximum=limit;if(maximum>(UINT64_C(16)<<20))maximum=UINT64_C(16)<<20;
            r=original_grammar_read(o->grammar_spec_file,maximum,&b->spec_text,&b->spec_bytes,e);if(r!=LIE_OK)return r;}
        b->typed_spec=(lie_grammar_spec){(lie_grammar_kind)o->grammar_kind,b->spec_text,b->spec_bytes};b->spec=&b->typed_spec;b->field="typed-spec";
    }
    if(!b->spec)return LIE_OK;
    if(!o->grammar_tokenizer_info || !*o->grammar_tokenizer_info)return serial_error(e,LIE_INVALID,"Original structured reply requires its TokenizerInfo artifact");
    r=original_grammar_read(o->grammar_tokenizer_info,limit,&b->tokenizer,&b->tokenizer_bytes,e);if(r!=LIE_OK)return r;
    lie_grammar_compiler_options p={1,sizeof(p),c->vocab,b->tokenizer,b->tokenizer_bytes,UINT64_C(16)<<20,(size_t)o->budget};
    r=lie_grammar_compiler_create(&p,&b->compiler,e);if(r!=LIE_OK)return r;
    int32_t stops[sizeof(c->eos)/sizeof(c->eos[0])];
    if(c->eos_count>sizeof(stops)/sizeof(stops[0]))return serial_error(e,LIE_INVALID,"Original checkpoint stop table exceeds serial compiler admission");
    for(uint32_t i=0;i<c->eos_count;++i)stops[i]=(int32_t)c->eos[i];
    r=lie_grammar_compiler_stops(b->compiler,stops,c->eos_count,e);if(r!=LIE_OK)return r;
    r=lie_grammar_compiler_validate_spec(b->compiler,b->spec,e);if(r!=LIE_OK)return r;
    free(b->tokenizer);b->tokenizer=NULL;b->tokenizer_bytes=0;return LIE_OK;
}
static lie_status serial_client_create(const struct bench_options *o,const struct bench_plan *p,lie_cuda_qwen_weights *w,
    lie_cuda_memory *memory,lie_io *io,lie_qwen_ple_pipeline *pipeline,lie_wake *notice,lie_serial_bench **out,lie_error *e) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(w));
    lie_serial_bench *b=calloc(1,sizeof(*b));if(!b)return LIE_RESOURCE_LIMIT;*out=b;b->options=o;b->memory=memory;
    b->outputs=calloc(o->outputs,4);b->times=calloc(o->outputs,8);b->committed=calloc((size_t)o->outputs+16,4);
    b->keeps=calloc(o->outputs,4);b->widths=calloc(o->outputs,4);
    if(!b->outputs || !b->times || !b->committed || !b->keeps || !b->widths)return LIE_RESOURCE_LIMIT;
    b->marker_openers=o->marker_openers_ids;b->opener_count=o->marker_opener_count;
    b->marker_assistant=o->marker_assistant_ids;b->assistant_count=o->marker_assistant_count;
    lie_status r=serial_grammar_setup(b,c,e);if(r!=LIE_OK)return r;
    if(o->logprobs) {
        b->top_capacity=o->logprob_top<c->vocab?o->logprob_top:c->vocab;
        uint64_t bytes=(uint64_t)o->outputs*(sizeof(lie_probability_row)+(uint64_t)b->top_capacity*12);
        if(bytes>SIZE_MAX || bytes>o->budget)return serial_error(e,LIE_RESOURCE_LIMIT,"Original serial report probabilities exceed admitted metadata ceiling");
        b->probability_rows=calloc(o->outputs,sizeof(*b->probability_rows));
        if(b->top_capacity) {b->top_ids=calloc((size_t)o->outputs*b->top_capacity,8);b->top_values=calloc((size_t)o->outputs*b->top_capacity,4);}
        if(!b->probability_rows || (b->top_capacity && (!b->top_ids || !b->top_values)))return LIE_RESOURCE_LIMIT;
    }
    r=lie_cuda_memory_pin(memory,&b->stream,e);if(r!=LIE_OK)return r;b->stream_pinned=1;
    lie_wake_options wake={10,lie_wake_storage()+lie_cuda_completion_storage()};
    r=lie_cuda_completion_create(b->stream,&wake,&b->completion,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_serial_engine_options options=p->serial;
#ifdef LIE_CUDA_NATIVE_WEIGHT_LOADING
    uint64_t page_budget=p->capacity_receipt.budget_bytes,page_estimate=p->capacity_receipt.total_bytes_estimate;
#else
    uint64_t page_budget=o->budget,page_estimate=p->accounted-p->table_startup.total_bytes+p->table_startup.own_bytes;
#endif
    options.serial.resources.device_budget_bytes=options.serial.resources.pinned_budget_bytes=options.serial.resources.metadata_budget_bytes=page_budget;
    lie_cuda_qwen_serial_cache_markers markers={1,sizeof(markers),b->opener_count,b->assistant_count,b->marker_openers,b->marker_assistant};
    r=lie_cuda_qwen_serial_engine_create_tables(w,memory,io,pipeline,b->completion,&options,
        o->marker_openers_file || o->marker_assistant_file?&markers:NULL,page_budget,
        page_estimate,&b->engine,e);if(r!=LIE_OK)return r;
    b->deadline=now_ns()+(uint64_t)o->timeout*UINT64_C(1000000000);return serial_drive(b,notice,1,e);
}
static int close_serial_bench(lie_serial_bench **out,lie_wake *notice,uint32_t failed,lie_error *e) {
    lie_serial_bench *b=*out;if(!b)return 0;uint64_t deadline=now_ns()+UINT64_C(10000000000);lie_status r;
    if(b->engine) {
        if(failed && !b->aborted) {
            do {r=lie_cuda_qwen_serial_engine_abort(b->engine,e);if(r==LIE_OK)break;
                if(r!=LIE_INVALID || now_ns()>=deadline)return 4;
                struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};(void)wait_for(&fd,1,10);
            } while(1);b->aborted=1;
        }
        if(b->result_borrowed) {r=lie_cuda_qwen_serial_engine_release(b->engine,e);if(r!=LIE_OK)return 4;b->result_borrowed=0;}
        do {r=lie_cuda_qwen_serial_engine_close(&b->engine,e);if(r==LIE_OK)break;
            if(r!=LIE_INVALID || now_ns()>=deadline)return 4;
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};(void)wait_for(&fd,1,10);
        } while(1);
    }
    if(lie_grammar_close(&b->grammar,e)!=LIE_OK || lie_probabilities_close(&b->probabilities,e)!=LIE_OK ||
       lie_grammar_compiler_close(&b->compiler,e)!=LIE_OK || lie_grammar_request_close(&b->fields,e)!=LIE_OK ||
       lie_cuda_completion_close(&b->completion,e)!=LIE_OK)return 4;
    if(b->stream_pinned) {if(lie_cuda_memory_unpin(b->memory,e)!=LIE_OK)return 4;b->stream_pinned=0;}
    free(b->outputs);free(b->times);free(b->committed);free(b->keeps);free(b->widths);
    free(b->spec_text);free(b->tokenizer);free(b->probability_rows);free(b->top_ids);free(b->top_values);free(b);*out=NULL;return 0;
}
static int run_serial_trial(const struct bench_options *o,const struct bench_plan *p,lie_cuda_qwen_weights *w,
    lie_io *io,lie_qwen_ple_pipeline *pipeline,lie_wake *notice,const int32_t *ids,uint32_t n,FILE *out,
    uint64_t load_ns,lie_cuda_memory *memory,lie_serial_bench **owner) {
    lie_error error={0};lie_status r;int status=0;uint64_t setup=now_ns();lie_serial_bench *b=*owner;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(w));
    if(!o->resident) {
        fputs("{\"event\":\"input\",\"ids\":[",out);for(uint32_t i=0;i<n;++i)fprintf(out,"%s%d",i?",":"",ids[i]);fputs("]}\n",out);
    }
#define SERIAL(call,label) do {r=(call);if(r!=LIE_OK){diagnostic(label,r,&error);status=r==LIE_CANCELLED?(interrupted?130:124):3;goto done;}} while(0)
    if(!b) {r=serial_client_create(o,p,w,memory,io,pipeline,notice,owner,&error);b=*owner;
        if(r!=LIE_OK){diagnostic("original serial engine startup",r,&error);status=r==LIE_CANCELLED?(interrupted?130:124):3;goto done;}}
    b->count=b->position=b->probability_count=0;b->start=b->setup_ns=b->end_ns=b->retirement_ns=0;b->result=(lie_cuda_qwen_serial_request_result){0};
    if(!o->prefix_reuse)SERIAL(lie_cuda_qwen_serial_engine_clear_prefixes(b->engine,&error),"original fresh-prefix client policy");
    if(b->spec) {lie_grammar_options g={1,sizeof(g),o->mtp_depth+1,o->grammar_think_end,(size_t)o->budget};
        SERIAL(lie_grammar_create(b->compiler,b->spec,&g,&b->grammar,&error),"original fresh reply constraint");}
    const lie_cuda_logprob_lse_bundle *lse=NULL;
#ifdef LIE_CUDA_LOGPROB_LSE_BUNDLE_AVAILABLE
    if(o->logprobs)lse=lie_cuda_logprob_lse_generated();
#endif
    if(o->logprobs) {
        if(!lse){status=3;snprintf(error.message,sizeof(error.message),"Original LSE build artifact is unavailable");diagnostic("original raw probabilities",LIE_UNSUPPORTED,&error);goto done;}
        lie_probabilities_options q={1,sizeof(q),o->logprob_top,c->vocab,o->outputs,n,(size_t)o->budget};
        SERIAL(lie_probabilities_create(&q,&b->probabilities,&error),"original reply probabilities");
    }
    b->start=now_ns();b->setup_ns=b->start-setup;b->deadline=b->start+(uint64_t)o->timeout*UINT64_C(1000000000);
    lie_cuda_qwen_serial_request_input input={.abi_version=1,.struct_bytes=sizeof(input),.rows=n,.stop_eos=!o->ignore_eos,.drafts=o->draft,
        .maximum_tokens=o->outputs,.tokens=ids,.sample={1,sizeof(lie_cuda_qwen_serial_sample_options),{o->sampling,0,1},b->grammar,b->probabilities,lse},
        .on_tokens=serial_emit,.userdata=b};
    SERIAL(lie_cuda_qwen_serial_engine_begin(b->engine,&input,&error),"original complete serial request");
    SERIAL(serial_drive(b,notice,0,&error),"original reactive serial inference");
    lie_cuda_qwen_serial_request_result v;SERIAL(lie_cuda_qwen_serial_engine_result_get(b->engine,&v,&error),"original serial completed result");b->result_borrowed=1;
    if(v.token_count!=b->count || !b->count || memcmp(v.tokens,b->outputs,(size_t)b->count*4) ||
       (!o->prefix_reuse && v.cached) || v.cached>=n || (v.has_decode && (v.decode.rounds>=o->outputs || v.decode.internal_token_count>o->outputs+16 || v.decode.committed_count>o->outputs+16)))
        {status=3;goto done;}
    b->result=v;b->result.tokens=b->outputs;
    if(v.has_decode) {
        memcpy(b->committed,v.decode.committed,(size_t)v.decode.committed_count*4);
        memcpy(b->widths,v.decode.widths,(size_t)v.decode.rounds*4);
        if(v.decode.keeps)memcpy(b->keeps,v.decode.keeps,(size_t)v.decode.rounds*4);
        b->result.decode.tokens=b->outputs;b->result.decode.committed=b->committed;b->result.decode.widths=b->widths;
        b->result.decode.keeps=v.decode.keeps?b->keeps:NULL;
    }
    lie_cuda_qwen_serial_engine_status snapshot;SERIAL(lie_cuda_qwen_serial_engine_snapshot(b->engine,&snapshot,&error),"original serial reply frontier");
    b->position=snapshot.reply.position;
    if(b->position!=n+(v.has_decode?v.decode.committed_count:0)){status=3;goto done;}
    if(b->probabilities) {
        const lie_probability_row *rows=NULL;SERIAL(lie_probabilities_emitted(b->probabilities,b->outputs,b->count,&rows,&error),"original emitted target probabilities");
        for(uint32_t i=0;i<b->count;++i) {
            if(rows[i].top_count>b->top_capacity){status=3;goto done;}b->probability_rows[i]=rows[i];
            int64_t *target=b->top_capacity?b->top_ids+(size_t)i*b->top_capacity:NULL;
            float *values=b->top_capacity?b->top_values+(size_t)i*b->top_capacity:NULL;
            if(rows[i].top_count) {memcpy(target,rows[i].top_ids,(size_t)rows[i].top_count*8);memcpy(values,rows[i].top_values,(size_t)rows[i].top_count*4);}
            b->probability_rows[i].top_ids=target;b->probability_rows[i].top_values=values;
        }
        b->probability_count=b->count;
    }
    b->end_ns=now_ns()-b->start;
    {uint64_t retirement=now_ns();SERIAL(lie_cuda_qwen_serial_engine_release(b->engine,&error),"original reply/profile release");b->result_borrowed=0;
        SERIAL(lie_grammar_close(&b->grammar,&error),"original reply constraint retirement");SERIAL(lie_probabilities_close(&b->probabilities,&error),"original collector retirement");b->retirement_ns=now_ns()-retirement;}
done:
    if(!b)return status?status:3;
    if(status && b->start)b->end_ns=now_ns()-b->start;
    const lie_cuda_qwen_serial_request_result *vout=&b->result;const lie_cuda_qwen_serial_decode_result *d=&vout->decode;
    uint32_t finish=b->count==o->outputs?2:1;
    fprintf(out,"{\"event\":\"run\",\"status\":%d,\"mode\":\"%s\",\"gdn_flow\":\"serial\",\"sampling_backend\":\"device\",\"prefill_logits\":\"last\",\"prefill_schedule\":\"original-serial\",\"sampling_position\":\"absolute-state-position\",\"prefetch_schedule\":\"original-selected-prompt\",\"graphs\":%s,\"prefix_cache\":\"%s\",\"seed\":%"PRIu64",\"temperature\":%.17g,\"top_k\":%u,\"top_p\":%.17g,\"ignore_eos\":%s,\"load_ns\":%"PRIu64",\"setup_ns\":%"PRIu64",\"generation_ns\":%"PRIu64",\"retirement_ns\":%"PRIu64"}\n",status,o->draft?"mtp":"ar",o->graphs?"true":"false",o->prefix_reuse?"reuse":"fresh",o->sampling.seed,o->sampling.temperature,o->sampling.top_k,o->sampling.top_p,o->ignore_eos?"true":"false",load_ns,b->setup_ns,b->end_ns,b->retirement_ns);
    uint64_t first=b->count?b->times[0]:0,last=b->count?b->times[b->count-1]:0;
    fprintf(out,"{\"event\":\"request\",\"request\":0,\"prompt_tokens\":%u,\"cached_tokens\":%u,\"outputs\":%u,\"position\":%u,\"finish\":%u,\"outcome\":%u,\"decode_windows\":%u,\"has_decode\":%s,\"request_drafts\":%s,\"committed_count\":%u,\"internal_token_count\":%u,\"source_pending\":%s,\"drafted\":%"PRIu64",\"accepted\":%"PRIu64",\"original_stats\":{\"prefill_s\":%.4f,\"cached\":%u,\"drafts\":%s",n,vout->cached,b->count,b->position,finish,status?1:0,d->rounds,vout->has_decode?"true":"false",vout->drafts?"true":"false",d->committed_count,vout->has_decode?d->internal_token_count:b->count,d->source_pending?"true":"false",d->drafted,d->accepted,vout->prefill_seconds,vout->cached,vout->drafts?"true":"false");
    if(vout->has_decode)fprintf(out,",\"decode_s\":%.4f,\"decode_tps\":%.2f,\"rounds\":%u",d->seconds,d->tokens_per_second,d->rounds);
    if(vout->has_decode && o->draft && o->mtp_depth) {
        uint32_t minimum=d->rounds?b->widths[0]:0;for(uint32_t i=1;i<d->rounds;++i)if(b->widths[i]<minimum)minimum=b->widths[i];
        fprintf(out,",\"drafted\":%"PRIu64",\"accepted\":%"PRIu64",\"min_rows\":%u",d->drafted,d->accepted,minimum);
    }
    fprintf(out,"},\"timing_scope\":\"original-serial-device-sync\",\"prefill_s_raw\":%.17g,\"decode_s_raw\":%.17g,\"prefill_window_ns\":%.0f,\"decode_window_ns\":%.0f,\"prefill_to_sample_ns\":%"PRIu64",\"ttft_ns\":%"PRIu64",\"last_output_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"ids\":[",vout->prefill_seconds,d->seconds,vout->prefill_seconds*1e9,d->seconds*1e9,first,first,last,b->end_ns);
    for(uint32_t i=0;i<b->count;++i)fprintf(out,"%s%d",i?",":"",b->outputs[i]);fputs("],\"token_ns\":[",out);
    for(uint32_t i=0;i<b->count;++i)fprintf(out,"%s%"PRIu64,i?",":"",b->times[i]);fputs("],\"committed_ids\":[",out);
    for(uint32_t i=0;i<d->committed_count;++i)fprintf(out,"%s%d",i?",":"",b->committed[i]);fputs("],\"widths\":[",out);
    for(uint32_t i=0;i<d->rounds;++i)fprintf(out,"%s%u",i?",":"",b->widths[i]);fputs("],\"keeps\":[",out);
    if(d->keeps)for(uint32_t i=0;i<d->rounds;++i)fprintf(out,"%s%u",i?",":"",b->keeps[i]);fputs("],\"probabilities\":[",out);
    for(uint32_t i=0;i<b->probability_count;++i) {lie_probability_row *q=b->probability_rows+i;
        fprintf(out,"%s{\"position\":%"PRIu64",\"id\":%d,\"logprob\":%.9g,\"top\":[",i?",":"",q->position,q->token,(double)q->logprob);
        for(uint32_t j=0;j<q->top_count;++j)fprintf(out,"%s[%"PRId64",%.9g]",j?",":"",q->top_ids[j],(double)q->top_values[j]);fputs("]}",out);}
    fputs("]}\n",out);return status;
#undef SERIAL
}
