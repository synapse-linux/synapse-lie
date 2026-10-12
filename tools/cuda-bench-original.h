/* SPDX-License-Identifier: MIT */
/* Client of the shared original request/Stream controllers. Model execution,
 * sampling, commit, initial/grouped MTP and reactive completion remain core. */
typedef struct lie_original_bench lie_original_bench;
typedef struct {lie_original_bench *bench;uint32_t user;} lie_original_emit;
struct lie_original_bench {
    const struct bench_options *options;
    uint64_t start,deadline;
    uint32_t emission_failed;
    lie_stream *requests[BENCH_USERS];lie_original_emit emit[BENCH_USERS];
    lie_probabilities *probabilities[BENCH_USERS];
    uint32_t slot[BENCH_USERS],limits[BENCH_USERS],admitted[BENCH_USERS],done[BENCH_USERS],counts[BENCH_USERS],finish[BENCH_USERS];
    uint32_t prompt[BENCH_USERS],positions[BENCH_USERS],request_failed[BENCH_USERS],user_for_slot[16];
    uint32_t cached[BENCH_USERS];
    uint64_t stream_metadata_bytes,collector_metadata_bytes;
    char *grammar_text,*grammar_tokenizer_info;
    size_t grammar_text_bytes,grammar_tokenizer_info_bytes;
    lie_grammar_request *grammar_request;
    lie_grammar_spec typed_spec;
    const lie_grammar_spec *grammar_spec;
    const char *grammar_field;
    lie_grammar_request_status grammar_request_status;
    uint64_t prefill_ns[BENCH_USERS],pp_ns[BENCH_USERS],tg_ns[BENCH_USERS],end_ns[BENCH_USERS];
    int32_t *outputs;uint64_t *times;
};
/* Counted build artifact/spec input; no implicit tokenizer conversion, Python,
 * package install, model weight read or unbounded regular-file allocation. */
static lie_status original_grammar_read(const char *path,size_t limit,char **out,size_t *bytes,lie_error *e) {
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);struct stat st;char *data=NULL;size_t n=0;
    if(fd<0 || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<=0 || (uint64_t)st.st_size>limit)goto refused;
    n=(size_t)st.st_size;data=malloc(n);if(!data)goto refused;
    size_t at=0;
    while(at<n){ssize_t got=read(fd,data+at,n-at);if(got<0 && errno==EINTR)continue;if(got<=0)goto refused;at+=(size_t)got;}
    char extra;if(read(fd,&extra,1)!=0 || memchr(data,0,n))goto refused;
    if(close(fd)){fd=-1;goto refused;}*out=data;*bytes=n;return LIE_OK;
refused:
    if(fd>=0)close(fd);
    free(data);
    if(e)snprintf(e->message,sizeof(e->message),"Original grammar input must be a bounded nonempty regular file without NUL bytes");
    return LIE_INVALID;
}
static lie_status original_tokenizer_read(const struct bench_options *o,size_t limit,char **out,size_t *bytes,lie_error *e) {
    if(!o->artifacts.tokenizer_info) {
        if(!o->grammar_tokenizer_info || !*o->grammar_tokenizer_info) {
            if(e)snprintf(e->message,sizeof(e->message),"Original structured reply requires its TokenizerInfo artifact");
            return LIE_INVALID;
        }
        return original_grammar_read(o->grammar_tokenizer_info,limit,out,bytes,e);
    }
    size_t n=o->artifacts.tokenizer_info_bytes;if(!n || n>limit)return LIE_RESOURCE_LIMIT;
    char *copy=malloc(n);if(!copy)return LIE_RESOURCE_LIMIT;
    memcpy(copy,o->artifacts.tokenizer_info,n);*out=copy;*bytes=n;return LIE_OK;
}
static int original_emit(void *context,const int32_t *tokens,uint32_t count) {
    lie_original_emit *e=context;lie_original_bench *b=e->bench;uint32_t user=e->user,n=b->counts[user];
    if(!count || count>b->options->outputs-n){b->emission_failed=1;return 1;}
    uint64_t now=now_ns()-b->start;
    for(uint32_t i=0;i<count;++i){b->outputs[(size_t)user*b->options->outputs+n+i]=tokens[i];b->times[(size_t)user*b->options->outputs+n+i]=now;}
    if(b->probabilities[user]) {
        const lie_probability_row *rows;lie_error error={0};
        lie_status r=lie_probabilities_emitted(b->probabilities[user],b->outputs+(size_t)user*b->options->outputs,n+count,&rows,&error);
        if(r!=LIE_OK){diagnostic("original emitted target probabilities",r,&error);b->emission_failed=1;return 1;}
    }
    if(!n)b->prefill_ns[user]=now;
    b->counts[user]+=count;return 0;
}
static lie_status original_forward_boundary(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_phase target,
    const lie_cuda_qwen_collective_status *state,uint32_t *ready,lie_error *e) {
    *ready=state->phase==target;
    if(!*ready && target==LIE_QCOL_READY && state->phase==LIE_QCOL_IDLE) {
        lie_cuda_qwen_collective_prompt_failure failure;
        lie_status r=lie_cuda_qwen_collective_prompt_failure_snapshot(p,&failure,e);if(r!=LIE_OK)return r;
        *ready=failure.failed_prompt_mask!=0;
    }
    return LIE_OK;
}
static lie_status original_drive(lie_cuda_qwen_collective *p,lie_original_bench *b,lie_wake *notice,
    uint32_t request,lie_cuda_qwen_collective_phase target,lie_error *e) {
    for(;;) {
        if(interrupted || now_ns()>b->deadline){if(e)snprintf(e->message,sizeof(e->message),"Original request deadline or interruption");return LIE_CANCELLED;}
        uint32_t ready=0,capture_wait=0;lie_cuda_qwen_collective_status state;lie_status r;
        if(request){r=lie_cuda_qwen_requests_step(p,now_ns(),&ready,e);if(r!=LIE_OK)return r;if(ready)return LIE_OK;
            lie_cuda_qwen_request_status s;r=lie_cuda_qwen_requests_snapshot(p,&s,e);if(r!=LIE_OK)return r;
            capture_wait=s.phase==LIE_QREQUEST_CAPTURE || s.phase==LIE_QREQUEST_PROMPT_CAPTURE || s.phase==LIE_QREQUEST_PROMPT_MASK;}
        else {
            r=lie_cuda_qwen_collective_snapshot(p,&state,e);if(r!=LIE_OK)return r;
            r=original_forward_boundary(p,target,&state,&ready,e);if(r!=LIE_OK)return r;if(ready)return LIE_OK;
            r=lie_cuda_qwen_collective_step(p,e);if(r!=LIE_OK)return r;
        }
        r=lie_cuda_qwen_collective_snapshot(p,&state,e);if(r!=LIE_OK)return r;
        if(!request){r=original_forward_boundary(p,target,&state,&ready,e);if(r!=LIE_OK)return r;if(ready)return LIE_OK;}
        if(capture_wait || state.phase==LIE_QCOL_IO || state.phase==LIE_QCOL_DEVICE || state.phase==LIE_QCOL_COMMIT ||
           state.phase==LIE_QCOL_PROMPT_CANCEL || state.phase==LIE_QCOL_PROMPT_DRAIN ||
           state.phase==LIE_QCOL_SAMPLING || state.phase==LIE_QCOL_GRAMMAR || state.phase==LIE_QCOL_DRAFT_DEVICE || state.phase==LIE_QCOL_RESUME_DEVICE) {
            struct pollfd fds[2]={{lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_qwen_collective_fd(p),POLLIN,0}};
            if(wait_for(fds,2,10)<0)return LIE_BACKEND_FAILED;
            lie_wake_events events;r=lie_wake_drain(notice,&events,e);if(r!=LIE_OK)return r;
        }
    }
}
static lie_status original_warm_drive(lie_cuda_qwen_collective *p,lie_wake *notice,uint64_t deadline,lie_error *e) {
    for(;;) {
        if(interrupted || now_ns()>deadline){if(e)snprintf(e->message,sizeof(e->message),"Original warm deadline or interruption");return LIE_CANCELLED;}
        uint32_t done;lie_status r=lie_cuda_qwen_warm_step(p,now_ns(),&done,e);if(r!=LIE_OK || done)return r;
        lie_cuda_qwen_warm_status s;r=lie_cuda_qwen_warm_snapshot(p,&s,e);if(r!=LIE_OK)return r;
        if(s.phase==LIE_QWARM_FILL || s.phase==LIE_QWARM_DECODE ||
           s.collective_phase==LIE_QCOL_IO || s.collective_phase==LIE_QCOL_DEVICE || s.collective_phase==LIE_QCOL_COMMIT ||
           s.collective_phase==LIE_QCOL_SAMPLING || s.collective_phase==LIE_QCOL_DRAFT_DEVICE) {
            struct pollfd fds[2]={{lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_qwen_collective_fd(p),POLLIN,0}};
            if(wait_for(fds,2,10)<0)return LIE_BACKEND_FAILED;
            lie_wake_events events;r=lie_wake_drain(notice,&events,e);if(r!=LIE_OK)return r;
        }
    }
}
static int run_collective_trial(const struct bench_options *o,const struct bench_plan *plan,
    lie_cuda_qwen_weights *weights,lie_io *io,lie_qwen_ple_pipeline *pipeline,lie_wake *notice,
    const int32_t *ids,uint32_t n,FILE *out,uint64_t load_ns,lie_cuda_memory *memory,const lie_memory_live_options *live_options,lie_cuda_qwen_collective **owner) {
    if(o->host_sampling)return run_collective_host_trial(o,plan,weights,io,pipeline,notice,ids,n,out,load_ns,memory,live_options,owner);
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(weights));
    lie_error error={0};lie_status r;int status=0;uint64_t setup=now_ns(),end=0,setup_ns=0,warmup_ns=0;
    uint32_t warmup_performed=0;lie_cuda_qwen_warm_status warmup={0};
    lie_cuda_qwen_collective_status initial={0},snapshot={0};lie_cuda_qwen_collective_admission_status admission={0},initial_admission={0};
    lie_cuda_sampling_streams_sizes sampling={0};uint64_t peak_held=0;uint32_t peak_capacity=0,memory_ends=0;
    lie_cuda_qwen_logprob_resources logprobs={0},initial_logprobs={0};uint32_t logprobs_observed=0;
    lie_cuda_qwen_grammar_resources grammars={0},initial_grammars={0};uint32_t grammars_observed=0;
    const lie_cuda_logprob_lse_bundle *logprob_bundle=original_lse(o);
    lie_cuda_qwen_collective_replay_status replay={0},initial_replay={0};uint32_t replay_observed=0;
    lie_original_bench *b=calloc(1,sizeof(*b));if(!b)return 3;b->options=o;
    b->outputs=calloc((size_t)o->users*o->outputs,4);b->times=calloc((size_t)o->users*o->outputs,8);
#define ORIGINAL(call,label) do {r=(call);if(r!=LIE_OK){diagnostic(label,r,&error);status=r==LIE_CANCELLED?(interrupted?130:124):3;goto done;}} while(0)
    if(!b->outputs || !b->times){status=3;goto done;}
    if(o->logprobs && !logprob_bundle){fputs("Raw target logprobs require the original LSE build bundle\n",stderr);status=3;goto done;}
    if(o->grammar_enabled) {
        size_t maximum=o->budget<SIZE_MAX?(size_t)o->budget:SIZE_MAX;if(maximum>(UINT64_C(64)<<20))maximum=UINT64_C(64)<<20;
        if(o->grammar_fields_file) {
            size_t limit=maximum;if(limit>(UINT64_C(16)<<20))limit=UINT64_C(16)<<20;
            ORIGINAL(original_grammar_read(o->grammar_fields_file,limit,&b->grammar_text,&b->grammar_text_bytes,&error),"original grammar request fields");
            lie_grammar_request_options request={1,sizeof(request),65535,256,b->grammar_text_bytes,
                UINT64_C(16)<<20,4300,(size_t)o->budget,UINT64_C(4)<<20};
            ORIGINAL(lie_grammar_request_parse(&request,b->grammar_text,b->grammar_text_bytes,&b->grammar_request,&error),"original grammar request normalization and required-tool refusal");
            ORIGINAL(lie_grammar_request_get(b->grammar_request,&b->grammar_spec,&b->grammar_field,&error),"original normalized grammar request");
            ORIGINAL(lie_grammar_request_snapshot(b->grammar_request,&b->grammar_request_status,&error),"original grammar request resources");
            free(b->grammar_text);b->grammar_text=NULL;b->grammar_text_bytes=0;
        }
        else {
            if(o->grammar_kind){size_t limit=maximum;if(limit>(UINT64_C(16)<<20))limit=UINT64_C(16)<<20;
                ORIGINAL(original_grammar_read(o->grammar_spec_file,limit,&b->grammar_text,&b->grammar_text_bytes,&error),"original grammar specification");}
            b->typed_spec=(lie_grammar_spec){(lie_grammar_kind)o->grammar_kind,b->grammar_text,b->grammar_text_bytes};
            b->grammar_spec=&b->typed_spec;b->grammar_field="typed-spec";
        }
        if(b->grammar_spec) {
            ORIGINAL(original_tokenizer_read(o,maximum,&b->grammar_tokenizer_info,&b->grammar_tokenizer_info_bytes,&error),"original grammar TokenizerInfo artifact");
        }
    }
    uint64_t grammar_metadata=b->grammar_request_status.metadata_bytes;
    if(!add(&grammar_metadata,b->grammar_tokenizer_info_bytes) || !add(&grammar_metadata,b->grammar_text_bytes) || grammar_metadata>o->budget){status=3;goto done;}
    if(!*owner) {
        lie_cuda_qwen_collective_options options=plan->collective;
        options.device_budget_bytes=options.pinned_budget_bytes=options.metadata_budget_bytes=o->budget;
        ORIGINAL(lie_cuda_qwen_collective_create_with_memory(weights,memory,io,pipeline,&options,live_options,owner,&error),"original collective creation");
        ORIGINAL(lie_cuda_qwen_requests_copy_configure(*owner,o->mtp_copy,&error),"original copy drafting configuration");
        /* Original MultiDecoder.warm uses Stream(synthetic,2)'s absent/greedy
         * sampling and MTP, independently of the following request's AR flag. */
        lie_draft_sampling profiles[16]={0};
        ORIGINAL(lie_cuda_qwen_collective_sample_prepare(*owner,profiles,options.slots,&error),"original main sampling admission");
        if(c->mtp_layers && options.depth){ORIGINAL(lie_cuda_qwen_collective_draft_prepare(*owner,profiles,options.slots,&error),"original grouped MTP admission");
            ORIGINAL(lie_cuda_qwen_collective_initial_draft_prepare(*owner,&error),"original initial MTP admission");}
        ORIGINAL(lie_cuda_qwen_collective_prompt_share(*owner,o->decode_share,&error),"original startup prompt share");
        const lie_cuda_qwen_warm_options warm_options={1,sizeof(warm_options),1,o->confidence};uint64_t started=now_ns();
        ORIGINAL(lie_cuda_qwen_warm_begin(*owner,&warm_options,started,&error),"original synthetic warm admission");
        ORIGINAL(original_warm_drive(*owner,notice,started+(uint64_t)o->timeout*1000000000,&error),"original warm prefill cut MTP round and reset");
        warmup_ns=now_ns()-started;warmup_performed=1;
    }
    ORIGINAL(lie_cuda_qwen_warm_snapshot(*owner,&warmup,&error),"original startup warm status");
    if(b->grammar_spec) {
        lie_cuda_qwen_collective_sizes sizes;ORIGINAL(lie_cuda_qwen_collective_sizes_get(*owner,&sizes,&error),"original grammar shared budget");
        lie_grammar_constraint_compiler_options grammar={1,sizeof(grammar),c->vocab,b->grammar_tokenizer_info,b->grammar_tokenizer_info_bytes,
            UINT64_C(16)<<20,(size_t)(o->budget-sizes.metadata_bytes)};
        ORIGINAL(lie_cuda_qwen_requests_grammar_configure(*owner,&grammar,&error),"original model grammar configuration");
        ORIGINAL(lie_cuda_qwen_requests_grammar_validate_spec(*owner,b->grammar_spec,&error),"original grammar cached compiler refusal preflight");
        free(b->grammar_tokenizer_info);b->grammar_tokenizer_info=NULL;
    }
    lie_draft_sampling profiles[16];for(uint32_t i=0;i<plan->collective.slots;++i)profiles[i]=(lie_draft_sampling){o->sampling,0,1};
    ORIGINAL(lie_cuda_qwen_collective_sampling_configure(*owner,profiles,plan->collective.slots,&error),"original request sampling configuration");
    ORIGINAL(lie_cuda_qwen_collective_prompt_share(*owner,o->decode_share,&error),"original prompt share");
    ORIGINAL(lie_cuda_qwen_collective_sample_resources(*owner,&sampling,&error),"original sampler resources");
    ORIGINAL(lie_cuda_qwen_collective_snapshot(*owner,&initial,&error),"initial original counters");
    ORIGINAL(lie_cuda_qwen_collective_replay_snapshot(*owner,&initial_replay,&error),"initial original replay preservation counters");
    replay=initial_replay;
    ORIGINAL(lie_cuda_qwen_collective_admission_snapshot(*owner,&initial_admission,&error),"initial original admission");
    ORIGINAL(lie_cuda_qwen_requests_logprob_resources(*owner,&initial_logprobs,&error),"initial original logprob resources");
    ORIGINAL(lie_cuda_qwen_requests_grammar_resources(*owner,&initial_grammars,&error),"initial original grammar resources");
    for(uint32_t i=0;i<16;++i)b->user_for_slot[i]=UINT32_MAX;
    b->start=now_ns();setup_ns=b->start-setup;b->deadline=b->start+(uint64_t)o->timeout*1000000000;
    /* MultiDecoder.round enters _make_room once, then _fill may execute
     * several standalone prompt passes before the newly joined stream's
     * first decode. Keep that whole sequence inside one logical round. */
    uint32_t filling_round=0,held_request=0;
    for(uint32_t finished=0;finished<o->users;) {
        if(interrupted || now_ns()>b->deadline){status=interrupted?130:124;goto done;}
        uint32_t active=0;
        if(!filling_round) {
            held_request=0;
            for(uint32_t i=0;i<o->users;++i)active+=b->admitted[i] && !b->done[i];
        }
        for(uint32_t i=0;!filling_round && i<o->users;++i)if(!b->done[i] && !b->admitted[i]) {
            if(!bench_user_arrived(o,i,b->counts[0],b->done[0]))break;
            /* Scheduler._admit leaves requests queued once max_streams is full.
             * Only a failed admit below that limit becomes its held request. */
            if(active==plan->collective.slots)break;
            uint64_t admission_start=now_ns();
            lie_cuda_qwen_text_request text={1,sizeof(text),n,o->outputs,o->draft,0,ids,NULL};
            uint32_t accepted;ORIGINAL(lie_cuda_qwen_collective_admit_text(*owner,&text,b->slot+i,b->limits+i,b->cached+i,&accepted,&error),"original text and prefix admission");
            if(!accepted){held_request=1;break;}
            ++active;
            b->admitted[i]=1;
            b->user_for_slot[b->slot[i]]=i;
            b->emit[i]=(lie_original_emit){b,i};
            ORIGINAL(original_drive(*owner,b,notice,0,LIE_QCOL_IDLE,&error),"original prefix restore retirement");b->prompt[i]=b->cached[i];
            if(o->logprobs) {
                lie_probabilities_options probabilities={1,sizeof(probabilities),o->logprob_top,c->vocab,b->limits[i],n,(size_t)o->budget};
                size_t bytes;ORIGINAL(lie_probabilities_plan(&probabilities,&bytes,&error),"original target probability collector plan");
                if(b->stream_metadata_bytes>o->budget-b->collector_metadata_bytes || bytes>o->budget-b->collector_metadata_bytes-b->stream_metadata_bytes){status=3;goto done;}
                ORIGINAL(lie_probabilities_create(&probabilities,b->probabilities+i,&error),"original target probability collector admission");
                b->collector_metadata_bytes+=bytes;
                ORIGINAL(lie_cuda_qwen_requests_probabilities_bind(*owner,b->slot[i],b->probabilities[i],logprob_bundle,&error),"original target probability capture binding");
            }
            lie_stream_options stream={1,sizeof(stream),n,b->limits[i],plan->collective.depth,c->vocab,o->draft,!o->ignore_eos,ids,original_emit,b->emit+i,(size_t)o->budget};
            ORIGINAL(lie_stream_create(&stream,b->requests+i,&error),"original Stream admission");
            if(b->grammar_spec) {
                ORIGINAL(lie_cuda_qwen_requests_grammar_create(*owner,b->slot[i],b->requests[i],b->grammar_spec,o->grammar_think_end,&error),"original reply grammar admission");
            }
            if(o->mtp_copy && o->draft)ORIGINAL(lie_stream_copy_prepare(b->requests[i],8,&error),"original Stream copy index admission");
            lie_stream_resources resources;ORIGINAL(lie_stream_resources_get(b->requests[i],&resources,&error),"original Stream resource accounting");
            if(!add(&b->stream_metadata_bytes,resources.metadata_bytes) || b->stream_metadata_bytes>o->budget-b->collector_metadata_bytes){status=3;goto done;}
            ORIGINAL(lie_stream_prefill(b->requests[i],(double)now_ns()/1e9-(double)admission_start/1e9,b->cached[i],&error),"original admission timing and cached tokens");
        }
        if(!filling_round)ORIGINAL(lie_cuda_qwen_collective_make_room(*owner,&error),"original round room");
        ORIGINAL(lie_cuda_qwen_collective_admission_snapshot(*owner,&admission,&error),"original admission progress");
        if(admission.policy.gate.held_bytes>peak_held)peak_held=admission.policy.gate.held_bytes;
        for(uint32_t i=0;i<o->users;++i)if(b->admitted[i] && !b->done[i]) {
            if(admission.capacities[b->slot[i]]>peak_capacity)peak_capacity=admission.capacities[b->slot[i]];
            if(admission.ended_mask&(1u<<b->slot[i])) {
                ORIGINAL(lie_stream_fail(b->requests[i],&error),"original newest-request memory-pressure failure");
                b->done[i]=b->request_failed[i]=1;b->finish[i]=3;b->end_ns[i]=now_ns()-b->start;++finished;++memory_ends;
                ORIGINAL(lie_cuda_qwen_collective_reset(*owner,b->slot[i],&error),"original terminated State retirement");
            }
        }
        if(finished==o->users)break;
        lie_cuda_qwen_collective_window windows[BENCH_USERS];uint32_t wn=0,live[BENCH_USERS],live_n=0;
        lie_cuda_qwen_request decode[BENCH_USERS];
        ORIGINAL(lie_cuda_qwen_collective_decode_select(*owner,live,BENCH_USERS,&live_n,&error),"original live-stream selection");
        uint32_t selected_live=live_n;
        /* The selected no-grammar path starts MultiDecoder.round's sample
         * before it constructs the decode windows. Grammar is LIE-only, so
         * its filtering stays outside the original timing sample. */
        uint64_t round_start=b->grammar_spec?0:now_ns();
        uint32_t kept_live=0;
        for(uint32_t j=0;j<live_n;++j) {
            uint32_t i=b->user_for_slot[live[j]];if(i>=o->users || b->done[i] || !b->requests[i]){status=3;goto done;}
            lie_cuda_qwen_collective_window window;uint32_t failed;
            ORIGINAL(lie_cuda_qwen_requests_window_prepare(*owner,live[j],b->requests[i],&window,&failed,&error),"original pending draft and grammar window");
            if(failed) {
                b->done[i]=b->request_failed[i]=1;b->finish[i]=3;b->end_ns[i]=now_ns()-b->start;++finished;
                ORIGINAL(lie_cuda_qwen_collective_reset(*owner,b->slot[i],&error),"original failed grammar State retirement");continue;
            }
            windows[wn++]=window;decode[kept_live++]=(lie_cuda_qwen_request){.slot=live[j],.stream=b->requests[i]};
        }
        live_n=kept_live;
        uint32_t return_round=0;
        ORIGINAL(lie_prompt_policy_after_grammar(selected_live,live_n,&return_round,&error),
            "original post-grammar round boundary");
        if(return_round) {
            filling_round=0;
            continue;
        }
        /* For grammar-enabled requests, keep that LIE-only filter outside the
         * source timing sample. Both paths include selection and forecast. */
        if(b->grammar_spec)round_start=now_ns();
        lie_prompt_policy_piece pieces[BENCH_USERS];uint32_t pn;
        ORIGINAL(lie_cuda_qwen_collective_prompt_select(*owner,pieces,BENCH_USERS,&pn,&error),"original prompt selection");
        lie_cuda_qwen_collective_absorb absorb[BENCH_USERS];uint32_t an=0;
        lie_cuda_qwen_prompt_request joins[BENCH_USERS];uint32_t jn=0;
        for(uint32_t j=0;j<pn;++j) {
            lie_prompt_policy_piece piece=pieces[j];uint32_t i=b->user_for_slot[piece.slot];
            if(i>=o->users || b->done[i] || piece.start!=b->prompt[i]){status=3;goto done;}
            windows[wn++]=(lie_cuda_qwen_collective_window){piece.slot,1,piece.rows,piece.logits,ids+piece.start};
            if(o->draft && piece.rows>piece.logits)absorb[an++]=(lie_cuda_qwen_collective_absorb){piece.slot,piece.rows-piece.logits,ids+piece.start+1};
            if(piece.logits)joins[jn++]=(lie_cuda_qwen_prompt_request){.request={.slot=piece.slot,.stream=b->requests[i]}};
        }
        if(!wn) {
            /* MultiDecoder.round returns its ended streams when no window is
             * live. NoRoom with no admitted stream is an admission error. */
            uint32_t owned=0;for(uint32_t i=0;i<o->users;++i)owned+=b->admitted[i] && !b->done[i];
            if(!owned) {fputs("Original collective admission has no live stream\n",stderr);status=3;goto done;}
            filling_round=0;
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};
            if(wait_for(&fd,1,100)<0) {status=3;goto done;}
            lie_wake_events events;ORIGINAL(lie_wake_drain(notice,&events,&error),"original idle admission wake");
            continue;
        }
        lie_prompt_policy_piece forecast[BENCH_USERS];
        lie_cuda_qwen_collective_window future[BENCH_USERS];uint32_t fn;
        ORIGINAL(lie_cuda_qwen_collective_prompt_forecast(*owner,forecast,BENCH_USERS,&fn,&error),"original read-ahead forecast");
        for(uint32_t j=0;j<fn;++j)future[j]=(lie_cuda_qwen_collective_window){forecast[j].slot,1,forecast[j].rows,forecast[j].logits,ids+forecast[j].start};
        if(!live_n && fn)
            ORIGINAL(lie_cuda_qwen_collective_prompt_read_ahead(*owner,windows,wn,future,fn,&error),"original prompt-only read-ahead before staging");
        for(;;) {
            uint32_t staging_ready=0;
            uint32_t roles=(live_n?1u:0u)|(!live_n && pn?2u:0u);
            ORIGINAL(lie_cuda_qwen_collective_stage_ready(*owner,roles,&staging_ready,&error),"original pinned staging frontier");
            if(staging_ready)break;
            if(interrupted || now_ns()>b->deadline){status=interrupted?130:124;goto done;}
            struct pollfd fds[2]={{lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0},{lie_cuda_qwen_collective_fd(*owner),POLLIN,0}};
            if(wait_for(fds,2,10)<0){status=3;goto done;}
            lie_wake_events events;ORIGINAL(lie_wake_drain(notice,&events,&error),"original staging wake");
        }
        if(o->draft)ORIGINAL(lie_cuda_qwen_collective_begin_absorbing(*owner,windows,wn,future,fn,absorb,an,&error),"original prompt MTP absorption");
        else ORIGINAL(lie_cuda_qwen_collective_begin_prefetched(*owner,windows,wn,future,fn,&error),"original collective read-ahead");
        ORIGINAL(original_drive(*owner,b,notice,0,LIE_QCOL_READY,&error),"original collective forward");
        ORIGINAL(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"original prompt failure boundary");
        lie_cuda_qwen_collective_prompt_failure prompt_failure;
        ORIGINAL(lie_cuda_qwen_collective_prompt_failure_snapshot(*owner,&prompt_failure,&error),"original selected prompt failure status");
        uint32_t failed_prompts=prompt_failure.failed_prompt_mask;
        if(failed_prompts) {
            uint32_t selected_mask=0;
            for(uint32_t j=0;j<pn;++j)selected_mask|=1u<<pieces[j].slot;
            if(failed_prompts!=selected_mask){status=3;goto done;}
            for(uint32_t j=0;j<pn;++j) {
                uint32_t slot=pieces[j].slot,i=b->user_for_slot[slot];
                if(!(failed_prompts&(1u<<slot)) || i>=o->users || b->done[i]){status=3;goto done;}
                ORIGINAL(lie_stream_fail(b->requests[i],&error),"original selected prompt failure");
                b->done[i]=b->request_failed[i]=1;b->finish[i]=3;b->end_ns[i]=now_ns()-b->start;++finished;
            }
            pn=jn=0;
            if(snapshot.phase==LIE_QCOL_IDLE) {
                for(uint32_t i=0;i<o->users;++i)if(b->admitted[i] && (failed_prompts&(1u<<b->slot[i])))
                    ORIGINAL(lie_cuda_qwen_collective_reset(*owner,b->slot[i],&error),"original failed prompt State retirement");
                lie_prompt_policy_piece remaining[BENCH_USERS];uint32_t remaining_n=0,waiting=0;
                ORIGINAL(lie_cuda_qwen_collective_prompt_select(*owner,remaining,BENCH_USERS,&remaining_n,&error),"remaining original prompt selection");
                for(uint32_t i=0;i<o->users;++i)if(!b->done[i] && bench_user_arrived(o,i,b->counts[0],b->done[0]) && !b->admitted[i])++waiting;
                ORIGINAL(lie_prompt_policy_fill_continue(0,remaining_n,0,waiting,held_request,&filling_round,&error),"failed original prompt fill continuation");
                continue;
            }
        }
        uint64_t forward=now_ns();
        for(uint32_t j=0;j<wn;++j){uint32_t i=b->user_for_slot[windows[j].slot];if(windows[j].prefill){if(failed_prompts&(1u<<windows[j].slot))continue;b->prompt[i]+=windows[j].rows;b->pp_ns[i]+=forward-round_start;}else b->tg_ns[i]+=forward-round_start;}
        ORIGINAL(lie_cuda_qwen_collective_sample_begin(*owner,&error),"original main sampling");
        ORIGINAL(original_drive(*owner,b,notice,0,LIE_QCOL_SAMPLED,&error),"original sampled rows");
        if(live_n) {
            ORIGINAL(lie_cuda_qwen_requests_begin(*owner,decode,live_n,o->confidence,&error),"original decode request completion");
            ORIGINAL(original_drive(*owner,b,notice,1,LIE_QCOL_IDLE,&error),"original commit drafts and take");
        } else {
            ORIGINAL(lie_cuda_qwen_collective_accept(*owner,&error),"original prompt-only commit");
            ORIGINAL(original_drive(*owner,b,notice,0,LIE_QCOL_IDLE,&error),"original prompt commit retirement");
        }
        uint64_t completed=now_ns();
        if(live_n)ORIGINAL(lie_cuda_qwen_collective_prompt_timed(*owner,completed-round_start,&error),"original decode pass timing");
        if(pn) {
            double spent=((double)completed/1e9-(double)round_start/1e9)/pn;
            for(uint32_t j=0;j<wn;++j)if(windows[j].prefill) {
                uint32_t i=b->user_for_slot[windows[j].slot];
                ORIGINAL(lie_stream_prefill(b->requests[i],spent,b->cached[i],&error),"original shared prompt pass timing");
            }
        }
        if(jn) {
            ORIGINAL(lie_cuda_qwen_prompts_begin(*owner,joins,jn,o->confidence,&error),"original serial prompt joining");
            ORIGINAL(original_drive(*owner,b,notice,1,LIE_QCOL_IDLE,&error),"original first take and initial drafting");
        }
        for(uint32_t i=0;i<o->users;++i)if(b->admitted[i] && (failed_prompts&(1u<<b->slot[i])))
            ORIGINAL(lie_cuda_qwen_collective_reset(*owner,b->slot[i],&error),"original failed prompt State retirement");
        if(b->emission_failed){status=3;goto done;}
        ORIGINAL(lie_cuda_qwen_collective_snapshot(*owner,&snapshot,&error),"original completed round");
        for(uint32_t i=0;i<o->users;++i)if(b->admitted[i] && !b->done[i]) {
            b->positions[i]=snapshot.positions[b->slot[i]];
            lie_stream_status stream;ORIGINAL(lie_stream_snapshot(b->requests[i],&stream,&error),"original Stream progress");
            if(stream.outputs!=b->counts[i]){status=3;goto done;}
            if(stream.done) {
                uint32_t eos=0;int32_t last=stream.outputs?b->outputs[(size_t)i*o->outputs+stream.outputs-1]:-1;
                if(!o->ignore_eos)for(uint32_t k=0;k<c->eos_count;++k)eos|=last==(int32_t)c->eos[k];
                b->done[i]=1;b->request_failed[i]=stream.error;b->finish[i]=eos?1:2;b->end_ns[i]=now_ns()-b->start;++finished;
                ORIGINAL(lie_cuda_qwen_collective_reset(*owner,b->slot[i],&error),"original finished State retirement");
            }
        }
        /* Scheduler.waiting.foreground observes queued requests, excluding
         * the one _admit held after NoRoom. A queued request makes _fill yield
         * after this pass; a held request does not. */
        uint32_t waiting=0,ready_slots[BENCH_USERS],joined_live=0;
        for(uint32_t i=0;i<o->users;++i)if(!b->done[i]) {
            if(bench_user_arrived(o,i,b->counts[0],b->done[0]) && !b->admitted[i])++waiting;
        }
        ORIGINAL(lie_cuda_qwen_collective_decode_select(*owner,ready_slots,BENCH_USERS,&joined_live,&error),"original joined live selection");
        ORIGINAL(lie_prompt_policy_fill_continue(live_n!=0,pn,joined_live!=0,
            waiting,held_request,&filling_round,&error),"original prompt-fill continuation");
    }
    if(memory_ends)status=3;
    ORIGINAL(lie_cuda_qwen_collective_admission_snapshot(*owner,&admission,&error),"original final admission");
done:
    end=now_ns();
    if(*owner) {
        lie_error replay_error={0};lie_status observed=lie_cuda_qwen_collective_replay_snapshot(*owner,&replay,&replay_error);
        replay_observed=observed==LIE_OK;
        if(observed!=LIE_OK){diagnostic("original replay preservation status",observed,&replay_error);if(!status)status=3;}
        lie_error probability_error={0};observed=lie_cuda_qwen_requests_logprob_resources(*owner,&logprobs,&probability_error);logprobs_observed=observed==LIE_OK;
        if(observed!=LIE_OK){diagnostic("original logprob capture resources",observed,&probability_error);if(!status)status=3;}
        observed=lie_cuda_qwen_requests_grammar_resources(*owner,&grammars,&probability_error);grammars_observed=observed==LIE_OK;
        if(observed!=LIE_OK){diagnostic("original grammar resources",observed,&probability_error);if(!status)status=3;}
    }
    /* Failed transactions retain client callbacks/Streams until the owning
     * collective checks THIS queue and all outstanding I/O. Heap ownership
     * survives a failed drain, rather than leaving pointers to a dead frame. */
    if(status && *owner) {
        r=lie_cuda_qwen_collective_cancel(*owner,&error);if(r!=LIE_OK){diagnostic("original cancellation",r,&error);return 4;}
        for(;;) {
            r=lie_cuda_qwen_collective_close(owner,&error);if(r==LIE_OK)break;
            if(r!=LIE_INVALID){diagnostic("original checked retirement",r,&error);return 4;}
            struct pollfd fd={lie_wake_fd(notice,LIE_WAKE_NOTICE),POLLIN,0};if(wait_for(&fd,1,10)<0)return 4;
            lie_wake_events events;if(lie_wake_drain(notice,&events,&error)!=LIE_OK)return 4;
        }
    }
    if(!o->resident){fputs("{\"event\":\"input\",\"ids\":[",out);for(uint32_t i=0;i<n;++i)fprintf(out,"%s%d",i?",":"",ids[i]);fputs("]}\n",out);}
    uint64_t retained_metadata=0;
    for(uint32_t i=0;i<o->users;++i)if(b->requests[i]) {
        lie_stream_resources resources;r=lie_stream_resources_get(b->requests[i],&resources,&error);if(r!=LIE_OK)return 4;
        if(!add(&retained_metadata,resources.metadata_bytes))return 4;
    }
    fprintf(out,"{\"event\":\"copy_drafting\",\"enabled\":%s,\"min_match\":8,\"query_phase\":\"after-mtp-absorption\",\"stream_metadata_bytes\":%"PRIu64"}\n",o->mtp_copy?"true":"false",retained_metadata);
    fprintf(out,"{\"event\":\"grammar_request\",\"wire_fields\":%s,\"present\":%s,\"field\":\"%s\",\"nodes\":%u,\"normalized_spec_bytes\":%zu,\"client_metadata_bytes\":%zu,\"original_float_scratch_peak_bytes\":%zu}\n",
        o->grammar_fields_file?"true":"false",b->grammar_spec?"true":"false",b->grammar_field?b->grammar_field:"",
        b->grammar_request_status.nodes,b->grammar_spec?b->grammar_spec->text_bytes:0,
        b->grammar_request_status.metadata_bytes,b->grammar_request_status.float_scratch_peak_bytes);
    fprintf(out,"{\"event\":\"grammar\",\"enabled\":%s,\"kind\":%u,\"think_end\":%d,\"observed\":%s,\"bindings\":%u,\"owners\":%u,\"incomplete_owners\":%u,\"pending_masks\":%u,\"device_bytes\":%"PRIu64",\"pinned_bytes\":%"PRIu64",\"metadata_bytes\":%"PRIu64",\"external_exact_bytes_known\":false,\"peak_mask_device_bytes\":%"PRIu64",\"peak_mask_pinned_bytes\":%"PRIu64",\"peak_mask_metadata_bytes\":%"PRIu64",\"compiler_cache_estimated_bytes\":%"PRIu64",\"calls\":%"PRIu64",\"skipped\":%"PRIu64",\"kernel_submissions\":%"PRIu64",\"device_copy_submissions\":%"PRIu64",\"host_frontiers\":%"PRIu64",\"completed_masks\":%"PRIu64"}\n",
        b->grammar_spec?"true":"false",b->grammar_spec?(unsigned)b->grammar_spec->kind:0,o->grammar_think_end,grammars_observed?"true":"false",grammars.bindings,grammars.owners,grammars.incomplete_owners,grammars.pending_masks,
        grammars.device_bytes,grammars.pinned_bytes,grammars.metadata_bytes,grammars.peak_mask_device_bytes,grammars.peak_mask_pinned_bytes,grammars.peak_mask_metadata_bytes,grammars.compiler_cache_estimated_bytes,
        grammars.calls>=initial_grammars.calls?grammars.calls-initial_grammars.calls:0,grammars.skipped>=initial_grammars.skipped?grammars.skipped-initial_grammars.skipped:0,grammars.kernel_submissions>=initial_grammars.kernel_submissions?grammars.kernel_submissions-initial_grammars.kernel_submissions:0,
        grammars.device_copy_submissions>=initial_grammars.device_copy_submissions?grammars.device_copy_submissions-initial_grammars.device_copy_submissions:0,grammars.host_frontiers>=initial_grammars.host_frontiers?grammars.host_frontiers-initial_grammars.host_frontiers:0,grammars.completed_masks>=initial_grammars.completed_masks?grammars.completed_masks-initial_grammars.completed_masks:0);
    fprintf(out,"{\"event\":\"logprob_capture\",\"enabled\":%s,\"top\":%u,\"scope\":\"raw-target-original\",\"observed\":%s,\"profiles\":%u,\"incomplete_profiles\":%u,\"bindings\":%u,\"active\":%u,\"device_bytes\":%"PRIu64",\"pinned_bytes\":%"PRIu64",\"metadata_bytes\":%"PRIu64",\"collector_metadata_bytes\":%"PRIu64",\"captures\":%"PRIu64",\"chunks\":%"PRIu64",\"host_frontiers\":%"PRIu64"}\n",
        o->logprobs?"true":"false",o->logprob_top,logprobs_observed?"true":"false",logprobs.profiles,logprobs.incomplete_profiles,logprobs.bindings,logprobs.active,
        logprobs.device_bytes,logprobs.pinned_bytes,logprobs.metadata_bytes,b->collector_metadata_bytes,
        logprobs.captures>=initial_logprobs.captures?logprobs.captures-initial_logprobs.captures:0,
        logprobs.chunks>=initial_logprobs.chunks?logprobs.chunks-initial_logprobs.chunks:0,
        logprobs.host_frontiers>=initial_logprobs.host_frontiers?logprobs.host_frontiers-initial_logprobs.host_frontiers:0);
    fprintf(out,"{\"event\":\"run\",\"status\":%d,\"mode\":\"%s\",\"gdn_flow\":\"collective\",\"request_flow\":\"original-shared-stream\",\"sampling_backend\":\"device\",\"sampling_rule\":\"original-streams\",\"sampling_position\":\"absolute-state-position\",\"prefill_schedule\":\"original-priority\",\"prefetch_schedule\":\"%s\",\"prefill_logits\":\"last\",\"seed\":%"PRIu64",\"temperature\":%.17g,\"top_k\":%u,\"top_p\":%.17g,\"mtp_confidence\":%.17g,\"ignore_eos\":%s,\"setup_ns\":%"PRIu64",\"generation_ns\":%"PRIu64",\"collective_rounds\":%"PRIu64",\"mixed_layers\":%"PRIu64",\"moe_launches\":%"PRIu64",\"sampling_device_bytes\":%"PRIu64",\"sampling_pinned_bytes\":%"PRIu64",\"sampling_metadata_bytes\":%"PRIu64",\"warmup_flow\":\"original-multidecoder\",\"warmup_performed\":%s,\"warmup_ns\":%"PRIu64",\"warmup_prompt_rows\":%u,\"warmup_prefill_passes\":%u,\"warmup_interior_cuts\":%u,\"warmup_decode_rounds\":%u,\"warmup_outputs\":%u,\"load_ns\":%"PRIu64",\"pending_replay\":{\"scope\":\"same-queue-operand-preservation\",\"observed\":%s,\"detached_mask\":%u,\"device_bytes\":%"PRIu64",\"owner_peak_device_bytes\":%"PRIu64",\"detached\":%"PRIu64",\"restored\":%"PRIu64",\"copy_submissions\":%"PRIu64",\"copy_bytes\":%"PRIu64"},\"decode_share\":%.17g,\"admission\":{\"policy\":\"original-cache-policy\",\"room_bytes\":%"PRIu64",\"reserve_bytes\":%"PRIu64",\"held_bytes\":%"PRIu64",\"peak_held_bytes\":%"PRIu64",\"free_slots\":%u,\"peak_capacity\":%u,\"waits\":%"PRIu64",\"ends\":%"PRIu64"}}\n",status,o->draft?"mtp":"ar",o->ple_future?"original-selected-prompt":"none",o->sampling.seed,o->sampling.temperature,o->sampling.top_k,o->sampling.top_p,o->confidence,o->ignore_eos?"true":"false",setup_ns,b->start?end-b->start:0,snapshot.rounds-initial.rounds,snapshot.mixed_layers-initial.mixed_layers,snapshot.moe_launches-initial.moe_launches,sampling.device_bytes,sampling.pinned_bytes,sampling.metadata_bytes,warmup_performed?"true":"false",warmup_ns,warmup.prompt_rows,warmup.prefill_passes,warmup.interior_cuts,warmup.decode_rounds,warmup.outputs,load_ns,replay_observed?"true":"false",replay.detached_mask,replay.device_bytes,replay.peak_device_bytes,replay.detached-initial_replay.detached,replay.restored-initial_replay.restored,replay.copy_submissions-initial_replay.copy_submissions,replay.copy_bytes-initial_replay.copy_bytes,o->decode_share,admission.policy.gate.room_bytes,admission.policy.gate.reserve_bytes,admission.policy.gate.held_bytes,peak_held,admission.policy.free_slots,peak_capacity,admission.policy.gate.waits-initial_admission.policy.gate.waits,admission.policy.gate.ends-initial_admission.policy.gate.ends);
    for(uint32_t i=0;i<o->users;++i) {
        lie_stream_status stream={0};lie_stream_original_stats stats={0};
        if(b->requests[i]){r=lie_stream_snapshot(b->requests[i],&stream,&error);if(r!=LIE_OK)return 4;
            r=lie_stream_stats_original(b->requests[i],&stats,&error);if(r!=LIE_OK)return 4;}
        lie_stream_resources resources={0};
        if(b->requests[i]){r=lie_stream_resources_get(b->requests[i],&resources,&error);if(r!=LIE_OK)return 4;}
        fprintf(out,"{\"event\":\"stream_resources\",\"request\":%u,\"metadata_bytes\":%zu,\"copy_index_bytes\":%zu,\"copy_indexed\":%u,\"copy_unique_grams\":%u}\n",
            i,resources.metadata_bytes,resources.copies.metadata_bytes,resources.copies.indexed,resources.copies.unique_grams);
        uint64_t first=b->counts[i]?b->times[(size_t)i*o->outputs]:0,last=b->counts[i]?b->times[(size_t)i*o->outputs+b->counts[i]-1]:0;
        fprintf(out,"{\"event\":\"request\",\"request\":%u,\"prompt_tokens\":%u,\"cached_tokens\":%u,\"outputs\":%u,\"position\":%u,\"finish\":%u,\"outcome\":%u,\"decode_windows\":%"PRIu64",\"drafted\":%"PRIu64",\"accepted\":%"PRIu64",\"original_stats\":{\"prefill_s\":%.4f,\"decode_s\":%.4f,\"rounds\":%"PRIu64",\"drafts\":%s,\"cached\":%u,\"min_rows\":%u,\"drafted\":%"PRIu64",\"accepted\":%"PRIu64"},\"timing_scope\":\"shared-round-wall\",\"prefill_window_ns\":%"PRIu64",\"decode_window_ns\":%"PRIu64",\"prefill_to_sample_ns\":%"PRIu64",\"ttft_ns\":%"PRIu64",\"last_output_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"ids\":[",i,n,b->cached[i],b->counts[i],b->positions[i],b->finish[i],b->request_failed[i] || (status && !b->done[i])?1:0,stream.stats.rounds,stream.stats.drafted,stream.stats.accepted,stats.prefill_s,stats.decode_s,stats.rounds,stats.drafts?"true":"false",stats.cached,stats.min_rows,stats.drafted,stats.accepted,b->pp_ns[i],b->tg_ns[i],b->prefill_ns[i],first,last,b->end_ns[i]);
        for(uint32_t j=0;j<b->counts[i];++j)fprintf(out,"%s%d",j?",":"",b->outputs[(size_t)i*o->outputs+j]);
        fputs("],\"token_ns\":[",out);for(uint32_t j=0;j<b->counts[i];++j)fprintf(out,"%s%"PRIu64,j?",":"",b->times[(size_t)i*o->outputs+j]);fputs("]}\n",out);
        if(b->probabilities[i]) {
            const lie_probability_row *rows=NULL;
            r=lie_probabilities_emitted(b->probabilities[i],b->outputs+(size_t)i*o->outputs,b->counts[i],&rows,&error);
            if(r!=LIE_OK){diagnostic("original final target probabilities",r,&error);if(!status)status=3;}
            fprintf(out,"{\"event\":\"probabilities\",\"request\":%u,\"complete\":%s,\"rows\":[",i,r==LIE_OK?"true":"false");
            if(r==LIE_OK)for(uint32_t j=0;j<b->counts[i];++j) {
                fprintf(out,"%s{\"position\":%"PRIu64",\"id\":%d,\"logprob\":%.9g,\"top\":[",j?",":"",rows[j].position,rows[j].token,(double)rows[j].logprob);
                for(uint32_t k=0;k<rows[j].top_count;++k)fprintf(out,"%s[%"PRId64",%.9g]",k?",":"",rows[j].top_ids[k],(double)rows[j].top_values[k]);
                fputs("]}",out);
            }
            fputs("]}\n",out);
            r=lie_probabilities_close(b->probabilities+i,&error);if(r!=LIE_OK){diagnostic("original target probability collector retirement",r,&error);return 4;}
        }
        if(b->requests[i]){r=lie_stream_close(b->requests+i,&error);if(r!=LIE_OK)return 4;}
    }
    r=lie_grammar_request_close(&b->grammar_request,&error);if(r!=LIE_OK){diagnostic("original grammar request retirement",r,&error);return 4;}
    free(b->grammar_text);free(b->grammar_tokenizer_info);free(b->outputs);free(b->times);free(b);if(fflush(out))status=3;return status;
#undef ORIGINAL
}
