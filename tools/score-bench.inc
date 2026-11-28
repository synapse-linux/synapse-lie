/* SPDX-License-Identifier: MIT */
/* Teacher forcing uses the shared executor's GPU forward and raw logits.
 * Only the metric reduction is host math. It is deliberately not a speed run. */
static int score_main(int argc,char **argv) {
    struct config c={.suite="score",.execution="reactive",.chunk=2048,
        .pp=2048,.tg=256,.walk_context=262144};
    bool frontier_details=false;
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--help")) {
            puts("Usage: synapse-lie-bench --suite score -m MODEL --prompt-ids FILE\n"
                 "  --output NEW-JSONL [--pp 2048] [--tg 256]\n"
                 "  [--prefill-chunk 2048] [--ctx-alloc 262144] [--frontier-details]\n"
                 "FILE contains the prefix followed by the fixed continuation.\n"
                 "Scores raw next-token logits and forces tokens admitted by the executor.\n"
                 "Frontier details include the native float logit hash and top-two scores.\n"
                 "Conditional perplexity covers only the continuation, not the prefix.\n"
                 "Quality diagnostic only; no throughput claim or acceptance threshold.");
            return 0;
        }
        if(!strcmp(argv[i],"--frontier-details")){frontier_details=true;continue;}
        if(i+1==argc)return 2;
        const char *key=argv[i],*value=argv[++i];
        if(!strcmp(key,"--suite")){if(strcmp(value,"score"))return 2;}
        else if(!strcmp(key,"-m")||!strcmp(key,"--model"))c.model=value;
        else if(!strcmp(key,"--output"))c.output=value;
        else if(!strcmp(key,"--prompt-ids")){c.corpus=value;c.corpus_ids=true;}
        else if(!strcmp(key,"--pp")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.pp)||!c.pp)return 2;}
        else if(!strcmp(key,"--tg")){if(!integer(value,MAX_OUTPUT,&c.tg)||!c.tg)return 2;}
        else if(!strcmp(key,"--prefill-chunk")){if(!integer(value,LIE_PREFILL_MAX_CHUNK,&c.chunk)||!c.chunk)return 2;}
        else if(!strcmp(key,"--ctx-alloc")){if(!integer(value,LIE_CONTEXT_LIMIT,&c.walk_context)||c.walk_context<128)return 2;}
        else return 2;
    }
    if(!c.model||!c.output||!c.corpus||(uint64_t)c.pp+c.tg>c.walk_context)return 2;
    struct sigaction sa={0};sa.sa_handler=stop;sigemptyset(&sa.sa_mask);
    if(sigaction(SIGINT,&sa,NULL)||sigaction(SIGTERM,&sa,NULL))return 1;
    int fd=open(c.output,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if(fd<0){perror("exclusive output");return 1;}
    FILE *f=fdopen(fd,"w");if(!f){close(fd);return 1;}
    lie_model *m=NULL;lie_sequence *q=NULL;lie_model_info info={0};lie_error e={{0}};
    struct prompt p={0};float *logits=NULL;int code=1;double total=0;unsigned hits=0;
    json_object *j=event("identity");str(j,"schema","synapse-lie.score.v1");
    str(j,"build_id",LIE_BUILD_ID);str(j,"engine",lie_backend_name());
    str(j,"source_pin",lie_backend_source_pin());str(j,"suite","score");
    json_object_object_add(j,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    str(j,"scope","conditional teacher-forced continuation; raw logits; no throughput measurement");
    num(j,"prefix_tokens",c.pp);num(j,"scored_tokens",c.tg);num(j,"prefill_chunk",c.chunk);
    if(!emit(f,j)||!open_model(&c,c.walk_context,1,&m,&info,f,&e))goto done;
    c.size_count=1;c.sizes[0]=c.pp+c.tg;
    if(!walk_corpus(m,&c,info.vocab_tokens,&p,f,&e))goto done;
    logits=malloc((size_t)info.vocab_tokens*sizeof(*logits));if(!logits)goto done;
    if(lie_sequence_create(m,&q,&e)!=LIE_OK||
       lie_sequence_set_eos_policy(q,LIE_EOS_IGNORE,&e)!=LIE_OK||
       !prefill(q,&p,0,c.pp,c.chunk,&e))goto done;
    for(unsigned i=0;i<c.tg;++i) {
        size_t count=0;
        if(interrupted||lie_sequence_logits(q,logits,info.vocab_tokens,&count,&e)!=LIE_OK||count!=info.vocab_tokens)goto done;
        unsigned best=0,runner_up=0;
        for(unsigned k=0;k<count;++k){
            if(!isfinite(logits[k])){snprintf(e.message,sizeof(e.message),"Nonfinite raw score logits");goto done;}
            if(logits[k]>logits[best]){
                runner_up=best;
                best=k;
            }else if(k!=best&&(runner_up==best||logits[k]>logits[runner_up])){
                runner_up=k;
            }
        }
        char digest[65];
        if(frontier_details&&(count<2||!hash(logits,count*sizeof(*logits),digest))){
            snprintf(e.message,sizeof(e.message),"Could not fingerprint the raw score frontier");
            goto done;
        }
        double sum=0;
        for(unsigned k=0;k<count;++k)sum+=exp((double)logits[k]-logits[best]);
        const int32_t expected=p.ids[c.pp+i];
        const double nll=((double)logits[best]-logits[expected])+log(sum);
        if(!isfinite(nll)||nll<0)goto done;
        lie_decode_result d={0};
        if(lie_sequence_force_next_token(q,expected,&e)!=LIE_OK||
           lie_sequence_decode(q,&d,&e)!=LIE_OK||d.emitted!=1||d.stop||
           d.token!=expected||d.position!=c.pp+i+1)goto done;
        total+=nll;hits+=(best==(unsigned)expected);
        j=event("token_score");num(j,"position",c.pp+i);num(j,"expected_id",expected);num(j,"argmax_id",best);
        json_object_object_add(j,"nll",json_object_new_double(nll));
        if(frontier_details){
            str(j,"full_logits_sha256",digest);
            num(j,"runner_up_id",runner_up);
            json_object_object_add(j,"argmax_logit",json_object_new_double(logits[best]));
            json_object_object_add(j,"runner_up_logit",json_object_new_double(logits[runner_up]));
            json_object_object_add(j,"expected_logit",json_object_new_double(logits[expected]));
        }
        if(!emit(f,j))goto done;
    }
    j=event("score");num(j,"scored_tokens",c.tg);num(j,"argmax_hits",hits);
    json_object_object_add(j,"nll_sum",json_object_new_double(total));
    const double mean=total/c.tg;
    json_object_object_add(j,"mean_nll",json_object_new_double(mean));
    /* Finite logits can still imply an unrepresentable perplexity. Preserve
     * log-space evidence without writing Infinity into JSON. */
    if(mean<=log(DBL_MAX))json_object_object_add(j,"conditional_perplexity",json_object_new_double(exp(mean)));
    else json_object_object_add(j,"conditional_perplexity",NULL);
    if(emit(f,j))code=0;
done:
    if(code){j=event("failure");str(j,"message",e.message[0]?e.message:"Scoring interrupted or failed");(void)emit(f,j);}
    if(q&&lie_sequence_close(&q,&e)!=LIE_OK)code=1;
    if(m&&lie_model_close(&m,&e)!=LIE_OK)code=1;
    free(logits);free(p.ids);
    j=event("completion");num(j,"exit_code",code);if(!emit(f,j))code=1;
    if(fclose(f))code=1;
    return code;
}
