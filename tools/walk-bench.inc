/* SPDX-License-Identifier: MIT */
/* Current C17 adaptation of the first-party Q2 raw-corpus/DS4 advancing method.
 * No DS4 code or historical provider capsule is imported. Multi-user clients
 * continue to submit independent jobs to the production shared core. */
/* Explicit physical-ID input bypasses raw text tokenization. Special chat
 * tokens remain their original IDs; raw corpus semantics never change. */
static bool walk_parse_ids(const char *text,size_t bytes,unsigned vocab,
                           int32_t *ids,size_t *count) {
    size_t at=0,n=0;
    while(at<bytes){
        while(at<bytes&&(text[at]==' '||text[at]=='\n'||text[at]=='\r'||text[at]=='\t'))++at;
        if(at==bytes)break;
        if(text[at]<'0'||text[at]>'9')return false;
        uint64_t value=0;
        while(at<bytes&&text[at]>='0'&&text[at]<='9'){
            value=value*10u+(unsigned)(text[at++]-'0');
            if(value>=vocab||value>INT32_MAX)return false;
        }
        if(at<bytes&&text[at]!=' '&&text[at]!='\n'&&text[at]!='\r'&&text[at]!='\t')return false;
        if(ids)ids[n]=(int32_t)value;
        ++n;
    }
    *count=n;return n>0;
}
static bool walk_corpus(lie_model *m,const struct config *c,unsigned vocab,
                        struct prompt *p,FILE *f,lie_error *e) {
    int fd=open(c->corpus,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if(fd<0){snprintf(e->message,sizeof(e->message),"cannot open raw corpus");return false;}
    struct stat before,after;char *text=NULL;bool ok=false;size_t bytes=0,at=0;
    if(fstat(fd,&before)||!S_ISREG(before.st_mode)||before.st_size<=0||
       (uint64_t)before.st_size>LIE_CHAT_BODY_BYTES)goto done;
    bytes=(size_t)before.st_size;text=malloc(bytes+1);if(!text)goto done;
    while(at<bytes){
        ssize_t got=read(fd,text+at,bytes-at);
        if(got<0&&errno==EINTR&&!interrupted)continue;
        if(got<=0||interrupted)goto done;
        at+=(size_t)got;
    }
    if(fstat(fd,&after)||before.st_dev!=after.st_dev||before.st_ino!=after.st_ino||
       before.st_size!=after.st_size||before.st_mtim.tv_sec!=after.st_mtim.tv_sec||
       before.st_mtim.tv_nsec!=after.st_mtim.tv_nsec||before.st_ctim.tv_sec!=after.st_ctim.tv_sec||
       before.st_ctim.tv_nsec!=after.st_ctim.tv_nsec||!lie_utf8_valid(text,bytes,false))goto done;
    text[bytes]=0;
    size_t needed=0;
    if(c->corpus_ids){
        if(!walk_parse_ids(text,bytes,vocab,NULL,&needed))goto done;
        p->ids=malloc(needed*sizeof(*p->ids));if(!p->ids)goto done;
        if(!walk_parse_ids(text,bytes,vocab,p->ids,&p->n))goto done;
    }else{
        lie_status rc=lie_model_tokenize(m,text,bytes,NULL,0,&needed,e);
        if((rc!=LIE_BUFFER_SMALL&&rc!=LIE_OK)||!needed||needed>LIE_CHAT_BODY_BYTES)goto done;
        p->ids=malloc(needed*sizeof(*p->ids));if(!p->ids)goto done;
        rc=lie_model_tokenize(m,text,bytes,p->ids,needed,&p->n,e);
        if(rc!=LIE_OK||p->n!=needed)goto done;
    }
    if(p->n<c->sizes[c->size_count-1])goto done;
    for(size_t i=0;i<p->n;++i)if(p->ids[i]<0||(unsigned)p->ids[i]>=vocab)goto done;
    /* Retain each used physical ID once, even for 512 advancing frontiers.
     * Whole-source tokenization remains separately counted and identified. */
    p->n=c->sizes[c->size_count-1];
    char source_hash[65],token_hash[65];
    /* Supported GPU platforms are little-endian; the output contract records
     * exact I32-LE IDs, matching the native report's explicit LE hashing. */
    uint32_t endian=1;if(*(unsigned char *)&endian!=1)goto done;
    if(!hash(text,bytes,source_hash)||!hash(p->ids,p->n*sizeof(*p->ids),token_hash))goto done;
    json_object *j=event("corpus");str(j,"tokenization",c->corpus_ids?"explicit-token-ids":"raw-utf8-no-chat-template");
    str(j,"source_text_sha256",source_hash);num(j,"source_bytes",bytes);
    num(j,"tokenized_source_tokens",needed);
    num(j,"prompt_tokens",p->n);str(j,"physical_ids_sha256",token_hash);
    json_object_object_add(j,"physical_ids",ids_json(p->ids,p->n));
    ok=emit(f,j);
done:
    if(close(fd))ok=false;
    free(text);
    if(!ok){free(p->ids);p->ids=NULL;p->n=0;
        if(!e->message[0])snprintf(e->message,sizeof(e->message),"invalid, changed or insufficient raw corpus");}
    return ok;
}

static void walk_state_dispose(struct walk_checkpoint *walk) {
#ifndef LIE_BENCH_REFERENCE
    lie_state_destroy(&walk->state);
#else
    (void)walk;
#endif
}

static int walk_main(struct config *c) {
    bool modern=!strcmp(c->suite,"corpus-walk");
    unsigned users=modern?c->concurrency:1;
#ifdef LIE_BENCH_REFERENCE
    if(modern||users>1){
        fputs("Gufo reference supports ds4-walk-v1 with natural EOS; corpus-walk-v2 is not implemented.\n",stderr);
        return 2;
    }
#endif
    if(c->depths_given||(c->users_given&&(c->user_count!=1||c->users[0]!=1))||
       (modern&&c->sizes_given))return 2;
    if(!c->warmups_given)c->warmups=0;
    if(modern){
        if(!c->ctx_start||c->ctx_start>c->ctx_max||
           (c->step_mul==1.0&&!c->step_incr))return 2;
        c->size_count=0;
        unsigned frontier=c->ctx_start;
        for(;;){
            if(c->size_count==MAX_POINTS)return 2;
            c->sizes[c->size_count++]=frontier;
            if(frontier==c->ctx_max)break;
            unsigned next;
            if(c->step_mul==1.0){
                next=c->ctx_max-frontier<c->step_incr?c->ctx_max:frontier+c->step_incr;
            }else{
                double scaled=ceil((double)frontier*c->step_mul);
                next=scaled>=(double)c->ctx_max?c->ctx_max:(unsigned)scaled;
                if(next<=frontier)next=frontier+1;
            }
            frontier=next;
        }
        if(!c->context_given){
            uint64_t capacity=(uint64_t)c->ctx_max+c->tg+1;
            if(capacity>LIE_CONTEXT_LIMIT)return 2;
            c->walk_context=capacity<128?128:(unsigned)capacity;
        }
    }else if(!c->sizes_given){
        c->size_count=131072u/c->pp;
        if(!c->size_count||c->size_count>MAX_POINTS)return 2;
        for(unsigned i=0;i<c->size_count;++i)c->sizes[i]=(i+1)*c->pp;
    }
    if(!c->corpus||!*c->corpus||!c->restore||
       (strcmp(c->restore,"auto")&&strcmp(c->restore,"replay"))||
       (uint64_t)c->sizes[c->size_count-1]+c->tg>c->walk_context)return 2;
    if(!modern)for(unsigned i=0;i<c->size_count;++i)
        if(c->sizes[i]!=(i+1)*c->pp)return 2;
    c->context=c->walk_context;
    int fd=open(c->output,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if(fd<0){perror("exclusive walk output");return 1;}
    FILE *f=fdopen(fd,"w");if(!f){close(fd);return 1;}
    lie_model *m=NULL;lie_model_info info={0};lie_error e={{0}};struct prompt corpus={0};
    struct walk_checkpoint walk={0};struct witness *w=calloc(c->size_count,sizeof(*w));
    float *logits=NULL;int code=1;EVP_MD_CTX *prefix=NULL,*digest_ctx=NULL;
    json_object *id=identity(c);
    str(id,"scope",modern?"one raw corpus; independent advancing prefixes; serial PP and reactive cohort TG; checkpoint/replay excluded":"one raw corpus; advancing C1 logical prefix; PP times appended tokens only; checkpoint/replay excluded and separately recorded");
    num(id,"context_capacity",c->context);str(id,"rope_scaling",lie_rope_profile_name(c->rope));
    str(id,"restore_policy",c->restore);num(id,"snapshot_budget_bytes",1073741824);
    num(id,"frontier_count",c->size_count);num(id,"concurrency",users);
    if(modern){num(id,"ctx_start",c->ctx_start);num(id,"ctx_max",c->ctx_max);
        num(id,"step_incr",c->step_incr);json_object_object_add(id,"step_mul",json_object_new_double(c->step_mul));}
    if(!emit(f,id)||!w||!open_model(c,c->context,users,&m,&info,f,&e)||
       !walk_corpus(m,c,info.vocab_tokens,&corpus,f,&e))goto done;
    logits=malloc((size_t)info.vocab_tokens*sizeof(*logits));if(!logits)goto done;
    prefix=EVP_MD_CTX_new();digest_ctx=EVP_MD_CTX_new();
    if(!prefix||!digest_ctx||!EVP_DigestInit_ex(prefix,EVP_sha256(),NULL))goto done;
    for(unsigned point=0;point<c->size_count;++point){
        w[point].ids=calloc(c->tg,sizeof(*w[point].ids));if(!w[point].ids)goto done;
        unsigned depth=point?c->sizes[point-1]:0,n=c->sizes[point];char digest[65];
        unsigned char bytes[32];unsigned used=0;
        if(!EVP_DigestUpdate(prefix,corpus.ids+depth,(size_t)(n-depth)*sizeof(*corpus.ids))||
           !EVP_MD_CTX_copy_ex(digest_ctx,prefix)||
           !EVP_DigestFinal_ex(digest_ctx,bytes,&used)||used!=32)goto done;
        for(unsigned k=0;k<32;++k)snprintf(digest+2*k,3,"%02x",bytes[k]);
        json_object *input=event("input");num(input,"point",point);num(input,"depth",depth);num(input,"users",users);
        num(input,"context_capacity",c->context);num(input,"target_prompt_tokens",n);num(input,"prompt_tokens",n);
        str(input,"physical_ids_sha256",digest);str(input,"physical_ids_source","corpus-prefix");
        if(!emit(f,input))goto done;
    }
    for(unsigned rep=0;rep<c->warmups+c->repetitions;++rep){
        for(unsigned i=0;i<users;++i){
            if(lie_sequence_create(m,&walk.sequence[i],&e)!=LIE_OK)goto done;
#ifndef LIE_BENCH_REFERENCE
            if(modern&&lie_sequence_set_eos_policy(walk.sequence[i],LIE_EOS_IGNORE,&e)!=LIE_OK)goto done;
#endif
        }
        for(unsigned point=0;point<c->size_count;++point){
            struct prompt p={corpus.ids,c->sizes[point]};unsigned depth=point?c->sizes[point-1]:0;
            walk.capture=point+1<c->size_count;
            if(!sample(m,&p,depth,users,point,rep,rep<c->warmups,c,info.vocab_tokens,
                       &w[point],&walk,f,&e))goto done;
            if(!walk.capture)continue;
            uint64_t begin=ns(),retained=0;const char *method="replay";
            if(!begin)goto done;
            for(unsigned i=0;i<users;++i){
                if(lie_sequence_create(m,&walk.sequence[i],&e)!=LIE_OK)goto done;
#ifndef LIE_BENCH_REFERENCE
                if(modern&&lie_sequence_set_eos_policy(walk.sequence[i],LIE_EOS_IGNORE,&e)!=LIE_OK)goto done;
#endif
            }
#ifndef LIE_BENCH_REFERENCE
            if(walk.state){
                retained=lie_state_bytes(walk.state);method="snapshot";
                for(unsigned i=0;i<users;++i)
                    if(lie_state_restore(walk.sequence[i],walk.state,&e)!=LIE_OK)goto done;
            }else
#endif
            for(unsigned i=0;i<users;++i)if(!prefill(walk.sequence[i],&p,0,p.n,c->chunk,&e))goto done;
            char restored[65];
            if(!frontier(walk.sequence[0],logits,info.vocab_tokens,restored,&e)||
               strcmp(restored,w[point].pp)){snprintf(e.message,sizeof(e.message),"restored/replayed prefix frontier differs");goto done;}
            for(unsigned i=1;i<users;++i){char peer[65];
                if(!frontier(walk.sequence[i],logits,info.vocab_tokens,peer,&e)||strcmp(peer,restored)){
                    snprintf(e.message,sizeof(e.message),"replayed peer prefix frontier differs");goto done;}}
            walk_state_dispose(&walk);uint64_t end=ns();if(end<=begin)goto done;
            json_object *row=event("walk_restore");num(row,"rep",rep);num(row,"point",point+1);
            num(row,"tokens",p.n);num(row,"users",users);str(row,"method",method);num(row,"retained_bytes",retained);
            str(row,"prefill_logits_sha256",restored);num(row,"begin_monotonic_ns",begin);num(row,"end_monotonic_ns",end);
            num(row,"elapsed_ns",end-begin);
            if(!emit(f,row))goto done;
        }
    }
    code=0;
done:
    for(unsigned i=0;i<users;++i)if(walk.sequence[i]){
        lie_error close_error={{0}};
        if(lie_sequence_close(&walk.sequence[i],&close_error)!=LIE_OK){
            if(!e.message[0])e=close_error;
            code=1;
        }
    }
    walk_state_dispose(&walk);
    if(m){
        lie_error close_error={{0}};
        if(lie_model_close(&m,&close_error)!=LIE_OK){
            if(!e.message[0])e=close_error;
            code=1;
        }
    }
    if(w){for(unsigned i=0;i<c->size_count;++i)free(w[i].ids);free(w);}
    EVP_MD_CTX_free(prefix);EVP_MD_CTX_free(digest_ctx);
    free(logits);free(corpus.ids);
    json_object *last=event(code?"failed":"complete");num(last,"exit_code",code);if(code)str(last,"error",e.message);
    bool written=emit(f,last);if(fclose(f)||!written)code=1;
    if(!code&&c->csv)code=lie_bench_csv(c->output,c->csv,c->compare);
    if(!code&&c->graphs)code=lie_bench_graphs(c->output,c->graphs,c->compare);
    return code;
}
