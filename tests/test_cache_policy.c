/* SPDX-License-Identifier: MIT */
/* Policy/serialization/reactive fixtures only. NOT-INFERENCE. */
#include "lie/core.h"
#include "../src/retention.h"
#include "../src/worker_internal.h"
#include "../src/state_codec.h"
#include "fake_executor.h"
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static lie_store_result wait_store(lie_store *s){
    lie_store_result r={0};
    for(unsigned i=0;i<5000;++i){if(lie_store_take(s,&r))return r;
        struct pollfd fd={lie_store_fd(s),POLLIN,0};assert(poll(&fd,1,1)>=0);}
    assert(!"store deadline");return r;
}
static lie_state *state(lie_model *m,int32_t value){
    lie_sequence *s=NULL;lie_error e={0};lie_state_layout l;uint64_t bytes;lie_state *p=NULL;
    int32_t tokens[]={0,value,value,value};
    assert(lie_sequence_create(m,&s,&e)==LIE_OK&&lie_sequence_prefill(s,tokens,4,&e)==LIE_OK);
    assert(lie_state_plan(s,&l,&bytes,&e)==LIE_OK&&lie_state_capture(s,&l,bytes,&p,&e)==LIE_OK);
    assert(lie_sequence_close(&s,&e)==LIE_OK);return p;
}
static lie_core_info wait_core(lie_core *c,lie_core_state target){
    lie_core_info i={0};for(unsigned n=0;n<5000;++n){lie_core_snapshot(c,&i);if(i.state==target)return i;
        struct pollfd fd={lie_core_fd(c),POLLIN,0};assert(poll(&fd,1,1)>=0);lie_core_drain(c);}
    assert(!"core deadline");return i;
}
static void drain(lie_job *j){
    for(unsigned i=0;i<5000;++i){lie_flow_event event;lie_flow_status rc=lie_flow_next(lie_job_flow(j),&event);
        if(rc==LIE_FLOW_WOULD_BLOCK){struct pollfd fd={lie_flow_fd(lie_job_flow(j),LIE_FLOW_OUTPUT_READY),POLLIN,0};
            assert(poll(&fd,1,1)>=0);assert(lie_flow_drain(lie_job_flow(j),LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);continue;}
        assert(rc==LIE_FLOW_OK);if(event.end!=LIE_FLOW_ACTIVE){assert(event.end==LIE_FLOW_COMPLETE);return;}
        assert(lie_flow_release(lie_job_flow(j),event.ticket)==LIE_FLOW_OK);(void)lie_flow_request(lie_job_flow(j),event.tokens);
    }
    assert(!"flow deadline");
}
static void clean(const char *path){
    DIR *d=opendir(path);assert(d);struct dirent *e;
    while((e=readdir(d)))if(strcmp(e->d_name,".")&&strcmp(e->d_name,".."))assert(!unlinkat(dirfd(d),e->d_name,0));
    closedir(d);assert(!rmdir(path));
}
static void assert_prompt(lie_job *job,const int32_t *expected,size_t count){
    int32_t tokens[16];size_t needed=0;
    assert(count<=sizeof(tokens)/sizeof(tokens[0]));
    assert(lie_job_prompt_tokens(job,tokens,sizeof(tokens)/sizeof(tokens[0]),&needed)==LIE_OK);
    assert(needed==count&&!memcmp(tokens,expected,count*sizeof(*expected)));
}
static void text_prefix_physical_control(void){
    /* A byte-prefix candidate must never change the prepared physical input. */
    static const int32_t cold[]={500,227,228,248};
    fake_tokenizer_merge(true);
    for(unsigned mode=0;mode<3;++mode){
        lie_core_options o;lie_core_options_init(&o);
        o.model_path=":fixture:";o.context=128;o.chunk=4;
        o.prefix_cache_bytes=mode?1024u*1024u:0;
        o.cache_policy=(lie_cache_policy){.enabled=true,.text_prefix=mode!=1,
            .min_tokens=4,.cold_max_tokens=4};
        lie_core *core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        for(unsigned index=mode?0:1;index<2;++index){
            lie_core_request request;lie_core_request_init(&request);
            request.kind=LIE_INPUT_TEXT;request.text=index?"abcdx":"abcd";
            request.text_bytes=strlen(request.text);request.max_tokens=4;
            lie_job *job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);
            if(index){
                lie_job_info info;lie_job_snapshot(job,&info);
                assert_prompt(job,cold,4);
                assert(info.prompt_tokens==4&&info.cached_tokens==0);
                assert(info.prefill_tokens==4&&!info.ssd_cached_tokens);
                printf("Physical prompt control (NOT-INFERENCE): %s, tokens=",
                    mode==0?"retention OFF":mode==1?"RAM ON/text-prefix OFF":"RAM ON/text-prefix ON");
                const int32_t *ids=cold;size_t count=4;
                for(size_t i=0;i<count;++i)printf("%s%d",i?",":"",(int)ids[i]);
                printf(", cached=0\n");
            }
            lie_job_release(job);
        }
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
    }
    fake_tokenizer_merge(false);
}
static void newline_boundary_controls(void){
    /* R10 shape: the old prompt ends in LF and the next prompt adds another
     * LF. A longer byte-prefix checkpoint is invalid; reuse a shorter exact
     * physical checkpoint without changing the canonical merged token. */
    static const int32_t canonical[]={248,249,250,501,241};
    fake_tokenizer_merge(true);
    for(unsigned disk=0;disk<2;++disk){
        char cwd[2048],base[2200],path[2300]={0};
        if(disk){assert(getcwd(cwd,sizeof(cwd)));snprintf(base,sizeof(base),"%s/newline-cache-XXXXXX",cwd);
            assert(mkdtemp(base));snprintf(path,sizeof(path),"%s/store",base);}
        lie_core_options o;lie_core_options_init(&o);
        o.model_path=":fixture:";o.context=128;o.chunk=4;
        o.prefix_cache_bytes=disk?0:1024u*1024u;
        o.cache_policy=(lie_cache_policy){.enabled=true,.text_prefix=true,.min_tokens=1,
            .cold_max_tokens=8,.boundary_trim_tokens=1};
        if(disk)o.ssd=(lie_store_options){path,1024u*1024u,1024u*1024u};
        lie_core *core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        for(unsigned step=0;step<3;++step){
            lie_core_request request;lie_core_request_init(&request);
            request.kind=LIE_INPUT_TEXT;request.text=step?"xyz\n\nq":"xyz\n";
            request.text_bytes=strlen(request.text);request.max_tokens=1;
            lie_job *job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);
            if(step){
                assert_prompt(job,canonical,5);
                lie_job_info info;lie_job_snapshot(job,&info);
                unsigned reused=step==1?3:5; /* Stable prefix, then full repeat. */
                if(info.cached_tokens!=reused||info.prefill_tokens!=5-reused)
                    fprintf(stderr,"newline disk=%u step=%u cached=%u pp=%u expected=%u\n",
                            disk,step,info.cached_tokens,info.prefill_tokens,reused);
                assert(info.cached_tokens==reused&&info.prefill_tokens==5-reused);
                assert(info.ssd_cached_tokens==(disk?reused:0));
            }
            lie_job_release(job);
            if(disk){lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
                core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);}
        }
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        if(disk){clean(path);assert(!rmdir(base));}
    }
    fake_tokenizer_merge(false);
}
static void literal_prefix_controls(void){
    for(unsigned disk=0;disk<2;++disk)for(unsigned mode=0;mode<5;++mode){
        char cwd[2048],base[2200],path[2300]={0};
        if(disk){assert(getcwd(cwd,sizeof(cwd)));snprintf(base,sizeof(base),"%s/literal-cache-XXXXXX",cwd);
            assert(mkdtemp(base));snprintf(path,sizeof(path),"%s/store",base);}
        fake_tokenizer_controls(mode!=3);fake_tokenizer_merge(mode>=3);
        lie_core_options o;lie_core_options_init(&o);
        o.model_path=":fixture:";o.context=128;o.chunk=mode==3?1:4;
        o.prefix_cache_bytes=disk?0:1024u*1024u;
        unsigned frontier=mode==2?8:mode==3?1:mode==4?3:4;
        o.cache_policy=(lie_cache_policy){.enabled=true,.text_prefix=true,
            .min_tokens=1,.cold_max_tokens=frontier};
        if(disk)o.ssd=(lie_store_options){path,1024u*1024u,1024u*1024u};
        lie_core *core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        for(unsigned step=0;step<2;++step){
            const char *text=mode==0?(step?"abcd<ctl>x":"abcd"):
                mode==3?(step?"abcdx":"a"):mode==4?(step?"ab<ctl>x":"ab<ctl>"):
                (step?"<ctl>abcd":"<ctl>abc");
            bool framed=(mode==1&&!step)||(mode==2&&step)||mode==4;
            lie_core_request request;lie_core_request_init(&request);
            lie_chat_message messages[]={{LIE_CHAT_SYSTEM,"FIXTURE-CONTROL-FRAME",21},
                {LIE_CHAT_USER,text,strlen(text)}};
            if(mode==3){request.kind=LIE_INPUT_TEXT;request.text=text;request.text_bytes=strlen(text);}
            else{request.kind=LIE_INPUT_MESSAGES;request.chat.messages=messages+(framed?0:1);request.chat.count=framed?2:1;}
            request.max_tokens=1;
            lie_job *job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);
            if(step){
                int32_t expected[16];size_t n=0;
                if(mode==2){expected[n++]=600;for(size_t i=5;i<strlen(text);++i)expected[n++]=128+(unsigned char)text[i];}
                else if(mode==3){expected[n++]=500;expected[n++]=227;expected[n++]=228;expected[n++]=248;}
                else if(mode==4){expected[n++]=500;expected[n++]=600;expected[n++]=248;}
                else for(size_t i=0;i<strlen(text);++i)expected[n++]=128+(unsigned char)text[i];
                assert_prompt(job,expected,n);
                lie_job_info info;lie_job_snapshot(job,&info);
                const unsigned reused=mode==0?4:0;
                if(info.cached_tokens!=reused||info.ssd_cached_tokens!=(disk?reused:0))
                    fprintf(stderr,"literal cache disk=%u mode=%u: cached=%u ssd=%u expected=%u prompt=%u pp=%u\n",
                        disk,mode,info.cached_tokens,info.ssd_cached_tokens,reused,info.prompt_tokens,info.prefill_tokens);
                assert(info.cached_tokens==reused&&info.ssd_cached_tokens==(disk?reused:0));
                assert(info.prefill_tokens==n-reused);
            }
            lie_job_release(job);
            if(disk&&!step){lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
                core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);}
        }
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        if(disk){clean(path);assert(!rmdir(base));}
    }
    fake_tokenizer_controls(false);fake_tokenizer_merge(false);
    puts("Literal suffix, control mismatch and BPE identity across RAM/SSD PASS (NOT-INFERENCE)");
}
static void checkpoint_policy(void){
    lie_cache_policy p;lie_cache_policy_init(&p);
    assert(lie_cache_cold_checkpoint(&p,8192,3001)==3001); /* Exact, unaligned anchor. */
    assert(lie_cache_cold_checkpoint(&p,8192,0)==6144); /* Only fallback is trimmed. */
    assert(lie_cache_cold_checkpoint(&p,8192,511)==6144);
    assert(lie_cache_cold_checkpoint(&p,8192,8192)==6144);
    assert(lie_cache_cold_checkpoint(&p,8192,SIZE_MAX)==6144);
    assert(!lie_cache_cold_checkpoint(&p,511,0));
    assert(lie_cache_cold_checkpoint(&p,30000,3001)==3001);
    assert(!lie_cache_cold_checkpoint(&p,30001,3001)); /* Full prompt gate. */
    p.cold_max_tokens=0;assert(!lie_cache_cold_checkpoint(&p,8192,3001));
    assert(lie_cache_continued_step(&p)==10240); /* Independent capture classes. */
    p.enabled=false;assert(!lie_cache_cold_checkpoint(&p,8192,3001));
    /* The shared core calls this policy; warm reuse, images and no storage
     * never request another cold waypoint. No model inference in this fixture. */
    lie_core w={0};lie_core_options_init(&w.options);w.options.prefix_cache_bytes=1024;
    w.options.cache_policy=(lie_cache_policy){.enabled=true,.min_tokens=4,.cold_max_tokens=12,
        .boundary_trim_tokens=2,.boundary_align_tokens=4,.continued_interval_tokens=4};
    lie_job j={0};j.tokens=12;j.prefill.chunk_tokens=4;j.request.kind=LIE_INPUT_MESSAGES;
    fake_chat_anchor(5);lie_core_cache_checkpoint_targets(&w,&j);
    assert(j.checkpoint==5&&j.next_continued==4&&j.prompt_cache_frontier==8);
    j.fed=4;j.position=4;lie_core_cache_checkpoint_targets(&w,&j);
    assert(!j.checkpoint&&j.next_continued==8&&j.prompt_cache_frontier==8);
    j.fed=j.position=0;j.request.image_count=1;lie_core_cache_checkpoint_targets(&w,&j);
    assert(!j.checkpoint&&j.prompt_cache_frontier==12);
    j.request.image_count=0;w.options.cache_policy.cold_max_tokens=0;
    lie_core_cache_checkpoint_targets(&w,&j);assert(!j.checkpoint&&j.next_continued==4);
    assert(j.prompt_cache_frontier==8); /* Not gated by cold_max_tokens. */
    j.request.kind=LIE_INPUT_TOKENS;lie_core_cache_checkpoint_targets(&w,&j);
    assert(j.prompt_cache_frontier==12); /* Corpus-walk geometry unchanged. */
    j.request.kind=LIE_INPUT_MESSAGES;j.request.cache.text_bytes=1;
    lie_core_cache_checkpoint_targets(&w,&j);assert(j.prompt_cache_frontier==12);
    j.request.cache.text_bytes=0;j.fed=j.position=10;
    lie_core_cache_checkpoint_targets(&w,&j);assert(j.prompt_cache_frontier==8);
    /* Restored progress beyond the stable frontier is never rewound. */
    assert(j.fed==10&&j.position==10);
    j.explicit_checkpoint=true;lie_core_cache_checkpoint_targets(&w,&j);
    assert(!j.prompt_cache_frontier&&!j.next_continued);j.explicit_checkpoint=false;
    w.options.prefix_cache_bytes=0;lie_core_cache_checkpoint_targets(&w,&j);
    assert(!j.checkpoint&&!j.next_continued&&!j.prompt_cache_frontier);fake_chat_anchor(0);
}
static void retention_policy(void){
    lie_retention p={.created=100,.touched=100,.hits=10,.reason=LIE_CACHE_COLD};
    const lie_retention_rules *rules=lie_retention_default_rules();
    assert(rules->version==1&&rules->half_life_seconds==21600);
    if(LIE_CACHE_UTILITY){
        assert(fabs(lie_retention_score(&p,100,100,100,false)-22)<1e-12);
        assert(fabs(lie_retention_score(&p,21700,100,100,false)-12)<1e-12);
        assert(fabs(lie_retention_score(&p,50,100,100,false)-22)<1e-12);
        p.reason=LIE_CACHE_CONTINUED;
        assert(fabs(lie_retention_score(&p,100,100,100,true)-5.05)<1e-12);
        /* Future policy changes are confined to a typed rule set; the current
         * default remains immutable and RAM/SSD continue to use that default. */
        lie_retention_rules future=*rules;future.anchor_factor=3;
        p.reason=LIE_CACHE_COLD;
        assert(lie_retention_score_with_rules(&future,&p,100,100,100,false)==33);
        assert(lie_retention_score(&p,100,100,100,false)==22);
        assert(lie_retention_score(&p,100+21600*20,100,100,false)==2);
        p.touched=p.created=0;assert(lie_retention_score(&p,100,100,100,false)==2);
    }
    p.hits=UINT32_MAX;lie_retention_hit(&p,100);assert(p.hits==UINT32_MAX);
    assert(!lie_retention_score(&p,100,100,0,false));
    lie_cache_metadata old={.text="stable",.text_bytes=6},new={.text="stable-task",.text_bytes=11};
    assert(lie_retention_supersedes(true,8192,4096,&old,&new,false));
    assert(!lie_retention_supersedes(true,4096,8192,&old,&new,false));
    assert(!lie_retention_supersedes(false,8192,4096,&old,&new,true));
    new.flags=LIE_CACHE_THINKING_VISIBLE;
    assert(!lie_retention_supersedes(true,8192,4096,&old,&new,true));
    new.flags=0;new.text="different";new.text_bytes=9;
    assert(!lie_retention_supersedes(true,8192,4096,&old,&new,true));
    assert(!lie_retention_supersedes(true,8192,4096,&old,NULL,true));
    assert(lie_retention_supersedes(true,8192,4096,NULL,NULL,true));
    assert(!lie_retention_supersedes(true,8192,4096,NULL,NULL,false));
    lie_retention_rank pinned=lie_retention_rank_entry(&p,100,1,100,false,1,true);
    lie_retention_rank a=lie_retention_rank_entry(&p,100,1,100,false,2,false);
    lie_retention_rank b=a;b.age=3;
    assert(!lie_retention_precedes(pinned,a));
    assert(lie_retention_precedes(a,pinned)&&lie_retention_precedes(a,b));
    assert(!lie_retention_precedes(b,a)&&!lie_retention_precedes(a,a));
}
int main(void){
    lie_cache_policy policy;lie_cache_policy_init(&policy);
    assert(policy.min_tokens==512&&lie_cache_continued_step(&policy)==10240);
    assert(lie_cache_store_len(&policy,8192)==6144);
    assert(lie_cache_policy_option(&policy,"--cache-min-tokens","-1")==-1);
    assert(lie_cache_policy_option(&policy,"--cache-min-tokens","4294967296")==-1);
    assert(lie_cache_policy_option(&policy,"--cache-text-prefix","off")==1&&!policy.text_prefix);
    assert(lie_cache_policy_option(&policy,"--kv-cache-policy","legacy")==1&&!policy.enabled);
    assert(lie_cache_policy_option(&policy,"--kv-cache-policy","ds4")==1&&policy.enabled);
    assert(lie_cache_policy_option(&policy,"--kv-cache-policy","off")==-1);
    assert(lie_cache_policy_option(&policy,"--kv-cache-text-prefix","on")==1&&policy.text_prefix);
    assert(lie_cache_policy_option(&policy,"--kv-cache-capture-finish","off")==1&&!policy.capture_finish);
    assert(lie_cache_policy_option(&policy,"--kv-cache-min-tokens","512")==1&&policy.min_tokens==512);
    assert(lie_cache_policy_option(&policy,"--kv-cache-min-tokens","4294967296")==-1);
    assert(lie_cache_policy_option(&policy,"--kv-cache-min-tokens","-1")==-1);
    assert(lie_cache_policy_option(&policy,"--kv-cache-cold-max-tokens","30000")==1&&policy.cold_max_tokens==30000);
    assert(lie_cache_policy_option(&policy,"--kv-cache-continued-interval-tokens","10000")==1&&lie_cache_continued_step(&policy)==10240);
    assert(lie_cache_policy_option(&policy,"--kv-cache-boundary-trim-tokens","32")==1&&policy.boundary_trim_tokens==32);
    assert(lie_cache_policy_option(&policy,"--kv-cache-boundary-align-tokens","2048")==1&&lie_cache_store_len(&policy,8192)==6144);
    assert(lie_cache_policy_option(&policy,"--model-disk-dir","/unused")==0);
    assert(!strcmp(lie_cache_option_name("--prefix-cache-mib"),"--kv-cache-ram-mb"));
    assert(!strcmp(lie_cache_option_name("--prefix-ssd-dir"),"--kv-disk-dir"));
    assert(!strcmp(lie_cache_option_name("--prefix-ssd-quota-mib"),"--kv-disk-space-mb"));
    assert(!strcmp(lie_cache_option_name("--prefix-ssd-staging-mib"),"--kv-disk-staging-mb"));
    assert(!strcmp(lie_cache_option_name("--model-disk-dir"),"--model-disk-dir"));
    checkpoint_policy();retention_policy();
    char cwd[2048],base[2200],path[2300];assert(getcwd(cwd,sizeof(cwd)));
    snprintf(base,sizeof(base),"%s/ds4-policy-XXXXXX",cwd);assert(mkdtemp(base));snprintf(path,sizeof(path),"%s/store",base);
    lie_model_options mo={LIE_EXECUTOR_ABI,sizeof(mo),128,4,LIE_ROPE_NATIVE};lie_model *m=NULL;lie_error error={0};
    assert(lie_backend_open(":fixture:",&mo,&m,&error)==LIE_OK);
    lie_state *p=state(m,10);uint64_t domain=lie_state_description(p)->domain;lie_state_identity id={{4}};
    lie_store_options options={path,1024u*1024u,1024u*1024u};lie_store *store=NULL;
    assert(lie_store_open(&options,&id,domain,&store,&error)==LIE_OK);
    const unsigned char trailer[]={0,1,0,255};
    lie_cache_metadata metadata={.reason=LIE_CACHE_COLD,.flags=LIE_CACHE_TOOL_MAP,.text="abcd",.text_bytes=4,.trailer=trailer,.trailer_bytes=sizeof(trailer)};
    /* Immutable metadata is digest-bound; advisory hit updates remain readable. */
    char file[2300];snprintf(file,sizeof(file),"%s/metadata",base);
    int fd=open(file,O_RDWR|O_CREAT|O_EXCL,0600);assert(fd>=0);
    assert(lie_state_file_write_ex(fd,&id,p,&metadata,NULL));
    assert(lie_state_file_touch(fd,&id,42,1234));
    lie_state *copy=lie_state_file_read(fd,&id,domain,1024u*1024u,NULL);assert(copy);lie_state_destroy(&copy);
    lie_cache_metadata got={0};assert(lie_state_file_metadata(fd,&id,1024,&got));
    assert(got.hits==42&&got.last_used==1234);lie_cache_metadata_clear(&got);
    off_t last=(off_t)lie_state_file_bytes_ex(p,&metadata)-1;unsigned char flipped=1;
    assert(pwrite(fd,&flipped,1,last)==1&&!lie_state_file_read(fd,&id,domain,1024u*1024u,NULL));
    assert(!close(fd)&&!unlink(file));
    assert(lie_store_write_ex(store,p,&metadata));lie_state_destroy(&p);lie_store_result r=wait_store(store);lie_store_result_release(store,&r);
    for(unsigned i=0;i<8;++i){assert(lie_store_read_text(store,"abcdef",6,4));r=wait_store(store);
        assert(r.state&&r.metadata.hits==i+1&&r.metadata.reason==LIE_CACHE_COLD&&r.metadata.created_at&&r.metadata.last_used);
        assert(r.metadata.text_bytes==4&&r.metadata.trailer_bytes==sizeof(trailer)&&!memcmp(r.metadata.trailer,trailer,sizeof(trailer)));
        lie_store_result_release(store,&r);}
    assert(lie_store_read_text_key(store,"abcdef",6,4,LIE_CACHE_RESPONSES_VISIBLE));r=wait_store(store);
    assert(!r.state);lie_store_result_release(store,&r);
    for(int value=11;value<91;++value){p=state(m,value);assert(lie_store_write(store,p));lie_state_destroy(&p);r=wait_store(store);lie_store_result_release(store,&r);}
    lie_store_info info;lie_store_snapshot(store,&info);assert(info.entries==81&&!info.evictions&&info.index_bytes<=info.index_budget_bytes);
    lie_store_close(&store);
    /* Policy history persists across restart and a reduced quota is enforced. */
    options.quota_bytes=8192;assert(lie_store_open(&options,&id,domain,&store,&error)==LIE_OK);
    lie_store_snapshot(store,&info);assert(info.entries==2&&info.allocated_bytes<=8192);
    assert(lie_store_read_text(store,"abcdef",6,4));r=wait_store(store);
    if(LIE_CACHE_UTILITY)assert(r.state&&r.metadata.hits==9);
    lie_store_result_release(store,&r);lie_store_close(&store);clean(path);
    assert(lie_model_close(&m,&error)==LIE_OK);

    if(LIE_DS4_CACHE_POLICY){
        text_prefix_physical_control();newline_boundary_controls();literal_prefix_controls();
        lie_core_options o;lie_core_options_init(&o);o.model_path=":fixture:";o.context=128;o.chunk=4;
        o.prefix_cache_bytes=UINT64_C(16)*1024u*1024u;
        o.cache_policy=(lie_cache_policy){.enabled=true,.capture_finish=true,.min_tokens=4,.cold_max_tokens=8,
            .continued_interval_tokens=4,.boundary_align_tokens=4};
        o.ssd=(lie_store_options){path,1024u*1024u,1024u*1024u};
        lie_core *core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        int32_t tokens[]={0,10,10,10,10,10,10,10,10,10,10,10};
        lie_core_request request;lie_core_request_init(&request);request.kind=LIE_INPUT_TOKENS;
        request.tokens=tokens;request.token_count=12;request.max_tokens=8;
        lie_job *job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);lie_job_release(job);
        lie_core_stop(core);lie_core_info ci=wait_core(core,LIE_STOPPED);
        if (ci.completed_requests!=1 || ci.failed_requests || ci.ssd.writes!=5 ||
            ci.cache.captures!=5)
          fprintf(stderr,"Policy completion=%llu failed=%llu writes=%llu captures=%llu\n",
                  (unsigned long long)ci.completed_requests,
                  (unsigned long long)ci.failed_requests,
                  (unsigned long long)ci.ssd.writes,
                  (unsigned long long)ci.cache.captures);
        assert(ci.completed_requests==1&&!ci.failed_requests&&ci.ssd.writes==5&&ci.cache.captures==5);
        lie_core_destroy(core);clean(path);
        /* Stop during prefill captures the last completed frontier, drains the
         * asynchronous writer, then cancels the request and closes the model. */
        o.cache_policy=(lie_cache_policy){.enabled=true,.capture_finish=true,.min_tokens=4};
        core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        fake_barrier_arm_phase(FAKE_PREFILL);job=NULL;
        assert(!lie_core_submit(core,&request,&job));fake_barrier_wait();
        lie_core_stop(core);fake_barrier_release();ci=wait_core(core,LIE_STOPPED);
        assert(ci.ssd.writes==1&&!ci.ssd.pending&&ci.cancelled_requests==1&&!ci.failed_requests);
        lie_job_release(job);lie_core_destroy(core);
        assert(lie_backend_open(":fixture:",&mo,&m,&error)==LIE_OK);
        assert(lie_model_state_identity(m,&id,&domain,&error)==LIE_OK);
        options=(lie_store_options){path,1024u*1024u,1024u*1024u};
        assert(lie_store_open(&options,&id,domain,&store,&error)==LIE_OK);
        assert(lie_store_read(store,tokens,12,4));r=wait_store(store);
        assert(r.state&&lie_state_description(r.state)->token_count==4&&r.metadata.reason==LIE_CACHE_SHUTDOWN);
        lie_store_result_release(store,&r);lie_store_close(&store);clean(path);
        assert(lie_model_close(&m,&error)==LIE_OK);
        /* Different BPE IDs refuse the old text candidate. The newly captured
         * canonical prompt is reusable after an SSD restart/context growth. */
        fake_tokenizer_merge(true);o.cache_policy=(lie_cache_policy){.enabled=true,.text_prefix=true,.min_tokens=4,.cold_max_tokens=4};
        for(unsigned process=0;process<2;++process){
            o.context=process?256:128; /* Smaller saved context admitted into a larger one. */
            core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
            for(unsigned request_index=process?1:0;request_index<2;++request_index){
                lie_core_request_init(&request);request.kind=LIE_INPUT_TEXT;request.text=request_index?"abcdx":"abcd";
                request.text_bytes=strlen(request.text);request.max_tokens=4;
                request.cache=(lie_cache_metadata){.flags=LIE_CACHE_TOOL_MAP,.trailer=trailer,.trailer_bytes=sizeof(trailer)};
                job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);
                lie_job_info ji;lie_job_snapshot(job,&ji);
                if(request_index){assert(ji.cached_tokens==(process?4u:0u)&&ji.prefill_tokens==(process?0u:4u)&&ji.prompt_tokens==4);
                    const int32_t physical[]={500,227,228,248};assert_prompt(job,physical,4);
                    assert(ji.ssd_cached_tokens==(process?4u:0u));
                    lie_cache_metadata got={0};assert(lie_job_cache_metadata(job,&got));
                    if(process)assert(got.flags==LIE_CACHE_TOOL_MAP&&got.trailer_bytes==sizeof(trailer)&&!memcmp(got.trailer,trailer,sizeof(trailer)));
                    else assert(!got.flags&&!got.text_bytes&&!got.trailer_bytes);
                    lie_cache_metadata_clear(&got);
                }
                lie_job_release(job);
            }
            lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        }
        fake_tokenizer_merge(false);clean(path);
        /* Identical physical tokens cannot bypass a visible-key-kind miss. */
        o.ssd=(lie_store_options){0};core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        for(unsigned k=0;k<3;++k){
            lie_core_request_init(&request);request.kind=LIE_INPUT_TEXT;request.text="abcd";request.text_bytes=4;request.max_tokens=4;
            request.cache=(lie_cache_metadata){.text="abcd",.text_bytes=4,.flags=k?LIE_CACHE_THINKING_VISIBLE:LIE_CACHE_RESPONSES_VISIBLE};
            job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);
            lie_job_info ji;lie_job_snapshot(job,&ji);assert(ji.cached_tokens==(k==2?4u:0u));lie_job_release(job);
        }
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        /* A disabled cache adds neither prompt rendering nor policy splits. */
        o.live_session_cache=false;o.prefix_cache_bytes=0;o.cache_policy.min_tokens=1;o.cache_policy.cold_max_tokens=3;
        o.cache_policy.continued_interval_tokens=3;o.cache_policy.boundary_align_tokens=0;
        fake_calls_reset();core=lie_core_create(&o);assert(core);wait_core(core,LIE_READY);
        lie_core_request_init(&request);request.kind=LIE_INPUT_TEXT;request.text="abcdefghijkl";request.text_bytes=12;request.max_tokens=4;
        job=NULL;assert(!lie_core_submit(core,&request,&job));drain(job);lie_job_info no_cache;lie_job_snapshot(job,&no_cache);
        assert(no_cache.prefill_calls==3&&fake_calls_snapshot().text==4&&!fake_calls_snapshot().capture);lie_job_release(job);
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
    }
    assert(!rmdir(base));puts("DS4 policy formulas, persistent utility, dynamic index, text keys, trailers, quota and progressive captures: PASS (NOT-INFERENCE)");return 0;
}
