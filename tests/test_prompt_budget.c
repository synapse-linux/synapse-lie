/* SPDX-License-Identifier: MIT */
/* Real C17 core, synthetic executor. NOT-INFERENCE: no model or GPU. */
#include "lie/core.h"
#include "fake_executor.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
enum { kContext = 128 };

static void pause_short(void){struct timespec t={0,1000000};nanosleep(&t,NULL);}
static lie_core *start(void){
    fake_calls_reset();lie_core_options o;lie_core_options_init(&o);
    o.model_path=":fixture:";o.context=kContext;o.chunk=8;o.max_active=1;
    o.prefix_cache_bytes=0;o.live_session_cache=false;
    lie_core *c=lie_core_create(&o);assert(c);
    for(unsigned n=0;n<5000;++n){lie_core_info i;lie_core_snapshot(c,&i);
        if (i.state == LIE_READY) return c;
        pause_short();
    }
    assert(!"ready deadline");return NULL;
}
static lie_prompt_budget_info snapshot(lie_core *c){
    lie_prompt_budget_info info;lie_prompt_budget_info_init(&info);
    assert(lie_core_prompt_budget_snapshot(c,&info,NULL)==LIE_OK);return info;
}
static void stop(lie_core *c){
    lie_core_stop(c);bool stopped=false;
    for(unsigned n=0;n<5000;++n){lie_core_info i;lie_core_snapshot(c,&i);
        if(i.state==LIE_STOPPED){stopped=true;break;}pause_short();}
    assert(stopped);lie_core_destroy(c);
}
static lie_prompt_budget_info run(lie_core *c,lie_core_request *r,lie_job_info *out){
    lie_job *j=NULL;assert(lie_core_submit(c,r,&j)==0);
    bool done=false;lie_prompt_budget_info budget;
    for(unsigned n=0;n<5000;++n){
        lie_flow_event event;lie_flow_status rc=lie_flow_next(lie_job_flow(j),&event);
        if(rc==LIE_FLOW_OK&&event.end==LIE_FLOW_ACTIVE){
            assert(lie_flow_release(lie_job_flow(j),event.ticket)==LIE_FLOW_OK);
            (void)lie_flow_request(lie_job_flow(j),event.tokens);
        }
        lie_job_snapshot(j,out);
        if(out->retired){
            lie_job_completion_info completion;lie_job_completion_info_init(&completion);
            assert(lie_job_completion_snapshot(j,&completion,NULL)==LIE_OK);
            budget=snapshot(c);
            if(budget.job_id==completion.job_id){done=true;break;}
        }
        pause_short();
    }
    assert(done&&budget.job_id);
    if(!out->prepared){size_t needed=123;
        assert(lie_job_prompt_tokens(j,NULL,0,&needed)==LIE_INVALID&&needed==123);}
    lie_job_release(j);
    lie_prompt_budget_info saved=snapshot(c);
    assert(!memcmp(&budget,&saved,sizeof(budget)));return budget;
}
int main(void){
    lie_core *c=start();lie_prompt_budget_info b=snapshot(c);
    assert(!b.observed&&!b.job_id&&!b.prompt_tokens_valid);
    lie_prompt_budget_info bad=b;bad.abi_version++;lie_prompt_budget_info saved=bad;
    assert(lie_core_prompt_budget_snapshot(c,&bad,NULL)==LIE_INVALID&&!memcmp(&bad,&saved,sizeof(bad)));
    bad=b;bad.struct_bytes--;saved=bad;
    assert(lie_core_prompt_budget_snapshot(c,&bad,NULL)==LIE_INVALID&&!memcmp(&bad,&saved,sizeof(bad)));
    assert(lie_core_prompt_budget_snapshot(NULL,&b,NULL)==LIE_INVALID);
    assert(lie_core_prompt_budget_snapshot(c,NULL,NULL)==LIE_INVALID);
    lie_prompt_budget_info_init(NULL);
    lie_core_request r;lie_core_request_init(&r);lie_job_info job;
    char text[kContext+2];memset(text,'a',sizeof(text));
    r.kind=LIE_INPUT_TEXT;r.text=text;r.text_bytes=8;r.max_tokens=4;
    b=run(c,&r,&job);
    assert(b.observed&&b.prompt_tokens_valid&&b.fits_context_budget&&!b.automatic_output);
    assert(b.context_tokens==kContext&&b.prompt_tokens_required==8&&b.requested_output_tokens==4&&b.output_limit==4&&b.tokenizer_status==LIE_OK);
    r.text_bytes=kContext+1;b=run(c,&r,&job);
    assert(job.finish==LIE_FINISH_INVALID&&!strcmp(job.error,"context_budget_exceeded"));
    assert(b.observed&&b.prompt_tokens_valid&&!b.fits_context_budget&&b.prompt_tokens_required==kContext+1&&b.tokenizer_status==LIE_BUFFER_SMALL);
    r.text_bytes=kContext;b=run(c,&r,&job);
    assert(job.finish==LIE_FINISH_INVALID&&b.prompt_tokens_required==kContext&&!b.fits_context_budget&&b.tokenizer_status==LIE_OK);
    int32_t tokens[kContext-4]={0};lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
    r.tokens=tokens;r.token_count=kContext-4;r.max_tokens=8;b=run(c,&r,&job);
    assert(job.finish==LIE_FINISH_INVALID&&b.prompt_tokens_required==kContext-4&&b.requested_output_tokens==8&&!b.fits_context_budget);
    r.max_tokens=0;b=run(c,&r,&job);
    assert(b.fits_context_budget&&b.automatic_output&&b.requested_output_tokens==0&&b.output_limit==4);
    lie_chat_message messages[]={{LIE_CHAT_SYSTEM,"TRUNCATION-FIXTURE",18},
        {LIE_CHAT_USER,text,kContext/2},{LIE_CHAT_ASSISTANT,text,kContext/4},{LIE_CHAT_USER,text,kContext/2}};
    lie_core_request_init(&r);r.kind=LIE_INPUT_MESSAGES;r.chat.messages=messages;r.chat.count=4;
    r.max_tokens=8;r.truncate_oldest=true;b=run(c,&r,&job);
    assert(b.fits_context_budget&&b.prompt_tokens_required==4+kContext/2&&b.tokenizer_status==LIE_OK);
    fake_tokenizer_fault(true);lie_core_request_init(&r);r.kind=LIE_INPUT_TEXT;r.text=text;r.text_bytes=8;r.max_tokens=4;
    b=run(c,&r,&job);fake_tokenizer_fault(false);
    assert(job.finish==LIE_FINISH_INVALID&&!strcmp(job.error,"synthetic_tokenizer_failure"));
    assert(b.observed&&!b.prompt_tokens_valid&&!b.fits_context_budget&&b.tokenizer_status==LIE_INVALID);
    b=snapshot(c);lie_core_stop(c);
    for(unsigned n=0;n<5000;++n){lie_core_info i;lie_core_snapshot(c,&i);if(i.state==LIE_STOPPED)break;pause_short();}
    saved=snapshot(c);assert(!memcmp(&b,&saved,sizeof(b)));stop(c);
    puts("{\"CPU_fixture_only\":true,\"budget_cases\":7,\"ABI_refusals\":4,\"physical_prompt_access_unchanged\":true}");
    return 0;
}
