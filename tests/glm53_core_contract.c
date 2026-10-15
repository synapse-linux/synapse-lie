/* SPDX-License-Identifier: MIT */
/* Real GLM provider plus the canonical worker, with literal mock device output.
 * No GPU, original weights, or CPU model forward. */
#define main lie_glm53_provider_fixture_main
#include "glm53_executor_contract.c"
#undef main
#include "lie/core.h"
#include <assert.h>
#include <errno.h>
#include <poll.h>

static void wait_core(lie_core *core,lie_core_state wanted) {
    for(unsigned i=0;i<5000;++i){
        lie_core_info state;lie_core_snapshot(core,&state);
        if(state.state==wanted)return;
        if(state.state==LIE_FAILED){fprintf(stderr,"Core failed: %s\n",state.error);assert(0);}
        struct timespec delay={0,1000000};nanosleep(&delay,NULL);
    }
    assert(!"GLM core deadline");
}
static void request(lie_core *core,lie_input_kind kind) {
    lie_core_request r;lie_core_request_init(&r);
    int32_t input[]={1,2,3};lie_chat_message message={LIE_CHAT_USER,"hello",5};
    r.kind=kind;r.max_tokens=3;
    if(kind==LIE_INPUT_TOKENS){r.tokens=input;r.token_count=3;}
    else {r.chat.messages=&message;r.chat.count=1;r.chat.reasoning.effort=LIE_REASONING_LOW;}
    lie_job *job=NULL;assert(lie_core_submit(core,&r,&job)==0 && job);
    assert(lie_flow_request(lie_job_flow(job),3)==LIE_FLOW_OK);
    unsigned count=0;bool done=false;
    for(unsigned i=0;i<5000 && !done;++i){
        lie_flow_event event;lie_flow_status status=lie_flow_next(lie_job_flow(job),&event);
        if(status==LIE_FLOW_WOULD_BLOCK){
            struct pollfd fd={lie_flow_fd(lie_job_flow(job),LIE_FLOW_OUTPUT_READY),POLLIN,0};
            assert(poll(&fd,1,1)>=0);
            assert(lie_flow_drain(lie_job_flow(job),LIE_FLOW_OUTPUT_READY)==LIE_FLOW_OK);
            continue;
        }
        assert(status==LIE_FLOW_OK);
        if(event.end!=LIE_FLOW_ACTIVE){
            if(event.end!=LIE_FLOW_COMPLETE){lie_job_info state;lie_job_snapshot(job,&state);fprintf(stderr,"Job failed: %s\n",state.error);}
            assert(event.end==LIE_FLOW_COMPLETE);done=true;
        } else {
            assert(event.token_offset==count);count+=(unsigned)event.tokens;
            assert(lie_flow_release(lie_job_flow(job),event.ticket)==LIE_FLOW_OK);
        }
    }
    assert(done && count==3);
    lie_job_info state;lie_job_snapshot(job,&state);
    assert(state.output_tokens==3 && state.finish==LIE_FINISH_LENGTH && state.timing_valid);
    lie_job_release(job);
}
static void unsupported_prefix_cache(void) {
    char directory[]="/tmp/lie-glm-prefix-refusal-XXXXXX",store[512];
    assert(mkdtemp(directory));
    assert(snprintf(store,sizeof(store),"%s/store",directory)<(int)sizeof(store));
    for(unsigned disk=0;disk<2;++disk){
        lie_core_options options={.model_path="literal-mock-only",.context=128,.chunk=2,.max_active=1};
        if(disk)options.ssd=(lie_store_options){.directory=store,.quota_bytes=1024*1024,.staging_bytes=65536};
        else options.prefix_cache_bytes=65536;
        unsigned before_opens=opens,before_steps=steps;
        lie_core *core=lie_core_create(&options);assert(core);wait_core(core,LIE_FAILED);
        lie_core_info state;lie_core_snapshot(core,&state);
        assert(strstr(state.error,"provider has no component-state support"));
        assert(!state.ssd.enabled&&!state.ssd.pending&&!state.ssd.lookups&&!state.ssd.writes);
        /* Unsupported state cannot fall back to another codec, open a store
         * or create a numerical session. The common owner reports refusal. */
        assert(access(store,F_OK)==-1&&errno==ENOENT);
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        assert(opens==before_opens&&steps==before_steps&&!live_sessions);
    }
    assert(!rmdir(directory));
}
static void unsupported_vision(void) {
    for(unsigned joint=0;joint<2;++joint){
        lie_core_options options={.model_path="literal-mock-only",.context=128,
            .chunk=2,.max_active=1,.vision_model_path="literal-projector-only"};
        if(joint)options.mtp_model_path="literal-mock-only";
        unsigned before_models=model_admissions,before_opens=opens,before_steps=steps;
        lie_core *core=lie_core_create(&options);assert(core);wait_core(core,LIE_FAILED);
        lie_core_info state;lie_core_snapshot(core,&state);
        assert(strstr(state.error,"does not implement this capability"));
        assert(!state.active&&!state.queued&&!state.vision.max_images);
        lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
        /* Actual GLM capability refusal: no target admission, numerical
         * session or plaintext fallback, including the combined mode. */
        assert(model_admissions==before_models&&opens==before_opens&&
               steps==before_steps&&!live_sessions);
    }
}
int main(void) {
    lie_core_options options={.model_path="literal-mock-only",.context=128,.chunk=2,.max_active=1};
    lie_core *core=lie_core_create(&options);assert(core);wait_core(core,LIE_READY);
    request(core,LIE_INPUT_TOKENS);
    request(core,LIE_INPUT_MESSAGES);
    lie_core_stop(core);wait_core(core,LIE_STOPPED);lie_core_destroy(core);
    assert(live_sessions==0);
    unsupported_prefix_cache();
    unsupported_vision();
    puts("GLM canonical core contract passed; mock device only, not inference");
    return 0;
}
