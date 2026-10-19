/* SPDX-License-Identifier: MIT */
/* ABI lifetime/control fixture: literal synthetic logits and mock sessions.
 * No original weights, GPU access or CPU numerical model forward. */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "lie/glm53_tokenizer.h"
#include "lie/execution.h"
#include "lie/mtp.h"
#include "lie/prefill.h"
#include "../src/models/glm53/batch_internal.h"
#include "../src/models/glm53/matrix_plan.h"
#include "../src/models/glm53/session_internal.h"
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifndef LIE_GLM53_BATCH_PREFILL
#define LIE_GLM53_BATCH_PREFILL 0
#endif
#ifndef LIE_GLM53_PREFILL_CHUNK4096
#define LIE_GLM53_PREFILL_CHUNK4096 0
#endif
struct lie_glm53_session {
    unsigned position, cancelled, mtp, predictor_position, pending_valid;
    int32_t pending_token;
    unsigned target_checkpoint, target_pending, predictor_checkpoint, predictor_active;
};
struct lie_glm53_model {unsigned unused;};
struct lie_glm53_tokenizer {unsigned unused;};
struct lie_gguf_catalog {unsigned unused;};
static struct lie_glm53_model weights;
static struct lie_glm53_tokenizer tokenizer;
static struct lie_gguf_catalog catalog;
static const lie_glm53_info info={.vocab=8,.all_weights_bytes=123456,.ar_ready=1,.mtp_ready=1};
static unsigned checks,steps,opens,closes,live_sessions,tokenizer_calls;
static uint32_t session_open_chunk,mtp_session_open_chunk;
static unsigned catalog_resolutions,model_admissions,resolved_session_opens;
static lie_glm53_matrix_catalog admitted_catalog;
static lie_glm53_dispatch_observer *mock_observer;
static unsigned prefill_steps,decode_steps;
static unsigned greedy_steps,lazy_logit_reads;
static unsigned prefill_calls;
static int32_t mtp_proposals[3],mtp_target_after[3],mtp_extra_after;
static unsigned mtp_step_count,mtp_capture_count,mtp_reconciled_count;
static int32_t mtp_reconciled_tokens[4];
static float mtp_reconciled_hidden[4];
static unsigned fail_on_step;
static int failure,stop_next,cancel_on_step;
static unsigned close_failures,stack_restore_failures;
extern int __real_sigaltstack(const stack_t *,stack_t *);
int __wrap_sigaltstack(const stack_t *in,stack_t *out) {
    if(stack_restore_failures){--stack_restore_failures;return -1;}
    return __real_sigaltstack(in,out);
}
static void *library_stack;
static lie_sequence *shared;
static unsigned catalog_open_faults,catalog_close_faults,model_close_faults;
static int missing_mtp;
#define CHECK(x) do {if(!(x)){fprintf(stderr,"Check failed %d: %s\n",__LINE__,#x);exit(1);}++checks;}while(0)
lie_status lie_gguf_catalog_open(const char *p,lie_gguf_catalog **out,lie_error *e) {
    CHECK(p!=NULL);*out=&catalog;
    if(catalog_open_faults){--catalog_open_faults;if(e)snprintf(e->message,sizeof(e->message),"catalog open fault");return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
void lie_gguf_catalog_close(lie_gguf_catalog **p){if(p)*p=NULL;}
lie_status lie_gguf_catalog_close_checked(lie_gguf_catalog **p,lie_error *e){
    if(p&&*p&&catalog_close_faults){--catalog_close_faults;if(e)snprintf(e->message,sizeof(e->message),"catalog close fault");return LIE_BACKEND_FAILED;}
    lie_gguf_catalog_close(p);return LIE_OK;
}
lie_status lie_glm53_tokenizer_open(const lie_gguf_catalog *c,lie_glm53_tokenizer **out,lie_error *e){
    (void)e;CHECK(c==&catalog);*out=&tokenizer;return LIE_OK;
}
void lie_glm53_tokenizer_close(lie_glm53_tokenizer **p){if(p)*p=NULL;}
lie_status lie_glm53_model_admit(lie_gguf_catalog **c,lie_glm53_model **out,lie_error *e){
    (void)e;CHECK(c && *c==&catalog);*c=NULL;*out=&weights;
    ++model_admissions;return LIE_OK;
}
void lie_glm53_model_close(lie_glm53_model **p){if(p)*p=NULL;}
lie_status lie_glm53_model_close_checked(lie_glm53_model **p,lie_error *e){
    if(p&&*p&&model_close_faults){--model_close_faults;if(e)snprintf(e->message,sizeof(e->message),"model catalog close fault");return LIE_BACKEND_FAILED;}
    lie_glm53_model_close(p);return LIE_OK;
}
const lie_glm53_info *lie_glm53_model_info(const lie_glm53_model *m){
    CHECK(m==&weights);
    if(missing_mtp){static lie_glm53_info alternate;alternate=info;alternate.mtp_ready=0;return &alternate;}
    return &info;
}
lie_status lie_glm53_matrix_catalog_from_model(const lie_glm53_model *m,
    const lie_glm53_matrix_profile *profile,lie_glm53_matrix_catalog *out,
    lie_error *e) {
    (void)e;CHECK(m==&weights && profile && out);
    memset(out,0,sizeof(*out));
    const lie_glm53_role roles[]={LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,LIE_GLM53_KDA_V};
    for(unsigned i=0;i<3;++i){
        const lie_glm53_role role=roles[i];out->valid[role]=1;
        for(unsigned phase=0;phase<2;++phase)
            out->plans[phase][role]=(lie_glm53_matrix_plan){
                .variant=GLM53_MATRIX_GENERIC,
                .reason=GLM53_MATRIX_PROFILE_DISABLED,
                .gguf_type=i==2?GLM53_GGUF_Q8_0:GLM53_GGUF_Q4_K,
                .k=4096,.m=8192,.experts=1,.decode=phase==1};
    }
    out->kda_qkv_grouped=profile->kda_qkv_group_enabled &&
        profile->qwen_decode_enabled;
    admitted_catalog=*out;
    ++catalog_resolutions;
    return LIE_OK;
}
lie_status lie_glm53_state_plan(const lie_glm53_model *m,uint32_t context,lie_glm53_state_capacity *p,lie_error *e){
    (void)e;CHECK(m==&weights && context>0);*p=(lie_glm53_state_capacity){.total_bytes=99};return LIE_OK;
}
int lie_glm53_is_stop(const lie_glm53_model *m,uint32_t token){CHECK(m==&weights);return token==7;}
lie_status lie_glm53_tokenize(const lie_glm53_tokenizer *t,const char *p,size_t n,int special,
                             int32_t *out,size_t capacity,size_t *required,lie_error *e){
    (void)e;CHECK(t==&tokenizer && p!=NULL);++tokenizer_calls;
    if(special)CHECK((n==51 && !memcmp(p,"[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>",n)) ||
                    (n==20 && !memcmp(p,"<|assistant|><think>",n)));
    *required=1;if(!capacity)return LIE_BUFFER_SMALL;out[0]=special?4:2;return LIE_OK;
}
lie_status lie_glm53_token_bytes(const lie_glm53_tokenizer *t,int32_t token,void *out,size_t c,size_t *n,lie_error *e){
    (void)e;CHECK(t==&tokenizer && token>=0 && token<8);*n=1;if(!c)return LIE_BUFFER_SMALL;*(char *)out='x';return LIE_OK;
}
lie_status lie_glm53_token_is_control(const lie_glm53_tokenizer *t,int32_t token,
    uint32_t *out,lie_error *e){
    (void)e;CHECK(t==&tokenizer);
    if(!out || token<0 || token>=8)return LIE_INVALID;
    *out=token==4 || token==7;return LIE_OK;
}
lie_status lie_glm53_session_open(const lie_glm53_model *m,uint32_t context,lie_glm53_session **out,lie_error *e){
    (void)e;CHECK(m==&weights && context>0);++opens;*out=NULL;
    if(failure==4 || failure==5){
        CHECK(!library_stack);library_stack=malloc(79040);CHECK(library_stack!=NULL);
        stack_t replacement={.ss_sp=library_stack,.ss_size=79040};
        CHECK(sigaltstack(&replacement,NULL)==0);
        if(failure==4)return LIE_RESOURCE_LIMIT;
    }
    if(failure==1)return LIE_RESOURCE_LIMIT;
    if(failure==3)return LIE_BACKEND_FAILED;
    *out=calloc(1,sizeof(**out));CHECK(*out!=NULL);++live_sessions;
    return failure==6?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_glm53_session_open_mtp(const lie_glm53_model *m,uint32_t context,lie_glm53_session **out,lie_error *e){
    lie_status status=lie_glm53_session_open(m,context,out,e);
    if(status==LIE_OK)(*out)->mtp=1;
    return status;
}
lie_status lie_glm53_session_open_with_prefill_chunk(const lie_glm53_model *m,
    uint32_t context,uint32_t chunk,lie_glm53_session **out,lie_error *e){
    session_open_chunk=chunk;
    return lie_glm53_session_open(m,context,out,e);
}
lie_status lie_glm53_session_open_mtp_with_prefill_chunk(const lie_glm53_model *m,
    uint32_t context,uint32_t chunk,lie_glm53_session **out,lie_error *e){
    mtp_session_open_chunk=chunk;
    return lie_glm53_session_open_mtp(m,context,out,e);
}
lie_status lie_glm53_session_open_resolved(const lie_glm53_model *m,
    const lie_glm53_matrix_catalog *resolved,
    lie_glm53_dispatch_observer *observer,uint32_t context,uint32_t chunk,
    bool mtp,lie_glm53_session **out,lie_error *e) {
    CHECK(resolved && !memcmp(resolved,&admitted_catalog,sizeof(*resolved)));
    CHECK(observer && observer->plan && observer->plan->supported);
    mock_observer=observer;
    CHECK(catalog_resolutions==model_admissions);
    ++resolved_session_opens;
    return mtp?lie_glm53_session_open_mtp_with_prefill_chunk(m,context,chunk,out,e):
        lie_glm53_session_open_with_prefill_chunk(m,context,chunk,out,e);
}
lie_status lie_glm53_session_close(lie_glm53_session **s,lie_error *e){
    if(!s || !*s)return LIE_OK;
    if(close_failures){--close_failures;if(e)snprintf(e->message,sizeof(e->message),"Session close fault");return LIE_BACKEND_FAILED;}
    free(*s);*s=NULL;++closes;--live_sessions;return LIE_OK;
}
lie_status lie_glm53_session_step_phase(lie_glm53_session *s,lie_glm53_phase phase,int32_t token,float *out,size_t n,lie_error *e){
    (void)e;CHECK(s!=NULL && n==8 && token>=0 && token<8);++steps;
    CHECK(phase==LIE_GLM53_PREFILL || phase==LIE_GLM53_DECODE);
    if(phase==LIE_GLM53_PREFILL)++prefill_steps;else ++decode_steps;
    if(failure==2 && (!fail_on_step || steps==fail_on_step))return LIE_BACKEND_FAILED;
    if(s->cancelled)return LIE_CANCELLED;
    /* Synthetic host-launch witness; no GPU kernel is executed here. */
    lie_glm53_dispatch_observe(mock_observer,phase==LIE_GLM53_DECODE,
        LIE_GLM53_KDA_Q,GLM53_MATRIX_GENERIC);
    static const float fixture[]={0,0,2,0,0,0,0,0};memcpy(out,fixture,sizeof(fixture));
    if(stop_next){out[7]=3;stop_next=0;}++s->position;
    if(s->mtp){s->pending_valid=1;s->pending_token=token;s->predictor_position=s->position-1;}
    if(cancel_on_step)lie_sequence_cancel(shared);
    return LIE_OK;
}
lie_status lie_glm53_session_read_logits(lie_glm53_session *s,float *out,
    size_t n,lie_error *e){(void)e;if(!s||!out||n<8)return LIE_INVALID;
    ++lazy_logit_reads;
    for(size_t i=0;i<n;++i)out[i]=-8.0f;
    out[2]=2.0f;
    return LIE_OK;}
lie_status lie_glm53_session_step_greedy(lie_glm53_session *s,
    lie_glm53_phase phase,int32_t token,int32_t *best,lie_error *e){
    float logits[8];if(!best)return LIE_INVALID;
    lie_status status=lie_glm53_session_step_phase(s,phase,token,logits,8,e);
    if(status==LIE_OK){
        *best=0;
        for(int32_t i=1;i<8;++i)
            if(logits[i]>logits[*best])*best=i;
        ++greedy_steps;
    }
    return status;
}
uint32_t lie_glm53_session_position(const lie_glm53_session *s){return s?s->position:0;}
lie_status lie_glm53_session_prefill(lie_glm53_session *s,const int32_t *tokens,
    size_t count,float *out,size_t capacity,lie_error *e) {
    CHECK(count>0);++prefill_calls;
    for(size_t i=0;i<count;++i) {
        lie_status status=lie_glm53_session_step_phase(s,LIE_GLM53_PREFILL,tokens[i],out,capacity,e);
        if(status!=LIE_OK)return status;
    }
    return LIE_OK;
}
static void mtp_set_logits(float *out,size_t capacity,int32_t best){
    for(size_t i=0;i<capacity;++i)out[i]=-8.0f;
    if(best>=0 && (size_t)best<capacity)out[best]=8.0f;
}
lie_status lie_glm53_session_mtp_draft_begin(lie_glm53_session *s,lie_error *e){
    (void)e;CHECK(s&&s->mtp&&!s->predictor_active);s->predictor_active=1;
    s->predictor_checkpoint=s->predictor_position;mtp_step_count=0;return LIE_OK;
}
lie_status lie_glm53_session_mtp_step(lie_glm53_session *s,int32_t token,
    const float *input_hidden,size_t input_hidden_count,int32_t *next_token,
    float *output_hidden,size_t output_hidden_count,lie_error *e){
    (void)e;CHECK(s&&s->predictor_active&&next_token&&output_hidden);
    CHECK(output_hidden_count==4096);
    if(!mtp_step_count){CHECK(!input_hidden&&!input_hidden_count&&s->pending_valid&&token==s->pending_token);}
    else CHECK(input_hidden&&input_hidden_count>=4096&&token==mtp_proposals[mtp_step_count-1]);
    *next_token=mtp_proposals[mtp_step_count];
    for(size_t i=0;i<output_hidden_count;++i)output_hidden[i]=(float)(mtp_step_count+1u);
    s->pending_valid=0;++s->predictor_position;++mtp_step_count;return LIE_OK;
}
lie_status lie_glm53_session_prefill_mtp_capture(lie_glm53_session *s,
    const int32_t *tokens,size_t count,float *position_logits,size_t logits_capacity,
    float *target_hidden,size_t hidden_capacity,lie_error *e){
    (void)e;CHECK(s&&s->mtp&&tokens&&count&&position_logits&&target_hidden);
    CHECK(!s->target_pending&&logits_capacity>=count*8&&hidden_capacity>=count*4096);
    s->target_checkpoint=s->position;s->target_pending=(unsigned)count;
    for(size_t row=0;row<count;++row){
        int32_t best=count==1?mtp_extra_after:mtp_target_after[row];
        mtp_set_logits(position_logits+row*8,8,best);
        for(size_t i=0;i<4096;++i)target_hidden[row*4096+i]=(float)(tokens[row]+10);
    }
    s->position+=(unsigned)count;++mtp_capture_count;return LIE_OK;
}
lie_status lie_glm53_session_prefill_mtp_verify(lie_glm53_session *s,
    const int32_t *tokens,size_t count,int32_t *target_tokens,
    size_t target_token_capacity,float *target_hidden,size_t hidden_capacity,
    lie_error *e){
    (void)e;CHECK(s&&s->mtp&&tokens&&count&&target_tokens&&target_hidden);
    CHECK(!s->target_pending&&target_token_capacity>=count&&hidden_capacity>=count*4096);
    s->target_checkpoint=s->position;s->target_pending=(unsigned)count;
    for(size_t row=0;row<count;++row){
        target_tokens[row]=mtp_target_after[row];
        for(size_t i=0;i<4096;++i)target_hidden[row*4096+i]=(float)(tokens[row]+10);
    }
    s->position+=(unsigned)count;++mtp_capture_count;return LIE_OK;
}
lie_status lie_glm53_session_mtp_commit_prefix(lie_glm53_session *s,
    uint32_t accepted,lie_error *e){
    (void)e;CHECK(s&&s->mtp&&s->target_pending&&accepted<=s->target_pending);
    s->position=s->target_checkpoint+accepted;s->target_pending=0;return LIE_OK;
}
lie_status lie_glm53_session_mtp_reconcile_verified(lie_glm53_session *s,
    const int32_t *tokens,size_t count,const float *hidden,size_t hidden_count,lie_error *e){
    (void)e;CHECK(s&&s->mtp&&s->predictor_active&&!s->target_pending);
    CHECK(count<=4&&hidden_count>=count*4096&&(!count||(tokens&&hidden)));
    CHECK(s->position==s->predictor_checkpoint+1u+count);
    mtp_reconciled_count=(unsigned)count;
    for(size_t i=0;i<count;++i){mtp_reconciled_tokens[i]=tokens[i];mtp_reconciled_hidden[i]=hidden[i*4096];}
    s->predictor_position=s->position-1u;s->pending_valid=count!=0;
    if(count)s->pending_token=tokens[count-1];
    s->predictor_active=0;return s->cancelled?LIE_CANCELLED:LIE_OK;
}
void lie_glm53_session_cancel(lie_glm53_session *s){if(s)s->cancelled=1;}
static lie_model *model(lie_error *e,unsigned context,unsigned chunk){
    lie_model *m=NULL;lie_model_options o={.abi_version=LIE_EXECUTOR_ABI,
        .struct_bytes=sizeof(o),.context_tokens=context,.prefill_chunk_tokens=chunk};
    CHECK(lie_backend_open("synthetic-only",&o,&m,e)==LIE_OK && m);return m;
}
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_MTP
static void mtp_reset(void){
    memset(mtp_proposals,0,sizeof(mtp_proposals));
    memset(mtp_target_after,0,sizeof(mtp_target_after));
    mtp_extra_after=4;mtp_step_count=mtp_capture_count=mtp_reconciled_count=0;
    memset(mtp_reconciled_tokens,0,sizeof(mtp_reconciled_tokens));
    memset(mtp_reconciled_hidden,0,sizeof(mtp_reconciled_hidden));
}
static void mtp_prepare(lie_error *e,lie_model **m,lie_sequence **s){
    char path[]="/tmp/lie-glm53-mtp-contract-XXXXXX";
    int fd=mkstemp(path);CHECK(fd>=0);CHECK(close(fd)==0);
    lie_model_options o={.abi_version=LIE_EXECUTOR_ABI,.struct_bytes=sizeof(o),
        .context_tokens=32,.prefill_chunk_tokens=8};
    CHECK(lie_backend_open_mtp(path,&o,1,path,0,m,e)==LIE_OK && *m);
    CHECK(unlink(path)==0);
    lie_model_info model_info;lie_mtp_info mtp_info;
    CHECK(lie_model_get_info(*m,&model_info,e)==LIE_OK && model_info.speculative_supported==1);
    CHECK(lie_model_mtp_info(*m,&mtp_info,e)==LIE_OK && mtp_info.max_draft_tokens==3 &&
          mtp_info.max_output_tokens==4 && !mtp_info.prefix_state_supported);
    CHECK(lie_sequence_create(*m,s,e)==LIE_OK && *s);
    CHECK(mtp_session_open_chunk==8);
    int32_t prompt[]={1,2,3};CHECK(lie_sequence_prefill(*s,prompt,3,e)==LIE_OK);
}
static void mtp_close(lie_error *e,lie_model **m,lie_sequence **s){
    CHECK(lie_sequence_close(s,e)==LIE_OK && !*s);
    CHECK(lie_model_close(m,e)==LIE_OK && !*m);
}
#endif
static void mtp_contract_tests(lie_error *e){
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_MTP
    lie_model *m=NULL;lie_sequence *s=NULL;lie_mtp_outcome out;uint32_t limit;
    mtp_reset();mtp_proposals[0]=mtp_proposals[1]=mtp_proposals[2]=2;
    mtp_target_after[0]=mtp_target_after[1]=2;mtp_target_after[2]=4;mtp_extra_after=5;
    mtp_prepare(e,&m,&s);limit=4;
    CHECK(lie_sequences_decode_mtp(&s,&limit,1,&out,e)==LIE_OK);
    CHECK(out.status==LIE_OK&&out.emitted==4&&!out.stop&&out.drafted==3&&out.accepted==3&&out.position==7);
    CHECK(out.tokens[0]==2&&out.tokens[1]==2&&out.tokens[2]==2&&out.tokens[3]==4);
    CHECK(mtp_reconciled_count==4&&mtp_reconciled_tokens[3]==4);
    CHECK(mtp_reconciled_hidden[0]==12&&mtp_reconciled_hidden[3]==14);
    mtp_close(e,&m,&s);

    mtp_reset();mtp_proposals[0]=2;mtp_proposals[1]=1;mtp_proposals[2]=2;
    mtp_target_after[0]=3;mtp_target_after[1]=2;mtp_target_after[2]=2;mtp_extra_after=6;
    mtp_prepare(e,&m,&s);limit=4;
    CHECK(lie_sequences_decode_mtp(&s,&limit,1,&out,e)==LIE_OK);
    CHECK(out.emitted==2&&!out.stop&&out.drafted==3&&out.accepted==1&&out.position==5);
    CHECK(out.tokens[0]==2&&out.tokens[1]==3&&mtp_reconciled_count==2);
    CHECK(mtp_reconciled_hidden[0]==12&&mtp_reconciled_hidden[1]==13);
    mtp_close(e,&m,&s);

    mtp_reset();mtp_proposals[0]=2;mtp_proposals[1]=7;mtp_proposals[2]=1;
    mtp_target_after[0]=7;mtp_target_after[1]=2;mtp_target_after[2]=2;
    mtp_prepare(e,&m,&s);limit=4;
    CHECK(lie_sequences_decode_mtp(&s,&limit,1,&out,e)==LIE_OK);
    CHECK(out.emitted==1&&out.stop&&out.drafted==2&&out.accepted==1&&out.position==4);
    CHECK(out.tokens[0]==2&&mtp_reconciled_count==1&&mtp_reconciled_tokens[0]==2);
    mtp_close(e,&m,&s);

    mtp_reset();mtp_prepare(e,&m,&s);lie_decode_result single={0};
    CHECK(lie_sequence_decode(s,&single,e)==LIE_OK&&single.emitted==1&&single.token==2&&single.position==4);
    CHECK(mtp_reconciled_count==1&&mtp_reconciled_tokens[0]==2);
    mtp_close(e,&m,&s);

    mtp_reset();mtp_prepare(e,&m,&s);int32_t stop_frontier[]={1,2,3,4};
    stop_next=1;CHECK(lie_sequence_prefill(s,stop_frontier,4,e)==LIE_OK);limit=4;
    CHECK(lie_sequences_decode_mtp(&s,&limit,1,&out,e)==LIE_OK);
    CHECK(out.status==LIE_OK&&!out.emitted&&out.stop&&out.position==4&&!mtp_step_count&&!mtp_capture_count);
    mtp_close(e,&m,&s);

    mtp_reset();mtp_prepare(e,&m,&s);lie_sequence_cancel(s);limit=4;
    CHECK(lie_sequences_decode_mtp(&s,&limit,1,&out,e)==LIE_OK&&out.status==LIE_CANCELLED);
    mtp_close(e,&m,&s);
#else
    lie_model *m=NULL;
    lie_model_options options={.abi_version=LIE_EXECUTOR_ABI,.struct_bytes=sizeof(options),
        .context_tokens=32,.prefill_chunk_tokens=8};
    CHECK(lie_backend_open_mtp("fixture",&options,1,"fixture",1,&m,e)==LIE_UNSUPPORTED && !m);
#endif
}
static void *other_thread(void *arg){
    lie_model *m=arg;lie_error e={{0}};lie_model_info i;lie_model *copy=m;lie_sequence *s=shared;
    CHECK(lie_model_get_info(m,&i,&e)==LIE_WRONG_OWNER);
    uint32_t control=99;size_t required=99;
    lie_reasoning_format format={.abi_version=LIE_REASONING_FORMAT_ABI,.struct_bytes=sizeof(format)};
    CHECK(lie_model_get_reasoning_format(m,&format,&e)==LIE_WRONG_OWNER && !format.supported);
    CHECK(lie_model_token_is_control(m,4,&control,&e)==LIE_WRONG_OWNER && control==99);
    CHECK(lie_model_tokenize_literal(m,"<think>",7,NULL,0,&required,&e)==LIE_WRONG_OWNER && required==99);
    CHECK(lie_model_close(&copy,&e)==LIE_WRONG_OWNER && copy==m);
    CHECK(lie_sequence_close(&s,&e)==LIE_WRONG_OWNER && s==shared);
    lie_sequence_cancel(shared);return NULL;
}
static void *stack_replacement_thread(void *unused){
    (void)unused;lie_error e={{0}};stack_t before,after;CHECK(sigaltstack(NULL,&before)==0);
    for(failure=4;failure<=5;++failure){
        lie_model *m=model(&e,8,3);lie_sequence *s=NULL;
        lie_status expected=failure==4?LIE_RESOURCE_LIMIT:LIE_OK;
        CHECK(lie_sequence_create(m,&s,&e)==expected);
        if(s)CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s);
        CHECK(sigaltstack(NULL,&after)==0 && after.ss_sp==before.ss_sp && after.ss_size==before.ss_size &&
              (after.ss_flags&SS_DISABLE)==(before.ss_flags&SS_DISABLE));
        free(library_stack);library_stack=NULL;CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    }
    failure=0;return NULL;
}
static void canonical_policy_contract(void) {
    lie_error e={{0}};lie_model *m=NULL;lie_sequence *s=NULL;
    lie_model_options options={.abi_version=LIE_EXECUTOR_ABI,.struct_bytes=sizeof(options),
        .context_tokens=8,.prefill_chunk_tokens=3,.rope_profile=LIE_ROPE_YARN2};
    CHECK(lie_backend_open("fixture",&options,&m,&e)==LIE_UNSUPPORTED && !m);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    uint32_t is_stop=99;
    CHECK(lie_model_token_is_stop(m,-1,&is_stop,&e)==LIE_INVALID && is_stop==99);
    CHECK(lie_model_token_is_stop(m,7,&is_stop,&e)==LIE_OK && is_stop==1);
    CHECK(lie_model_token_is_stop(m,2,&is_stop,&e)==LIE_OK && is_stop==0);
    uint32_t control=99;int32_t literal=-1;size_t literal_count=0;
    CHECK(lie_model_token_is_control(m,-1,&control,&e)==LIE_INVALID && control==99);
    CHECK(lie_model_token_is_control(m,4,&control,&e)==LIE_OK && control==1);
    CHECK(lie_model_token_is_control(m,2,&control,&e)==LIE_OK && control==0);
    CHECK(lie_model_tokenize_literal(m,"<think>",7,&literal,1,&literal_count,&e)==LIE_OK);
    CHECK(literal_count==1 && literal==2); /* mock ordinary ID, not framing ID4 */
    lie_reasoning_format format={.abi_version=LIE_REASONING_FORMAT_ABI,.struct_bytes=sizeof(format)};
    CHECK(lie_model_get_reasoning_format(m,&format,&e)==LIE_OK && format.supported==1);
    CHECK(!strcmp(format.open_text,"<think>") && !strcmp(format.close_marker,"</think>"));
    CHECK(!format.close_text[0]); /* existing natural-only reasoning */
    format.abi_version++;lie_reasoning_format saved_format=format;
    CHECK(lie_model_get_reasoning_format(m,&format,&e)==LIE_INVALID);
    CHECK(!memcmp(&format,&saved_format,sizeof(format)));
    CHECK(lie_model_reasoning_close_tokens(m,NULL,0,&literal_count,&e)==LIE_UNSUPPORTED);
    lie_generation_options g={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(g),.top_p=1,.top_k=2};
    CHECK(lie_sequence_configure(s,&g,&e)==LIE_UNSUPPORTED);
    g.top_k=0;g.min_p=0.1;CHECK(lie_sequence_configure(s,&g,&e)==LIE_UNSUPPORTED);
    g.min_p=0;CHECK(lie_sequence_configure(s,&g,&e)==LIE_OK);
    unsigned char scope[32]={0};int32_t input[]={1,2,3};
    CHECK(lie_sequence_configure_prefill(s,2,scope,&e)==LIE_OK);
    CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_INVALID);
    CHECK(lie_sequence_set_eos_policy(s,LIE_EOS_IGNORE,&e)==LIE_OK);
    int32_t terminal=99;CHECK(lie_sequence_terminal_token(s,&terminal,&e)==LIE_OK && terminal==-1);
    stop_next=1;CHECK(lie_sequence_prefill(s,input,1,&e)==LIE_OK);
    CHECK(lie_sequence_set_eos_policy(s,LIE_EOS_STOP,&e)==LIE_INVALID);
    CHECK(lie_sequence_configure_prefill(s,3,scope,&e)==LIE_INVALID);
    lie_decode_result result={0};
    CHECK(lie_sequence_decode(s,&result,&e)==LIE_OK && result.token==7 && result.emitted==1 && !result.stop);
    CHECK(lie_sequence_terminal_token(s,&terminal,&e)==LIE_OK && terminal==-1);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);
    CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    stop_next=1;CHECK(lie_sequence_prefill(s,input,1,&e)==LIE_OK);
    CHECK(lie_sequence_decode(s,&result,&e)==LIE_OK && result.stop && !result.emitted);
    CHECK(lie_sequence_terminal_token(s,&terminal,&e)==LIE_OK && terminal==7);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);
    lie_chat_message message={LIE_CHAT_USER,"hi",2};lie_chat_details detail={0};
    lie_chat_template chat={.messages=&message,.count=1,.details=&detail};
    size_t required=0;int32_t output[4];
    CHECK(lie_model_chat_tokens_ex(m,&chat,output,4,&required,&e)==LIE_OK && required==3);
    chat.reasoning.mode=LIE_THINKING_OFF;
    CHECK(lie_model_chat_tokens_ex(m,&chat,output,4,&required,&e)==LIE_UNSUPPORTED);
    chat.reasoning.mode=LIE_THINKING_ON;detail.reasoning_content="history";
    CHECK(lie_model_chat_tokens_ex(m,&chat,output,4,&required,&e)==LIE_UNSUPPORTED);
    lie_attention_dispatch_info dispatch;
    lie_attention_dispatch_info_init(&dispatch);
    CHECK(lie_model_attention_dispatch_snapshot(m,&dispatch,&e)==LIE_OK && !dispatch.supported);
    lie_kernel_plan_info kernel;lie_kernel_plan_info_init(&kernel);
    CHECK(lie_model_kernel_plan_snapshot(m,&kernel,&e)==LIE_OK);
    CHECK(kernel.supported && kernel.count==7 && kernel.fingerprint);
    CHECK(!strcmp(kernel.provider,"glm53"));
    CHECK(kernel.entries[0].role==LIE_GLM53_KDA_K && kernel.entries[0].phase==0);
    CHECK(kernel.entries[1].role==LIE_GLM53_KDA_Q && kernel.entries[1].phase==0);
    CHECK(kernel.entries[2].role==LIE_GLM53_KDA_V && kernel.entries[2].phase==0);
    CHECK(kernel.entries[3].role==LIE_GLM53_KDA_K && kernel.entries[3].phase==1);
    CHECK(kernel.entries[4].role==LIE_GLM53_KDA_Q && kernel.entries[4].phase==1);
    CHECK(kernel.entries[5].role==LIE_GLM53_KDA_V && kernel.entries[5].phase==1);
    CHECK(kernel.entries[6].role==UINT32_MAX && kernel.entries[6].phase==1);
    CHECK(!strcmp(kernel.entries[6].name,"kda.qkv.group"));
    CHECK(kernel.entries[1].dispatch_count>0 ||
          kernel.entries[4].dispatch_count>0);
    CHECK((kernel.entries[1].observed_route_mask |
           kernel.entries[4].observed_route_mask) & UINT64_C(1));
#if LIE_GLM53_KDA_QKV_DECODE_GROUP && LIE_GLM53_QWEN_PROJECTIONS_DECODE
    CHECK(kernel.entries[6].selected_variant==GLM53_MATRIX_KDA_QKV_GROUP);
#else
    CHECK(kernel.entries[6].selected_variant==GLM53_MATRIX_GENERIC);
#endif
    lie_kernel_plan_info invalid=kernel,prior;
    invalid.struct_bytes++;prior=invalid;
    CHECK(lie_model_kernel_plan_snapshot(m,&invalid,&e)==LIE_INVALID);
    CHECK(!memcmp(&invalid,&prior,sizeof(invalid)));
    CHECK(lie_model_close(&m,&e)==LIE_OK);
}
int main(void){
    lie_error e={{0}};lie_model *m=NULL;lie_sequence *s=NULL,*second=NULL;unsigned before=steps;
    lie_model_options o={.abi_version=LIE_EXECUTOR_ABI,.struct_bytes=sizeof(o),
        .context_tokens=8,.prefill_chunk_tokens=3};
    CHECK(lie_backend_open(NULL,&o,&m,&e)==LIE_INVALID && !m);
    CHECK(lie_backend_open_batch("synthetic",&o,2,&m,&e)==LIE_UNSUPPORTED && !m && !opens);
    m=model(&e,8,3);lie_model_info mi;
    lie_execution_api execution;
    memset(&execution,0xa5,sizeof(execution));
    CHECK(lie_model_execution(m,NULL,&e)==LIE_INVALID);
    CHECK(lie_model_execution(m,&execution,&e)==LIE_UNSUPPORTED);
    CHECK(execution.ready_fd==-1 && !execution.prefill && !execution.decode &&
          !execution.progress && !execution.release);
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_OK && mi.vocab_tokens==8 && mi.native_batch_capacity==1 && mi.session_bytes==99);
#if LIE_GLM53_BATCH_PREFILL
    lie_glm53_batch_plan expected_workspace;
    CHECK(lie_glm53_batch_plan_make_for_prefill(8,3,&expected_workspace,&e)==LIE_OK);
    CHECK(mi.deferred_workspace_bytes==expected_workspace.total_bytes);
#if LIE_GLM53_ROUTER_MATRIX
    CHECK(!strcmp(lie_backend_name(),"LIE-owned-GLM53-HIP-F32router-prefill-candidate"));
#elif LIE_GLM53_BF16_MATRIX
    CHECK(!strcmp(lie_backend_name(),"LIE-owned-GLM53-HIP-BF16matrix-prefill-candidate"));
#elif LIE_GLM53_KYOJIN_KDA
    CHECK(!strcmp(lie_backend_name(),"LIE-owned-GLM53-HIP-KyojinKDA-prefill-candidate"));
    CHECK(strstr(lie_backend_source_pin(),"Kyojin chunk KDA: 9b43d671640f227277dad68002679f9857aba336"));
#else
    CHECK(!strcmp(lie_backend_name(),"LIE-owned-GLM53-HIP-QwenMMQ-prefill-candidate"));
#endif
#else
    CHECK(!mi.deferred_workspace_bytes);
#endif
    failure=1;CHECK(lie_sequence_create(m,&s,&e)==LIE_RESOURCE_LIMIT && !s && !live_sessions);failure=0;
    CHECK(lie_sequence_create(m,&s,&e)==LIE_OK && s);
    CHECK(session_open_chunk==3);
    CHECK(lie_sequence_create(m,&second,&e)==LIE_RESOURCE_LIMIT && !second);
    CHECK(lie_model_close(&m,&e)==LIE_INVALID && m);
    float logits[8]={-99};size_t required=0;
    CHECK(lie_sequence_logits(s,logits,8,&required,&e)==LIE_INVALID && logits[0]==-99);
    lie_generation_options g={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(g),.temperature=0,.top_p=1,.seed=77};
    CHECK(lie_sequence_configure(s,&g,&e)==LIE_OK);g.temperature=1;
    CHECK(lie_sequence_configure(s,&g,&e)==LIE_UNSUPPORTED && steps==before);
    int32_t input[]={1,2,3,4,5,6,1,2},bad[]={1,2,8};
    CHECK(lie_sequence_prefill(s,bad,3,&e)==LIE_INVALID && steps==before);
    CHECK(lie_sequence_prefill(s,input,4,&e)==LIE_INVALID && steps==before);
    CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_OK && steps==before+3);
    CHECK(prefill_steps==3 && !decode_steps);
    CHECK(prefill_calls==1);
    CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_OK && steps==before+3);
    int32_t mismatch[]={2,2,3,4};CHECK(lie_sequence_prefill(s,mismatch,4,&e)==LIE_INVALID && steps==before+3);
    CHECK(lie_sequence_logits(s,logits,1,&required,&e)==LIE_BUFFER_SMALL && required==8 && logits[0]==-99);
    CHECK(lie_sequence_logits(s,logits,8,&required,&e)==LIE_OK && logits[2]==2);
    lie_decode_result d={.token=-99,.position=999};
    CHECK(lie_sequence_decode(s,&d,&e)==LIE_OK && d.emitted==1 && !d.stop && d.token==2 && d.position==4);
    CHECK(prefill_steps==3 && decode_steps==1);
#if LIE_GLM53_GREEDY_DECODE
    CHECK(greedy_steps==1 && !lazy_logit_reads);
    CHECK(lie_sequence_logits(s,logits,8,&required,&e)==LIE_OK && logits[2]==2 &&
          lazy_logit_reads==1);
#endif
    CHECK(lie_sequence_prefill(s,input,5,&e)==LIE_INVALID);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s && !live_sessions);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_PREFILL_CHUNK4096
    m=model(&e,131200,4096);
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_OK && mi.prefill_capacity==4096);
    lie_glm53_batch_plan expected_4096;
    CHECK(lie_glm53_batch_plan_make_for_prefill(131200,4096,&expected_4096,&e)==LIE_OK);
    CHECK(mi.deferred_workspace_bytes==expected_4096.total_bytes);
    CHECK(lie_sequence_create(m,&s,&e)==LIE_OK && s && session_open_chunk==4096);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK && lie_model_close(&m,&e)==LIE_OK);
#else
    lie_model_options unsupported_chunk={.abi_version=LIE_EXECUTOR_ABI,
        .struct_bytes=sizeof(unsupported_chunk),.context_tokens=131200,.prefill_chunk_tokens=4096};
    CHECK(lie_backend_open("synthetic-only",&unsupported_chunk,&m,&e)==LIE_INVALID && !m);
#endif
    /* A cumulative prefix adding exactly one token is still prefill. */
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    unsigned pp_before=prefill_steps,tg_before=decode_steps;
    CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_OK);
    CHECK(lie_sequence_prefill(s,input,4,&e)==LIE_OK);
    CHECK(prefill_steps==pp_before+4 && decode_steps==tg_before);
    CHECK(lie_sequence_decode(s,&d,&e)==LIE_OK && d.position==5);
    CHECK(prefill_steps==pp_before+4 && decode_steps==tg_before+1);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_model_close(&m,&e)==LIE_OK);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    stop_next=1;CHECK(lie_sequence_prefill(s,input,1,&e)==LIE_OK);before=steps;
    CHECK(lie_sequence_decode(s,&d,&e)==LIE_OK && !d.emitted && d.stop && d.position==1 && steps==before);
    CHECK(lie_sequence_decode(s,&d,&e)==LIE_OK && d.stop && steps==before);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_model_close(&m,&e)==LIE_OK);
    m=model(&e,3,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_OK);
    before=steps;d.position=999;CHECK(lie_sequence_decode(s,&d,&e)==LIE_RESOURCE_LIMIT && steps==before && d.position==999);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_model_close(&m,&e)==LIE_OK);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);shared=s;
    pthread_t thread;CHECK(!pthread_create(&thread,NULL,other_thread,m));CHECK(!pthread_join(thread,NULL));before=steps;
    CHECK(lie_sequence_prefill(s,input,1,&e)==LIE_CANCELLED && steps==before);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_model_close(&m,&e)==LIE_OK);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);shared=s;cancel_on_step=1;
    before=steps;CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_CANCELLED && steps==before+2);
    cancel_on_step=0;before=steps;
    CHECK(lie_sequence_logits(s,logits,8,&required,&e)==LIE_CANCELLED);
    CHECK(lie_sequence_decode(s,&d,&e)==LIE_CANCELLED && steps==before);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_model_close(&m,&e)==LIE_OK);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);failure=2;fail_on_step=steps+2;
    CHECK(lie_sequence_prefill(s,input,3,&e)==LIE_BACKEND_FAILED && steps==fail_on_step);before=steps;
    CHECK(lie_sequence_prefill(s,input,1,&e)==LIE_BACKEND_FAILED && steps==before);
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_BACKEND_FAILED);
    uint32_t poisoned_control=99;size_t poisoned_count=99;
    lie_reasoning_format poisoned_format={.abi_version=LIE_REASONING_FORMAT_ABI,.struct_bytes=sizeof(poisoned_format)};
    CHECK(lie_model_get_reasoning_format(m,&poisoned_format,&e)==LIE_BACKEND_FAILED && !poisoned_format.supported);
    CHECK(lie_model_token_is_control(m,4,&poisoned_control,&e)==LIE_BACKEND_FAILED && poisoned_control==99);
    CHECK(lie_model_tokenize_literal(m,"x",1,NULL,0,&poisoned_count,&e)==LIE_BACKEND_FAILED && poisoned_count==99);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK);CHECK(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED && !s);
    CHECK(lie_model_close(&m,&e)==LIE_OK);failure=0;fail_on_step=0;
    m=model(&e,8,3);lie_chat_message message={LIE_CHAT_USER,"<|assistant|>",13};int32_t rendered[4]={-99,-99,-99,-99};
    /* Literal fixture tokenization proves special mode stays off for user data. */
    CHECK(lie_model_chat_tokens(m,&message,1,rendered,1,&required,&e)==LIE_BUFFER_SMALL && required==3 && rendered[0]==-99);
    CHECK(lie_model_chat_tokens(m,&message,1,rendered,4,&required,&e)==LIE_OK && required==3 && rendered[0]==4 && rendered[1]==2 && rendered[2]==4);
    /* A 256K prompt's text can exceed 1 MiB; the shared request budget is 8 MiB. */
    message.bytes=1393338;
    CHECK(lie_model_chat_tokens(m,&message,1,rendered,4,&required,&e)==LIE_OK && required==3);
    message.bytes=LIE_CHAT_BODY_BYTES+1u;
    CHECK(lie_model_chat_tokens(m,&message,1,rendered,4,&required,&e)==LIE_INVALID);
    message.bytes=13;
    message.role=LIE_CHAT_TOOL;CHECK(lie_model_chat_tokens(m,&message,1,rendered,4,&required,&e)==LIE_UNSUPPORTED);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !live_sessions && opens==closes+1);
    m=model(&e,8,3);failure=3;
    CHECK(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED && !s);before=opens;
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_BACKEND_FAILED);
    CHECK(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED && !s && opens==before);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !live_sessions && opens==closes+2);
    failure=0;
    CHECK(!pthread_create(&thread,NULL,stack_replacement_thread,NULL));CHECK(!pthread_join(thread,NULL));
    CHECK(!library_stack && !live_sessions && opens==closes+3);
    mtp_contract_tests(&e);
    canonical_policy_contract();
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    lie_sequence *retained=s;unsigned retained_closes=closes;
    close_failures=1;
    CHECK(lie_sequence_close(&s,&e)==LIE_BACKEND_FAILED && s==retained && live_sessions==1);
    CHECK(lie_model_close(&m,&e)==LIE_INVALID && m);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s && closes==retained_closes+1 && !live_sessions);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    m=model(&e,8,3);CHECK(lie_sequence_create(m,&s,&e)==LIE_OK);
    retained=s;retained_closes=closes;stack_restore_failures=1;
    CHECK(lie_sequence_close(&s,&e)==LIE_BACKEND_FAILED && s==retained && !live_sessions);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s && closes==retained_closes+1);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    m=model(&e,8,3);failure=6;
    CHECK(lie_sequence_create(m,&s,&e)==LIE_BACKEND_FAILED && s && live_sessions==1);
    CHECK(lie_model_close(&m,&e)==LIE_INVALID && m);
    failure=0;CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s && !live_sessions);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    CHECK(catalog_resolutions==model_admissions && resolved_session_opens>0);
    CHECK(!live_sessions);
    m=model(&e,8,3);model_close_faults=1;lie_model *saved_model=m;
    CHECK(lie_model_close(&m,&e)==LIE_BACKEND_FAILED && m==saved_model);
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_BACKEND_FAILED);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    lie_model_options partial_options={.abi_version=LIE_EXECUTOR_ABI,
        .struct_bytes=sizeof(partial_options),.context_tokens=8,.prefill_chunk_tokens=3};
    catalog_open_faults=catalog_close_faults=1;
    CHECK(lie_backend_open("partial-catalog",&partial_options,&m,&e)==LIE_BACKEND_FAILED && m);
    CHECK(strstr(e.message,"catalog open fault") && strstr(e.message,"catalog close fault"));
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_BACKEND_FAILED);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_MTP
    char missing_predictor_path[]="/tmp/lie-glm-mapping-mtp-XXXXXX";
    int missing_predictor_fd=mkstemp(missing_predictor_path);
    CHECK(missing_predictor_fd>=0 && close(missing_predictor_fd)==0);
    missing_mtp=1;model_close_faults=1;
    CHECK(lie_backend_open_mtp(missing_predictor_path,&partial_options,1,
        missing_predictor_path,1,&m,&e)==LIE_UNSUPPORTED && m);
    CHECK(strstr(e.message,"cleanup") && strstr(e.message,"model catalog close fault"));
    missing_mtp=0;
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_BACKEND_FAILED);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
    CHECK(unlink(missing_predictor_path)==0);
#endif
    printf("CPU GLM executor ABI fixture: %u checks pass; literal mock logits, no model forward or GPU access\n",checks);
    return 0;
}
