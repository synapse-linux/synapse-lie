/* SPDX-License-Identifier: MIT */
/* ABI lifetime/control fixture: literal synthetic logits and mock sessions.
 * No original weights, GPU access or CPU numerical model forward. */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "lie/glm53_tokenizer.h"
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_glm53_session {unsigned position, cancelled;};
struct lie_glm53_model {unsigned unused;};
struct lie_glm53_tokenizer {unsigned unused;};
struct lie_gguf_catalog {unsigned unused;};
static struct lie_glm53_model weights;
static struct lie_glm53_tokenizer tokenizer;
static struct lie_gguf_catalog catalog;
static const lie_glm53_info info={.vocab=8,.all_weights_bytes=123456};
static unsigned checks,steps,opens,closes,live_sessions,tokenizer_calls;
static unsigned prefill_steps,decode_steps;
static unsigned prefill_calls;
static unsigned fail_on_step;
static int failure,stop_next,cancel_on_step;
static void *library_stack;
static lie_sequence *shared;
#define CHECK(x) do {if(!(x)){fprintf(stderr,"Check failed %d: %s\n",__LINE__,#x);exit(1);}++checks;}while(0)
lie_status lie_gguf_catalog_open(const char *p,lie_gguf_catalog **out,lie_error *e) {
    (void)e;CHECK(p!=NULL);*out=&catalog;return LIE_OK;
}
void lie_gguf_catalog_close(lie_gguf_catalog **p){if(p)*p=NULL;}
lie_status lie_glm53_tokenizer_open(const lie_gguf_catalog *c,lie_glm53_tokenizer **out,lie_error *e){
    (void)e;CHECK(c==&catalog);*out=&tokenizer;return LIE_OK;
}
void lie_glm53_tokenizer_close(lie_glm53_tokenizer **p){if(p)*p=NULL;}
lie_status lie_glm53_model_admit(lie_gguf_catalog **c,lie_glm53_model **out,lie_error *e){
    (void)e;CHECK(c && *c==&catalog);*c=NULL;*out=&weights;return LIE_OK;
}
void lie_glm53_model_close(lie_glm53_model **p){if(p)*p=NULL;}
const lie_glm53_info *lie_glm53_model_info(const lie_glm53_model *m){CHECK(m==&weights);return &info;}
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
    *out=calloc(1,sizeof(**out));CHECK(*out!=NULL);++live_sessions;return LIE_OK;
}
lie_status lie_glm53_session_close(lie_glm53_session **s,lie_error *e){
    (void)e;if(!s || !*s)return LIE_OK;free(*s);*s=NULL;++closes;--live_sessions;return LIE_OK;
}
lie_status lie_glm53_session_step_phase(lie_glm53_session *s,lie_glm53_phase phase,int32_t token,float *out,size_t n,lie_error *e){
    (void)e;CHECK(s!=NULL && n==8 && token>=0 && token<8);++steps;
    CHECK(phase==LIE_GLM53_PREFILL || phase==LIE_GLM53_DECODE);
    if(phase==LIE_GLM53_PREFILL)++prefill_steps;else ++decode_steps;
    if(failure==2 && (!fail_on_step || steps==fail_on_step))return LIE_BACKEND_FAILED;
    if(s->cancelled)return LIE_CANCELLED;
    static const float fixture[]={0,0,2,0,0,0,0,0};memcpy(out,fixture,sizeof(fixture));
    if(stop_next){out[7]=3;stop_next=0;}++s->position;
    if(cancel_on_step)lie_sequence_cancel(shared);
    return LIE_OK;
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
void lie_glm53_session_cancel(lie_glm53_session *s){if(s)s->cancelled=1;}
static lie_model *model(lie_error *e,unsigned context,unsigned chunk){
    lie_model *m=NULL;lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),context,chunk};
    CHECK(lie_backend_open("synthetic-only",&o,&m,e)==LIE_OK && m);return m;
}
static void *other_thread(void *arg){
    lie_model *m=arg;lie_error e={{0}};lie_model_info i;lie_model *copy=m;lie_sequence *s=shared;
    CHECK(lie_model_get_info(m,&i,&e)==LIE_WRONG_OWNER);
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
int main(void){
    lie_error e={{0}};lie_model *m=NULL;lie_sequence *s=NULL,*second=NULL;unsigned before=steps;
    lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),8,3};
    CHECK(lie_backend_open(NULL,&o,&m,&e)==LIE_INVALID && !m);
    CHECK(lie_backend_open_batch("synthetic",&o,2,&m,&e)==LIE_UNSUPPORTED && !m && !opens);
    m=model(&e,8,3);lie_model_info mi;
    CHECK(lie_model_get_info(m,&mi,&e)==LIE_OK && mi.vocab_tokens==8 && mi.native_batch_capacity==1 && mi.session_bytes==99);
#if LIE_GLM53_BATCH_PREFILL
    CHECK(mi.deferred_workspace_bytes>0);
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
    CHECK(lie_sequence_prefill(s,input,5,&e)==LIE_INVALID);
    CHECK(lie_sequence_close(&s,&e)==LIE_OK && !s && !live_sessions);
    CHECK(lie_model_close(&m,&e)==LIE_OK && !m);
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
    printf("CPU GLM executor ABI fixture: %u checks pass; literal mock logits, no model forward or GPU access\n",checks);
    return 0;
}
