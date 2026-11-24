/* SPDX-License-Identifier: MIT */
/* Synthetic transport/lifetime fixture. No weights, neural computation or GPU. */
#include "lie/executor.h"
#include "lie/live_session.h"
#include "lie/preparation.h"
lie_status lie_model_preparation(lie_model *m, lie_preparation_api *out, lie_error *e) {
    (void)m; (void)out; (void)e;
    /* Synchronous provider until the prepared-row binding is qualified. */
    return LIE_UNSUPPORTED;
}
#include "lie/mtp.h"
#include "lie/vision.h"
#include "lie/state.h"
#include "lie/store.h"
#include "lie/steering_state.h"
#include "lie/sampling_observer.h"
#include "fake_executor.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
lie_status lie_sequences_sampling_observed(lie_sequence *const *rows,size_t n,
    const lie_sampling_scope_observer *observer,lie_sampling_observed_operation operation,
    void *context,lie_sampling_scope_info *info,lie_error *e) {
    (void)rows;(void)n;(void)observer;(void)operation;(void)context;(void)info;(void)e;
    return LIE_UNSUPPORTED;
}
struct lie_model { pthread_t owner; unsigned context, chunk, sequences, width; bool failed, mtp, close_fault; uint64_t domain; uint32_t drafts, predictor; bool mtp_state; unsigned vision; bool vision_state;
  bool retained_close_fault;
  unsigned info_fault, kernel_plan_fault, kernel_plan_reads;
  bool reasoning_suffix;
  bool reasoning_alternative, reasoning_mismatch;
  lie_reasoning_format reasoning_format;
  lie_steering_bank *steering_bank;
  lie_steering_settings steering_defaults;
};
struct lie_sequence {
  lie_model *model;
  unsigned position, step, prefill_chunk;
  int mode;
  bool terminal_selected, live_configuring;
  unsigned predictor_position;
  int32_t *prompt;
  unsigned char scope[32];
  lie_steering_policy *steering_policy;
  atomic_bool cancelled;
  lie_eos_policy eos_policy;
  const char *constrained_output;
  bool preserve_constraint;
  bool forced;
  int32_t forced_token;
  float bias[2048];
};
static pthread_mutex_t gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t condition=PTHREAD_COND_INITIALIZER;
static atomic_bool mtp_short_first_burst;
static atomic_uint mtp_second_burst_limit;
void fake_mtp_short_first_burst(bool enabled) {
    atomic_store(&mtp_short_first_burst,enabled);
    atomic_store(&mtp_second_burst_limit,0);
}
unsigned fake_mtp_second_burst_limit(void) {
    return atomic_load(&mtp_second_burst_limit);
}
static lie_generation_options last_generation;
lie_generation_options fake_generation_snapshot(void) {
  pthread_mutex_lock(&gate);lie_generation_options o=last_generation;pthread_mutex_unlock(&gate);return o;
}
static fake_constraints last_constraints;
static atomic_bool tool_syntax_enabled=true;
void fake_tool_syntax_enable(bool enabled) {atomic_store(&tool_syntax_enabled,enabled);}
uint32_t lie_model_tool_syntax_supported(lie_model *m) {return m&&atomic_load(&tool_syntax_enabled);}
fake_constraints fake_constraints_snapshot(void) {
  pthread_mutex_lock(&gate);fake_constraints o=last_constraints;pthread_mutex_unlock(&gate);return o;
}
static bool held, entered;
static fake_phase held_phase;
static atomic_uint prefill_calls, decode_calls, text_calls, create_calls, close_calls, batch_calls, capture_calls, restore_calls, state_fault;
static atomic_uint_fast64_t domain_counter=1;
static atomic_uint state_padding;
static atomic_uint steering_fault;
static atomic_bool close_fault;
static atomic_uint retained_sequence_closes, retained_model_closes, model_close_calls;
static atomic_bool sequence_close_success, model_close_success;
static atomic_bool partial_sequence_create, configure_fault;
void fake_retained_sequence_close(unsigned n, bool success) {
    atomic_store(&retained_sequence_closes,n);atomic_store(&sequence_close_success,success);
}
void fake_retained_model_close(unsigned n, bool success) {
    atomic_store(&retained_model_closes,n);atomic_store(&model_close_success,success);
}
void fake_partial_sequence_create(bool on) {atomic_store(&partial_sequence_create,on);}
void fake_configure_fault(bool on) {atomic_store(&configure_fault,on);}
static bool retain_close(atomic_uint *remaining) {
    unsigned n=atomic_load(remaining);
    while(n) if(atomic_compare_exchange_weak(remaining,&n,n-1))return true;
    return false;
}
static atomic_bool live_sessions;
void fake_live_sessions(bool enabled) {atomic_store(&live_sessions,enabled);}
void fake_close_fault(bool enabled){atomic_store(&close_fault,enabled);}
static atomic_bool model_close_fault;
void fake_model_close_fault(bool enabled){atomic_store(&model_close_fault,enabled);}
static atomic_bool vision_close_fault;
void fake_vision_close_fault(bool enabled){atomic_store(&vision_close_fault,enabled);}
static atomic_bool sampling_logits_fault;
void fake_sampling_logits_fault(bool enabled){atomic_store(&sampling_logits_fault,enabled);}
static atomic_uint kernel_plan_fault;
void fake_kernel_plan_fault(unsigned value){atomic_store(&kernel_plan_fault,value);}
void fake_steering_fault(unsigned value){atomic_store(&steering_fault,value);}
static atomic_size_t chat_anchor;
void fake_chat_anchor(size_t position){atomic_store(&chat_anchor,position);}
static atomic_bool merge_tokenizer;
void fake_tokenizer_merge(bool enabled){atomic_store(&merge_tokenizer,enabled);}
static atomic_bool control_tokenizer;
static atomic_bool tokenizer_fault;
void fake_tokenizer_fault(bool enabled){atomic_store(&tokenizer_fault,enabled);}
void fake_tokenizer_controls(bool enabled){atomic_store(&control_tokenizer,enabled);}
void fake_state_padding(unsigned bytes){atomic_store(&state_padding,bytes);}
void fake_state_fault(unsigned value){atomic_store(&state_fault,value);}
static const char *reasoning_outputs[] = {
    "Check STOP and <tool_call>bad</tool_call> carefully 🙂.</think>Final "
    "answer.",
    "Check <tool_call>bad</tool_call> carefully "
    "🙂.</"
    "think><tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"fixture."
    "txt\"}}</tool_call>",
    "Unclosed thought 🙂.", "🙂</thi"};
static const char *tool_outputs[]={
    "Reading.\n<tool_call>\n<function=read>\n<parameter=path>\n  caffè 🙂.txt  \n</parameter>\n<parameter=offset>\n3\n</parameter>\n<parameter=options>\n{\"raw\":true}\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=read>\n<parameter=path>\nincomplete",
    "<tool_call>\n<function=unknown>\n</function>\n</tool_call>",
    "<tool_call>\n<function=read>\n<parameter=path>a</parameter>\n<parameter=path>b</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=read>\n<parameter=path>x</parameter>\n<parameter=offset>three</parameter>\n</function>\n</tool_call>",
    "Tool result received.",
    "<tool_call>\n<function=read>\n<parameter=path>\nlie-pi-fixture.txt\n</parameter>\n</function>\n</tool_call>",
    "CPU fixture tool result received.",
    ("Reading.\n<tool_call><function=read><parameter=path>  caffè 🙂.txt  </parameter><parameter=offset>3</parameter><parameter=options>{\"raw\":true}</parameter></function></tool_call>"
     "<tool_call><function=read><parameter=path>  caffè 🙂.txt  </parameter><parameter=offset>3</parameter><parameter=options>{\"raw\":true}</parameter></function></tool_call>"),
    "Reading.\n<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"  caffè 🙂.txt  \",\"offset\":3,\"options\":{\"raw\":true}}}</tool_call>"
};
enum { BAD_POSITION=20, BAD_EMITTED, BAD_STOP, NO_PROGRESS, BAD_EOS_POSITION,
       NEGATIVE_TOKEN, LARGE_TOKEN, DECODE_REFUSAL, PREFILL_REFUSAL, TEXT_REFUSAL, TEXT_SIZE };
void fake_barrier_arm_phase(fake_phase phase) {
    pthread_mutex_lock(&gate); held=true; entered=false; held_phase=phase; pthread_mutex_unlock(&gate);
}
void fake_barrier_arm(void) { fake_barrier_arm_phase(FAKE_DECODE); }
void fake_barrier_wait(void) { pthread_mutex_lock(&gate); while (!entered) pthread_cond_wait(&condition,&gate); pthread_mutex_unlock(&gate); }
void fake_barrier_release(void) { pthread_mutex_lock(&gate); held=false; pthread_cond_broadcast(&condition); pthread_mutex_unlock(&gate); }
void fake_calls_reset(void) {
    fake_mtp_short_first_burst(false);
    fake_tokenizer_fault(false);
    fake_retained_sequence_close(0,false);fake_retained_model_close(0,false);
    fake_partial_sequence_create(false);fake_configure_fault(false);
    atomic_store(&model_close_calls,0);
    pthread_mutex_lock(&gate);memset(&last_constraints,0,sizeof(last_constraints));pthread_mutex_unlock(&gate);
    atomic_store(&steering_fault,0);
    atomic_store(&sampling_logits_fault,false);
    atomic_store(&capture_calls,0);atomic_store(&restore_calls,0);atomic_store(&state_fault,0);
    atomic_store(&prefill_calls,0); atomic_store(&decode_calls,0); atomic_store(&text_calls,0);
    atomic_store(&batch_calls,0); atomic_store(&create_calls,0); atomic_store(&close_calls,0);
}
fake_calls fake_calls_snapshot(void) {
    return (fake_calls){atomic_load(&prefill_calls),atomic_load(&decode_calls),atomic_load(&text_calls),
                       atomic_load(&create_calls),atomic_load(&close_calls),atomic_load(&batch_calls),atomic_load(&capture_calls),atomic_load(&restore_calls),atomic_load(&model_close_calls)};
}
static unsigned decode_delay_ns=1000000;
void fake_decode_delay_ns(unsigned delay) { assert(delay<1000000000);decode_delay_ns=delay; }
static void barrier(fake_phase phase) {
    pthread_mutex_lock(&gate);
    if (held && held_phase==phase) { entered=true; pthread_cond_broadcast(&condition); while (held) pthread_cond_wait(&condition,&gate); }
    pthread_mutex_unlock(&gate);
    if (phase==FAKE_DECODE && decode_delay_ns) { struct timespec delay={0,(long)decode_delay_ns}; nanosleep(&delay,NULL); }
}
static void owner(lie_model *m) { assert(m && pthread_equal(m->owner,pthread_self())); }
static lie_status error(lie_error *e, lie_status code, const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
const char *lie_backend_name(void) { return "cpu-test-fixture-NOT-INFERENCE"; }
const char *lie_backend_ownership(void) { return "synthetic-test-fixture"; }
const char *lie_backend_dense_sampling(void) { return "synthetic-test-fixture"; }
const char *lie_backend_source_pin(void) { return "synthetic"; }
lie_status lie_backend_open(const char *p, const lie_model_options *o, lie_model **m, lie_error *e) { return lie_gufo_open(p,o,m,e); }
int lie_backend_is_synthetic(void) { return 1; }
lie_status lie_model_state_identity(lie_model *m,lie_state_identity *id,uint64_t *domain,lie_error *e){
    (void)e;owner(m);memset(id,0,sizeof(*id));
    memcpy(id->bytes,"NOT-INFERENCE-state-v1",22);
    if(m->mtp){memcpy(id->bytes,"NOT-INFERENCE-MTP-v1",20);
        unsigned values[]={m->chunk,m->width,m->predictor,m->drafts};
        for(unsigned i=0;i<4;++i)for(unsigned k=0;k<3;++k)id->bytes[20+i*3+k]=(unsigned char)(values[i]>>(8*k));
        id->bytes[19]^=(unsigned char)m->vision;*domain=m->domain;return LIE_OK;}
    unsigned values[]={1,m->chunk,m->width};
    for(unsigned i=0;i<3;++i)for(unsigned k=0;k<3;++k)id->bytes[22+i*3+k]=(unsigned char)(values[i]>>(8*k));
    id->bytes[21]^=(unsigned char)m->vision;*domain=m->domain;return LIE_OK;
}
lie_status lie_gufo_open(const char *path, const lie_model_options *o, lie_model **out, lie_error *e) {
    unsigned info_fault=0;
    if(!strcmp(path,":fixture-bad-info-abi:"))info_fault=1;
    else if(!strcmp(path,":fixture-bad-info-context:"))info_fault=2;
    else if(!strcmp(path,":fixture-bad-info-vocab:"))info_fault=3;
    else if(!strcmp(path,":fixture-bad-info-width:"))info_fault=4;
    else if(!strcmp(path,":fixture-bad-info-speculation:"))info_fault=5;
    if ((!info_fault&&strcmp(path,":fixture:")&&strcmp(path,":embedded-mtp-fixture:")&&strcmp(path,":fixture-prefill-limit:")&&strcmp(path,":fixture-reasoning-suffix:")&&
         strcmp(path,":fixture-reasoning-alt:")&&strcmp(path,":fixture-reasoning-none:")&&
         strcmp(path,":fixture-reasoning-invalid:")&&strcmp(path,":fixture-reasoning-mismatch:")&&strcmp(path,":fixture-model-close-failure:")&&strcmp(path,":fixture-model-retained-close-failure:")&&strcmp(path,":fixture-model-partial-open:")) ||
        o->abi_version!=LIE_EXECUTOR_ABI) return error(e,LIE_INVALID,"fixture_path_required");
    lie_model *m=calloc(1,sizeof(*m)); assert(m);
    m->domain=atomic_fetch_add(&domain_counter,1);m->owner=pthread_self(); m->width=1; m->context=o->context_tokens; m->chunk=o->prefill_chunk_tokens;m->info_fault=info_fault;m->kernel_plan_fault=atomic_load(&kernel_plan_fault);
    m->close_fault=!strcmp(path,":fixture-model-close-failure:");
    m->retained_close_fault=!strcmp(path,":fixture-model-retained-close-failure:");
    if(!strcmp(path,":fixture-prefill-limit:")&&m->chunk>8)m->chunk=8;
    m->reasoning_suffix = !strcmp(path, ":fixture-reasoning-suffix:");
    m->reasoning_alternative = !strcmp(path, ":fixture-reasoning-alt:");
    m->reasoning_mismatch = !strcmp(path, ":fixture-reasoning-mismatch:");
    lie_reasoning_format_init(&m->reasoning_format);
    m->reasoning_format.supported = 1;
    strcpy(m->reasoning_format.open_text, m->reasoning_alternative ? "[[reason]]\n" : "<think>\n");
    strcpy(m->reasoning_format.close_marker, m->reasoning_alternative ? "[[/reason]]" : "</think>");
    strcpy(m->reasoning_format.close_text, m->reasoning_alternative ? "\n[[/reason]]\n\n" :
        m->reasoning_suffix ? "\n</think>\n\n" : "</think>");
    if(!strcmp(path, ":fixture-reasoning-none:"))lie_reasoning_format_init(&m->reasoning_format);
    if(!strcmp(path, ":fixture-reasoning-invalid:"))m->reasoning_format.supported = 2;
    *out=m;
    if(!strcmp(path,":fixture-model-partial-open:")){m->failed=true;return error(e,LIE_BACKEND_FAILED,"synthetic_partial_model_open");}
    return LIE_OK;
}
lie_status lie_model_get_info(lie_model *m, lie_model_info *out, lie_error *e) {
    (void)e; owner(m); *out=(lie_model_info){.abi_version=LIE_EXECUTOR_ABI,.context_tokens=m->context,.vocab_tokens=2048,.prefill_capacity=m->chunk,.native_batch_capacity=m->width,.speculative_supported=m->mtp};
    switch(m->info_fault){
    case 1:out->abi_version=0;break;
    case 2:out->context_tokens=m->context-1;break;
    case 3:out->vocab_tokens=0;break;
    case 4:out->native_batch_capacity=0;break;
    case 5:out->speculative_supported=2;break;
    }
    return LIE_OK;
}
lie_status lie_model_attention_dispatch_snapshot(lie_model *m,
    lie_attention_dispatch_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_ATTENTION_DISPATCH_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid fixture attention dispatch snapshot");
    owner(m);lie_attention_dispatch_info_init(out);return LIE_OK;
}
lie_status lie_model_kernel_plan_snapshot(lie_model *m,
    lie_kernel_plan_info *out,lie_error *e) {
    if(!m||!out||out->abi_version!=LIE_KERNEL_PLAN_ABI||out->struct_bytes!=sizeof(*out))
        return error(e,LIE_INVALID,"invalid fixture kernel plan snapshot");
    owner(m);lie_kernel_plan_info_init(out);
    if(!m->kernel_plan_fault)return LIE_OK;
    out->supported=true;out->count=1;out->fingerprint=UINT64_C(0x4c4945504c414e);
    snprintf(out->provider,sizeof(out->provider),"fixture");
    lie_kernel_plan_entry *entry=&out->entries[0];
    entry->role=1;entry->phase=0;entry->storage_type=2;
    entry->k=4;entry->m=8;entry->experts=1;entry->selected_variant=3;
    entry->requested=true;entry->compiled=true;
    snprintf(entry->name,sizeof(entry->name),"fixture.projection");
    if(m->kernel_plan_fault==5)out->provider[0]=0;
    if(m->kernel_plan_fault==6)entry->name[0]=0;
    if(m->kernel_plan_fault==7)entry->dispatch_count=1;
    if(m->kernel_plan_fault==9){entry->dispatch_count=1;entry->observed_route_mask=1;}
    if(++m->kernel_plan_reads>1){
        if(m->kernel_plan_fault==1)++out->fingerprint;
        if(m->kernel_plan_fault==2)
            return error(e,LIE_BACKEND_FAILED,"synthetic_kernel_plan_snapshot_failure");
        if(m->kernel_plan_fault==3)
            snprintf(entry->name,sizeof(entry->name),"fixture.other");
        entry->dispatch_count=1;
        entry->observed_route_mask=1;
        if(m->kernel_plan_fault==8)entry->observed_route_mask=0;
    }
    return LIE_OK;
}
lie_status lie_model_close(lie_model **m, lie_error *e) {
    owner(*m);assert(!(*m)->sequences);atomic_fetch_add(&model_close_calls,1);
    barrier(FAKE_MODEL_CLOSE);
    if((*m)->retained_close_fault || retain_close(&retained_model_closes))return atomic_load(&model_close_success)?LIE_OK:
        error(e,LIE_BACKEND_FAILED,"synthetic_retained_model_close_failure");
    bool fault=(*m)->close_fault||atomic_exchange(&model_close_fault,false);
    lie_steering_bank_release(&(*m)->steering_bank);free(*m);*m=NULL;
    return fault?error(e,LIE_BACKEND_FAILED,"synthetic_model_close_failure"):LIE_OK;
}
lie_status lie_model_chat_tokens(lie_model *m, const lie_chat_message *messages, size_t count, int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    owner(m); assert(count && !m->failed);
    if(atomic_load(&control_tokenizer)){
        /* Explicit synthetic framing arm, never a production template rule. */
        if(count==2&&messages[0].role==LIE_CHAT_SYSTEM&&
           !strcmp(messages[0].content,"FIXTURE-CONTROL-FRAME"))
            return lie_model_tokenize(m,messages[1].content,messages[1].bytes,out,capacity,required,e);
        return lie_model_tokenize_literal(m,messages[count-1].content,
            messages[count-1].bytes,out,capacity,required,e);
    }
    const char *text=messages[count-1].content;
    int mode=!strcmp(text,"FAULT")?2:!strcmp(text,"LONG-A")?3:!strcmp(text,"LONG-B")?4:
             !strcmp(text,"CONTROL")?10:!strcmp(text,"EMPTY")?6:!strcmp(text,"PREFILL-FAULT")?7:!strcmp(text,"SLOW-PREFILL")?8:
             !strcmp(text,"SLOW-DECODE")?9:!strcmp(text,"LONG")?1:0;
    const char *faults[]={"BAD-POSITION","BAD-EMITTED","BAD-STOP","NO-PROGRESS","BAD-EOS-POSITION",
        "NEGATIVE-TOKEN","LARGE-TOKEN","DECODE-REFUSAL","PREFILL-REFUSAL","TEXT-REFUSAL","TEXT-SIZE"};
    for (unsigned i=0;i<sizeof(faults)/sizeof(*faults);++i) if (!strcmp(text,faults[i])) mode=BAD_POSITION+(int)i;
    const char *tool_modes[]={"TOOL","TOOL-TRUNCATED","TOOL-UNKNOWN","TOOL-DUPLICATE","TOOL-JSON-BAD","TOOL-RESULT","PI-SYNTHETIC-READ"};
    for (size_t i=0;i<sizeof(tool_modes)/sizeof(*tool_modes);++i) if (!strcmp(text,tool_modes[i])) mode=100+(int)i;
    if(!strcmp(text,"TOOL-TWICE"))mode=108;
    if(!strcmp(text,"TOOL-JSON"))mode=109;
    if(!strcmp(text,"TOOL-ABSENT"))mode=121;
    if(!strcmp(text,"TOKEN-LOOP"))mode=114;
    if(!strcmp(text,"LONG-TOKEN-LOOP"))mode=122;
    if(!strcmp(text,"REPEATED-OBJECT"))mode=123;
    if(!strcmp(text,"HIDDEN-OBJECT-EOS"))mode=124;
    if(!strcmp(text,"STALE-HIDDEN-OBJECT"))mode=125;
    if(!strcmp(text,"REASONING-CLOSED-EMPTY"))mode=115;
    if(!strcmp(text,"REASONING-WHITESPACE"))mode=116;
    if(!strcmp(text,"REASONING-WHITESPACE-TEXT"))mode=117;
    if(!strcmp(text,"WHITESPACE"))mode=118;
    if(!strcmp(text,"WHITESPACE-STOP"))mode=119;
    if(!strcmp(text,"REASONING-UTF8-SPACE"))mode=120;
    const char *reasoning_modes[] = {"REASONING", "REASONING-TOOL",
                                     "REASONING-UNCLOSED", "REASONING-PARTIAL"};
    for (unsigned i = 0; i < 4; ++i)
      if (!strcmp(text, reasoning_modes[i]))
        mode = 110 + (int)i;
    *required=!strcmp(text,"OVERSIZED")?(size_t)m->context+1:4;
    /* Synthetic physical-token count for HTTP admission/chunk boundaries.
     * This does not tokenize text or perform model computation. */
    if (!strncmp(text,"FIXTURE-TOKENS:",15)) {
        char *end=NULL; unsigned long n=strtoul(text+15,&end,10);
        assert(end && *end=='\n' && n>=4 && n<=(unsigned long)m->context+1);
        *required=(size_t)n;
    }
    if (*required>capacity) return error(e,LIE_BUFFER_SMALL,"fixture_context_bound");
    out[0]=mode; for (size_t i=1;i<*required;++i) out[i]=10; return LIE_OK;
}
lie_status lie_model_chat_tokens_ex(lie_model *m, const lie_chat_template *t, int32_t *out, size_t cap, size_t *needed, lie_error *e) {
    owner(m); assert(t && t->count && t->count<=LIE_CHAT_MAX_MESSAGES && t->tool_count<=LIE_CHAT_MAX_TOOLS);
    if (t->messages[0].role == LIE_CHAT_SYSTEM &&
        !strcmp(t->messages[0].content, "REASONING-HISTORY-FIXTURE")) {
        assert(t->count == 4 && t->messages[2].role == LIE_CHAT_ASSISTANT);
        const char *previous = t->details[2].reasoning_content;
        assert(previous && !strcmp(previous, "prior"));
        size_t bytes = t->reasoning.discard_history ? 0 : strlen(previous);
        *needed = 4 + bytes;
        if (*needed > cap) return error(e, LIE_BUFFER_SMALL, "fixture_history_bound");
        for (size_t i = 0; i < 4; ++i) out[i] = i ? 10 : 0;
        for (size_t i = 0; i < bytes; ++i) out[4 + i] = 128 + (unsigned char)previous[i];
        return LIE_OK;
    }
    if(t->messages[0].role==LIE_CHAT_SYSTEM&&!strcmp(t->messages[0].content,"TRUNCATION-FIXTURE")){
        *needed=4;for(size_t i=1;i<t->count;++i)*needed+=t->messages[i].bytes;
        if(*needed>cap)return error(e,LIE_BUFFER_SMALL,"fixture_history_bound");
        for(size_t i=0;i<*needed;++i)out[i]=i?10:0;
        return LIE_OK;
    }
    if (t->messages[t->count-1].role==LIE_CHAT_TOOL) {
        assert(t->details && t->details[t->count-1].tool_call_id && t->count>=3);
        assert(t->details[t->count-2].call_count==1);
        assert(!strcmp(t->details[t->count-2].calls[0].id,t->details[t->count-1].tool_call_id));
        const char *path=t->details[t->count-2].calls[0].arguments[0].value;
        if (!strcmp(path,"lie-pi-fixture.txt")) {
            assert(strstr(t->messages[t->count-1].content,"LIE-PI-FIXTURE-CONTENT"));
            *needed=4; if (cap<4) return LIE_BUFFER_SMALL;
            out[0]=107; out[1]=out[2]=out[3]=10; return LIE_OK;
        }
        assert(!strcmp(path,"  caffè 🙂.txt  "));
    }
    return lie_model_chat_tokens(m,t->messages,t->count,out,cap,needed,e);
}
lie_status lie_model_tokenize(lie_model *m, const char *s, size_t n, int32_t *out, size_t cap, size_t *needed, lie_error *e) {
    if(atomic_load(&tokenizer_fault)){
        owner(m);return error(e,LIE_INVALID,"synthetic_tokenizer_failure");
    }
    owner(m);bool merged=atomic_load(&merge_tokenizer)&&n>=5&&s[0]=='a'&&s[1]=='b';
    if(atomic_load(&merge_tokenizer)&&n>=2&&s[0]=='x'){
        size_t count=0;
        for(size_t i=0;i<n;++count){
            bool pair=i+1<n&&s[i]=='\n'&&s[i+1]=='\n';
            if(count<cap)out[count]=pair?501:128+(unsigned char)s[i];
            i+=pair?2:1;
        }
        *needed=count;return count>cap?LIE_BUFFER_SMALL:LIE_OK;
    }
    if(atomic_load(&control_tokenizer)){
        size_t count=0;for(size_t i=0;i<n;++count){
            if(i==0&&n>=8&&merged){if(count<cap)out[count]=500;i=2;continue;}
            bool special=n-i>=5&&!memcmp(s+i,"<ctl>",5);
            if(count<cap)out[count]=special?600:128+(unsigned char)s[i];
            i+=special?5:1;
        }
        *needed=count;return count>cap?LIE_BUFFER_SMALL:LIE_OK;
    }
    *needed=n-(merged?1:0);if(*needed>cap)return error(e,LIE_BUFFER_SMALL,"fixture_byte_bound");
    if(merged)out[0]=500;
    for(size_t i=merged?2:0;i<n;++i)out[i-(merged?1:0)]=128+(unsigned char)s[i];
    return LIE_OK;
}
lie_status lie_model_tokenize_literal(lie_model *m,const char *s,size_t n,int32_t *out,size_t cap,size_t *needed,lie_error *e){
    owner(m);*needed=n;if(n>cap)return error(e,LIE_BUFFER_SMALL,"fixture_literal_bound");
    for(size_t i=0;i<n;++i)out[i]=128+(unsigned char)s[i];
    return LIE_OK;
}
lie_status lie_model_token_is_control(lie_model *m,int32_t token,uint32_t *out,lie_error *e){
    owner(m);if(!out||token<0||token>=2048)return error(e,LIE_INVALID,"invalid fixture control token");
    *out=token==600||token==2047;return LIE_OK;
}
lie_status lie_model_token_is_stop(lie_model *m, int32_t token, uint32_t *out, lie_error *e) {
    owner(m);
    if(!out || token < 0 || token >= 2048)return error(e,LIE_INVALID,"invalid fixture token");
    *out = token == 2047; return LIE_OK;
}
lie_status lie_model_token_text(lie_model *m, int32_t token, char *out, size_t capacity, size_t *required, lie_error *e) {
    owner(m); assert(!m->failed); atomic_fetch_add(&text_calls,1);
    if(token==600){*required=5;if(capacity<5)return LIE_BUFFER_SMALL;memcpy(out,"<ctl>",5);return LIE_OK;}
    if (token==1010 || token==1011) {
        *required=capacity+1;
        if (token==1010) { out[0]='X'; return LIE_OK; } /* Invalid claimed size, not an actual overrun. */
        return error(e,LIE_BUFFER_SMALL,"synthetic_text_refusal");
    }
    if (token>=128 && token<384) {
        *required=1; if (!capacity) return error(e,LIE_BUFFER_SMALL,"fixture_byte_bound");
        out[0]=(char)(token-128); return LIE_OK;
    }
    const char *pieces[]={"fixture:"," ","\xf0","\x9f\x99","\x82","\"\\\n","\xff","\xe2"};
    if (token>=1000) {
        *required=256; if (capacity<256) return error(e,LIE_BUFFER_SMALL,"fixture_piece_bound");
        memset(out,token==1003?1:token==1001?'A':token==1002?'B':'Z',256); return LIE_OK;
    }
    if(token==500&&atomic_load(&merge_tokenizer)){*required=2;if(capacity<2)return LIE_BUFFER_SMALL;memcpy(out,"ab",2);return LIE_OK;}
    if(token==501&&atomic_load(&merge_tokenizer)){*required=2;if(capacity<2)return LIE_BUFFER_SMALL;memcpy(out,"\n\n",2);return LIE_OK;}
    if(token>=8&&token<1000){*required=1;if(!capacity)return LIE_BUFFER_SMALL;out[0]='x';return LIE_OK;}
    assert(token>=0 && token<8); *required=strlen(pieces[token]);
    if (*required>capacity) return error(e,LIE_BUFFER_SMALL,"fixture_piece_bound");
    memcpy(out,pieces[token],*required); return LIE_OK;
}
lie_status lie_sequence_create(lie_model *m, lie_sequence **out, lie_error *e) {
    owner(m); assert(!m->failed);
    lie_sequence *s=calloc(1,sizeof(*s)); assert(s);
    s->prompt=calloc(m->context,sizeof(*s->prompt));assert(s->prompt);s->model=m;
    if(m->steering_bank){
        lie_steering_policy_options o={LIE_STEERING_POLICY_ABI,sizeof(o),m->context,m->steering_bank,m->steering_defaults};
        lie_status rc=lie_steering_policy_create(&o,&s->steering_policy,e);
        if(rc!=LIE_OK){free(s->prompt);free(s);return rc;}
    }
    atomic_fetch_add(&create_calls,1);atomic_init(&s->cancelled,false); ++m->sequences; *out=s;
    return atomic_exchange(&partial_sequence_create,false)?
        error(e,LIE_BACKEND_FAILED,"synthetic_partial_sequence_create_failure"):LIE_OK;
}
lie_status lie_sequence_close(lie_sequence **s, lie_error *e) {
    owner((*s)->model); atomic_fetch_add(&close_calls,1);
    barrier(FAKE_CLOSE);
    if(retain_close(&retained_sequence_closes))return atomic_load(&sequence_close_success)?LIE_OK:
        error(e,LIE_BACKEND_FAILED,"synthetic_retained_sequence_close_failure");
    bool fault=atomic_exchange(&close_fault,false);
    --(*s)->model->sequences; lie_steering_policy_release(&(*s)->steering_policy);free((*s)->prompt);free(*s); *s=NULL;
    return fault ? error(e,LIE_BACKEND_FAILED,"synthetic_sequence_close_failure") : LIE_OK;
}
static void select_fixture_output(lie_sequence *s) {
    /* Scripted raw tool/reasoning fixtures deliberately bypass sampling,
     * including configured constraints. Exercise the parser independently
     * with exact valid/malformed streams; these are not model mask tests. */
    if (s->mode >= 100 && s->mode <= 121 && (s->mode != 110 || !s->preserve_constraint))
      s->constrained_output = NULL;
    if (s->mode == 124) s->constrained_output = "{\"action\":1}";
    if (s->mode == 125) s->constrained_output = "{\"action\":1}more";
    if (s->mode == 123)
      s->constrained_output = "{\"answer\":1}\n{\"answer\":2}more words</think>{\"ok\":true}";
    if (s->mode == 121) s->constrained_output = NULL;
}
static lie_status fixture_prefill(lie_sequence *s, const int32_t *tokens, size_t count, lie_error *e) {
    owner(s->model); assert(!s->model->failed && count>s->position && count-s->position<=s->model->chunk);
    atomic_fetch_add(&prefill_calls,1); barrier(FAKE_PREFILL);
    if (atomic_load(&s->cancelled)) return LIE_CANCELLED;
    s->live_configuring=false;s->mode=tokens[0];
    select_fixture_output(s);
    if (s->mode==8) { struct timespec t={0,500000000}; nanosleep(&t,NULL); }
    if (atomic_load(&s->cancelled)) return LIE_CANCELLED;
    if (s->mode==PREFILL_REFUSAL) return error(e,LIE_INVALID,"synthetic_prefill_refusal");
    if (s->mode==7 && count>2) { s->model->failed=true; return error(e,LIE_BACKEND_FAILED,"synthetic_prefill_failure"); }
    memcpy(s->prompt,tokens,count*sizeof(*tokens));s->position=(unsigned)count;s->predictor_position=(unsigned)count-1; return LIE_OK;
}
static lie_status fixture_decode(lie_sequence *s, lie_decode_result *out, lie_error *e) {
    if (s->live_configuring) {
      select_fixture_output(s);
      s->live_configuring = false;
    }
    owner(s->model); assert(!s->model->failed); atomic_fetch_add(&decode_calls,1); barrier(FAKE_DECODE);
    if (s->mode==9) { struct timespec t={0,50000000}; nanosleep(&t,NULL); }
    if (s->mode==DECODE_REFUSAL) return error(e,LIE_INVALID,"synthetic_decode_refusal");
    if (s->mode==2) { s->model->failed=true; return error(e,LIE_BACKEND_FAILED,"synthetic_mutating_failure"); }
    if (atomic_load(&s->cancelled)) return LIE_CANCELLED;
    if (s->forced) {
      s->forced = false;
      s->prompt[s->position++] = s->forced_token;
      if (s->model->mtp) s->predictor_position = s->position - 1;
      /* Generic diagnostic IDs advance this synthetic continuation counter;
       * byte-coded reasoning-close fixtures retain their existing semantics. */
      if(s->forced_token<128||s->forced_token>=384)++s->step;
      *out = (lie_decode_result){s->forced_token, 1, 0, s->position};
      /* Synthetic model continuation after a real accepted close marker. */
      size_t close_bytes = strlen(s->model->reasoning_format.close_marker);
      bool closed = close_bytes && s->position >= close_bytes;
      for(size_t k = 0; closed && k < close_bytes; ++k)
        closed = s->prompt[s->position - close_bytes + k] ==
                 128 + (unsigned char)s->model->reasoning_format.close_marker[k];
      if (closed) {
        s->constrained_output = s->constrained_output && strstr(s->constrained_output, "{\"ok\":true}")
            ? "{\"ok\":true}" : "Budget answer.";
        s->step = 0;
      }
      return LIE_OK;
    }
    if (s->constrained_output) {
      const char *text = s->constrained_output;
      bool done = s->step == strlen(text);
      *out = (lie_decode_result){.stop = done, .position = s->position};
      if (!done) {
        out->token = 128 + (unsigned char)text[s->step++];
        s->prompt[s->position] = out->token;
        out->emitted = 1;
        out->position = ++s->position;
      }
      return LIE_OK;
    }
    if(s->mode==114 || s->mode==122){
      bool done=s->step==(s->mode==122 ? 4*817+16 : 256);
      *out=(lie_decode_result){.stop=done,.position=s->position};
      if(!done){
        if (s->mode == 122) {
          /* One 817-token period, written as interleaved upper/lower digits. */
          unsigned k = s->step % 817;
          out->token = 128 + (k % 2 ? 'a' + (k / 2) % 26 : 'A' + k / 52);
        } else {
          out->token = 128 + (unsigned char)"abc "[s->step % 4];
        }
        ++s->step;
        s->prompt[s->position]=out->token;out->emitted=1;out->position=++s->position;
      }
      return LIE_OK;
    }
    if (s->mode >= 110 && s->mode <= 120) {
      const char *text = s->mode==110 && s->model->reasoning_alternative
        ? "Check </think> literally.[[/reason]]Final answer."
        : s->mode==115?"Done.</think>":
        s->mode==116?"Done.</think>\n\t \r\n":
        s->mode==117?"Done.</think> \nFinal":
        s->mode==118?" \t\n\v\f\r":
        s->mode==119?" \tSTOPignored":
        s->mode==120?"Done.</think>\xc2\xa0":reasoning_outputs[s->mode - 110];
      bool done = s->step == strlen(text);
      *out = (lie_decode_result){.stop = done, .position = s->position};
      if (!done) {
        out->token = 128 + (unsigned char)text[s->step++];
        s->prompt[s->position] = out->token;
        out->emitted = 1;
        out->position = ++s->position;
      }
      return LIE_OK;
    }
    if (s->mode>=100 && s->mode<=109) {
        const char *text=tool_outputs[s->mode-100];
        bool done=s->step==strlen(text);
        *out=(lie_decode_result){.stop=done,.position=s->position};
        if (!done) { out->token=128+(unsigned char)text[s->step++];s->prompt[s->position]=out->token;out->emitted=1;out->position=++s->position; }
        return LIE_OK;
    }
    const int mode = s->mode == 121 ? 0 : s->mode;
    bool done=s->eos_policy==LIE_EOS_STOP && (mode==6 || (mode==0 && s->step==8));
    *out=(lie_decode_result){.stop=done,.position=s->position};
    if (!done) {
        out->token=mode==0?(int)s->step:s->mode==3?1001:s->mode==4?1002:s->mode==10?1003:1000;
        if(mode==0){float best=2+s->bias[out->token];int32_t selected=out->token;
            for(int32_t t=0;t<2048;++t){float value=-10+s->bias[t];if(value>best){best=value;selected=t;}}
            out->token=selected;
        }
        out->emitted=1; out->position=++s->position; ++s->step;
    }
    switch (s->mode) {
        case BAD_POSITION: ++out->position; break;
        case BAD_EMITTED: out->emitted=2; ++out->position; break;
        case BAD_STOP: out->stop=2; break;
        case NO_PROGRESS: out->emitted=out->stop=0; --out->position; break;
        case BAD_EOS_POSITION: out->emitted=0; out->stop=1; break;
        case NEGATIVE_TOKEN: out->token=-1; break;
        case LARGE_TOKEN: out->token=2048; break;
        case TEXT_REFUSAL: out->token=1011; break;
        case TEXT_SIZE: out->token=1010; break;
    }
    if(out->emitted==1&&out->position<=s->model->context)s->prompt[out->position-1]=out->token;
    if(s->model->mtp)s->predictor_position=s->position-1;
    return LIE_OK;
}
/* Simulate retained frontiers only; no numerical steering or device allocation. */
static lie_status fixture_forward_finish(lie_sequence *s,lie_steering_update **update,lie_status rc,lie_error *e){
    if(rc==LIE_OK){rc=lie_steering_forward_complete(s->steering_policy,update,s->position,e);
        if(rc!=LIE_OK)s->model->failed=true;}
    lie_steering_update_discard(update);return rc;
}
lie_status lie_sequence_configure_prefill(lie_sequence *s,uint32_t chunk,const unsigned char scope[32],lie_error *e){
    unsigned char zero[32]={0};
    if(!s||!scope||!chunk||chunk>s->model->chunk||(s->position&&!s->live_configuring)||s->prefill_chunk||!memcmp(scope,zero,32))return error(e,LIE_INVALID,"invalid fixture prefill configuration");
    owner(s->model);s->prefill_chunk=chunk;memcpy(s->scope,scope,32);return LIE_OK;
}
lie_status lie_sequence_prefill(lie_sequence *s,const int32_t *tokens,size_t count,lie_error *e){
    if(!s->steering_policy)return fixture_prefill(s,tokens,count,e);
    lie_steering_update *u=NULL;
    lie_status rc=lie_steering_forward_prepare(s->steering_policy,s->position,count,&u,e);
    if(rc==LIE_OK)rc=fixture_prefill(s,tokens,count,e);
    return fixture_forward_finish(s,&u,rc,e);
}
lie_status lie_sequence_decode(lie_sequence *s,lie_decode_result *out,lie_error *e){
    s->terminal_selected=false;s->live_configuring=false;
    if(!s->steering_policy){
      lie_status rc=fixture_decode(s,out,e);
      s->terminal_selected=rc==LIE_OK&&out->stop==1;return rc;
    }
    lie_steering_update *u=NULL;
    lie_status rc=lie_steering_forward_prepare(s->steering_policy,s->position,
        s->position<s->model->context?s->position+1:s->position,&u,e);
    if(rc==LIE_OK)rc=fixture_decode(s,out,e);
    rc=fixture_forward_finish(s,&u,rc,e);
    s->terminal_selected=rc==LIE_OK&&out->stop==1;return rc;
}
lie_status lie_sequence_terminal_token(lie_sequence *s,int32_t *out,lie_error *e){
    (void)e;if(!s||!out)return LIE_INVALID;owner(s->model);
    *out=s->terminal_selected?2047:-1;return LIE_OK;
}
lie_status lie_sequence_logits(lie_sequence *s, float *out, size_t capacity, size_t *required, lie_error *e) {
    (void)out; (void)capacity; (void)required; owner(s->model); return error(e,LIE_UNSUPPORTED,"fixture_has_no_logits");
}
void lie_sequence_cancel(lie_sequence *s) { atomic_store(&s->cancelled,true); }

lie_status lie_sequence_live_check(lie_sequence *s,const int32_t *tokens,size_t n,lie_error *e) {
    if(!atomic_load(&live_sessions))return LIE_UNSUPPORTED;
    owner(s->model);
    if(atomic_load(&s->cancelled))return LIE_CANCELLED;
    if(s->position!=n || (n&&(!tokens||memcmp(tokens,s->prompt,n*sizeof(*tokens)))))
        return error(e,LIE_BACKEND_FAILED,"synthetic_live_frontier_mismatch");
    return LIE_OK;
}
lie_status lie_sequence_live_begin(lie_sequence *s,const int32_t *tokens,size_t n,lie_error *e) {
    lie_status rc=lie_sequence_live_check(s,tokens,n,e);if(rc!=LIE_OK)return rc;
    s->step=0;s->terminal_selected=false;s->eos_policy=LIE_EOS_STOP;
    s->constrained_output=NULL;s->preserve_constraint=false;s->forced=false;s->forced_token=-1;
    s->prefill_chunk=0;memset(s->scope,0,sizeof(s->scope));
    memset(s->bias,0,sizeof(s->bias));s->live_configuring=true;return LIE_OK;
}
lie_status lie_sequence_set_eos_policy(lie_sequence *s,lie_eos_policy p,lie_error *e) {
    if(!s)return error(e,LIE_INVALID,"invalid sequence");
    owner(s->model);
    if((s->position&&!s->live_configuring)||s->step||(p!=LIE_EOS_STOP&&p!=LIE_EOS_IGNORE))
        return error(e,LIE_INVALID,"invalid EOS policy or started sequence");
    s->eos_policy=p;return LIE_OK;
}
lie_status lie_sequence_configure(lie_sequence *s,const lie_generation_options *o,lie_error *e) {
    owner(s->model); assert(!s->position||s->live_configuring);
    if(atomic_exchange(&configure_fault,false))return error(e,LIE_INVALID,"synthetic_configuration_refusal");
    /* Internal synthetic submissions historically use an all-zero request. */
    assert(!o->abi_version || (o->abi_version==LIE_GENERATION_ABI && o->struct_bytes==sizeof(*o)));
    assert(lie_penalty_options_valid(&o->penalties));
    pthread_mutex_lock(&gate);last_generation=*o;last_generation.logit_bias=NULL;
    last_generation.logit_bias_count=0;pthread_mutex_unlock(&gate);
    for (size_t i = 0; i < o->logit_bias_count; ++i) {
      if (o->logit_bias[i].token >= 2048)
        return LIE_INVALID;
      s->bias[o->logit_bias[i].token] = (float)o->logit_bias[i].bias;
    }
    return LIE_OK;
}
lie_status lie_sequence_constrain(lie_sequence *s,
                                  const lie_generation_constraints *o,
                                  lie_error *e) {
  (void)e;
  owner(s->model);
  assert(!s->position||s->live_configuring);
  pthread_mutex_lock(&gate);
  ++last_constraints.calls;last_constraints.required=o->required;
  last_constraints.parallel=o->parallel;last_constraints.tools=o->tool_count;
  snprintf(last_constraints.first_name,sizeof(last_constraints.first_name),"%s",
      o->tool_count ? o->tools[0].name : "");
  pthread_mutex_unlock(&gate);
  s->preserve_constraint = o->required_answer_close || o->format != LIE_FORMAT_TEXT;
  if (o->required_answer_close) {
    if (!o->thinking || (o->format != LIE_FORMAT_TEXT && o->format != LIE_FORMAT_JSON_OBJECT) || o->tool_count ||
        strcmp(o->required_answer_close, s->model->reasoning_format.close_marker))
      return error(e, LIE_INVALID, "invalid plain thinking answer constraint");
    if (o->format == LIE_FORMAT_JSON_OBJECT)
      s->constrained_output = s->model->reasoning_alternative
          ? "Check.[[/reason]]Result: {}" : "Check.</think>Result: {}";
    else
      s->constrained_output = s->model->reasoning_alternative
          ? "Check.[[/reason]]Free text." : "Check.</think>Free text.";
    return LIE_OK;
  }
  if (o->format != LIE_FORMAT_TEXT)
    s->constrained_output = "{\"ok\":true}";
  if (o->tool_count)
    s->constrained_output = "<tool_call>{\"name\":\"read\",\"arguments\":{"
                            "\"path\":\"fixture.txt\"}}</tool_call>";
  if (o->thinking && s->constrained_output) {
    if (s->model->reasoning_alternative) {
      s->constrained_output = o->tool_count
        ? "Check </think> literally.[[/reason]]<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"fixture.txt\"}}</tool_call>"
        : "Check </think> literally.[[/reason]]{\"ok\":true}";
      return LIE_OK;
    }
    s->constrained_output =
        o->tool_count ? "Check "
                        "constraints.</"
                        "think><tool_call>{\"name\":\"read\",\"arguments\":{"
                        "\"path\":\"fixture.txt\"}}</tool_call>"
                      : "Check constraints.</think>{\"ok\":true}";
  }
  return LIE_OK;
}
lie_status lie_model_get_reasoning_format(lie_model *m, lie_reasoning_format *out,
    lie_error *e) {
  owner(m);
  if (!out || out->abi_version != LIE_REASONING_FORMAT_ABI || out->struct_bytes != sizeof(*out))
    return error(e, LIE_INVALID, "invalid fixture reasoning format");
  *out = m->reasoning_format;
  return LIE_OK;
}
lie_status lie_model_reasoning_close_tokens(lie_model *m, int32_t *p,
    size_t capacity, size_t *required, lie_error *e) {
  owner(m);
  if (!m->reasoning_format.close_text[0]) return LIE_UNSUPPORTED;
  const char *close = m->reasoning_mismatch ? "<wrong>" : m->reasoning_format.close_text;
  *required = strlen(close);
  if (capacity < *required) return error(e, LIE_BUFFER_SMALL, "fixture close capacity");
  for (size_t i = 0; i < *required; ++i) p[i] = 128 + close[i];
  return LIE_OK;
}
lie_status lie_sequence_resume_after_terminal(lie_sequence *s, uint32_t position, lie_error *e) {
    owner(s->model);
    if (atomic_load(&s->cancelled)) return LIE_CANCELLED;
    if (!s->terminal_selected || s->position != position || s->forced)
        return error(e, LIE_INVALID, "invalid synthetic terminal frontier");
    s->terminal_selected = false;
    return LIE_OK;
}
lie_status lie_sequence_force_next_token(lie_sequence *s, int32_t token, lie_error *e) {
  owner(s->model);
  if (!s->position || s->forced || token < 0 || token >= 2047)
    return error(e, LIE_INVALID, "invalid fixture forced token");
  s->forced = true; s->forced_token = token; return LIE_OK;
}
lie_status lie_sequence_sampling_logits(lie_sequence *s, float *row,
                                        size_t capacity, size_t *required,
                                        lie_error *e) {
  owner(s->model);
  if (atomic_exchange(&sampling_logits_fault, false))
    return error(e, LIE_BACKEND_FAILED, "synthetic_sampling_logits_failure");
  *required = 2048;
  if (capacity < 2048)
    return LIE_BUFFER_SMALL;
  if (s->forced) {
    for (size_t i = 0; i < 2048; ++i) row[i] = -INFINITY;
    row[s->forced_token] = 0; return LIE_OK;
  }
  for (size_t i = 0; i < 2048; ++i)
    row[i] = -10 + s->bias[i];
  row[s->step % 8] = 2 + s->bias[s->step % 8];
  return LIE_OK;
}

lie_status lie_backend_open_batch(const char *p,const lie_model_options *o,uint32_t w,lie_model **m,lie_error *e) {
    if(!w||w>LIE_DECODE_MAX_ROWS)return LIE_INVALID;
    lie_status rc=lie_backend_open(p,o,m,e);if(rc==LIE_OK)(*m)->width=w;return rc;
}
lie_status lie_sequences_decode(lie_sequence *const *s,size_t n,lie_decode_outcome *o,lie_error *e) {
    assert(n>1&&n<=s[0]->model->width);atomic_fetch_add(&batch_calls,1);
    for(size_t i=0;i<n;++i){o[i].result=(lie_decode_result){0};o[i].status=lie_sequence_decode(s[i],&o[i].result,e);
        if(o[i].status!=LIE_OK&&o[i].status!=LIE_CANCELLED){for(size_t j=0;j<n;++j)o[j]=(lie_decode_outcome){.status=LIE_BACKEND_FAILED};return LIE_BACKEND_FAILED;}}
    return LIE_OK;
}

int lie_backend_prefix_state_supported(void){return 1;}
const char *lie_backend_state_format(void){
#ifdef LIE_TEST_KVC_STATE
    return "synthetic-kvc-payload";
#else
    return "synthetic-aligned-components";
#endif
}
static lie_status fixture_state_describe(lie_sequence *s,const lie_state_layout *from,lie_state_layout *out,lie_error *e){
    owner(s->model);if(atomic_load(&s->cancelled))return LIE_CANCELLED;
    if((from?(s->position||from->domain!=s->model->domain||from->context_tokens>s->model->context):!s->position))return error(e,LIE_INVALID,"fixture state domain/frontier");
    *out=(lie_state_layout){.abi_version=LIE_STATE_ABI,.representation_version=1,.domain=s->model->domain,
        .token_count=from?from->token_count:s->position,.context_tokens=from?from->context_tokens:s->model->context,.prefill_chunk=s->prefill_chunk?s->prefill_chunk:s->model->chunk};
#ifdef LIE_TEST_KVC_STATE
    /* Deliberately synthetic family; exercises the shared core/store without
     * Qwen geometry, numerical computation or model inference claims. */
    out->format=LIE_STATE_KVC;out->model_id=250;out->quant_bits=8;
#endif
    if(s->model->mtp){
        if(!s->model->mtp_state)return LIE_UNSUPPORTED;
        out->model_data[0]=s->model->predictor;out->model_data[1]=s->model->drafts;
    }
    uint64_t shape=out->token_count;assert(lie_state_add(out,LIE_STATE_TOKENS,0,LIE_STATE_I32,1,&shape));
    shape=4;assert(lie_state_add(out,LIE_STATE_LOGITS,0,LIE_STATE_F32,1,&shape));
    shape=2;assert(lie_state_add(out,LIE_STATE_RECURRENT,0,LIE_STATE_I32,1,&shape));
    shape=atomic_load(&state_padding);if(shape)assert(lie_state_add(out,LIE_STATE_MODEL_COMPONENT,0,LIE_STATE_U8,1,&shape));
    if(s->model->mtp){
#ifdef LIE_TEST_KVC_STATE
        out->format=LIE_STATE_KVC_AUX;
        shape=4;assert(lie_state_add(out,LIE_STATE_AUXILIARY,0,LIE_STATE_U8,1,&shape));
#endif
        shape=4;assert(lie_state_add(out,LIE_STATE_MODEL_COMPONENT+9,0,LIE_STATE_I32,1,&shape));
    }
    unsigned char zero[32]={0};if(memcmp(s->scope,zero,32)){
#ifdef LIE_TEST_KVC_STATE
        if(!s->model->mtp){out->format=LIE_STATE_KVC_AUX;shape=8;assert(lie_state_add(out,LIE_STATE_AUXILIARY,0,LIE_STATE_U8,1,&shape));}
#endif
        shape=32;assert(lie_state_add(out,LIE_STATE_CACHE_SCOPE,0,LIE_STATE_U8,1,&shape));
    }
    if(from&&!lie_state_layout_equal(from,out))return error(e,LIE_INVALID,"fixture predictor state mismatch");
    if(atomic_load(&state_fault)==1)out->sections[0].bytes++;
    return LIE_OK;
}
static lie_status fixture_state_read(lie_sequence *s,const lie_state_layout *l,void *bytes,size_t n,lie_error *e){
    owner(s->model);uint64_t expected;assert(lie_state_validate(l,&expected)&&n==expected);
    atomic_fetch_add(&capture_calls,1);barrier(FAKE_CAPTURE);if(atomic_load(&s->cancelled))return LIE_CANCELLED;
    if(atomic_load(&state_fault)==2){s->model->failed=true;return error(e,LIE_BACKEND_FAILED,"synthetic state read fault");}
    memcpy((char*)bytes+l->sections[0].offset,s->prompt,l->sections[0].bytes);
    const float logits[]={1,2,3,4};memcpy((char*)bytes+l->sections[1].offset,logits,sizeof(logits));
    const int32_t recurrent[]={s->mode,(int32_t)s->step};memcpy((char*)bytes+l->sections[2].offset,recurrent,sizeof(recurrent));
    for(unsigned i=3;i<l->section_count;++i){const lie_state_section *p=&l->sections[i];
        if(p->role==LIE_STATE_MODEL_COMPONENT+9){
            const unsigned predictor[]={s->predictor_position,s->step,s->model->drafts,s->model->predictor};
            memcpy((char*)bytes+p->offset,predictor,sizeof(predictor));
        }else if(p->role==LIE_STATE_CACHE_SCOPE)memcpy((char*)bytes+p->offset,s->scope,32);
        else memset((char*)bytes+p->offset,0x5a,(size_t)p->bytes);
    }
    return LIE_OK;
}
static lie_status fixture_state_write(lie_sequence *s,const lie_state_layout *l,const void *bytes,size_t n,const unsigned char expected_scope[32],lie_error *e){
    owner(s->model);uint64_t expected;assert(lie_state_validate(l,&expected)&&n==expected&&!s->position);
    for(unsigned i=3;i<l->section_count;++i){const lie_state_section *part=&l->sections[i];
        if(part->role==LIE_STATE_CACHE_SCOPE&&memcmp((const char*)bytes+part->offset,expected_scope,32))return error(e,LIE_INVALID,"fixture semantic scope mismatch before mutation");
    }
    atomic_fetch_add(&restore_calls,1);barrier(FAKE_RESTORE);if(atomic_load(&s->cancelled))return LIE_CANCELLED;
    for(unsigned i=3;i<l->section_count;++i)if(l->sections[i].role==LIE_STATE_MODEL_COMPONENT+9){
        unsigned predictor[4];memcpy(predictor,(const char *)bytes+l->sections[i].offset,sizeof(predictor));
        if(predictor[0]!=l->token_count-1||predictor[2]!=s->model->drafts||predictor[3]!=s->model->predictor)
            return error(e,LIE_INVALID,"fixture predictor payload mismatch");
        s->predictor_position=predictor[0];
    }
    s->position=l->token_count;
    if(atomic_load(&state_fault)==3){s->model->failed=true;return error(e,LIE_BACKEND_FAILED,"synthetic mutating state write fault");}
    memcpy(s->prompt,(const char*)bytes+l->sections[0].offset,l->sections[0].bytes);
    int32_t recurrent[2];memcpy(recurrent,(const char*)bytes+l->sections[2].offset,sizeof(recurrent));
    for(unsigned j=3;j<l->section_count;++j){const lie_state_section *p=&l->sections[j];
        if(p->role==LIE_STATE_MODEL_COMPONENT+9){unsigned predictor[4];memcpy(predictor,(const char *)bytes+p->offset,sizeof(predictor));assert(predictor[1]==(unsigned)recurrent[1]);}
        else if(p->role!=LIE_STATE_CACHE_SCOPE)for(uint64_t i=0;i<p->bytes;++i)assert(((const unsigned char *)bytes)[p->offset+i]==0x5a);
    }
    s->mode=recurrent[0];s->step=(unsigned)recurrent[1];
    select_fixture_output(s);
    return LIE_OK;
}

static uint32_t fixture_state_format(lie_sequence *s){
#ifdef LIE_TEST_KVC_STATE
    const unsigned char zero[32]={0};
    return s->model->mtp||memcmp(s->scope,zero,32)?LIE_STATE_KVC_AUX:LIE_STATE_KVC;
#else
    (void)s;return LIE_STATE_ALIGNED;
#endif
}
lie_status lie_sequence_state_describe(lie_sequence *s,const lie_state_layout *from,lie_state_layout *out,lie_error *e){
    if(!s->steering_policy)return fixture_state_describe(s,from,out,e);
    lie_state_layout model;
    if(!from){lie_status rc=fixture_state_describe(s,NULL,&model,e);
        return rc==LIE_OK?lie_steering_state_plan(s->steering_policy,&model,out,e):rc;}
    lie_steering_state_view v={.abi_version=LIE_STEERING_STATE_BINDING_ABI,.struct_bytes=sizeof(v)};
    lie_status rc=lie_steering_state_inspect(from,fixture_state_format(s),&v,e);
    if(rc==LIE_OK)rc=fixture_state_describe(s,&v.model,&model,e);
    if(rc==LIE_OK){
        if(v.policy_offset==LIE_STEERING_STATE_NO_OFFSET)*out=model;
        else rc=lie_steering_state_extend(&model,out,e);
    }
    if(rc==LIE_OK&&!lie_state_layout_equal(from,out))return error(e,LIE_INVALID,"fixture steering layout mismatch");
    return rc;
}
lie_status lie_sequence_state_read(lie_sequence *s,const lie_state_layout *l,void *bytes,size_t n,lie_error *e){
    if(!s->steering_policy)return fixture_state_read(s,l,bytes,n,e);
    lie_steering_state_view v={.abi_version=LIE_STEERING_STATE_BINDING_ABI,.struct_bytes=sizeof(v)};
    lie_status rc=lie_steering_state_inspect(l,fixture_state_format(s),&v,e);
    if(rc==LIE_OK)rc=fixture_state_read(s,&v.model,bytes,(size_t)v.model_bytes,e);
    return rc==LIE_OK?lie_steering_state_capture(s->steering_policy,l,v.model.format,s->scope,bytes,n,e):rc;
}
lie_status lie_sequence_state_write(lie_sequence *s,const lie_state_layout *l,const void *bytes,size_t n,lie_error *e){
    if(!s->steering_policy)return fixture_state_write(s,l,bytes,n,s->scope,e);
    lie_steering_state_view v={.abi_version=LIE_STEERING_STATE_BINDING_ABI,.struct_bytes=sizeof(v)};
    lie_steering_update *u=NULL;unsigned char combined[32];
    lie_status rc=lie_steering_state_inspect(l,fixture_state_format(s),&v,e);
    if(rc==LIE_OK)rc=lie_steering_state_prepare_restore(s->steering_policy,l,v.model.format,s->scope,bytes,n,&u,combined,e);
    if(rc==LIE_OK)rc=fixture_state_write(s,&v.model,bytes,(size_t)v.model_bytes,combined,e);
    if(rc==LIE_OK){rc=lie_steering_update_commit(&u,s->position,e);if(rc!=LIE_OK)s->model->failed=true;}
    lie_steering_update_discard(&u);return rc;
}

lie_status lie_model_chat_anchor(lie_model *m,const int32_t *t,size_t n,size_t *out,lie_error *e){
    (void)m;(void)t;(void)n;(void)e;*out=atomic_load(&chat_anchor);return LIE_OK;
}

lie_status lie_backend_open_mtp(const char *p,const lie_model_options *o,uint32_t width,const char *predictor,uint32_t drafts,lie_model **m,lie_error *e){
    if(!predictor)return LIE_INVALID;
    uint32_t cap=!strcmp(predictor,":wide-fixture:")||
        (!strcmp(p,":embedded-mtp-fixture:")&&!strcmp(predictor,p))?12:
        (!strcmp(predictor,":fixture:")||!strcmp(predictor,":no-state-fixture:"))?7:0;
    if(!cap||drafts>cap)return LIE_INVALID;
    if(!drafts)drafts=cap;
    lie_status rc=lie_backend_open_batch(p,o,width,m,e);if(rc==LIE_OK){(*m)->mtp=true;(*m)->drafts=drafts;(*m)->predictor=cap==12?2:1;(*m)->mtp_state=strcmp(predictor,":no-state-fixture:")!=0;}return rc;
}
lie_status lie_sequences_decode_mtp(lie_sequence *const *rows,const uint32_t *limits,size_t n,lie_mtp_outcome *out,lie_error *e){
    if(!rows||!limits||!out||!n||n>LIE_DECODE_MAX_ROWS)return LIE_INVALID;
    for(size_t i=0;i<n;++i){
        out[i]=(lie_mtp_outcome){.status=LIE_OK};
        if(!limits[i]||limits[i]>LIE_MTP_MAX_OUTPUT)return LIE_INVALID;
        uint32_t emission_limit=limits[i];
        if(atomic_load(&mtp_short_first_burst)) {
            if(rows[i]->step==0)emission_limit=1;
            else if(rows[i]->step==1) {
                atomic_store(&mtp_second_burst_limit,limits[i]);
                barrier(FAKE_MTP_SECOND_BURST);
            }
        }
        for(uint32_t k=0;k<emission_limit;++k){lie_decode_result d={0};lie_status rc=lie_sequence_decode(rows[i],&d,e);
            if(rc!=LIE_OK){out[i]=(lie_mtp_outcome){.status=rc};if(rc!=LIE_CANCELLED)return rc;break;}
            out[i].stop=d.stop;out[i].position=d.position;
            if(d.emitted){out[i].tokens[out[i].emitted++]=d.token;if(d.emitted>1)out[i].emitted=limits[i]+1;}
            if(d.stop||d.emitted!=1)break;
        }
        if(out[i].emitted){out[i].drafted=out[i].emitted-1;out[i].accepted=out[i].drafted;}
    }
    return LIE_OK;
}

lie_status lie_model_mtp_info(lie_model *m,lie_mtp_info *out,lie_error *e){
    (void)e;if(!m||!out||!m->mtp)return LIE_UNSUPPORTED;
    *out=(lie_mtp_info){LIE_MTP_ABI,sizeof(*out),m->drafts,m->drafts+1,m->mtp_state};return LIE_OK;
}

struct lie_vision_prompt { lie_model *model;unsigned char scope[32]; };
lie_status lie_backend_open_vision(const char *p,const lie_model_options *o,uint32_t width,const char *encoder,lie_model **m,lie_error *e){
    unsigned count=!strcmp(encoder,":vision-a:")?16:!strcmp(encoder,":vision-b:")?2:!strcmp(encoder,":vision-no-state:")?16:0;if(!count)return LIE_INVALID;
    lie_status rc=lie_backend_open_batch(p,o,width,m,e);if(rc==LIE_OK){(*m)->vision=count;(*m)->vision_state=strcmp(encoder,":vision-no-state:")!=0;}return rc;
}
lie_status lie_model_vision_info(lie_model *m,lie_vision_info *out,lie_error *e){
    (void)e;if(!m||!out||!m->vision)return LIE_UNSUPPORTED;
    *out=(lie_vision_info){LIE_VISION_ABI,sizeof(*out),m->vision,LIE_VISION_MAX_PIXELS,LIE_VISION_MAX_BYTES,6,m->vision_state};return LIE_OK;
}
lie_status lie_model_prepare_vision(lie_model *m,const lie_chat_template *t,const lie_image_input *images,size_t count,
    int32_t *tokens,size_t cap,size_t *n,lie_vision_prompt **out,lie_error *e){
    if(!m||!t||!images||!count||count>m->vision||!out||*out)return LIE_INVALID;
    lie_status rc=lie_model_chat_tokens_ex(m,t,tokens,cap,n,e);if(rc!=LIE_OK)return rc;
    unsigned stride=m->vision==2?13:3;size_t extra=count*stride;
    if(*n>cap||extra>cap-*n){*n+=extra;return LIE_BUFFER_SMALL;}
    for(size_t i=0;i<count;++i){lie_image_dimensions d;if(lie_image_inspect(&images[i],&d,e)!=LIE_OK)return LIE_INVALID;
        for(unsigned j=0;j<stride;++j)tokens[(*n)++]=images[i].data[images[i].bytes-1];}
    *out=calloc(1,sizeof(**out));if(!*out)return LIE_RESOURCE_LIMIT;(*out)->model=m;
    /* Deliberately non-cryptographic fixture identity; production Qwen hashes
     * decoded/resized pixels, grid/preprocessor and actual encoder identity. */
    uint64_t hash=UINT64_C(1469598103934665603)^m->vision;
    for(size_t i=0;i<count;++i){for(size_t j=0;j<images[i].bytes;++j)hash=(hash^images[i].data[j])*UINT64_C(1099511628211);
        hash=(hash^images[i].text_offset)*UINT64_C(1099511628211);hash=(hash^images[i].message_index)*UINT64_C(1099511628211);
    }
    for(unsigned i=0;i<32;++i)(*out)->scope[i]=(unsigned char)(hash>>(8*(i%8)));
    return LIE_OK;
}
lie_status lie_sequence_attach_vision(lie_sequence *s,const lie_vision_prompt *p,lie_error *e){
    (void)e;if(!s||!p||s->model!=p->model||s->position)return LIE_INVALID;memcpy(s->scope,p->scope,32);return LIE_OK;
}
lie_status lie_vision_prompt_close(lie_vision_prompt **p,lie_error *e){if(!p||!*p)return LIE_INVALID;bool fault=atomic_exchange(&vision_close_fault,false);free(*p);*p=NULL;return fault?error(e,LIE_BACKEND_FAILED,"synthetic_vision_close_failure"):LIE_OK;}

lie_status lie_vision_prompt_cache_scope(const lie_vision_prompt *p,unsigned char out[32],lie_error *e){(void)e;if(!p||!out)return LIE_INVALID;memcpy(out,p->scope,32);return LIE_OK;}

lie_status lie_backend_open_mtp_vision(const char *p,const lie_model_options *o,uint32_t w,const char *d,uint32_t n,const char *v,lie_model **out,lie_error *e){
    lie_model *encoder=NULL;lie_status rc=lie_backend_open_vision(p,o,w,v,&encoder,e);if(rc!=LIE_OK)return rc;
    rc=lie_backend_open_mtp(p,o,w,d,n,out,e);
    if(rc==LIE_OK){(*out)->vision=encoder->vision;(*out)->vision_state=encoder->vision_state;}
    (void)lie_model_close(&encoder,NULL);return rc;
}

lie_status lie_backend_open_steered(const char *p,const lie_model_options *o,uint32_t width,
    const char *predictor,uint32_t drafts,const char *projector,const lie_steering_model_options *steering,
    lie_model **out,lie_error *e){
    if(!LIE_DIRECTIONAL_STEERING)return error(e,LIE_UNSUPPORTED,"steering disabled at build time");
    if(!out||*out||(!predictor&&drafts))return LIE_INVALID;
    barrier(FAKE_STEERING_OPEN);
    lie_steering_bank *bank=NULL;
    /* Tiny independent fixture geometry, deliberately not a model family. */
    lie_status rc=lie_steering_model_bank_load(steering,1,4,&bank,e);
    lie_model *m=NULL;
    if(rc==LIE_OK)rc=predictor&&projector?lie_backend_open_mtp_vision(p,o,width,predictor,drafts,projector,&m,e):
        projector?lie_backend_open_vision(p,o,width,projector,&m,e):
        predictor?lie_backend_open_mtp(p,o,width,predictor,drafts,&m,e):lie_backend_open_batch(p,o,width,&m,e);
    if(rc==LIE_OK){m->steering_bank=bank;m->steering_defaults=steering->defaults;*out=m;}
    else lie_steering_bank_release(&bank);
    return rc;
}
lie_status lie_model_steering_info(lie_model *m,lie_steering_model_info *out,lie_error *e){
    owner(m);
    if(!out||out->abi_version!=LIE_STEERING_MODEL_ABI||out->struct_bytes!=sizeof(*out))return LIE_INVALID;
    lie_steering_model_info value={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(value),
        .admitted=m->steering_bank!=NULL,.prefix_state_supported=true};
    value.bank.abi_version=LIE_STEERING_ABI;value.bank.struct_bytes=sizeof(value.bank);
    lie_steering_settings_init(&value.defaults,false);
    if(m->steering_bank){lie_status rc=lie_steering_bank_info(m->steering_bank,&value.bank,e);
        if(rc!=LIE_OK)return rc;
        value.defaults=m->steering_defaults;}
    /* device_vector_bytes stays zero: this fixture never allocates on a GPU. */
    *out=value;return LIE_OK;
}
lie_status lie_sequence_configure_steering(lie_sequence *s,const lie_steering_settings *settings,lie_error *e){
    owner(s->model);
    if(s->position||s->step)return LIE_UNSUPPORTED;
    if(!s->steering_policy)return LIE_UNSUPPORTED;
    lie_steering_update *u=NULL;lie_status rc=lie_steering_policy_prepare_change(s->steering_policy,settings,&u,e);
    if(rc==LIE_OK)rc=lie_steering_update_commit(&u,0,e);
    lie_steering_update_discard(&u);return rc;
}
lie_status lie_sequence_change_steering(lie_sequence *s,const lie_steering_settings *settings,lie_error *e){
    owner(s->model);if(!s->steering_policy)return LIE_UNSUPPORTED;
    barrier(FAKE_STEERING_CHANGE);
    lie_steering_update *u=NULL;lie_status rc=lie_steering_policy_prepare_change(s->steering_policy,settings,&u,e);
    if(rc==LIE_OK&&atomic_load(&steering_fault)==1)rc=error(e,LIE_INVALID,"synthetic steering pure refusal");
    if(rc==LIE_OK)rc=lie_steering_update_commit(&u,s->position,e);
    if(rc==LIE_OK&&atomic_load(&steering_fault)==2){s->model->failed=true;rc=error(e,LIE_BACKEND_FAILED,"synthetic steering mutating failure");}
    lie_steering_update_discard(&u);return rc;
}
lie_status lie_sequence_steering_info(lie_sequence *s,lie_steering_policy_info *out,lie_error *e){
    owner(s->model);
    return s->steering_policy?lie_steering_policy_snapshot(s->steering_policy,out,e):LIE_UNSUPPORTED;
}
lie_status lie_sequence_steering_cache_scope(lie_sequence *s,const unsigned char semantic[32],unsigned char out[32],lie_error *e){
    owner(s->model);if(!out)return LIE_INVALID;
    if(s->steering_policy)return lie_steering_policy_cache_scope(s->steering_policy,semantic,out,e);
    memset(out,0,32);if(semantic)memcpy(out,semantic,32);return LIE_OK;
}
