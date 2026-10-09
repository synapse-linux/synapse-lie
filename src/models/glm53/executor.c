/* SPDX-License-Identifier: MIT */
/* Link-time C17 provider for the existing LIE executor ABI. Numerical work is
 * exclusively the owned GLM session; no Gufo executor or CPU forward fallback. */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "lie/glm53_tokenizer.h"
#include "thread_stack.h"
#include "batch_internal.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_model {
    lie_glm53_model *weights;
    lie_glm53_tokenizer *tokenizer;
    lie_model_options options;
    pthread_t owner;
    unsigned sequences;
    int failed;
};
struct lie_sequence {
    lie_model *model;
    lie_glm53_session *session;
    int32_t *prefix;
    float *logits;
    size_t tokens;
    atomic_bool cancelled;
    lie_glm53_stack_guard caller_stack;
    int frontier, stopped, decoding;
};
static lie_status fail(lie_error *e, lie_status status, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return status;
}
static lie_status owner(lie_model *m, lie_error *e) {
    if (!m) return fail(e, LIE_INVALID, "Missing GLM model");
    if (!pthread_equal(m->owner, pthread_self()))
        return fail(e, LIE_WRONG_OWNER, "Wrong GLM model calling thread");
    return LIE_OK;
}
static lie_status ready(lie_model *m, lie_error *e) {
    lie_status status = owner(m, e);
    if (status == LIE_OK && m->failed)
        status = fail(e, LIE_BACKEND_FAILED, "GLM model is poisoned");
    return status;
}
static lie_status active(lie_sequence *s, lie_error *e) {
    if (!s) return fail(e, LIE_INVALID, "Missing GLM sequence");
    lie_status status = ready(s->model, e);
    if (status == LIE_OK && atomic_load_explicit(&s->cancelled, memory_order_acquire))
        status = fail(e, LIE_CANCELLED, "GLM sequence cancelled");
    return status;
}
const char *lie_backend_name(void) {
#if LIE_GLM53_ROUTER_MATRIX
    return "LIE-owned-GLM53-HIP-F32router-prefill-candidate";
#elif LIE_GLM53_BF16_MATRIX
    return "LIE-owned-GLM53-HIP-BF16matrix-prefill-candidate";
#elif LIE_GLM53_KYOJIN_KDA
    return "LIE-owned-GLM53-HIP-KyojinKDA-prefill-candidate";
#elif LIE_GLM53_BATCH_PREFILL
    return "LIE-owned-GLM53-HIP-QwenMMQ-prefill-candidate";
#elif LIE_GLM53_QWEN_PROJECTIONS
    return "LIE-owned-GLM53-HIP-QwenQ8_1-candidate";
#else
    return "LIE-owned-GLM53-HIP";
#endif
}
const char *lie_backend_ownership(void) { return "C17 GLM graph/state/contracts; selected HIP operators"; }
const char *lie_backend_dense_sampling(void) { return "owned-C17-greedy; GLM-template-Low"; }
const char *lie_backend_source_pin(void) {
#if LIE_GLM53_KYOJIN_KDA
    return "Kyojin chunk KDA: 9b43d671640f227277dad68002679f9857aba336; Qwen MMQ: Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e + retained LIE; residual Flash KDA: kyuz0 4738e702dbb1eeba2a3296b9bbd153e586a76f70";
#elif LIE_GLM53_BATCH_PREFILL
    return "Qwen MMQ: Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e + retained LIE; Flash KDA prefill: kyuz0 4738e702dbb1eeba2a3296b9bbd153e586a76f70";
#elif LIE_GLM53_QWEN_PROJECTIONS
    return "Qwen projections: Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e + retained LIE; other GLM ports: antirez b1b4ea03645434423e5cb4f39818fdc075e49825";
#else
    return "GLM numerical provenance: antirez b1b4ea03645434423e5cb4f39818fdc075e49825";
#endif
}
int lie_backend_is_synthetic(void) { return 0; }
lie_status lie_backend_open(const char *path, const lie_model_options *o,
                            lie_model **out, lie_error *e) {
    if (!out) return fail(e, LIE_INVALID, "Missing GLM model output");
    *out = NULL;
    if (!path || !o || o->abi_version != LIE_EXECUTOR_ABI ||
        o->struct_bytes != sizeof(*o) || !o->context_tokens ||
        o->context_tokens > 1048576 || !o->prefill_chunk_tokens ||
        o->prefill_chunk_tokens > o->context_tokens)
        return fail(e, LIE_INVALID, "Invalid GLM model options");
    lie_model *m = calloc(1, sizeof(*m));
    if (!m) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GLM model");
    m->owner = pthread_self(); m->options = *o;
    lie_gguf_catalog *catalog = NULL;
    lie_status status = lie_gguf_catalog_open(path, &catalog, e);
    if (status == LIE_OK) status = lie_glm53_tokenizer_open(catalog, &m->tokenizer, e);
    if (status == LIE_OK) status = lie_glm53_model_admit(&catalog, &m->weights, e);
    lie_glm53_state_capacity plan;
    if (status == LIE_OK) status = lie_glm53_state_plan(m->weights, o->context_tokens, &plan, e);
#if LIE_GLM53_BATCH_PREFILL
    lie_glm53_batch_plan workspace;
    if(status==LIE_OK)status=lie_glm53_batch_plan_make(o->context_tokens,
        o->context_tokens<2048?o->context_tokens:2048,&workspace,e);
#endif
    lie_gguf_catalog_close(&catalog);
    if (status != LIE_OK) {
        lie_glm53_tokenizer_close(&m->tokenizer);
        lie_glm53_model_close(&m->weights); free(m); return status;
    }
    *out = m; return LIE_OK;
}
lie_status lie_backend_open_batch(const char *p, const lie_model_options *o,
                                  uint32_t width, lie_model **out, lie_error *e) {
    if (out) *out = NULL;
    if (width != 1) return fail(e, width ? LIE_UNSUPPORTED : LIE_INVALID,
                               "GLM provider currently admits C1 only");
    return lie_backend_open(p, o, out, e);
}
lie_status lie_gufo_open(const char *p, const lie_model_options *o,
                         lie_model **out, lie_error *e) {
    (void)p; (void)o; if (out) *out = NULL;
    return fail(e, LIE_UNSUPPORTED, "GLM composition contains no Gufo executor");
}
lie_status lie_model_get_info(lie_model *m, lie_model_info *out, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    if (!out) return fail(e, LIE_INVALID, "Missing GLM model info output");
    lie_glm53_state_capacity plan;
    status = lie_glm53_state_plan(m->weights, m->options.context_tokens, &plan, e);
    if (status != LIE_OK) return status;
    const lie_glm53_info *info = lie_glm53_model_info(m->weights);
    *out = (lie_model_info){.abi_version=LIE_EXECUTOR_ABI,
        .context_tokens=m->options.context_tokens, .vocab_tokens=info->vocab,
        .prefill_capacity=m->options.prefill_chunk_tokens, .native_batch_capacity=1,
        .weights_bytes=info->all_weights_bytes, .session_bytes=plan.total_bytes};
#if LIE_GLM53_BATCH_PREFILL
    lie_glm53_batch_plan workspace;
    status=lie_glm53_batch_plan_make(m->options.context_tokens,
        m->options.context_tokens<2048?m->options.context_tokens:2048,&workspace,e);
    if(status!=LIE_OK)return status;
    out->deferred_workspace_bytes=workspace.total_bytes;
#endif
    /* session_bytes is the persistent-state estimate. The explicit batched
     * composition also reports its exact owned device workspace reserved at
     * sequence creation; registration/HIP overhead and host staging are separate. */
    return LIE_OK;
}
lie_status lie_model_close(lie_model **out, lie_error *e) {
    if (!out || !*out) return LIE_OK;
    lie_model *m = *out; lie_status status = owner(m, e);
    if (status != LIE_OK) return status;
    if (m->sequences) return fail(e, LIE_INVALID, "GLM model still has a live sequence");
    lie_glm53_tokenizer_close(&m->tokenizer); lie_glm53_model_close(&m->weights);
    free(m); *out = NULL; return LIE_OK;
}
lie_status lie_model_tokenize(lie_model *m, const char *text, size_t bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    return lie_glm53_tokenize(m->tokenizer, text, bytes, 0, out, capacity, required, e);
}
lie_status lie_model_token_text(lie_model *m, int32_t token, char *out,
    size_t capacity, size_t *required, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    return lie_glm53_token_bytes(m->tokenizer, token, out, capacity, required, e);
}
lie_status lie_model_chat_tokens(lie_model *m, const lie_chat_message *messages,
    size_t count, int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    if (!messages || !required || (capacity && !out))
        return fail(e, LIE_INVALID, "Invalid GLM chat output");
    if (count != 1 || messages[0].role != LIE_CHAT_USER)
        return fail(e, LIE_UNSUPPORTED, "GLM initial template supports one user message");
    if (!messages[0].content || messages[0].bytes > LIE_CHAT_BODY_BYTES)
        return fail(e, LIE_INVALID, "Invalid GLM user text");
    const char *parts[] = {"[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>",
        messages[0].content, "<|assistant|><think>"};
    size_t bytes[] = {strlen(parts[0]), messages[0].bytes, strlen(parts[2])};
    size_t lengths[3] = {0}; *required = 0;
    for (unsigned i=0; i<3; ++i) {
        status = lie_glm53_tokenize(m->tokenizer, parts[i], bytes[i], i!=1,
                                   NULL, 0, &lengths[i], e);
        if (status != LIE_OK && status != LIE_BUFFER_SMALL) return status;
        if (lengths[i] > SIZE_MAX-*required) return fail(e, LIE_RESOURCE_LIMIT, "GLM chat size overflow");
        *required += lengths[i];
    }
    if (capacity < *required) return fail(e, LIE_BUFFER_SMALL, "GLM chat buffer is too small");
    /* Stage the complete result so a later tokenizer refusal never exposes a
     * partial rendered prefix. User markers remain ordinary text. */
    int32_t *tokens = malloc((*required ? *required : 1)*sizeof(*tokens));
    if (!tokens) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GLM chat tokens");
    size_t at=0;
    for (unsigned i=0; i<3; ++i) {
        size_t n=0; status=lie_glm53_tokenize(m->tokenizer, parts[i], bytes[i], i!=1,
                                              tokens+at, lengths[i], &n, e);
        if (status != LIE_OK || n != lengths[i]) break;
        at += n;
    }
    if (status == LIE_OK && at == *required) {
        if (at) memcpy(out, tokens, at*sizeof(*tokens));
    } else if (status == LIE_OK) status=fail(e, LIE_BACKEND_FAILED, "GLM tokenizer size changed");
    free(tokens); return status;
}
lie_status lie_model_chat_tokens_ex(lie_model *m, const lie_chat_template *t,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    if (!t) return fail(e, LIE_INVALID, "Missing GLM chat template");
    if (t->tools || t->tool_count || t->details || t->require_tool_call)
        return fail(e, LIE_UNSUPPORTED, "GLM tool templates are not yet implemented");
    return lie_model_chat_tokens(m, t->messages, t->count, out, capacity, required, e);
}
lie_status lie_model_chat_anchor(lie_model *m, const int32_t *p, size_t n,
                                 size_t *out, lie_error *e) {
    lie_status status=ready(m,e); if(status!=LIE_OK)return status;
    if (!out || (n && !p)) return fail(e,LIE_INVALID,"Invalid GLM chat anchor");
    *out=0; return LIE_OK;
}
lie_status lie_sequence_create(lie_model *m, lie_sequence **out, lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GLM sequence output");
    *out=NULL; lie_status status=ready(m,e); if(status!=LIE_OK)return status;
    if(m->sequences)return fail(e,LIE_RESOURCE_LIMIT,"GLM C1 sequence capacity is occupied");
    lie_sequence *s=calloc(1,sizeof(*s));
    if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM sequence");
    s->model=m; atomic_init(&s->cancelled,0);
    s->prefix=malloc((size_t)m->options.context_tokens*sizeof(*s->prefix));
    s->logits=malloc((size_t)lie_glm53_model_info(m->weights)->vocab*sizeof(*s->logits));
    if(!s->prefix || !s->logits){free(s->prefix);free(s->logits);free(s);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM sequence buffers");}
    if(lie_glm53_stack_save(&s->caller_stack)!=0)
        status=fail(e,LIE_BACKEND_FAILED,"Cannot capture GLM caller signal stack");
    else status=lie_glm53_session_open(m->weights,m->options.context_tokens,&s->session,e);
    if(status!=LIE_OK){
        if(lie_glm53_stack_restore(&s->caller_stack)!=0)
            status=fail(e,LIE_BACKEND_FAILED,"Cannot restore GLM caller signal stack");
        if(status==LIE_BACKEND_FAILED)m->failed=1;
        free(s->prefix);free(s->logits);free(s);return status;
    }
    ++m->sequences; *out=s; return LIE_OK;
}
lie_status lie_sequence_close(lie_sequence **out, lie_error *e) {
    if(!out || !*out)return LIE_OK;
    lie_sequence *s=*out; lie_status status=owner(s->model,e); if(status!=LIE_OK)return status;
    status=lie_glm53_session_close(&s->session,e);
    if(lie_glm53_stack_restore(&s->caller_stack)!=0)
        status=fail(e,LIE_BACKEND_FAILED,"Cannot restore GLM caller signal stack");
    if(status!=LIE_OK)s->model->failed=1;
    --s->model->sequences; free(s->prefix);free(s->logits);free(s);*out=NULL;return status;
}
static lie_status completed(lie_sequence *s,lie_status status,const int32_t *tokens,size_t count,lie_error *e) {
    if(status!=LIE_OK){s->frontier=0;if(status!=LIE_CANCELLED)s->model->failed=1;return status==LIE_CANCELLED?status:LIE_BACKEND_FAILED;}
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire)){
        s->frontier=0;return fail(e,LIE_CANCELLED,"GLM completed result suppressed after cancellation");
    }
    memmove(s->prefix+s->tokens,tokens,count*sizeof(*tokens));s->tokens+=count;s->frontier=1;return LIE_OK;
}
static lie_status step(lie_sequence *s, int32_t token, lie_glm53_phase phase, lie_error *e) {
    lie_status status=lie_glm53_session_step_phase(s->session,phase,token,s->logits,
                                           lie_glm53_model_info(s->model->weights)->vocab,e);
    return completed(s,status,&token,1,e);
}
lie_status lie_sequence_prefill(lie_sequence *s, const int32_t *p, size_t n, lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!p || !n || n<s->tokens || n>s->model->options.context_tokens ||
       n-s->tokens>s->model->options.prefill_chunk_tokens || s->decoding ||
       (s->tokens && memcmp(p,s->prefix,s->tokens*sizeof(*p))))
        return fail(e,LIE_INVALID,"Invalid cumulative GLM prefill prefix");
    uint32_t vocab=lie_glm53_model_info(s->model->weights)->vocab;
    for(size_t i=s->tokens;i<n;++i)if(p[i]<0 || (uint32_t)p[i]>=vocab)
        return fail(e,LIE_INVALID,"Invalid GLM prefill token");
    if(s->tokens==n)return LIE_OK;
    size_t added=n-s->tokens;
    status=lie_glm53_session_prefill(s->session,p+s->tokens,added,s->logits,vocab,e);
    return completed(s,status,p+s->tokens,added,e);
}
lie_status lie_sequence_logits(lie_sequence *s,float *out,size_t capacity,size_t *required,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!required || (capacity && !out))return fail(e,LIE_INVALID,"Invalid GLM logits output");
    *required=lie_glm53_model_info(s->model->weights)->vocab;
    if(!s->frontier)return fail(e,LIE_INVALID,"GLM sequence has no completed frontier");
    if(capacity<*required)return fail(e,LIE_BUFFER_SMALL,"GLM logits output is too small");
    memcpy(out,s->logits,*required*sizeof(*out));return LIE_OK;
}
lie_status lie_sequence_decode(lie_sequence *s,lie_decode_result *out,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!out || !s->frontier)return fail(e,LIE_INVALID,"Missing GLM decode frontier or output");
    uint32_t vocab=lie_glm53_model_info(s->model->weights)->vocab;
    int32_t best=0;for(uint32_t i=1;i<vocab;++i)if(s->logits[i]>s->logits[best])best=(int32_t)i;
    if(s->stopped || lie_glm53_is_stop(s->model->weights,(uint32_t)best)){
        s->decoding=1;s->stopped=1;*out=(lie_decode_result){.stop=1,.position=(uint32_t)s->tokens};return LIE_OK;
    }
    if(s->tokens>=s->model->options.context_tokens)return fail(e,LIE_RESOURCE_LIMIT,"GLM context is full");
    status=step(s,best,LIE_GLM53_DECODE,e);if(status!=LIE_OK)return status;
    s->decoding=1;*out=(lie_decode_result){.token=best,.emitted=1,.position=(uint32_t)s->tokens};return LIE_OK;
}
lie_status lie_sequences_decode(lie_sequence *const *seq,size_t count,lie_decode_outcome *out,lie_error *e) {
    if(!seq || !out || count!=1 || !seq[0])return fail(e,count>1?LIE_UNSUPPORTED:LIE_INVALID,"GLM decode admits one row only");
    lie_decode_result result={0};lie_status status=lie_sequence_decode(seq[0],&result,e);
    *out=(lie_decode_outcome){.status=status,.result=result};return status;
}
void lie_sequence_cancel(lie_sequence *s) {
    if(s){atomic_store_explicit(&s->cancelled,1,memory_order_release);lie_glm53_session_cancel(s->session);}
}
lie_status lie_sequence_configure(lie_sequence *s,const lie_generation_options *o,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!o || o->abi_version!=LIE_GENERATION_ABI || o->struct_bytes!=sizeof(*o) || s->tokens)
        return fail(e,LIE_INVALID,"Invalid GLM generation configuration");
    if(!isfinite(o->temperature) || !isfinite(o->top_p) || !isfinite(o->frequency_penalty) || !isfinite(o->presence_penalty))
        return fail(e,LIE_INVALID,"Non-finite GLM generation configuration");
    if(o->temperature!=0 || o->top_p!=1 || o->frequency_penalty!=0 || o->presence_penalty!=0 ||
       o->logit_bias_count || o->logprobs || o->top_logprobs)
        return fail(e,LIE_UNSUPPORTED,"GLM initial provider supports plain greedy generation only");
    return LIE_OK;
}
lie_status lie_sequence_constrain(lie_sequence *s,const lie_generation_constraints *o,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!o || s->tokens)return fail(e,LIE_INVALID,"Invalid GLM constraints configuration");
    if(o->format!=LIE_FORMAT_TEXT || o->schema_json || o->strict || o->tools || o->tool_count || o->required)
        return fail(e,LIE_UNSUPPORTED,"GLM constrained generation is not yet implemented");
    return LIE_OK;
}
lie_status lie_sequence_sampling_logits(lie_sequence *s,float *p,size_t c,size_t *n,lie_error *e) {
    return lie_sequence_logits(s,p,c,n,e);
}
