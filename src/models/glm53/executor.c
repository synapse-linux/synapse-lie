/* SPDX-License-Identifier: MIT */
/* Link-time C17 provider for the existing LIE executor ABI. Numerical work is
 * exclusively the owned GLM session; no Gufo executor or CPU forward fallback. */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "lie/glm53_tokenizer.h"
#include "lie/execution.h"
#include "lie/mtp.h"
#include "lie/prefill.h"
#include "thread_stack.h"
#include "batch_internal.h"
#include "matrix_plan.h"
#include "session_internal.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifndef LIE_GLM53_BATCH_PREFILL
#define LIE_GLM53_BATCH_PREFILL 0
#endif
#ifndef LIE_GLM53_MTP
#define LIE_GLM53_MTP 0
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS
#define LIE_GLM53_QWEN_PROJECTIONS 0
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_PREFILL
#define LIE_GLM53_QWEN_PROJECTIONS_PREFILL LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_DECODE
#define LIE_GLM53_QWEN_PROJECTIONS_DECODE LIE_GLM53_QWEN_PROJECTIONS
#endif
#define GLM53_VOCAB 154880u
#define GLM53_HIDDEN 4096u
#define GLM53_REASONING_OPEN "<think>"
#define GLM53_REASONING_CLOSE "</think>"
#ifndef LIE_GLM53_GREEDY_DECODE
#define LIE_GLM53_GREEDY_DECODE 0
#endif
#ifndef LIE_GLM53_MTP_PREDICTOR_HISTORY
#define LIE_GLM53_MTP_PREDICTOR_HISTORY 0
#endif
#ifndef LIE_GLM53_BATCH_PREFILL
#define LIE_GLM53_BATCH_PREFILL 0
#endif
#ifndef LIE_GLM53_PREFILL_CHUNK4096
#define LIE_GLM53_PREFILL_CHUNK4096 0
#endif
#ifndef LIE_GLM53_KDA_QKV_DECODE_GROUP
#define LIE_GLM53_KDA_QKV_DECODE_GROUP 0
#endif
_Static_assert(2u*LIE_GLM53_ROLE_COUNT+1u<=LIE_KERNEL_PLAN_MAX_ENTRIES,
    "GLM matrix plans exceed the shared snapshot bound");
static const char *const matrix_role_names[LIE_GLM53_ROLE_COUNT]={
#define GLM_ROLE(id, name, group, type, rank, a, b, c) name,
#include "lie/glm53_roles.def"
#undef GLM_ROLE
};

struct lie_model {
    lie_gguf_catalog *admission_catalog;
    lie_glm53_model *weights;
    lie_glm53_matrix_catalog matrix_catalog;
    lie_kernel_plan_info kernel_plan;
    lie_glm53_dispatch_observer dispatch_observer;
    lie_glm53_tokenizer *tokenizer;
    lie_model_options options;
    pthread_t owner;
    unsigned sequences;
    uint32_t mtp_drafts;
    int mtp;
    int failed;
};
struct lie_sequence {
    lie_model *model;
    lie_glm53_session *session;
    int32_t *prefix;
    float *logits;
    float *mtp_step_hidden,*mtp_target_hidden;
    int32_t mtp_target_tokens[LIE_GLM53_MTP_MAX_DRAFT];
    size_t tokens;
    atomic_bool cancelled;
    lie_glm53_stack_guard caller_stack;
    int frontier, stopped, decoding;
    int logits_valid,frontier_best_valid;
    int32_t frontier_best;
    int32_t terminal_token;
    lie_eos_policy eos_policy;
    uint32_t prefill_chunk;
};
static lie_status fail(lie_error *e, lie_status status, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return status;
}
lie_status lie_model_execution(lie_model *m, lie_execution_api *out, lie_error *e) {
    (void)m;
    if (!out) return fail(e, LIE_INVALID, "Missing GLM execution API output");
    memset(out, 0, sizeof(*out));
    out->ready_fd = -1;
    return fail(e, LIE_UNSUPPORTED,
                "GLM uses completed-return inference; asynchronous execution is unavailable");
}
static int32_t greedy_token(const float *logits,uint32_t vocab) {
    int32_t best=0;
    for(uint32_t i=1;i<vocab;++i)if(logits[i]>logits[best])best=(int32_t)i;
    return best;
}
static uint64_t mtp_clock_ns(void) {
    struct timespec now={0};
    (void)clock_gettime(CLOCK_MONOTONIC,&now);
    return (uint64_t)now.tv_sec*1000000000u+(uint64_t)now.tv_nsec;
}
static uint64_t mtp_gpu_extra_bytes(uint32_t context) {
    const uint64_t target_checkpoints=34u*(9u*8192u*4u+64u*128u*128u*4u)+
        11u*(2u*4u*128u*4u);
    const uint64_t target_state_history=LIE_GLM53_MTP_MAX_DRAFT*target_checkpoints;
    const uint64_t target_rows=(uint64_t)LIE_GLM53_MTP_MAX_DRAFT*
        (GLM53_VOCAB+GLM53_HIDDEN)*sizeof(float);
    const uint64_t predictor=(uint64_t)context*512u*2u+
        (uint64_t)(context/4u?context/4u:1u)*128u*2u+
        (2u+LIE_GLM53_MTP_PREDICTOR_HISTORY)*2u*4u*128u*4u+
        2u*4096u*4u;
    return target_checkpoints+target_state_history+target_rows+predictor;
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
static uint64_t plan_fingerprint_u32(uint64_t hash,uint32_t value) {
    for(unsigned i=0;i<4;++i) {
        hash^=(uint8_t)(value>>(8u*i));
        hash*=UINT64_C(1099511628211);
    }
    return hash;
}
static lie_status bind_kernel_plan(lie_model *m,lie_error *e) {
    const lie_glm53_matrix_profile profile={
        LIE_GLM53_QWEN_PROJECTIONS_PREFILL,
        LIE_GLM53_QWEN_PROJECTIONS_DECODE,
        LIE_GLM53_BATCH_PREFILL,
        LIE_GLM53_KDA_QKV_DECODE_GROUP};
    lie_status status=lie_glm53_matrix_catalog_from_model(m->weights,
        &profile,&m->matrix_catalog,e);
    if(status!=LIE_OK)return status;
    const lie_glm53_matrix_catalog *catalog=&m->matrix_catalog;
    lie_kernel_plan_info_init(&m->kernel_plan);
    m->dispatch_observer.plan=&m->kernel_plan;
    m->dispatch_observer.kda_qkv_group=UINT16_MAX;
    for(unsigned phase=0;phase<2;++phase)
    for(unsigned role=0;role<LIE_GLM53_ROLE_COUNT;++role)
        m->dispatch_observer.entry[phase][role]=UINT16_MAX;
    snprintf(m->kernel_plan.provider,sizeof(m->kernel_plan.provider),"glm53");
    uint64_t hash=UINT64_C(14695981039346656037);
    for(unsigned phase=0;phase<2;++phase)
    for(unsigned role=0;role<LIE_GLM53_ROLE_COUNT;++role) {
        if(!catalog->valid[role])continue;
        const lie_glm53_matrix_plan *plan=&catalog->plans[phase][role];
        m->dispatch_observer.entry[phase][role]=(uint16_t)m->kernel_plan.count;
        lie_kernel_plan_entry *entry=&m->kernel_plan.entries[m->kernel_plan.count++];
        entry->role=role;entry->phase=phase;
        entry->storage_type=plan->gguf_type;
        entry->k=plan->k;entry->m=plan->m;entry->experts=plan->experts;
        entry->selected_variant=plan->variant;
        entry->fallback_reason=plan->reason;
        const bool hc=role==LIE_GLM53_HC_ATTN_FN || role==LIE_GLM53_HC_FFN_FN;
        const bool lowrank=role==LIE_GLM53_KDA_F_B || role==LIE_GLM53_KDA_G_B;
        entry->requested=phase?profile.qwen_decode_enabled:
            profile.qwen_prefill_enabled;
        if(phase && profile.batch_prefill_enabled &&
           (hc || (lowrank && profile.qwen_decode_enabled)))entry->requested=true;
        entry->compiled=true;
        snprintf(entry->name,sizeof(entry->name),"%s",matrix_role_names[role]);
        const uint32_t facts[]={entry->role,entry->phase,entry->storage_type,
            entry->k,entry->m,entry->experts,entry->selected_variant,
            entry->fallback_reason,entry->requested,entry->compiled};
        for(unsigned i=0;i<sizeof(facts)/sizeof(facts[0]);++i)
            hash=plan_fingerprint_u32(hash,facts[i]);
    }
    if(catalog->valid[LIE_GLM53_KDA_Q] && catalog->valid[LIE_GLM53_KDA_K] &&
       catalog->valid[LIE_GLM53_KDA_V]) {
        const lie_glm53_matrix_plan *q=&catalog->plans[1][LIE_GLM53_KDA_Q];
        m->dispatch_observer.kda_qkv_group=(uint16_t)m->kernel_plan.count;
        lie_kernel_plan_entry *entry=&m->kernel_plan.entries[m->kernel_plan.count++];
        entry->role=UINT32_MAX;entry->phase=1;entry->k=q->k;entry->m=q->m;
        entry->experts=1;
        entry->selected_variant=catalog->kda_qkv_grouped?
            GLM53_MATRIX_KDA_QKV_GROUP:GLM53_MATRIX_GENERIC;
        entry->requested=profile.kda_qkv_group_enabled && profile.qwen_decode_enabled;
        entry->compiled=true;
        entry->fallback_reason=catalog->kda_qkv_grouped?GLM53_MATRIX_SELECTED:
            entry->requested?GLM53_MATRIX_GROUP_INELIGIBLE:
            GLM53_MATRIX_PROFILE_DISABLED;
        snprintf(entry->name,sizeof(entry->name),"kda.qkv.group");
        const uint32_t facts[]={entry->role,entry->phase,entry->k,entry->m,
            entry->selected_variant,entry->fallback_reason,entry->requested,
            entry->compiled};
        for(unsigned i=0;i<sizeof(facts)/sizeof(facts[0]);++i)
            hash=plan_fingerprint_u32(hash,facts[i]);
    }
    m->kernel_plan.supported=true;
    m->kernel_plan.fingerprint=hash;
    return LIE_OK;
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
#elif LIE_GLM53_QWEN_PROJECTIONS_PREFILL && LIE_GLM53_QWEN_PROJECTIONS_DECODE
    return "LIE-owned-GLM53-HIP-QwenQ8_1-candidate";
#elif LIE_GLM53_QWEN_PROJECTIONS_PREFILL
    return "LIE-owned-GLM53-HIP-QwenQ8_1-prefill-candidate";
#elif LIE_GLM53_QWEN_PROJECTIONS_DECODE
    return "LIE-owned-GLM53-HIP-QwenQ8_1-decode-candidate";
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
#elif LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE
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
        o->prefill_chunk_tokens > o->context_tokens ||
        o->prefill_chunk_tokens >
            (LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u))
        return fail(e, LIE_INVALID, "Invalid GLM model options");
    if (o->rope_profile != LIE_ROPE_NATIVE)
        return fail(e, LIE_UNSUPPORTED, "GLM supports its model-native RoPE profile only");
    lie_model *m = calloc(1, sizeof(*m));
    if (!m) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GLM model");
    m->owner = pthread_self(); m->options = *o;m->failed=1;*out=m;
    lie_status status = lie_gguf_catalog_open(path, &m->admission_catalog, e);
    if (status == LIE_OK) status = lie_glm53_tokenizer_open(m->admission_catalog, &m->tokenizer, e);
    if (status == LIE_OK) status = lie_glm53_model_admit(&m->admission_catalog, &m->weights, e);
    if (status == LIE_OK) status = bind_kernel_plan(m,e);
    lie_glm53_state_capacity plan;
    if (status == LIE_OK) status = lie_glm53_state_plan(m->weights, o->context_tokens, &plan, e);
#if LIE_GLM53_BATCH_PREFILL
    lie_glm53_batch_plan workspace;
    if(status==LIE_OK)status=lie_glm53_batch_plan_make_for_prefill(
        o->context_tokens,o->prefill_chunk_tokens,&workspace,e);
#endif
    if (status != LIE_OK) {
        lie_error original={{0}},cleanup={{0}};if(e)original=*e;
        if(lie_model_close(out,&cleanup)!=LIE_OK&&e)
            snprintf(e->message,sizeof(e->message),"%.115s; cleanup: %.115s",original.message,cleanup.message);
        return status;
    }
    m->failed=0;return LIE_OK;
}
lie_status lie_backend_open_batch(const char *p, const lie_model_options *o,
                                  uint32_t width, lie_model **out, lie_error *e) {
    if (out) *out = NULL;
    if (width != 1) return fail(e, width ? LIE_UNSUPPORTED : LIE_INVALID,
                               "GLM provider currently admits C1 only");
    return lie_backend_open(p, o, out, e);
}
lie_status lie_backend_open_mtp(const char *path,const lie_model_options *o,
    uint32_t width,const char *predictor,uint32_t drafts,lie_model **out,
    lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing GLM MTP model output");
    *out=NULL;
#if !LIE_GLM53_BATCH_PREFILL || !LIE_GLM53_MTP
    (void)path;(void)o;(void)width;(void)predictor;(void)drafts;
    return fail(e,LIE_UNSUPPORTED,"GLM MTP requires explicit support and the batched target path");
#else
    if(width!=1)return fail(e,width?LIE_UNSUPPORTED:LIE_INVALID,
        "GLM MTP currently admits C1 only");
    if(!path || !predictor || !*predictor)
        return fail(e,LIE_INVALID,"GLM MTP requires an explicit embedded predictor path");
    struct stat target_stat,predictor_stat;
    if(stat(path,&target_stat)!=0 || stat(predictor,&predictor_stat)!=0 ||
       !S_ISREG(target_stat.st_mode) || !S_ISREG(predictor_stat.st_mode) ||
       target_stat.st_dev!=predictor_stat.st_dev || target_stat.st_ino!=predictor_stat.st_ino)
        return fail(e,LIE_INVALID,"GLM layer-45 predictor must resolve to the admitted target GGUF");
    const uint32_t max_drafts=drafts?drafts:LIE_GLM53_MTP_MAX_DRAFT;
    if(max_drafts>LIE_GLM53_MTP_MAX_DRAFT || !max_drafts ||
       max_drafts+1u>LIE_MTP_MAX_OUTPUT)
        return fail(e,LIE_INVALID,"GLM MTP draft count exceeds the embedded predictor bound");
    lie_status status=lie_backend_open(path,o,out,e);
    if(status!=LIE_OK)return status;
    const lie_glm53_info *info=lie_glm53_model_info((*out)->weights);
    if(!info || !info->mtp_ready) {
        lie_error cleanup={{0}};
        lie_status closed=lie_model_close(out,&cleanup);
        fail(e,LIE_UNSUPPORTED,"Admitted GLM GGUF has no ready embedded layer-45 predictor");
        if(closed!=LIE_OK&&e)snprintf(e->message,sizeof(e->message),
            "GLM predictor is not ready; cleanup: %.210s",cleanup.message);
        return LIE_UNSUPPORTED;
    }
    (*out)->mtp=1;
    (*out)->mtp_drafts=max_drafts;
    return LIE_OK;
#endif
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
        .speculative_supported=(uint32_t)m->mtp,
        .weights_bytes=info->all_weights_bytes,
        .session_bytes=plan.total_bytes+(m->mtp?mtp_gpu_extra_bytes(m->options.context_tokens):0)};
#if LIE_GLM53_BATCH_PREFILL
    lie_glm53_batch_plan workspace;
    status=lie_glm53_batch_plan_make_for_prefill(m->options.context_tokens,
        m->options.prefill_chunk_tokens,&workspace,e);
    if(status!=LIE_OK)return status;
    out->deferred_workspace_bytes=workspace.total_bytes;
#endif
    /* session_bytes includes base AR state and, only for explicit MTP
     * admission, its predictor frontier, rollback snapshots and target rows.
     * Batched workspace is separately reported; registration/HIP overhead and
     * all host staging are separate. */
    return LIE_OK;
}
lie_status lie_model_close(lie_model **out, lie_error *e) {
    if (!out || !*out) return LIE_OK;
    lie_model *m = *out; lie_status status = owner(m, e);
    if (status != LIE_OK) return status;
    if (m->sequences) return fail(e, LIE_INVALID, "GLM model still has a live sequence");
    m->failed=1;
    status=lie_gguf_catalog_close_checked(&m->admission_catalog,e);
    if(status!=LIE_OK)return status;
    status=lie_glm53_model_close_checked(&m->weights,e);
    if(status!=LIE_OK)return status;
    lie_glm53_tokenizer_close(&m->tokenizer);
    free(m); *out = NULL; return LIE_OK;
}
lie_status lie_model_tokenize(lie_model *m, const char *text, size_t bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    return lie_glm53_tokenize(m->tokenizer, text, bytes, 0, out, capacity, required, e);
}
lie_status lie_model_tokenize_literal(lie_model *m, const char *text, size_t bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    /* Ordinary GLM input already disables special matching and BOS/EOS. */
    return lie_model_tokenize(m,text,bytes,out,capacity,required,e);
}
lie_status lie_model_token_is_control(lie_model *m, int32_t token, uint32_t *out,
                                     lie_error *e) {
    lie_status status=ready(m,e); if(status!=LIE_OK)return status;
    return lie_glm53_token_is_control(m->tokenizer,token,out,e);
}
lie_status lie_model_get_reasoning_format(lie_model *m,
    lie_reasoning_format *out, lie_error *e) {
    lie_status status=ready(m,e); if(status!=LIE_OK)return status;
    if(!out || out->abi_version!=LIE_REASONING_FORMAT_ABI ||
       out->struct_bytes!=sizeof(*out))
        return fail(e,LIE_INVALID,"Invalid GLM reasoning format output");
    /* Describe the existing Low template and natural close marker. Forced
     * closing remains unsupported; no forced suffix is advertised. */
    *out=(lie_reasoning_format){.abi_version=LIE_REASONING_FORMAT_ABI,
        .struct_bytes=sizeof(*out),.supported=1,
        .open_text=GLM53_REASONING_OPEN,.close_marker=GLM53_REASONING_CLOSE};
    return LIE_OK;
}
lie_status lie_model_token_text(lie_model *m, int32_t token, char *out,
    size_t capacity, size_t *required, lie_error *e) {
    lie_status status = ready(m, e); if (status != LIE_OK) return status;
    return lie_glm53_token_bytes(m->tokenizer, token, out, capacity, required, e);
}
lie_status lie_model_token_is_stop(lie_model *m, int32_t token, uint32_t *out,
                                  lie_error *e) {
    lie_status status=ready(m,e); if(status!=LIE_OK)return status;
    if(!out || token<0 || (uint32_t)token>=lie_glm53_model_info(m->weights)->vocab)
        return fail(e,LIE_INVALID,"Invalid GLM stop-token query");
    *out=lie_glm53_is_stop(m->weights,(uint32_t)token)?1u:0u;
    return LIE_OK;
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
        messages[0].content, "<|assistant|>" GLM53_REASONING_OPEN};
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
    lie_status status=ready(m,e);if(status!=LIE_OK)return status;
    if (!t) return fail(e, LIE_INVALID, "Missing GLM chat template");
    if (!t->messages || !t->count)
        return fail(e,LIE_INVALID,"Missing GLM chat messages");
    if (t->count!=1 || t->messages[0].role!=LIE_CHAT_USER)
        return fail(e,LIE_UNSUPPORTED,"GLM initial template supports one user message");
    if (t->tool_count || t->require_tool_call)
        return fail(e, LIE_UNSUPPORTED, "GLM tool templates are not yet implemented");
    if(t->reasoning.mode==LIE_THINKING_OFF ||
       (t->reasoning.mode!=LIE_THINKING_DEFAULT && t->reasoning.mode!=LIE_THINKING_ON) ||
       (t->reasoning.effort!=LIE_REASONING_DEFAULT && t->reasoning.effort!=LIE_REASONING_LOW) ||
       t->reasoning.discard_history || (t->reasoning.budget_set && t->reasoning.budget_tokens))
        return fail(e,LIE_UNSUPPORTED,"GLM template supports Low reasoning without a forced budget only");
    if(t->details)for(size_t i=0;i<t->count;++i) {
        const lie_chat_details *d=&t->details[i];
        if(d->tool_call_id || d->name || d->call_count || d->reasoning_content)
            return fail(e,LIE_UNSUPPORTED,"GLM assistant/tool history is not yet implemented");
    }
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
    s->terminal_token=-1;
    s->prefill_chunk=m->options.prefill_chunk_tokens;
    s->prefix=malloc((size_t)m->options.context_tokens*sizeof(*s->prefix));
    s->logits=malloc((size_t)lie_glm53_model_info(m->weights)->vocab*sizeof(*s->logits));
    if(m->mtp) {
        s->mtp_step_hidden=malloc((size_t)GLM53_HIDDEN*sizeof(*s->mtp_step_hidden));
        s->mtp_target_hidden=malloc((size_t)(LIE_GLM53_MTP_MAX_DRAFT+1u)*GLM53_HIDDEN*sizeof(*s->mtp_target_hidden));
    }
    if(!s->prefix || !s->logits || (m->mtp&&(!s->mtp_step_hidden||
       !s->mtp_target_hidden))) {
        free(s->prefix);free(s->logits);free(s->mtp_step_hidden);
        free(s->mtp_target_hidden);free(s);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM sequence buffers");
    }
    if(lie_glm53_stack_save(&s->caller_stack)!=0)
        status=fail(e,LIE_BACKEND_FAILED,"Cannot capture GLM caller signal stack");
    else status=lie_glm53_session_open_resolved(m->weights,&m->matrix_catalog,
        &m->dispatch_observer,
        m->options.context_tokens,m->options.prefill_chunk_tokens,m->mtp,
        &s->session,e);
    if(status!=LIE_OK){
        /* A failed admission may return a retained session. Keep its parent
         * buffers/model and caller stack until the explicit close succeeds. */
        if(s->session) {
            m->failed=1;++m->sequences;*out=s;return LIE_BACKEND_FAILED;
        }
        if(lie_glm53_stack_restore(&s->caller_stack)!=0) {
            m->failed=1;++m->sequences;*out=s;
            return fail(e,LIE_BACKEND_FAILED,"Cannot restore GLM caller signal stack");
        }
        if(status==LIE_BACKEND_FAILED)m->failed=1;
        free(s->prefix);free(s->logits);free(s->mtp_step_hidden);
        free(s->mtp_target_hidden);free(s);return status;
    }
    ++m->sequences; *out=s; return LIE_OK;
}
lie_status lie_sequence_close(lie_sequence **out, lie_error *e) {
    if(!out || !*out)return LIE_OK;
    lie_sequence *s=*out; lie_status status=owner(s->model,e); if(status!=LIE_OK)return status;
    status=lie_glm53_session_close(&s->session,e);
    if(status!=LIE_OK){s->model->failed=1;return status;}
    if(lie_glm53_stack_restore(&s->caller_stack)!=0) {
        s->model->failed=1;return fail(e,LIE_BACKEND_FAILED,"Cannot restore GLM caller signal stack");
    }
    --s->model->sequences; free(s->prefix);free(s->logits);
    free(s->mtp_step_hidden);free(s->mtp_target_hidden);
    free(s);*out=NULL;return status;
}
static lie_status completed(lie_sequence *s,lie_status status,const int32_t *tokens,size_t count,lie_error *e) {
    if(status!=LIE_OK){s->frontier=0;if(status!=LIE_CANCELLED)s->model->failed=1;return status==LIE_CANCELLED?status:LIE_BACKEND_FAILED;}
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire)){
        s->frontier=0;return fail(e,LIE_CANCELLED,"GLM completed result suppressed after cancellation");
    }
    memmove(s->prefix+s->tokens,tokens,count*sizeof(*tokens));s->tokens+=count;s->frontier=1;return LIE_OK;
}
static lie_status step(lie_sequence *s, int32_t token, lie_glm53_phase phase, lie_error *e) {
    lie_status status;
#if LIE_GLM53_GREEDY_DECODE
    int32_t next_best=-1;
    if(phase==LIE_GLM53_DECODE && !s->model->mtp)
        status=lie_glm53_session_step_greedy(s->session,phase,token,&next_best,e);
    else
#endif
        status=lie_glm53_session_step_phase(s->session,phase,token,s->logits,
            lie_glm53_model_info(s->model->weights)->vocab,e);
    status=completed(s,status,&token,1,e);
    if(status==LIE_OK) {
#if LIE_GLM53_GREEDY_DECODE
        if(phase==LIE_GLM53_DECODE && !s->model->mtp) {
            s->frontier_best=next_best;s->frontier_best_valid=1;s->logits_valid=0;
        } else
#endif
        {
            s->logits_valid=1;
            s->frontier_best=greedy_token(s->logits,
                lie_glm53_model_info(s->model->weights)->vocab);
            s->frontier_best_valid=1;
        }
    }
    return status;
}
lie_status lie_sequence_prefill(lie_sequence *s, const int32_t *p, size_t n, lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!p || !n || n<s->tokens || n>s->model->options.context_tokens ||
       n-s->tokens>s->prefill_chunk || s->decoding ||
       (s->tokens && memcmp(p,s->prefix,s->tokens*sizeof(*p))))
        return fail(e,LIE_INVALID,"Invalid cumulative GLM prefill prefix");
    uint32_t vocab=lie_glm53_model_info(s->model->weights)->vocab;
    for(size_t i=s->tokens;i<n;++i)if(p[i]<0 || (uint32_t)p[i]>=vocab)
        return fail(e,LIE_INVALID,"Invalid GLM prefill token");
    if(s->tokens==n)return LIE_OK;
    size_t added=n-s->tokens;
    status=lie_glm53_session_prefill(s->session,p+s->tokens,added,s->logits,vocab,e);
    status=completed(s,status,p+s->tokens,added,e);
    if(status==LIE_OK) {
        s->logits_valid=1;s->frontier_best=greedy_token(s->logits,vocab);
        s->frontier_best_valid=1;
    }
    return status;
}
lie_status lie_sequence_logits(lie_sequence *s,float *out,size_t capacity,size_t *required,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!required || (capacity && !out))return fail(e,LIE_INVALID,"Invalid GLM logits output");
    *required=lie_glm53_model_info(s->model->weights)->vocab;
    if(!s->frontier)return fail(e,LIE_INVALID,"GLM sequence has no completed frontier");
    if(capacity<*required)return fail(e,LIE_BUFFER_SMALL,"GLM logits output is too small");
    if(!s->logits_valid) {
        status=lie_glm53_session_read_logits(s->session,s->logits,*required,e);
        if(status!=LIE_OK)return status;
        s->logits_valid=1;
    }
    memcpy(out,s->logits,*required*sizeof(*out));return LIE_OK;
}
static lie_status sequence_decode_mtp_burst(lie_sequence *s,uint32_t limit,
    lie_mtp_outcome *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing GLM MTP decode output");
    *out=(lie_mtp_outcome){.status=LIE_INVALID};
    lie_status status=active(s,e);
    if(status!=LIE_OK){out->status=status;return status;}
    if(!s->model->mtp)return fail(e,LIE_UNSUPPORTED,"GLM model was not admitted for MTP");
    if(!s->frontier || !s->tokens)
        return fail(e,LIE_INVALID,"GLM MTP sequence has no target frontier");
    if(!limit || limit>s->model->mtp_drafts+1u || limit>LIE_MTP_MAX_OUTPUT)
        return fail(e,LIE_INVALID,"GLM MTP output reservation exceeds admission");
    const uint32_t vocab=lie_glm53_model_info(s->model->weights)->vocab;
    const int32_t frontier_best=greedy_token(s->logits,vocab);
    if(s->stopped || lie_glm53_is_stop(s->model->weights,(uint32_t)frontier_best)) {
        s->decoding=1;s->stopped=1;
        *out=(lie_mtp_outcome){.status=LIE_OK,.stop=1,.position=(uint32_t)s->tokens};
        return LIE_OK;
    }
    const size_t remaining=s->model->options.context_tokens-s->tokens;
    if(!remaining || limit>remaining)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP output reservation exceeds context");

    const uint32_t draft_limit=limit>1u?
        (limit-1u<s->model->mtp_drafts?limit-1u:s->model->mtp_drafts):0u;
    const char *trace_env=getenv("LIE_GLM53_MTP_BURST_TRACE");
    const int trace=trace_env && trace_env[0]=='1' && trace_env[1]=='\0';
    const uint64_t trace_start=trace?mtp_clock_ns():0;
    uint64_t draft_begin_end=0,draft_end=0,verify_end=0,match_end=0;
    uint64_t commit_end=0,correction_end=0,reconcile_end=0;
    const size_t input_position=s->tokens;
    const char *trace_stage="draft_begin";
    uint32_t draft_count=0;
    int32_t proposals[LIE_GLM53_MTP_MAX_DRAFT]={0};
    lie_mtp_outcome result={.status=LIE_OK};
    status=lie_glm53_session_mtp_draft_begin(s->session,e);
    if(status!=LIE_OK)goto failed;
    if(trace)draft_begin_end=mtp_clock_ns();
    trace_stage="draft";
    for(uint32_t i=0;i<draft_limit;++i) {
        const int32_t input_token=i?proposals[i-1]:s->prefix[s->tokens-1];
        const float *input_hidden=i?s->mtp_step_hidden:NULL;
        int32_t proposed=-1;
        status=lie_glm53_session_mtp_step(s->session,input_token,input_hidden,
            input_hidden?GLM53_HIDDEN:0,&proposed,s->mtp_step_hidden,
            GLM53_HIDDEN,e);
        if(status!=LIE_OK)goto failed;
        proposals[i]=proposed;
        draft_count=i+1u;
        if(lie_glm53_is_stop(s->model->weights,(uint32_t)proposals[i]))break;
    }
    if(trace)draft_end=mtp_clock_ns();

    trace_stage="verify";
    if(draft_count) {
        status=lie_glm53_session_prefill_mtp_verify(s->session,proposals,draft_count,
            s->mtp_target_tokens,LIE_GLM53_MTP_MAX_DRAFT,s->mtp_target_hidden,
            (size_t)draft_count*GLM53_HIDDEN,e);
        if(status!=LIE_OK)goto failed;
        result.drafted=draft_count;
    }
    if(trace)verify_end=mtp_clock_ns();

    uint32_t accepted=0;
    int32_t extra_token=-1;
    int stop=0;
    int mismatch=0;
    if(draft_count) {
        for(uint32_t i=0;i<draft_count;++i) {
            const int32_t target_best=i?s->mtp_target_tokens[i-1u]:
                greedy_token(s->logits,vocab);
            if(target_best!=proposals[i]) {
                extra_token=target_best;mismatch=1;
                if(lie_glm53_is_stop(s->model->weights,(uint32_t)target_best))stop=1;
                break;
            }
            if(lie_glm53_is_stop(s->model->weights,(uint32_t)target_best)) {
                stop=1;break;
            }
            result.tokens[result.emitted++]=target_best;
            ++accepted;
        }
    }
    if(!mismatch && !stop && accepted==draft_count) {
        extra_token=draft_count?s->mtp_target_tokens[draft_count-1u]:
            greedy_token(s->logits,vocab);
        if(lie_glm53_is_stop(s->model->weights,(uint32_t)extra_token))stop=1;
    }
    result.accepted=accepted;
    if(trace)match_end=mtp_clock_ns();

    trace_stage="commit";
    if(draft_count) {
        status=lie_glm53_session_mtp_commit_prefix(s->session,accepted,e);
        if(status!=LIE_OK) {
            if(status==LIE_CANCELLED)
                (void)lie_glm53_session_mtp_reconcile_verified(s->session,NULL,0,NULL,0,NULL);
            goto failed;
        }
    }
    if(trace)commit_end=mtp_clock_ns();

    trace_stage="correction";
    if(extra_token>=0 && !stop) {
        status=lie_glm53_session_prefill_mtp_capture(s->session,&extra_token,1,
            s->logits,vocab,s->mtp_target_hidden+(size_t)accepted*GLM53_HIDDEN,
            (size_t)(LIE_GLM53_MTP_MAX_DRAFT+1u-accepted)*GLM53_HIDDEN,e);
        if(status==LIE_OK)status=lie_glm53_session_mtp_commit_prefix(s->session,1,e);
        if(status!=LIE_OK)goto failed;
        result.tokens[result.emitted++]=extra_token;
    }
    if(trace)correction_end=mtp_clock_ns();
    trace_stage="reconcile";
    result.stop=(uint32_t)stop;
    status=lie_glm53_session_mtp_reconcile_verified(s->session,result.tokens,
        result.emitted,s->mtp_target_hidden,(size_t)result.emitted*GLM53_HIDDEN,e);
    if(status!=LIE_OK)goto failed;
    if(trace)reconcile_end=mtp_clock_ns();
    trace_stage="publish";
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {
        status=fail(e,LIE_CANCELLED,"GLM MTP result suppressed after cancellation");
        goto failed;
    }
    memmove(s->prefix+s->tokens,result.tokens,(size_t)result.emitted*sizeof(*result.tokens));
    s->tokens+=result.emitted;s->frontier=1;s->decoding=1;s->stopped=stop;
    result.position=(uint32_t)s->tokens;
    *out=result;
    if(trace) {
        const uint64_t finish=mtp_clock_ns();
        fprintf(stderr,
            "{\"event\":\"glm53_mtp_burst_timing\",\"position\":%zu,\"limit\":%u,\"drafted\":%llu,\"accepted\":%llu,\"emitted\":%u,\"stop\":%u,\"draft_begin_ns\":%llu,\"draft_ns\":%llu,\"verify_ns\":%llu,\"match_ns\":%llu,\"commit_ns\":%llu,\"correction_ns\":%llu,\"reconcile_ns\":%llu,\"publish_ns\":%llu,\"total_ns\":%llu}\n",
            input_position,limit,(unsigned long long)result.drafted,
            (unsigned long long)result.accepted,result.emitted,
            result.stop,(unsigned long long)(draft_begin_end-trace_start),
            (unsigned long long)(draft_end-draft_begin_end),
            (unsigned long long)(verify_end-draft_end),
            (unsigned long long)(match_end-verify_end),
            (unsigned long long)(commit_end-match_end),
            (unsigned long long)(correction_end-commit_end),
            (unsigned long long)(reconcile_end-correction_end),
            (unsigned long long)(finish-reconcile_end),
            (unsigned long long)(finish-trace_start));
    }
    return LIE_OK;

failed:
    if(trace)fprintf(stderr,
        "{\"event\":\"glm53_mtp_burst_failure\",\"position\":%zu,\"limit\":%u,\"stage\":\"%s\",\"status\":%d,\"elapsed_ns\":%llu}\n",
        input_position,limit,trace_stage,(int)status,
        (unsigned long long)(mtp_clock_ns()-trace_start));
    s->frontier=0;
    if(status!=LIE_CANCELLED)s->model->failed=1;
    *out=(lie_mtp_outcome){.status=status};
    return status;
}
lie_status lie_sequence_decode(lie_sequence *s,lie_decode_result *out,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!out || !s->frontier)return fail(e,LIE_INVALID,"Missing GLM decode frontier or output");
    if(s->model->mtp) {
        lie_mtp_outcome burst={0};
        status=sequence_decode_mtp_burst(s,1,&burst,e);
        if(status==LIE_OK)*out=(lie_decode_result){.token=burst.emitted?burst.tokens[0]:-1,
            .emitted=burst.emitted,.stop=burst.stop,.position=burst.position};
        return status;
    }
    uint32_t vocab=lie_glm53_model_info(s->model->weights)->vocab;
    int32_t best=s->frontier_best_valid?s->frontier_best:greedy_token(s->logits,vocab);
    if(s->stopped || (s->eos_policy==LIE_EOS_STOP &&
       lie_glm53_is_stop(s->model->weights,(uint32_t)best))){
        if(!s->stopped)s->terminal_token=best;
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
lie_status lie_sequences_decode_mtp(lie_sequence *const *seq,const uint32_t *limits,
    size_t count,lie_mtp_outcome *out,lie_error *e) {
    if(!seq || !limits || !out || !count || count>LIE_DECODE_MAX_ROWS)
        return fail(e,LIE_INVALID,"Invalid GLM MTP decode batch");
    for(size_t i=0;i<count;++i)out[i]=(lie_mtp_outcome){.status=LIE_INVALID};
    if(count!=1) {
        for(size_t i=0;i<count;++i)out[i].status=LIE_UNSUPPORTED;
        return fail(e,LIE_UNSUPPORTED,"GLM MTP currently decodes one C1 row");
    }
    if(!seq[0])return fail(e,LIE_INVALID,"Missing GLM MTP sequence");
    lie_status status=sequence_decode_mtp_burst(seq[0],limits[0],&out[0],e);
    if(status!=LIE_OK && status!=LIE_CANCELLED)out[0].status=status;
    return status==LIE_CANCELLED?LIE_OK:status;
}
lie_status lie_model_mtp_info(lie_model *m,lie_mtp_info *out,lie_error *e) {
    lie_status status=ready(m,e);if(status!=LIE_OK)return status;
    if(!out)return fail(e,LIE_INVALID,"Missing GLM MTP info output");
    if(!m->mtp)return fail(e,LIE_UNSUPPORTED,"GLM predictor was not explicitly admitted");
    *out=(lie_mtp_info){.abi_version=LIE_MTP_ABI,.struct_bytes=sizeof(*out),
        .max_draft_tokens=m->mtp_drafts,.max_output_tokens=m->mtp_drafts+1u,
        .prefix_state_supported=0};
    return LIE_OK;
}
void lie_sequence_cancel(lie_sequence *s) {
    if(s){atomic_store_explicit(&s->cancelled,1,memory_order_release);lie_glm53_session_cancel(s->session);}
}
lie_status lie_sequence_configure(lie_sequence *s,const lie_generation_options *o,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!o || o->abi_version!=LIE_GENERATION_ABI || o->struct_bytes!=sizeof(*o) || s->tokens)
        return fail(e,LIE_INVALID,"Invalid GLM generation configuration");
    if(!isfinite(o->temperature) || !isfinite(o->top_p) || !isfinite(o->frequency_penalty) || !isfinite(o->presence_penalty) || !isfinite(o->min_p))
        return fail(e,LIE_INVALID,"Non-finite GLM generation configuration");
    if(o->temperature!=0 || o->top_p!=1 || o->frequency_penalty!=0 || o->presence_penalty!=0 ||
       o->logit_bias_count || o->logprobs || o->top_logprobs || o->top_k || o->min_p!=0)
        return fail(e,LIE_UNSUPPORTED,"GLM initial provider supports plain greedy generation only");
    return LIE_OK;
}
lie_status lie_sequence_constrain(lie_sequence *s,const lie_generation_constraints *o,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!o || s->tokens)return fail(e,LIE_INVALID,"Invalid GLM constraints configuration");
    if(o->format!=LIE_FORMAT_TEXT || o->schema_json || o->strict || o->tools || o->tool_count || o->required || o->required_answer_close)
        return fail(e,LIE_UNSUPPORTED,"GLM constrained generation is not yet implemented");
    return LIE_OK;
}
lie_status lie_sequence_sampling_logits(lie_sequence *s,float *p,size_t c,size_t *n,lie_error *e) {
    return lie_sequence_logits(s,p,c,n,e);
}
lie_status lie_sequence_terminal_token(lie_sequence *s,int32_t *out,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(!out)return fail(e,LIE_INVALID,"Missing GLM terminal-token output");
    if(s->model->mtp)return fail(e,LIE_UNSUPPORTED,"GLM MTP terminal observation is unavailable");
    *out=s->terminal_token;return LIE_OK;
}
lie_status lie_sequence_set_eos_policy(lie_sequence *s,lie_eos_policy policy,lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(s->tokens || (policy!=LIE_EOS_STOP && policy!=LIE_EOS_IGNORE))
        return fail(e,LIE_INVALID,"Invalid GLM EOS policy or sequence frontier");
    if(s->model->mtp && policy!=LIE_EOS_STOP)
        return fail(e,LIE_UNSUPPORTED,"GLM MTP requires stop-at-EOS policy");
    s->eos_policy=policy;return LIE_OK;
}
lie_status lie_sequence_configure_prefill(lie_sequence *s,uint32_t chunk,
                                         const unsigned char scope[32],lie_error *e) {
    lie_status status=active(s,e);if(status!=LIE_OK)return status;
    if(s->tokens || !scope || !chunk || chunk>s->model->options.prefill_chunk_tokens)
        return fail(e,LIE_INVALID,"Invalid GLM prefill chunk or sequence frontier");
    s->prefill_chunk=chunk;return LIE_OK;
}
lie_status lie_model_attention_dispatch_snapshot(lie_model *m,
    lie_attention_dispatch_info *out,lie_error *e){
    lie_status status=owner(m,e);if(status!=LIE_OK)return status;
    if(!out || out->abi_version!=LIE_ATTENTION_DISPATCH_ABI || out->struct_bytes!=sizeof(*out))
        return fail(e,LIE_INVALID,"Invalid GLM attention snapshot");
    lie_attention_dispatch_info_init(out);
    return LIE_OK;
}
lie_status lie_model_kernel_plan_snapshot(lie_model *m,
    lie_kernel_plan_info *out,lie_error *e) {
    lie_status status=owner(m,e);if(status!=LIE_OK)return status;
    if(!out || out->abi_version!=LIE_KERNEL_PLAN_ABI ||
       out->struct_bytes!=sizeof(*out))
        return fail(e,LIE_INVALID,"Invalid GLM kernel plan snapshot");
    *out=m->kernel_plan;
    return LIE_OK;
}
