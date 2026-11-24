/* SPDX-License-Identifier: MIT */
/* Owner-only original-weight diagnostic. Never a task score or throughput test.
 * Restore one typed prefix, then capture actual MTP sampling rows at budgets
 * 1..8. The prefix is teacher-forced through real singleton GPU forwards; RNG
 * starts fresh in each arm. This is not an exact HTTP/cache/RNG resume. */
#define _POSIX_C_SOURCE 200809L
#include "lie/executor.h"
#include "lie/mtp.h"
#include "lie/sampling_observer.h"
#include "lie/state.h"
#ifdef LIE_QUAL_FINAL_HEAD
#include "lie/kvc_qwen_state.h"
#endif
#if defined(LIE_QUAL_GDN_BOUNDARY) && !defined(LIE_QUAL_FINAL_HEAD)
#error "The GDN boundary must be read from the validated final-head checkpoint"
#endif
#ifdef LIE_QUAL_GDN_BOUNDARY
#include "sqlite_gdn_frontier.h"
#endif
#ifdef LIE_QUAL_HC_COMBINE
#include "hc_combine_trace.h"
#if defined(LIE_QUAL_GDN_OUTPUT) || defined(LIE_QUAL_GDN_STATE) || defined(LIE_QUAL_SSM_PROJECTION) || defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Use one independently qualified observation per client"
#endif
static lie_qual_hc_trace *hc_combine;
#endif
#ifdef LIE_QUAL_MOE_INPUT
#include "moe_input_trace.h"
#ifdef LIE_QUAL_MOE_ROUTED
#include "moe_routed_trace.h"
static lie_qual_mr_trace *moe_routed;
#endif
#if defined(LIE_QUAL_HC_FFN) || defined(LIE_QUAL_HC_COMBINE) || defined(LIE_QUAL_GDN_OUTPUT) || defined(LIE_QUAL_GDN_STATE) || defined(LIE_QUAL_SSM_PROJECTION) || defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Use one independently qualified observation per client"
#endif
static lie_qual_mi_trace *moe_input;
#endif
#ifdef LIE_QUAL_HC_FFN
#include "hc_ffn_trace.h"
#if defined(LIE_QUAL_HC_COMBINE) || defined(LIE_QUAL_GDN_OUTPUT) || defined(LIE_QUAL_GDN_STATE) || defined(LIE_QUAL_SSM_PROJECTION) || defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Use one independently qualified observation per client"
#endif
static lie_qual_ffn_trace *hc_ffn;
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
#include "gdn_output_trace.h"
static lie_qual_go_trace *gdn_output;
#endif
#ifdef LIE_QUAL_GDN_STATE
#include "gdn_state_trace.h"
static lie_qual_gdn_trace *gdn_state;
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
#include "ssm_projection_trace.h"
static lie_qual_ssm_projection *ssm_projection;
#if defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Use one independently qualified diagnostic observation per client"
#endif
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
#include "layer0_trace.h"
#include <json-c/json.h>
static lie_qual_layer0_trace *layer0_trace;
#ifdef LIE_QUAL_HC_PRECISION
#include "hc_precision_probe.h"
static lie_qual_hcp *hc_precision;
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Use one independently qualified diagnostic observation per client"
#endif
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
#include "lie/activation_observer.h"
#endif
#ifdef LIE_QUAL_DECODE_STAGES
#if !defined(LIE_QUAL_FINAL_HEAD) || defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_PREFIX_SUPPORT)
#error "Decode-stage capture uses the single final-head diagnostic"
#endif
#include "decode_stage_copy.h"
#endif
#ifdef LIE_QUAL_SQLITE_NATIVE_INDEXER
#ifndef LIE_QUAL_DECODE_STAGES
#error "SQLite indexer capture requires the decode-stage layer anchor"
#endif
#include "sqlite_native_indexer.h"
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
#include "activation_frontier_trace.h"
static lie_qual_activation_trace *activation_trace;
#endif
#if defined(LIE_QUAL_ACTIVATION_PROMPT_TAIL) && !defined(LIE_QUAL_ACTIVATION_TRACE)
#error "Prompt-tail observation requires activation tracing"
#endif
#ifdef LIE_QUAL_PREFIX_SUPPORT
#include "prefix_support_trace.h"
#include <json-c/json.h>
static lie_qual_prefix_support *prefix_support;
static json_object *prefix_support_rows;
static float *prefix_support_logits;
static size_t prefix_support_breaker_count;
static size_t prefix_support_stop_count;
#endif
#include <errno.h>
#include <fcntl.h>
#include <json-c/json.h>
#include <math.h>
#include <openssl/evp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define INPUT_LIMIT (8u * 1024u * 1024u)
#define STATE_LIMIT (UINT64_C(4) * 1024u * 1024u * 1024u)
#define ARMS 11u
static volatile sig_atomic_t interrupted;
static uint64_t written_bytes;
static void stop(int sig) { (void)sig; interrupted = 1; }
static json_object *object_field(json_object *j, const char *key, enum json_type type) {
    json_object *v = NULL;
    return json_object_object_get_ex(j, key, &v) && json_object_is_type(v, type) ? v : NULL;
}
static void number(json_object *j, const char *key, uint64_t value) {
    json_object_object_add(j, key, json_object_new_uint64(value));
}
static void boolean(json_object *j, const char *key, bool value) {
    json_object_object_add(j, key, json_object_new_boolean(value));
}
static void text(json_object *j, const char *key, const char *value) {
    json_object_object_add(j, key, json_object_new_string(value));
}
static bool digest(const void *data, size_t bytes, char hash[65]) {
    unsigned char out[EVP_MAX_MD_SIZE]; unsigned n = 0;
    if (EVP_Digest(data, bytes, out, &n, EVP_sha256(), NULL) != 1 || n != 32) return false;
    for (unsigned i = 0; i < n; ++i) snprintf(hash + 2*i, 3, "%02x", out[i]);
    return true;
}
static bool write_all(int fd, const void *data, size_t size) {
    const unsigned char *p = data;
    for (size_t at = 0; at < size;) {
        ssize_t n = write(fd, p + at, size - at);
        if (n < 0 && errno == EINTR && !interrupted) continue;
        if (n <= 0 || interrupted) return false;
        at += (size_t)n;
    }
    return true;
}
static bool blob(int dir, const char *name, const void *data, size_t bytes, json_object *inventory) {
    char hash[65];
    if (bytes > UINT64_C(512)*1024*1024-written_bytes || !digest(data, bytes, hash)) return false;
    int fd = openat(dir, name, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    bool ok = write_all(fd, data, bytes);
    if (close(fd)) ok = false;
    if (!ok) return false;
    written_bytes += bytes;
    json_object *entry = json_object_new_object(); number(entry, "bytes", bytes); text(entry, "sha256", hash);
    json_object_object_add(inventory, name, entry); return true;
}
#ifdef LIE_QUAL_FINAL_HEAD
/* The retained MTP target row is the final trunk residual before the HC head.
 * Read it only after the uninstrumented forward and check its physical history
 * and logits in the same provider transfer. */
static bool capture_head_input(lie_sequence *seq, const int32_t *prompt, size_t prompt_count,
                               const int32_t *prefix, size_t prefix_count, const float *logits,
                               size_t vocab, int dir, json_object *inventory, json_object *report,
                               lie_error *error) {
    lie_state_layout layout;
    uint64_t retained, bytes;
    if (lie_state_plan(seq, &layout, &retained, error) != LIE_OK ||
        layout.format != LIE_STATE_KVC_AUX || layout.token_count != prompt_count + prefix_count ||
        retained > STATE_LIMIT || !lie_state_validate(&layout, &bytes) || bytes > retained)
        return false;
    const lie_state_section *hidden = NULL, *tokens = NULL, *scores = NULL;
#ifdef LIE_QUAL_GDN_BOUNDARY
    const lie_state_section *state = NULL, *conv = NULL;
#endif
    for (unsigned i = 0; i < layout.section_count; ++i) {
        const lie_state_section *s = &layout.sections[i];
        if (s->role == LIE_KVC_QWEN_MTP_HIDDEN) hidden = s;
        if (s->role == LIE_STATE_TOKENS) tokens = s;
        if (s->role == LIE_STATE_LOGITS) scores = s;
#ifdef LIE_QUAL_GDN_BOUNDARY
        if (s->layer == 46 && s->role == LIE_STATE_RECURRENT) state = s;
        if (s->layer == 46 && s->role == LIE_STATE_CONV) conv = s;
#endif
    }
#ifdef LIE_QUAL_GDN_BOUNDARY
    /* lie_state_validate checked section bounds, byte counts and uniqueness. */
    if (layout.model_id != 5 || layout.quant_bits != 2 ||
        layout.context_tokens != 262144 || layout.prefill_chunk != 2048 ||
        !lie_qual_sqlite_gdn_case(prompt_count, prefix_count) ||
        vocab != 248320 || !state || !conv ||
        state->dtype != LIE_STATE_F32 || state->rank != 3 ||
        state->shape[0] != 48 || state->shape[1] != 128 || state->shape[2] != 128 ||
        conv->dtype != LIE_STATE_F32 || conv->rank != 2 ||
        conv->shape[0] != 3 || conv->shape[1] != 10240)
        return false;
#endif
    const size_t width = 4u * 2560u, row_bytes = width * sizeof(float);
    if (!hidden || hidden->dtype != LIE_STATE_F32 || hidden->rank != 2 ||
        hidden->shape[1] != width || !hidden->shape[0] ||
        hidden->shape[0] != layout.model_data[3] ||
        hidden->shape[0] > LIE_KVC_QWEN_MTP_DEPTHS + 1u ||
        hidden->bytes != row_bytes * hidden->shape[0] ||
        !tokens || tokens->dtype != LIE_STATE_I32 || tokens->bytes != layout.token_count * sizeof(int32_t) ||
        !scores || scores->dtype != LIE_STATE_F32 || scores->bytes != vocab * sizeof(float))
        return false;
    unsigned char *payload = malloc((size_t)bytes);
    if (!payload) return false;
    bool ok = lie_sequence_state_read(seq, &layout, payload, (size_t)bytes, error) == LIE_OK &&
        !memcmp(payload + tokens->offset, prompt, prompt_count * sizeof(int32_t)) &&
        !memcmp(payload + tokens->offset + prompt_count * sizeof(int32_t), prefix, prefix_count * sizeof(int32_t)) &&
        !memcmp(payload + scores->offset, logits, scores->bytes) &&
        blob(dir, "final-head-input.f32", payload + hidden->offset + hidden->bytes - row_bytes, row_bytes, inventory);
#ifdef LIE_QUAL_GDN_BOUNDARY
    if (ok) {
        ok = blob(dir, "gdn46-state.f32", payload + state->offset, state->bytes, inventory) &&
             blob(dir, "gdn46-conv.f32", payload + conv->offset, conv->bytes, inventory);
    }
#endif
    free(payload);
    number(report, "retained_hidden_rows", hidden->shape[0]);
    return ok;
}
#endif
#ifdef LIE_QUAL_HC_COMBINE
struct hc_output {int dir;json_object *inventory;};
static bool hc_write(void *data,enum lie_qual_hc_role role,const void *values,size_t bytes) {
    struct hc_output *out=data;const char *name=lie_qual_hc_filename(role);
    return name&&bytes==lie_qual_hc_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#ifdef LIE_QUAL_MOE_INPUT
struct mi_output {int dir;json_object *inventory;};
static bool mi_write(void *data,enum lie_qual_mi_role role,const void *values,size_t bytes) {
    struct mi_output *out=data;const char *name=lie_qual_mi_filename(role);
    return name&&blob(out->dir,name,values,bytes,out->inventory);
}
#ifdef LIE_QUAL_MOE_ROUTED
static bool mr_write(void *data,const char *name,const void *values,size_t bytes) {
    struct mi_output *out=data;
    return blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#endif
#ifdef LIE_QUAL_HC_FFN
struct ffn_output {int dir;json_object *inventory;};
static bool ffn_write(void *data,enum lie_qual_ffn_role role,const void *values,size_t bytes) {
    struct ffn_output *out=data;const char *name=lie_qual_ffn_filename(role);
    return name&&bytes==lie_qual_ffn_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
static bool ffn_anchor_write(void *data,enum lie_qual_hc_role role,const void *values,size_t bytes) {
    struct ffn_output *out=data;const char *name=lie_qual_hc_filename(role);
    return name&&bytes==lie_qual_hc_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
struct go_output {int dir;json_object *inventory;};
static bool go_write(void *data,enum lie_qual_go_role role,const void *values,size_t bytes) {
    struct go_output *out=data;const char *name=lie_qual_go_filename(role);
    return name&&bytes==lie_qual_go_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#ifdef LIE_QUAL_GDN_STATE
struct gdn_state_output {int dir;json_object *inventory;};
static bool gdn_state_write(void *data,enum lie_qual_gdn_role role,const void *values,size_t bytes) {
 struct gdn_state_output *out=data;const char *name=lie_qual_gdn_filename(role);
 return name&&bytes==lie_qual_gdn_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
struct ssm_projection_output {int dir;json_object *inventory;};
static bool ssm_projection_write(void *data,enum lie_qual_ssm_role role,const void *values,size_t bytes) {
    struct ssm_projection_output *out=data;const char *name=lie_qual_ssm_filename(role);
    return name&&bytes==lie_qual_ssm_bytes(role)&&blob(out->dir,name,values,bytes,out->inventory);
}
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
struct layer0_output {int dir;json_object *inventory;};
static bool layer0_write(void *data,enum lie_qual_layer0_role role,const float *values,size_t count) {
    struct layer0_output *out=data;const char *name=lie_qual_layer0_filename(role);
    return name && blob(out->dir,name,values,count*sizeof(float),out->inventory);
}
#ifdef LIE_QUAL_HC_PRECISION
static bool precision_write(void *data,enum lie_qual_hcp_row role,const float *values,size_t count){
    struct layer0_output *out=data;const char *name=lie_qual_hcp_filename(role);
    return name&&blob(out->dir,name,values,count*sizeof(float),out->inventory);
}
#endif
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
struct activation_output { int dir; json_object *inventory; };
#ifdef LIE_QUAL_SQLITE_NATIVE_INDEXER
static bool indexer_write(void *context, const char *name, const void *data, size_t bytes) {
    struct activation_output *out = context;
    return blob(out->dir, name, data, bytes, out->inventory);
}
#endif
static bool activation_write(void *data,uint32_t layer,enum lie_qual_activation_component role,
    const float *values,size_t count) {
    struct activation_output *out=data;char name[64];
    return lie_qual_activation_filename(name,sizeof(name),layer,role) &&
        blob(out->dir,name,values,count*sizeof(float),out->inventory);
}
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
static void activation_observe(void *data,const lie_activation_observation *row) {
    lie_qual_activation_trace *trace=data;
    if (!row || row->abi_version!=LIE_ACTIVATION_OBSERVER_ABI || row->struct_bytes!=sizeof(*row) ||
        row->layers!=trace->geometry.layers || row->width!=trace->geometry.width ||
        row->branches!=(row->component==LIE_ACTIVATION_FFN?trace->geometry.ffn_branches:1u)) {
        trace->failed=true;return;
    }
    (void)lie_qual_activation_add(trace,row->layer,(enum lie_qual_activation_component)row->component,
                                row->token_position,row->values,row->value_count);
}
#endif
static json_object *read_case(const char *path, const char *expected) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW); struct stat st;
    if (fd < 0) return NULL;
    bool valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        ((st.st_mode & 0777) == 0600 || (st.st_mode & 0777) == 0400) && st.st_size > 0 && st.st_size <= INPUT_LIMIT;
    size_t size = valid ? (size_t)st.st_size : 0, at = 0;
    char *raw = valid ? malloc(size + 1) : NULL;
    while (raw && at < size) {
        ssize_t n = read(fd, raw + at, size - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += (size_t)n;
    }
    close(fd); char hash[65]; json_object *j = NULL;
    if (raw && at == size && digest(raw, size, hash) && !strcmp(hash, expected)) {
        raw[size] = 0; struct json_tokener *tok = json_tokener_new();
        if (tok) {
            json_tokener_set_flags(tok, JSON_TOKENER_STRICT);
            j = json_tokener_parse_ex(tok, raw, (int)size);
            size_t end = json_tokener_get_parse_end(tok);
            while (end < size && (raw[end]==' ' || raw[end]=='\n' || raw[end]=='\r' || raw[end]=='\t')) ++end;
            if (json_tokener_get_error(tok) != json_tokener_success || end != size ||
                !j || !json_object_is_type(j, json_type_object)) { json_object_put(j); j = NULL; }
            json_tokener_free(tok);
        }
    }
    free(raw); return j;
}
static bool scalar(json_object *j, const char *key, uint64_t min, uint64_t max, uint64_t *out) {
    json_object *v = object_field(j, key, json_type_int);
    if (!v || json_object_get_int64(v) < 0) return false;
    uint64_t n = json_object_get_uint64(v); if (n < min || n > max) return false;
    *out = n; return true;
}
static int32_t *tokens(json_object *j, const char *key, size_t *count) {
    json_object *a = object_field(j, key, json_type_array);
    if (!a) return NULL;
    *count = json_object_array_length(a);
    if (*count > LIE_CONTEXT_LIMIT) return NULL;
    int32_t *out = calloc(*count ? *count : 1, sizeof(*out)); if (!out) return NULL;
    for (size_t i=0; i<*count; ++i) {
        json_object *v = json_object_array_get_idx(a, i);
        int64_t n = json_object_get_int64(v);
        if (!json_object_is_type(v, json_type_int) || n < 0 || n > INT32_MAX) { free(out); return NULL; }
        out[i] = (int32_t)n;
    }
    return out;
}
/* Reuse the shared numerical-control parser. These strings are data, never
 * shell arguments; unknown flags/types refuse before any model admission. */
static bool penalties(json_object *input, lie_generation_options *generation) {
    json_object *args=NULL;
    if(!json_object_object_get_ex(input,"penalty_argv",&args))return true;
    if(!json_object_is_type(args,json_type_array))return false;
    size_t count=json_object_array_length(args);
    if(count>64 || count%2)return false;
    for(size_t i=0;i<count;i+=2) {
        json_object *flag=json_object_array_get_idx(args,i), *value=json_object_array_get_idx(args,i+1);
        if(!json_object_is_type(flag,json_type_string)||!json_object_is_type(value,json_type_string))return false;
        const char *f=json_object_get_string(flag), *v=json_object_get_string(value);
        size_t fn=(size_t)json_object_get_string_len(flag), vn=(size_t)json_object_get_string_len(value);
        if(!fn||fn>64||!vn||vn>128||strlen(f)!=fn||strlen(v)!=vn||
           lie_penalty_cli(&generation->penalties,&generation->frequency_penalty,
                           &generation->presence_penalty,f,v)!=1)return false;
    }
    return true;
}
static json_object *generation_report(const lie_generation_options *generation) {
    lie_penalty_options resolved;
    if(!lie_penalty_options_resolve(NULL,&generation->penalties,&resolved))return NULL;
    json_object *out=json_object_new_object(), *breakers=json_object_new_array();
    json_object_object_add(out,"temperature",json_object_new_double(generation->temperature));
    number(out,"top_k",(uint64_t)generation->top_k);
    json_object_object_add(out,"top_p",json_object_new_double(generation->top_p));
    json_object_object_add(out,"frequency_penalty",json_object_new_double(generation->frequency_penalty));
    json_object_object_add(out,"presence_penalty",json_object_new_double(generation->presence_penalty));
    json_object_object_add(out,"repeat_penalty",json_object_new_double(resolved.repeat_penalty));
    number(out,"repeat_last_n",resolved.repeat_last_n);
    json_object_object_add(out,"dry_multiplier",json_object_new_double(resolved.dry.multiplier));
    json_object_object_add(out,"dry_base",json_object_new_double(resolved.dry.base));
    number(out,"dry_allowed_length",resolved.dry.allowed_length);
    number(out,"dry_penalty_last_n",resolved.dry.penalty_last_n);
    for(uint32_t i=0;i<resolved.breaker_count;++i)
        json_object_array_add(breakers,json_object_new_string(resolved.breakers[i]));
    json_object_object_add(out,"dry_sequence_breakers",breakers);
    return out;
}
static bool finite_row(const float *p, size_t count) {
    for (size_t i=0; i<count; ++i) if (!isfinite(p[i])) return false;
    return count != 0;
}
typedef struct {
    int dir; unsigned arm, traces, vocab, verification_rows;
    bool failed; float *first_verification;
    json_object *inventory, *events;
} observer_state;
static bool observation_blob(observer_state *s,json_object *event,const char *key,
    const void *data,size_t bytes) {
    if(!bytes) return true;
    char name[96];snprintf(name,sizeof(name),"arm-%02u-trace-%02u-%s.bin",s->arm,s->traces,key);
    if(!blob(s->dir,name,data,bytes,s->inventory))return false;
    text(event,key,name);return true;
}
static void observe(void *context, const lie_sampling_observation *row) {
    observer_state *s = context;
    if (s->failed) return;
    bool proposal = row && row->kind == LIE_SAMPLING_OBSERVE_PROPOSAL;
    bool verification = row && row->kind == LIE_SAMPLING_OBSERVE_VERIFICATION;
    if (!row || row->abi_version != LIE_SAMPLING_OBSERVER_ABI || row->struct_bytes != sizeof(*row) ||
        (!proposal && !verification && row->kind != LIE_SAMPLING_OBSERVE_TARGET_DRAW) ||
        row->token >= s->vocab || row->accepted > 1 || row->deferred > 1 || s->traces >= 24 ||
        !row->logits || !row->logit_count ||
        (proposal ? (!row->logit_ids || row->logit_count > 64) : (row->logit_ids || row->logit_count != s->vocab)) ||
        row->history_count>LIE_CONTEXT_LIMIT || (row->history_count&&!row->history) ||
        row->penalty_count>s->vocab || (row->penalty_count&&!row->penalties) ||
        (row->allowed_count && (!row->allowed || row->allowed_count!=s->vocab)) ||
        row->proposal_count>64 || (row->proposal_count&&(!row->proposal_ids||!row->proposal_probabilities)) ||
        !isfinite(row->proposal_probability) ||
        !finite_row(row->logits, row->logit_count)) {
        s->failed = true; return;
    }
    char name[80]; snprintf(name, sizeof(name), "arm-%02u-trace-%02u.f32", s->arm, s->traces);
    if (!blob(s->dir, name, row->logits, row->logit_count*sizeof(float), s->inventory)) { s->failed=true; return; }
    if (verification) {
        if(s->verification_rows>=8) { s->failed=true;return; }
        memcpy(s->first_verification+(size_t)s->verification_rows*s->vocab,row->logits,s->vocab*sizeof(float));
        ++s->verification_rows;
    }
    json_object *e = json_object_new_object(); number(e, "kind", row->kind); text(e, "logits", name);
    number(e, "token", row->token); number(e, "accepted", row->accepted); number(e, "deferred", row->deferred);
    number(e, "rng_before", row->rng_before); number(e, "rng_after", row->rng_after);
    number(e, "history_count", row->history_count); number(e, "proposal_count", row->proposal_count);
    number(e, "logit_count", row->logit_count);number(e,"penalty_count",row->penalty_count);number(e,"allowed_count",row->allowed_count);
    number(e,"proposal_token",row->proposal_token);
    json_object_object_add(e,"proposal_probability",json_object_new_double(row->proposal_probability));
    bool saved=observation_blob(s,e,"history",row->history,row->history_count*sizeof(uint32_t)) &&
        observation_blob(s,e,"penalties",row->penalties,row->penalty_count*sizeof(lie_sampling_penalty)) &&
        observation_blob(s,e,"allowed",row->allowed,row->allowed_count) &&
        observation_blob(s,e,"logit_ids",row->logit_ids,proposal?row->logit_count*sizeof(uint32_t):0) &&
        observation_blob(s,e,"proposal_ids",row->proposal_ids,row->proposal_count*sizeof(uint32_t)) &&
        observation_blob(s,e,"proposal_probabilities",row->proposal_probabilities,row->proposal_count*sizeof(float));
    json_object_array_add(s->events, e); ++s->traces; if(!saved)s->failed=true;
}
static bool frontier(lie_sequence *seq, float *row, size_t vocab, lie_error *error) {
    size_t needed = 0;
    return lie_sequence_logits(seq, row, vocab, &needed, error) == LIE_OK && needed == vocab && finite_row(row, vocab);
}
#ifdef LIE_QUAL_PREFIX_SUPPORT
struct support_tokenizer { lie_model *model; char *text; size_t capacity; };
static int support_piece(void *data, uint32_t token, const char **text_out, size_t *bytes) {
    struct support_tokenizer *t=data; lie_error error={0};
    lie_status rc=lie_model_token_text(t->model,(int32_t)token,t->text,t->capacity,bytes,&error);
    if(rc!=LIE_OK)return -1;
    *text_out=t->text;return 0;
}
static int support_tail(void *data,const char *text_in,size_t bytes,uint32_t *out,
    size_t capacity,size_t *count) {
    struct support_tokenizer *t=data; lie_error error={0};
    int32_t tokens_out[LIE_DRY_BREAKER_BYTES*4u];size_t needed=0;
    if(lie_model_tokenize_literal(t->model,text_in,bytes,tokens_out,
        sizeof(tokens_out)/sizeof(tokens_out[0]),&needed,&error)!=LIE_OK)return -1;
    *count=needed<capacity?needed:capacity;
    for(size_t i=0;i<*count;++i) {
        if(tokens_out[i]<0)return -1;
        out[i]=(uint32_t)tokens_out[i];
    }
    return 0;
}
static bool support_init(lie_qual_prefix_support *s,lie_model *model,size_t vocab,
    const lie_generation_options *generation,const int32_t *prompt,size_t prompt_count,
    size_t prefix_count) {
    lie_penalty_options p;lie_error error={0};size_t stops=0;
    if(!lie_penalty_options_resolve(NULL,&generation->penalties,&p) ||
        generation->temperature!=1 || generation->top_k!=20 || (float)generation->top_p!=.95f ||
        generation->frequency_penalty!=0 || generation->presence_penalty!=0 ||
        generation->min_p!=0 || generation->logit_bias_count ||
        p.repeat_penalty!=1 || p.breaker_count>LIE_DRY_BREAKERS_MAX)return false;
    for(size_t i=0;i<vocab;++i) {
        uint32_t yes=0;
        if(lie_model_token_is_stop(model,(int32_t)i,&yes,&error)!=LIE_OK || yes>1)return false;
        if(yes)++stops;
    }
    /* This qualified Qwen GGUF declares im_end as EOS; its tokenizer also
     * recognizes endoftext. Do not infer the declared EOS from cardinality.
     * The source-matched metadata test binds this marker to the original EOS.
     * The trace reports that EOS's mass, not the sum of all stop-token mass. */
    const char marker[]="<|im_end|>";int32_t stop_token=-1;size_t needed=0;uint32_t yes=0;
    if(stops<1 || stops>2 || lie_model_tokenize(model,marker,sizeof(marker)-1,
        &stop_token,1,&needed,&error)!=LIE_OK || needed!=1 || stop_token<0 ||
        lie_model_token_is_stop(model,stop_token,&yes,&error)!=LIE_OK || yes!=1)return false;
    prefix_support_stop_count=stops;
    prefix_support_breaker_count=0;
    if(!lie_dry_enabled(&p.dry) || !p.breaker_count)
        return lie_qual_prefix_support_init(s,vocab,(uint32_t)stop_token,&p.dry,
            NULL,0,(const uint32_t *)prompt,prompt_count,prefix_count);
    struct support_tokenizer tokenizer={model,NULL,1024u*1024u};
    tokenizer.text=malloc(tokenizer.capacity);
    if(!tokenizer.text)return false;
    const char *strings[LIE_DRY_BREAKERS_MAX];
    for(size_t i=0;i<p.breaker_count;++i)strings[i]=p.breakers[i];
    lie_dry_breaker *breakers=NULL;size_t count=0;
    bool good=lie_dry_compile_breakers((uint32_t)vocab,strings,p.breaker_count,support_piece,support_tail,
        &tokenizer,32u*1024u*1024u,&breakers,&count)==LIE_DRY_OK &&
        lie_qual_prefix_support_init(s,vocab,(uint32_t)stop_token,&p.dry,breakers,count,(const uint32_t *)prompt,
                                    prompt_count,prefix_count);
    if(good)prefix_support_breaker_count=count;
    lie_dry_breakers_free(breakers);free(tokenizer.text);return good;
}
static bool support_record(lie_sequence *sequence,size_t ordinal,uint32_t accepted,lie_error *error) {
    lie_qual_prefix_support_row row;char hash[65];
    if(!frontier(sequence,prefix_support_logits,prefix_support->vocabulary,error) ||
        !digest(prefix_support_logits,prefix_support->vocabulary*sizeof(float),hash) ||
        !lie_qual_prefix_support_add(prefix_support,ordinal,prefix_support_logits,
            prefix_support->vocabulary,accepted,&row))return false;
    json_object *entry=json_object_new_object();number(entry,"ordinal",ordinal);
    number(entry,"support_count",row.support_count);number(entry,"raw_rank",row.raw_rank);
    number(entry,"adjusted_rank",row.adjusted_rank);text(entry,"logits_sha256",hash);
    json_object_object_add(entry,"accepted_probability",json_object_new_double(row.accepted_probability));
    json_object_object_add(entry,"stop_probability",json_object_new_double(row.stop_probability));
    boolean(entry,"accepted_is_stop",row.accepted_is_stop);boolean(entry,"DRY_changed",row.dry_changed);
    json_object_array_add(prefix_support_rows,entry);return true;
}
#endif
static bool force_token(lie_sequence *sequence, int32_t token, size_t position,
                        lie_error *error) {
    lie_decode_result out={0};
    return !interrupted && lie_sequence_force_next_token(sequence,token,error)==LIE_OK &&
        lie_sequence_decode(sequence,&out,error)==LIE_OK && out.emitted==1 && !out.stop &&
        out.token==token && out.position==position;
}
/* Replay the same bounded MTP bursts as the untreated continuation. An EOS
 * may share its last burst with committed tokens. Preserve those tokens and
 * the advanced RNG in the live sequence when reopening the terminal. */
static bool sample_until_terminal(lie_sequence *sequence, size_t position,
                                  size_t expected, uint32_t budget, size_t vocab,
                                  int32_t *ids, lie_error *error) {
    size_t emitted = 0;
    for (;;) {
        uint32_t left = budget - (uint32_t)emitted;
        uint32_t limit = left < 8 ? left : 8;
        lie_mtp_outcome burst = {0};
        if (interrupted || !limit ||
            lie_sequences_decode_mtp(&sequence, &limit, 1, &burst, error) != LIE_OK ||
            burst.status != LIE_OK || burst.stop > 1 || burst.emitted > limit ||
            burst.emitted > expected - emitted || burst.position != position + emitted + burst.emitted ||
            burst.drafted >= 8 || burst.accepted > burst.drafted) return false;
        for (unsigned t = 0; t < burst.emitted; ++t) {
            if (burst.tokens[t] < 0 || (size_t)burst.tokens[t] >= vocab) return false;
            ids[emitted++] = burst.tokens[t];
        }
        if (burst.stop) return emitted == expected;
        if (!burst.emitted) return false;
    }
}
static bool prefill_range(lie_sequence *sequence, const int32_t *prompt, size_t begin,
    size_t end, size_t chunk, lie_error *error) {
    for(size_t at=begin;at<end;) {
        at=end-at>chunk?at+chunk:end;
#ifdef LIE_QUAL_HC_COMBINE
        if(hc_combine&&!hc_combine->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_hc_wrap_bind(hc_combine);
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_hc_wrap_bind(NULL);
            bool retired=lie_qual_hc_retire(hc_combine);
            if(!good||!retired||hc_combine->failed||!hc_combine->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_MOE_INPUT
        if(moe_input&&!moe_input->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_mi_wrap_bind(moe_input);
#ifdef LIE_QUAL_MOE_ROUTED
            lie_qual_mr_wrap_bind(moe_routed);
#endif
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_mi_wrap_bind(NULL);
#ifdef LIE_QUAL_MOE_ROUTED
            lie_qual_mr_wrap_bind(NULL);
            bool mr_ok=lie_qual_mr_retire(moe_routed);
            if(!mr_ok||moe_routed->failed||!moe_routed->sealed)return false;
#endif
            bool retired=lie_qual_mi_retire(moe_input);
            if(!good||!retired||moe_input->failed||!moe_input->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_HC_FFN
        if(hc_ffn&&!hc_ffn->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_ffn_wrap_bind(hc_ffn);
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_ffn_wrap_bind(NULL);
            bool retired=lie_qual_ffn_retire(hc_ffn);
            if(!good||!retired||hc_ffn->failed||!hc_ffn->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
        if(gdn_output&&!gdn_output->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_go_wrap_bind(gdn_output);
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_go_wrap_bind(NULL);
            bool retired=lie_qual_go_retire(gdn_output);
            if(!good||!retired||gdn_output->failed||!gdn_output->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_GDN_STATE
        if(gdn_state&&!gdn_state->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_gdn_wrap_bind(gdn_state);
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_gdn_wrap_bind(NULL);
            bool retired=lie_qual_gdn_retire(gdn_state);
            if(!good||!retired||gdn_state->failed||!gdn_state->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
        if(ssm_projection&&!ssm_projection->sealed&&at==chunk) {
            if(chunk!=2048)return false;
            lie_qual_ssm_wrap_bind(ssm_projection);
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_ssm_wrap_bind(NULL);
            bool retired=lie_qual_ssm_retire(ssm_projection);
            if(!good||!retired||ssm_projection->failed||!ssm_projection->sealed)return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
        if(layer0_trace&&!layer0_trace->sealed&&at==chunk) {
            if(chunk!=2048||!lie_qual_layer0_begin(layer0_trace))return false;
            lie_qual_layer0_wrap_bind(layer0_trace);
#ifdef LIE_QUAL_HC_PRECISION
            lie_qual_hcp_bind(hc_precision);
#endif
            bool good=!interrupted&&lie_sequence_prefill(sequence,prompt,at,error)==LIE_OK;
            lie_qual_layer0_wrap_bind(NULL);
#ifdef LIE_QUAL_HC_PRECISION
            lie_qual_hcp_bind(NULL);
            if(!lie_qual_hcp_retire(hc_precision))return false;
#endif
            if(!lie_qual_layer0_wrap_retire(layer0_trace)||!good||
                !lie_qual_layer0_finish(layer0_trace))return false;
            continue;
        }
#endif
#ifdef LIE_QUAL_ACTIVATION_TRACE
        if(activation_trace && !activation_trace->sealed && at-1==activation_trace->geometry.position) {
            lie_activation_observer observer={.abi_version=LIE_ACTIVATION_OBSERVER_ABI,
                .struct_bytes=sizeof(observer),.components=LIE_ACTIVATION_ATTENTION|LIE_ACTIVATION_FFN,
                .max_row_bytes=(uint64_t)activation_trace->geometry.width*activation_trace->geometry.ffn_branches*sizeof(float),
                .observe=activation_observe,.context=activation_trace};
            if(interrupted || lie_sequence_prefill_observed(sequence,prompt,at,&observer,error)!=LIE_OK ||
                !lie_qual_activation_finish(activation_trace))return false;
            continue;
        }
#endif
        if(interrupted || lie_sequence_prefill(sequence,prompt,at,error)!=LIE_OK) return false;
    }
    return true;
}
/* Recreate a RAM hit at a prefill chunk boundary. Keep only one live sequence,
 * as the serving core does when it restores the checkpoint for a new request. */
static bool restore_prompt(lie_model *model, lie_sequence **sequence,
    const lie_generation_options *generation, const lie_generation_constraints *constraints,
    const int32_t *prompt, size_t count, size_t chunk, uint64_t *bytes, lie_error *error) {
    if (!prefill_range(*sequence, prompt, 0, count, chunk, error))
        return false;
    lie_state_layout layout;
    lie_state *state = NULL;
    uint64_t retained;
    if (lie_state_plan(*sequence, &layout, &retained, error) != LIE_OK ||
        layout.token_count != count || retained > STATE_LIMIT ||
        lie_state_capture(*sequence, &layout, STATE_LIMIT, &state, error) != LIE_OK)
        return false;
    const int32_t *saved = lie_state_tokens(state);
    bool ok = saved && !memcmp(saved, prompt, count * sizeof(*prompt)) &&
        lie_sequence_close(sequence, error) == LIE_OK &&
        lie_sequence_create(model, sequence, error) == LIE_OK &&
        lie_sequence_configure(*sequence, generation, error) == LIE_OK &&
        (!constraints || lie_sequence_constrain(*sequence, constraints, error) == LIE_OK) &&
        lie_state_restore(*sequence, state, error) == LIE_OK;
    *bytes = lie_state_bytes(state);
    lie_state_destroy(&state);
    return ok;
}

static bool prime(lie_sequence *sequence, const int32_t *prompt, size_t prompt_count, size_t restored,
    const int32_t *prefix, size_t prefix_count, size_t chunk, lie_error *error) {
    if (!prefill_range(sequence, prompt, restored, prompt_count, chunk, error))
        return false;
#ifdef LIE_QUAL_PREFIX_SUPPORT
    for(size_t i=0;i<prefix_count;++i) {
        if(prefix_support && !prefix_support->sealed &&
            !support_record(sequence,i,(uint32_t)prefix[i],error))return false;
        if(!force_token(sequence,prefix[i],prompt_count+i+1,error)) return false;
    }
    if(prefix_support && !prefix_support->sealed &&
        !lie_qual_prefix_support_finish(prefix_support))return false;
#else
    for(size_t i=0;i<prefix_count;++i) {
#ifdef LIE_QUAL_DECODE_STAGES
        if(i+1==prefix_count) {
            if(!lie_qual_decode_stages_begin(activation_trace)) return false;
#ifdef LIE_QUAL_SQLITE_NATIVE_INDEXER
            if (!lie_qual_sqlite_indexer_begin(activation_trace, indexer_write, activation_trace->context)) {
                (void)lie_qual_decode_stages_end();
                return false;
            }
#endif
            bool forwarded=force_token(sequence,prefix[i],prompt_count+i+1,error);
            bool captured = lie_qual_decode_stages_end();
#ifdef LIE_QUAL_SQLITE_NATIVE_INDEXER
            captured = lie_qual_sqlite_indexer_end() && captured;
#endif
            return captured && forwarded;
        }
#endif
        if(!force_token(sequence,prefix[i],prompt_count+i+1,error)) return false;
    }
#endif
    return true;
}
static json_object *row_difference(const float *a, const float *b, size_t count) {
    unsigned different=0; double maximum=0,squared=0;
    for(size_t i=0;i<count;++i) {
        double diff=fabs((double)a[i]-b[i]);
        if(memcmp(a+i,b+i,sizeof(float))) ++different;
        if(diff>maximum) maximum=diff;
        squared+=diff*diff;
    }
    json_object *out=json_object_new_object();number(out,"different_elements",different);
    json_object_object_add(out,"max_abs",json_object_new_double(maximum));
    json_object_object_add(out,"rms",json_object_new_double(sqrt(squared/count)));
    return out;
}
static bool same_events(json_object *a, json_object *b, json_object *inventory) {
    if (json_object_array_length(a) != json_object_array_length(b)) return false;
    const char *fields[]={"kind","token","accepted","deferred","rng_before","rng_after","history_count","proposal_count","logit_count","penalty_count","allowed_count","proposal_token"};
    const char *blobs[]={"logits","history","penalties","allowed","logit_ids","proposal_ids","proposal_probabilities"};
    for(size_t i=0;i<json_object_array_length(a);++i) {
        json_object *x=json_object_array_get_idx(a,i), *y=json_object_array_get_idx(b,i);
        for(unsigned k=0;k<sizeof(fields)/sizeof(fields[0]);++k) {
            json_object *u=object_field(x,fields[k],json_type_int), *v=object_field(y,fields[k],json_type_int);
            if(!u||!v||json_object_get_uint64(u)!=json_object_get_uint64(v)) return false;
        }
        json_object *xp=object_field(x,"proposal_probability",json_type_double), *yp=object_field(y,"proposal_probability",json_type_double);
        if(!xp||!yp||json_object_get_double(xp)!=json_object_get_double(yp))return false;
        for(unsigned k=0;k<sizeof(blobs)/sizeof(blobs[0]);++k) {
            json_object *u=object_field(x,blobs[k],json_type_string), *v=object_field(y,blobs[k],json_type_string);
            if(!u&&!v) continue;
            if(!u||!v) return false;
            json_object *p=object_field(inventory,json_object_get_string(u),json_type_object), *q=object_field(inventory,json_object_get_string(v),json_type_object);
            json_object *ph=p?object_field(p,"sha256",json_type_string):NULL, *qh=q?object_field(q,"sha256",json_type_string):NULL;
            if(!ph||!qh||strcmp(json_object_get_string(ph),json_object_get_string(qh))) return false;
        }
    }
    return true;
}
int main(int argc, char **argv) {
    bool check_only = argc == 4 && !strcmp(argv[1], "--check-input");
    if (!check_only && argc != 6) { fputs("Usage: lie-mtp-frontier-capture MODEL CASE.json CASE-SHA256 NEW-DIRECTORY PREDICTOR\n", stderr); return 2; }
    umask(077); struct sigaction action = {.sa_handler=stop}; sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL); sigaction(SIGTERM, &action, NULL);
    json_object *input = strlen(argv[3])==64 ? read_case(argv[2], argv[3]) : NULL;
    uint64_t context=0, chunk=0, seed=0, warmup_cycles=0, restore_tokens=0, continuation_max_tokens=0;
    size_t prompt_count=0, prefix_count=0;
    bool independent_prefix_oracle=false, continuation_only=false;
    bool require_reasoning_answer = false, require_reasoning_object = false;
    uint64_t expected_terminal = 0, resume_after = 0;
    json_object *resume_value = NULL;
    lie_generation_options generation={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(generation),
        .temperature=1,.top_k=20,.top_p=.95};
    int32_t *prompt=input?tokens(input,"prompt_ids",&prompt_count):NULL;
    int32_t *prefix=input?tokens(input,"prefix_ids",&prefix_count):NULL;
    json_object *rope=input?object_field(input,"rope",json_type_string):NULL; lie_rope_profile profile;
    bool valid = input && prompt && prefix && prompt_count &&
        scalar(input,"context",32,LIE_CONTEXT_LIMIT,&context) && scalar(input,"chunk",1,32768,&chunk) &&
        scalar(input,"seed",0,INT64_MAX,&seed) && rope &&
        lie_rope_profile_parse(json_object_get_string(rope),&profile) &&
        chunk <= context && penalties(input,&generation);
    json_object *warmup_value=NULL;
    if(input&&json_object_object_get_ex(input,"warmup_cycles",&warmup_value))
        valid=valid&&scalar(input,"warmup_cycles",0,32,&warmup_cycles);
    json_object *independent_value=NULL;
    if(input&&json_object_object_get_ex(input,"independent_prefix_oracle",&independent_value)) {
        valid=valid&&json_object_is_type(independent_value,json_type_boolean);
        independent_prefix_oracle=json_object_get_boolean(independent_value);
    }
    json_object *continuation_value=NULL;
    if(input&&json_object_object_get_ex(input,"continuation_only",&continuation_value)) {
        valid=valid&&json_object_is_type(continuation_value,json_type_boolean);
        continuation_only=json_object_get_boolean(continuation_value);
    }
    if(input && json_object_object_get_ex(input,"continuation_max_tokens",&continuation_value))
        valid = valid && continuation_only && !warmup_cycles &&
            scalar(input,"continuation_max_tokens",1,4096,&continuation_max_tokens);
    json_object *answer_policy = NULL;
    if (input && json_object_object_get_ex(input, "require_reasoning_answer", &answer_policy)) {
        valid = valid && json_object_is_type(answer_policy, json_type_boolean);
        require_reasoning_answer = json_object_get_boolean(answer_policy);
        valid = valid && (!require_reasoning_answer || continuation_max_tokens > 0);
    }
    json_object *object_policy = NULL;
    if (input && json_object_object_get_ex(input, "require_reasoning_object", &object_policy)) {
        valid = valid && json_object_is_type(object_policy, json_type_boolean);
        require_reasoning_object = json_object_get_boolean(object_policy);
        valid = valid && (!require_reasoning_object || require_reasoning_answer);
    }
    valid=valid&&(!continuation_only||((warmup_cycles||continuation_max_tokens)&&!independent_prefix_oracle));
    if (input && json_object_object_get_ex(input, "resume_terminal_id", &resume_value))
        valid = valid && continuation_only && continuation_max_tokens && !require_reasoning_answer &&
            scalar(input, "resume_terminal_id", 0, INT32_MAX, &expected_terminal);
    json_object *after_value = NULL;
    if (input && json_object_object_get_ex(input, "resume_after_tokens", &after_value))
        valid = valid && resume_value && continuation_max_tokens &&
            scalar(input, "resume_after_tokens", 0, continuation_max_tokens - 1, &resume_after);
    json_object *restore_value = NULL;
    if (input && json_object_object_get_ex(input, "restore_prompt_tokens", &restore_value)) {
        valid = valid && (independent_prefix_oracle || continuation_only) &&
            scalar(input, "restore_prompt_tokens", 1, prompt_count - 1, &restore_tokens) &&
            restore_tokens % chunk == 0;
    }
    size_t warm_capacity = (size_t)(continuation_max_tokens ? continuation_max_tokens : warmup_cycles * 8);
    /* A continuation returns immediately after its last bounded decode.
     * The other modes run additional verification arms from that position. */
    size_t end_position = prompt_count + prefix_count + warm_capacity + (size_t)resume_after;
    if (resume_value) valid = valid && end_position < context;
    valid = valid && (continuation_only ? end_position <= context : end_position + 16 < context);
#ifdef LIE_QUAL_FINAL_HEAD
    valid=valid&&!continuation_only; /* This mode exits at the observed frontier. */
#endif
#ifdef LIE_QUAL_GDN_BOUNDARY
    valid = valid && lie_qual_sqlite_gdn_case(prompt_count, prefix_count) &&
            chunk == SQLITE_GDN_CHUNK && context == 262144 && !warmup_cycles &&
            !continuation_only;
    for (size_t i = 0; valid && i < prompt_count; ++i) valid = prompt[i] < 248320;
    for (size_t i = 0; valid && i < prefix_count; ++i) valid = prefix[i] < 248320;
#endif
#ifdef LIE_QUAL_ACTIVATION_PROMPT_TAIL
    /* This client stops at the first target row: no draft, sampler or retry. */
    valid=valid&&prefix_count==0&&warmup_cycles==0&&!continuation_only&&!independent_prefix_oracle;
#endif
    if (!valid) { json_object_put(input); free(prompt); free(prefix); fputs("Invalid or mismatched private case.\n",stderr); return 2; }
    if (check_only) {
        json_object_put(input);
        free(prompt);
        free(prefix);
        return 0;
    }
    generation.seed=(int64_t)seed;
    if (mkdir(argv[4],0700)) { json_object_put(input); free(prompt); free(prefix); return 2; }
    int dir=open(argv[4],O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if (dir<0) { json_object_put(input); free(prompt); free(prefix); return 2; }
    json_object *report=json_object_new_object(), *inventory=json_object_new_object(), *arms=json_object_new_array(), *warmup=json_object_new_array();
    text(report,"schema","synapse-lie.mtp-frontier-capture.v1"); text(report,"case_sha256",argv[3]);
    text(report,"binary_encoding","native little-endian F32/I32/U32; penalties are U32 triples");
    text(report,"classification",lie_backend_is_synthetic()?"NOT-INFERENCE":"ORIGINAL-WEIGHT-NUMERICAL-DIAGNOSTIC");
    text(report,"state_semantics","Teacher-forced singleton GPU prefix, optional recorded adaptive MTP warmup, fresh deterministic RNG per restored arm; not an exact HTTP/cache resume.");
    boolean(report,"quality_qualified",false); boolean(report,"performance_qualified",false);
    number(report,"context",context); number(report,"chunk",chunk); number(report,"seed",seed);
    number(report,"prompt_count",prompt_count); number(report,"forced_prefix_count",prefix_count);
    number(report,"warmup_cycles_limit",warmup_cycles);
    if(continuation_max_tokens) number(report,"continuation_max_tokens",continuation_max_tokens);
    boolean(report,"continuation_only",continuation_only);
    if (answer_policy) boolean(report, "require_reasoning_answer", require_reasoning_answer);
    if (object_policy) boolean(report, "require_reasoning_object", require_reasoning_object);
    boolean(report,"independent_prefix_oracle_requested",independent_prefix_oracle);
    json_object_object_add(report,"generation_controls",generation_report(&generation));
    json_object_object_add(report,"artifacts",inventory); json_object_object_add(report,"arms",arms);json_object_object_add(report,"warmup",warmup);
    lie_model *model=NULL; lie_sequence *sequence=NULL; lie_state *state=NULL; lie_error error={0};
    float *initial=NULL, *row=NULL, *first=NULL, *single_after=NULL, *forced_frontier=NULL;
    int32_t *warm_tokens=NULL; size_t warm_count=0;
    float *repeat_rows[3]={0}; lie_mtp_outcome repeat_outcomes[3]={{0}};
    json_object *repeat_events[3]={0};
    unsigned repeat_widths[3]={1,7,8}; bool repeat_saved[3]={false,false,false};
    bool ok=false, repeat_equal=true, continuation_stop=false;
    unsigned completed=0; size_t vocab=0, common_count=prompt_count+prefix_count;
#ifdef LIE_QUAL_HC_COMBINE
    lie_qual_hc_trace hc_sink={0};bool hc_retired=false;
    struct hc_output hc_artifacts={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_hc_init(&hc_sink,
        lie_qual_hc_hip_copy,lie_qual_hc_hip_drain,hc_write,&hc_artifacts))goto done;
    hc_combine=&hc_sink;
#endif
#ifdef LIE_QUAL_MOE_INPUT
    lie_qual_mi_trace mi_sink={0};bool mi_retired=false;
#ifdef LIE_QUAL_MOE_ROUTED
    lie_qual_mr_trace mr_sink={0};bool mr_retired=false;
#endif
    struct mi_output mi_artifacts={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_mi_init(&mi_sink,
        lie_qual_mi_hip_copy,lie_qual_mi_hip_drain,mi_write,&mi_artifacts))goto done;
    moe_input=&mi_sink;
#ifdef LIE_QUAL_MOE_ROUTED
    if(!lie_qual_mr_init(&mr_sink,&mi_sink,lie_qual_mi_hip_copy,
        lie_qual_mi_hip_drain,mr_write,&mi_artifacts))goto done;
    moe_routed=&mr_sink;
#endif
#endif
#ifdef LIE_QUAL_HC_FFN
    lie_qual_ffn_trace ffn_sink={0};bool ffn_retired=false;
    struct ffn_output ffn_artifacts={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_ffn_init(&ffn_sink,
        lie_qual_ffn_hip_copy,lie_qual_ffn_hip_drain,ffn_anchor_write,ffn_write,&ffn_artifacts))goto done;
    hc_ffn=&ffn_sink;
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
    lie_qual_go_trace go_sink={0};bool go_retired=false;
    struct go_output go_artifacts={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_go_init(&go_sink,
        lie_qual_go_hip_copy,lie_qual_go_hip_drain,go_write,&go_artifacts))goto done;
    gdn_output=&go_sink;
#endif
#ifdef LIE_QUAL_GDN_STATE
    lie_qual_gdn_trace gdn_sink={0};
    bool gdn_retired=false;
    struct gdn_state_output gdn_output={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_gdn_init(&gdn_sink,
        lie_qual_gdn_hip_copy,lie_qual_gdn_hip_drain,gdn_state_write,&gdn_output))goto done;
    gdn_state=&gdn_sink;
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
    lie_qual_ssm_projection ssm_sink={0};
    bool ssm_retired=false;
    struct ssm_projection_output ssm_output={dir,inventory};
    if(chunk!=2048||prompt_count<2048||!lie_qual_ssm_init(&ssm_sink,
        lie_qual_ssm_hip_copy,lie_qual_ssm_hip_drain,ssm_projection_write,&ssm_output))goto done;
    ssm_projection=&ssm_sink;
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
    lie_qual_layer0_trace layer0_sink={0};
    struct layer0_output layer0_output={dir,inventory};
#ifdef LIE_QUAL_HC_PRECISION
    lie_qual_hcp precision_sink={0};
    bool precision_retired=false;
    if(!lie_qual_hcp_init(&precision_sink,precision_write,&layer0_output))goto done;
    hc_precision=&precision_sink;
#endif
    if(chunk!=2048||prompt_count<2048||
        !lie_qual_layer0_init(&layer0_sink,layer0_write,&layer0_output))goto done;
    layer0_trace=&layer0_sink;
#endif
#ifdef LIE_QUAL_PREFIX_SUPPORT
    lie_qual_prefix_support support_sink={0};
    prefix_support_rows=json_object_new_array();
    json_object_object_add(report,"prefix_support_rows",prefix_support_rows);
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
    lie_qual_activation_trace trace_sink={0};
    struct activation_output trace_output={.dir=dir,.inventory=inventory};
#endif
    lie_model_options options={.abi_version=LIE_EXECUTOR_ABI,.struct_bytes=sizeof(options),
        .context_tokens=(uint32_t)context,.prefill_chunk_tokens=(uint32_t)chunk,.rope_profile=profile};
    if(warm_capacity && !(warm_tokens=calloc(warm_capacity,sizeof(*warm_tokens)))) goto done;
    if (lie_backend_open_mtp(argv[1],&options,1,argv[5],7,&model,&error)!=LIE_OK) goto done;
    lie_model_info info={0};
    if (lie_model_get_info(model,&info,&error)!=LIE_OK || info.vocab_tokens<2 || info.vocab_tokens>1048576) goto done;
    vocab=info.vocab_tokens; number(report,"vocab",vocab);
#ifdef LIE_QUAL_PREFIX_SUPPORT
    if(!support_init(&support_sink,model,vocab,&generation,prompt,prompt_count,prefix_count))goto done;
    prefix_support_logits=malloc(vocab*sizeof(float));
    if(!prefix_support_logits)goto done;
    prefix_support=&support_sink;
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
    lie_activation_geometry geometry={.abi_version=LIE_ACTIVATION_OBSERVER_ABI,.struct_bytes=sizeof(geometry)};
    if(chunk!=2048 || prompt_count<chunk || lie_model_activation_geometry(model,&geometry,&error)!=LIE_OK)goto done;
    lie_qual_activation_geometry trace_geometry={geometry.layers,geometry.width,geometry.ffn_branches,chunk-1,8u*1024u*1024u};
#ifdef LIE_QUAL_ACTIVATION_PROMPT_TAIL
    trace_geometry.position=prompt_count-1;
#elif defined(LIE_QUAL_DECODE_STAGES)
    if(!prefix_count || warmup_cycles || continuation_only)goto done;
    trace_geometry.position=prompt_count+prefix_count-1;
#endif
    if(!lie_qual_activation_init(&trace_sink,&trace_geometry,activation_write,&trace_output))goto done;
    activation_trace=&trace_sink;
#endif
    for(size_t i=0;i<prompt_count;++i) if((uint32_t)prompt[i]>=vocab) goto done;
    for(size_t i=0;i<prefix_count;++i) if((uint32_t)prefix[i]>=vocab) goto done;
    initial=malloc(vocab*sizeof(float)); row=malloc(vocab*sizeof(float)); first=malloc(8*vocab*sizeof(float)); single_after=malloc(vocab*sizeof(float));
    if(independent_prefix_oracle)forced_frontier=malloc(vocab*sizeof(float));
    for(unsigned i=0;i<3;++i) repeat_rows[i]=malloc(vocab*sizeof(float));
    if(!initial||!row||!first||!single_after||!repeat_rows[0]||!repeat_rows[1]||!repeat_rows[2]||
       (independent_prefix_oracle&&!forced_frontier)) goto done;
    if(lie_sequence_create(model,&sequence,&error)!=LIE_OK || lie_sequence_configure(sequence,&generation,&error)!=LIE_OK) goto done;
    lie_reasoning_format format;
    lie_generation_constraints constraints = {0};
    if (require_reasoning_answer) {
        lie_reasoning_format_init(&format);
        if (lie_model_get_reasoning_format(model, &format, &error) != LIE_OK ||
            !format.supported || !format.close_marker[0]) goto done;
        constraints.format = require_reasoning_object ? LIE_FORMAT_JSON_OBJECT : LIE_FORMAT_TEXT;
        constraints.thinking = true;
        constraints.required_answer_close = format.close_marker;
    }
    if (restore_tokens) {
        uint64_t retained = 0;
        /* Configure the destination request before loading its cached prompt. */
        if (!restore_prompt(model, &sequence, &generation, require_reasoning_answer ? &constraints : NULL,
                            prompt, restore_tokens, chunk, &retained, &error)) goto done;
        number(report, "restored_prompt_tokens", restore_tokens);
        number(report, "restored_prompt_state_bytes", retained);
    } else if (require_reasoning_answer && lie_sequence_constrain(sequence, &constraints, &error) != LIE_OK) {
        goto done;
    }
    if(!prime(sequence,prompt,prompt_count,restore_tokens,prefix,prefix_count,(size_t)chunk,&error)) goto done;
    if(!frontier(sequence,initial,vocab,&error) || !blob(dir,"forced-frontier.f32",initial,vocab*sizeof(float),inventory)) goto done;
#ifdef LIE_QUAL_FINAL_HEAD
    number(report, "common_frontier_tokens", prompt_count + prefix_count);
    ok = capture_head_input(sequence, prompt, prompt_count, prefix, prefix_count, initial, vocab,
                            dir, inventory, report, &error) &&
         frontier(sequence, row, vocab, &error) && !memcmp(row, initial, vocab * sizeof(float));
    boolean(report, "typed_state_and_frontier_match", ok);
    goto done;
#endif
#ifdef LIE_QUAL_ACTIVATION_PROMPT_TAIL
    boolean(report,"prompt_tail_only",true);
    ok=trace_sink.sealed&&!trace_sink.failed;
    goto done;
#endif
    if(independent_prefix_oracle)memcpy(forced_frontier,initial,vocab*sizeof(float));
    if (resume_value) {
        int32_t observed = -1, close[LIE_REASONING_CLOSE_MAX];
        size_t count = 0;
        uint32_t declared = 0;
        if (interrupted || lie_model_reasoning_close_tokens(model,close,LIE_REASONING_CLOSE_MAX,&count,&error)!=LIE_OK ||
            !count || count>LIE_REASONING_CLOSE_MAX || count>context-end_position ||
            !sample_until_terminal(sequence,common_count,(size_t)resume_after,(uint32_t)warm_capacity,
                                   vocab,warm_tokens,&error) ||
            lie_sequence_terminal_token(sequence,&observed,&error)!=LIE_OK || observed!=(int32_t)expected_terminal ||
            lie_model_token_is_stop(model,observed,&declared,&error)!=LIE_OK || declared!=1) goto done;
        if (resume_after) {
            if (!blob(dir,"pre-resume-output.i32",warm_tokens,(size_t)resume_after*sizeof(*warm_tokens),inventory) ||
                !frontier(sequence,initial,vocab,&error) ||
                !blob(dir,"terminal-frontier.f32",initial,vocab*sizeof(float),inventory)) goto done;
            common_count += (size_t)resume_after;
            number(report,"pre_resume_tokens",resume_after);
        }
        number(report,"sampled_terminal_before_resume",(uint32_t)observed);
        number(report,"resume_position",common_count);
        if (lie_sequence_resume_after_terminal(sequence,(uint32_t)common_count,&error)!=LIE_OK ||
            lie_sequence_terminal_token(sequence,&observed,&error)!=LIE_OK || observed!=-1 ||
            !frontier(sequence,row,vocab,&error) || !blob(dir,"resumed-frontier.f32",row,vocab*sizeof(float),inventory) ||
            memcmp(row,initial,vocab*sizeof(float))) goto done;
        json_object *separator = json_object_new_array();
        json_object_object_add(report,"committed_reasoning_close_ids",separator);
        for (size_t i=0; i<count; ++i) {
            if (!force_token(sequence,close[i],common_count+1,&error)) goto done;
            ++common_count;
            json_object_array_add(separator,json_object_new_int(close[i]));
        }
    }
    /* An optional bounded real MTP warmup lets the unchanged adaptive policy
     * explore deeper chains. Save every new token; never call this the exact
     * original frontier, force acceptance, or infer width from the reservation. */
    for(unsigned i=0;warm_count<warm_capacity && (continuation_max_tokens || i<warmup_cycles);++i) {
        size_t remaining=warm_capacity-warm_count;
        lie_sequence *rows[]={sequence};uint32_t limit=remaining<8?(uint32_t)remaining:8;
        lie_mtp_outcome out={0};
        if(interrupted||lie_sequences_decode_mtp(rows,&limit,1,&out,&error)!=LIE_OK||out.status!=LIE_OK||
            out.stop>1||out.emitted>limit||(!out.stop&&!out.emitted)||out.drafted>=8||out.accepted>out.drafted||
            out.position!=common_count+out.emitted) goto done;
        for(unsigned k=0;k<out.emitted;++k)if(out.tokens[k]<0||(size_t)out.tokens[k]>=vocab)goto done;
        json_object *item=json_object_new_object();number(item,"cycle",i);number(item,"emitted",out.emitted);
        number(item,"drafted",out.drafted);number(item,"accepted",out.accepted);number(item,"stop",out.stop);
        json_object_array_add(warmup,item);
        if(continuation_max_tokens) {
            number(item,"output_offset_tokens",warm_count);
            number(item,"requested_tokens",limit);
        } else {
            char name[80];snprintf(name,sizeof(name),"warmup-%02u-output.i32",i);
            if(!blob(dir,name,out.tokens,out.emitted*sizeof(int32_t),inventory))goto done;
            text(item,"output",name);
        }
        memcpy(warm_tokens+warm_count,out.tokens,out.emitted*sizeof(int32_t));warm_count+=out.emitted;
        common_count+=out.emitted;
        if(out.stop) {
            /* The bounded continuation ends successfully at a natural terminal.
             * Existing frontier/oracle mode still refuses this warmup state. */
            if(!continuation_only)goto done;
            continuation_stop=true;break;
        }
        if(!continuation_only&&out.drafted==7&&out.accepted==7)break;
    }
    number(report,"common_frontier_tokens",common_count);number(report,"new_warmup_tokens",warm_count);
    if(continuation_only) {
        boolean(report,"continuation_natural_stop",continuation_stop);
        number(report,"continuation_cycles",json_object_array_length(warmup));
        if(continuation_max_tokens) {
            if(!blob(dir,"continuation-output.i32",warm_tokens,warm_count*sizeof(*warm_tokens),inventory))goto done;
            if(continuation_stop) {
                int32_t token=-1; uint32_t declared=0;
                if(lie_sequence_terminal_token(sequence,&token,&error)!=LIE_OK || token<0 ||
                   (size_t)token>=vocab || lie_model_token_is_stop(model,token,&declared,&error)!=LIE_OK || declared!=1)goto done;
                number(report,"continuation_terminal_token",(uint32_t)token);
            }
            ok=continuation_stop||warm_count==continuation_max_tokens;
        } else {
            ok=continuation_stop||json_object_array_length(warmup)==warmup_cycles;
        }
        boolean(report,"continuation_complete",ok);
        goto done;
    }
    if(!frontier(sequence,initial,vocab,&error)||!blob(dir,"common-frontier.f32",initial,vocab*sizeof(float),inventory))goto done;
    lie_state_layout layout; uint64_t retained=0;
    if(lie_state_plan(sequence,&layout,&retained,&error)!=LIE_OK || retained>STATE_LIMIT ||
        lie_state_capture(sequence,&layout,STATE_LIMIT,&state,&error)!=LIE_OK ||
        lie_sequence_close(&sequence,&error)!=LIE_OK) goto done;
    number(report,"snapshot_retained_bytes",lie_state_bytes(state));
    const unsigned widths[ARMS]={1,2,3,4,5,6,7,8,7,1,8};
    int32_t first_seed=-1;
    for(unsigned arm=0;arm<ARMS;++arm) {
        if(interrupted || lie_sequence_create(model,&sequence,&error)!=LIE_OK ||
            lie_sequence_configure(sequence,&generation,&error)!=LIE_OK ||
            lie_state_restore(sequence,state,&error)!=LIE_OK || !frontier(sequence,row,vocab,&error) ||
            memcmp(row,initial,vocab*sizeof(float))) goto done;
        json_object *entry=json_object_new_object(), *events=json_object_new_array();
        number(entry,"arm",arm); number(entry,"requested_budget",widths[arm]); json_object_object_add(entry,"events",events);
        json_object_array_add(arms,entry);
        observer_state observation={.dir=dir,.arm=arm,.vocab=(unsigned)vocab,.inventory=inventory,.events=events,.first_verification=first};
        lie_sampling_observer observer={LIE_SAMPLING_OBSERVER_ABI,sizeof(observer),observe,&observation}; lie_mtp_outcome out={0};
        lie_status status=lie_sequence_decode_mtp_observed(sequence,widths[arm],&observer,&out,&error);
        number(entry,"actual_status",status); number(entry,"emitted",out.emitted); number(entry,"stop",out.stop);
        number(entry,"actual_drafted",out.drafted); number(entry,"actual_accepted",out.accepted);
        number(entry,"verification_rows",observation.verification_rows);
        if(status!=LIE_OK||observation.failed||!observation.traces||out.status!=LIE_OK||out.stop>1||out.emitted>widths[arm]||
            (!out.stop&&!out.emitted)||out.drafted>=widths[arm]||out.accepted>out.drafted||
            out.position!=common_count+out.emitted || !frontier(sequence,row,vocab,&error)) goto done;
        for(unsigned i=0;i<out.emitted;++i) if(out.tokens[i]<0||(size_t)out.tokens[i]>=vocab) goto done;
        if(!arm) { first_seed=out.emitted?out.tokens[0]:-1; memcpy(single_after,row,vocab*sizeof(float)); }
        boolean(entry,"first_seed_matches_singleton",out.emitted&&first_seed==out.tokens[0]);
        if(observation.verification_rows && out.emitted && first_seed==out.tokens[0]) {
            double maximum=0, squared=0; unsigned different=0;
            for(size_t i=0;i<vocab;++i) { double diff=fabs((double)first[i]-single_after[i]);
                if(memcmp(first+i,single_after+i,sizeof(float))) ++different;
                if(diff>maximum) maximum=diff;
                squared+=diff*diff; }
            number(entry,"singleton_cross_geometry_different_elements",different);
            json_object_object_add(entry,"singleton_cross_geometry_max_abs",json_object_new_double(maximum));
            json_object_object_add(entry,"singleton_cross_geometry_rms",json_object_new_double(sqrt(squared/vocab)));
        }
        char name[80]; snprintf(name,sizeof(name),"arm-%02u-output.i32",arm);
        if(!blob(dir,name,out.tokens,out.emitted*sizeof(int32_t),inventory)) goto done;
        snprintf(name,sizeof(name),"arm-%02u-frontier.f32",arm);
        if(!blob(dir,name,row,vocab*sizeof(float),inventory)) goto done;
        for(unsigned r=0;r<3;++r) if(widths[arm]==repeat_widths[r]) {
            if(!repeat_saved[r]) { repeat_outcomes[r]=out; memcpy(repeat_rows[r],row,vocab*sizeof(float)); repeat_events[r]=events; repeat_saved[r]=true; }
            else { lie_mtp_outcome *before=&repeat_outcomes[r];
                bool equal=out.emitted==before->emitted && out.stop==before->stop && out.drafted==before->drafted &&
                    out.accepted==before->accepted && out.position==before->position &&
                    !memcmp(out.tokens,before->tokens,out.emitted*sizeof(int32_t)) && !memcmp(row,repeat_rows[r],vocab*sizeof(float)) &&
                    same_events(repeat_events[r],events,inventory);
                boolean(entry,"same_geometry_repeat_equal",equal); repeat_equal &= equal;
            }
        }
        if(lie_sequence_close(&sequence,&error)!=LIE_OK) goto done;
        if(independent_prefix_oracle && !arm) {
            /* Rebuild the same complete prefix on a fresh sequence. Never restore
             * the common MTP snapshot into this oracle. Only already emitted warmup
             * IDs are forced, through ordinary singleton target forwards. */
            json_object *oracle=json_object_new_object();
            json_object_object_add(report,"independent_prefix_oracle",oracle);
            boolean(oracle,"rebuilt_without_state_restore",true);
            number(oracle,"forced_generated_tokens",warm_count);
            if(warm_count!=common_count-prompt_count-prefix_count ||
               lie_sequence_create(model,&sequence,&error)!=LIE_OK ||
               lie_sequence_configure(sequence,&generation,&error)!=LIE_OK ||
               !prime(sequence,prompt,prompt_count,0,prefix,prefix_count,(size_t)chunk,&error) ||
               !frontier(sequence,row,vocab,&error) ||
               !blob(dir,"independent-forced-frontier.f32",row,vocab*sizeof(float),inventory))goto done;
            json_object_object_add(oracle,"before_warmup",row_difference(row,forced_frontier,vocab));
            for(size_t i=0;i<warm_count;++i)
                if(!force_token(sequence,warm_tokens[i],prompt_count+prefix_count+i+1,&error))goto done;
            if(!frontier(sequence,row,vocab,&error) ||
               !blob(dir,"independent-common-frontier.f32",row,vocab*sizeof(float),inventory))goto done;
            json_object_object_add(oracle,"after_warmup",row_difference(row,initial,vocab));
            boolean(oracle,"restored_state_first_forward_checked",first_seed>=0);
            if(first_seed>=0) {
                if(!force_token(sequence,first_seed,common_count+1,&error) ||
                   !frontier(sequence,row,vocab,&error) ||
                   !blob(dir,"independent-after-seed.f32",row,vocab*sizeof(float),inventory))goto done;
                json_object_object_add(oracle,"after_confirmed_seed",row_difference(row,single_after,vocab));
            }
            boolean(oracle,"comparison_complete",true);
            /* Differences are diagnostic evidence, not a task-quality veto or a
             * writer failure. The original MTP state still seeds the existing arms. */
            if(lie_sequence_close(&sequence,&error)!=LIE_OK)goto done;
        }
        /* Every observed target row has an AR oracle at its identical causal
         * prefix. Only already-confirmed seed/accepted IDs are teacher-forced;
         * a rejected proposal is never put into the oracle. Cross-geometry
         * differences are recorded, not used as a task-quality veto. */
        json_object *oracle=json_object_new_array();json_object_object_add(entry,"oracle",oracle);
        if(observation.verification_rows) {
            if(observation.verification_rows>out.emitted || lie_sequence_create(model,&sequence,&error)!=LIE_OK ||
                lie_sequence_configure(sequence,&generation,&error)!=LIE_OK || lie_state_restore(sequence,state,&error)!=LIE_OK) goto done;
            for(unsigned k=0;k<observation.verification_rows;++k) {
                lie_decode_result serial={0};
                if(interrupted||lie_sequence_force_next_token(sequence,out.tokens[k],&error)!=LIE_OK ||
                    lie_sequence_decode(sequence,&serial,&error)!=LIE_OK||serial.stop||serial.emitted!=1||
                    serial.token!=out.tokens[k]||serial.position!=common_count+k+1||!frontier(sequence,row,vocab,&error)) goto done;
                const float *target=first+(size_t)k*vocab;double maximum=0,squared=0;unsigned different=0;
                for(size_t i=0;i<vocab;++i) {
                    const double diff=fabs((double)target[i]-row[i]);
                    if(memcmp(target+i,row+i,sizeof(float)))++different;
                    if(diff>maximum)maximum=diff;
                    squared+=diff*diff;
                }
                snprintf(name,sizeof(name),"arm-%02u-oracle-%02u.f32",arm,k);
                if(!blob(dir,name,row,vocab*sizeof(float),inventory))goto done;
                json_object *check=json_object_new_object();number(check,"verification_index",k);number(check,"prefix_tokens",serial.position);
                text(check,"row",name);number(check,"different_elements",different);
                json_object_object_add(check,"max_abs",json_object_new_double(maximum));
                json_object_object_add(check,"rms",json_object_new_double(sqrt(squared/vocab)));json_object_array_add(oracle,check);
            }
            if(lie_sequence_close(&sequence,&error)!=LIE_OK)goto done;
        }
        ++completed;
    }
    ok=completed==ARMS&&repeat_equal;
done:
#ifdef LIE_QUAL_HC_COMBINE
    hc_combine=NULL;lie_qual_hc_wrap_bind(NULL);
    hc_retired=lie_qual_hc_retire(&hc_sink);
    json_object *hc_report=json_object_new_object();
    number(hc_report,"records",hc_sink.records);number(hc_report,"bytes",hc_sink.bytes_written);
    boolean(hc_report,"complete",hc_sink.sealed&&!hc_sink.failed&&hc_sink.records==LIE_QUAL_HC_COUNT);
    boolean(hc_report,"pending_copy",hc_sink.pending);boolean(hc_report,"retired",hc_retired);
    json_object_object_add(report,"hc_combine",hc_report);
    if(!hc_retired||hc_sink.failed||!hc_sink.sealed)ok=false;
#endif
#ifdef LIE_QUAL_MOE_INPUT
    moe_input=NULL;lie_qual_mi_wrap_bind(NULL);
    mi_retired=lie_qual_mi_retire(&mi_sink);
    json_object *mi_report=json_object_new_object();
    number(mi_report,"records",mi_sink.records);number(mi_report,"bytes",mi_sink.bytes_written);
    boolean(mi_report,"complete",mi_sink.sealed&&!mi_sink.failed&&mi_sink.records==LIE_QUAL_MI_COUNT);
    number(mi_report,"router_storage",mi_sink.router_plan.storage);number(mi_report,"router_variant",mi_sink.router_plan.variant);
    boolean(mi_report,"router_cached",mi_sink.router_plan.cached);number(mi_report,"experts_used",mi_sink.used);
    boolean(mi_report,"pending_copy",mi_sink.pending);boolean(mi_report,"retired",mi_retired);
    json_object_object_add(report,"moe_input",mi_report);
    if(!mi_retired||mi_sink.failed||!mi_sink.sealed)ok=false;
#ifdef LIE_QUAL_MOE_ROUTED
    moe_routed=NULL;lie_qual_mr_wrap_bind(NULL);mr_retired=lie_qual_mr_retire(&mr_sink);
    json_object *mr_report=json_object_new_object();
    number(mr_report,"records",mr_sink.records);number(mr_report,"bytes",mr_sink.bytes_written);
    number(mr_report,"pair_calls",mr_sink.pair_calls);number(mr_report,"down_calls",mr_sink.down_calls);
    number(mr_report,"down_half",mr_sink.down_half);number(mr_report,"final_kind",mr_sink.final_kind);
    number(mr_report,"inject_parts",mr_sink.parts);
    boolean(mr_report,"complete",mr_sink.sealed&&!mr_sink.failed);
    boolean(mr_report,"pending_copy",mr_sink.pending);boolean(mr_report,"retired",mr_retired);
    json_object_object_add(report,"moe_routed",mr_report);
    if(!mr_retired||mr_sink.failed||!mr_sink.sealed)ok=false;
#endif
#endif
#ifdef LIE_QUAL_HC_FFN
    hc_ffn=NULL;lie_qual_ffn_wrap_bind(NULL);
    ffn_retired=lie_qual_ffn_retire(&ffn_sink);
    json_object *ffn_report=json_object_new_object();
    number(ffn_report,"records",ffn_sink.records);number(ffn_report,"bytes",ffn_sink.bytes_written);
    boolean(ffn_report,"complete",ffn_sink.sealed&&!ffn_sink.failed&&ffn_sink.records==LIE_QUAL_FFN_COUNT);
    number(ffn_report,"down_source",ffn_sink.down_source);
    boolean(ffn_report,"anchor_complete",ffn_sink.anchor.sealed&&!ffn_sink.anchor.failed);
    boolean(ffn_report,"pending_copy",ffn_sink.pending||ffn_sink.anchor.pending);boolean(ffn_report,"retired",ffn_retired);
    json_object_object_add(report,"hc_ffn",ffn_report);
    if(!ffn_retired||ffn_sink.failed||!ffn_sink.sealed)ok=false;
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
    gdn_output=NULL;lie_qual_go_wrap_bind(NULL);
    go_retired=lie_qual_go_retire(&go_sink);
    json_object *go_report=json_object_new_object();
    number(go_report,"records",go_sink.records);number(go_report,"bytes",go_sink.bytes_written);
    boolean(go_report,"complete",go_sink.sealed&&!go_sink.failed&&go_sink.records==LIE_QUAL_GO_COUNT);
    boolean(go_report,"pending_copy",go_sink.pending);boolean(go_report,"retired",go_retired);
    json_object_object_add(report,"gdn_output",go_report);
    if(!go_retired||go_sink.failed||!go_sink.sealed)ok=false;
#endif
#ifdef LIE_QUAL_GDN_STATE
    gdn_state=NULL;lie_qual_gdn_wrap_bind(NULL);
    gdn_retired=lie_qual_gdn_retire(&gdn_sink);
    json_object *gdn_report=json_object_new_object();
    number(gdn_report,"records",gdn_sink.records);number(gdn_report,"bytes",gdn_sink.bytes_written);
    boolean(gdn_report,"complete",gdn_sink.sealed&&!gdn_sink.failed&&gdn_sink.records==LIE_QUAL_GDN_ROLES);
    boolean(gdn_report,"pending_copy",gdn_sink.pending);boolean(gdn_report,"retired",gdn_retired);
    json_object_object_add(report,"gdn_state",gdn_report);
    if(!gdn_retired||gdn_sink.failed||!gdn_sink.sealed)ok=false;
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
    ssm_projection=NULL;lie_qual_ssm_wrap_bind(NULL);
    ssm_retired=lie_qual_ssm_retire(&ssm_sink);
    json_object *ssm_report=json_object_new_object();
    number(ssm_report,"records",ssm_sink.records);number(ssm_report,"bytes",ssm_sink.bytes_written);
    number(ssm_report,"physical_position",2047);
    boolean(ssm_report,"complete",ssm_sink.sealed&&!ssm_sink.failed&&ssm_sink.records==LIE_QUAL_SSM_ROLES);
    boolean(ssm_report,"pending_copy",ssm_sink.pending);boolean(ssm_report,"retired",ssm_retired);
    json_object_object_add(report,"ssm_projection",ssm_report);
    if(!ssm_retired||ssm_sink.failed||!ssm_sink.sealed)ok=false;
#endif
#ifdef LIE_QUAL_HC_PRECISION
    hc_precision=NULL;lie_qual_hcp_bind(NULL);
    precision_retired=lie_qual_hcp_retire(&precision_sink);
    if(!precision_retired)ok=false;
    json_object *precision_report=json_object_new_object();
    boolean(precision_report,"fixture",precision_sink.fixture);
    boolean(precision_report,"negative_control",precision_sink.negative);
    boolean(precision_report,"complete",precision_sink.complete);
    boolean(precision_report,"native_activation_bits_equal",precision_sink.verified);
    boolean(precision_report,"retired",precision_retired);
    boolean(precision_report,"failed",precision_sink.failed);
    number(precision_report,"source",precision_sink.source);
    json_object_object_add(report,"hc_precision",precision_report);
    if(precision_sink.failed||!precision_sink.complete||!precision_sink.verified)ok=false;
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
    layer0_trace=NULL;lie_qual_layer0_wrap_bind(NULL);
    if(!lie_qual_layer0_wrap_retire(&layer0_sink))ok=false;
#endif
#ifdef LIE_QUAL_PREFIX_SUPPORT
    prefix_support=NULL;
    boolean(report,"prefix_support_complete",support_sink.sealed&&!support_sink.failed&&
        support_sink.completed==prefix_count&&json_object_array_length(prefix_support_rows)==prefix_count);
    number(report,"prefix_support_breaker_count",prefix_support_breaker_count);
    number(report,"prefix_support_stop_count",prefix_support_stop_count);
    if(!support_sink.sealed||support_sink.failed)ok=false;
    free(prefix_support_logits);prefix_support_logits=NULL;
    lie_qual_prefix_support_destroy(&support_sink);
#endif
#if defined(LIE_QUAL_ACTIVATION_TRACE) || defined(LIE_QUAL_DECODE_STAGES)
    activation_trace=NULL;
    json_object *trace=json_object_new_object();
    number(trace,"rows",trace_sink.rows);number(trace,"position",trace_sink.geometry.position);
    number(trace,"width",trace_sink.geometry.width);number(trace,"ffn_branches",trace_sink.geometry.ffn_branches);
    boolean(trace,"complete",trace_sink.sealed&&!trace_sink.failed&&trace_sink.rows==96);
    json_object_object_add(report,"activation_trace",trace);
#endif
#ifdef LIE_QUAL_HC_PRECISION
    /* A failed drain retains the live stream and every borrower until process
     * retirement. Never destroy the model beneath unresolved diagnostic work. */
    if(precision_retired) {
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
    if(ssm_retired) {
#endif
#ifdef LIE_QUAL_GDN_STATE
    if(gdn_retired) {
#endif
#ifdef LIE_QUAL_HC_COMBINE
    if(hc_retired) {
#endif
#ifdef LIE_QUAL_MOE_INPUT
#ifdef LIE_QUAL_MOE_ROUTED
    if(mr_retired) {
#endif
    if(mi_retired) {
#endif
#ifdef LIE_QUAL_HC_FFN
    if(ffn_retired) {
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
    if(go_retired) {
#endif
    if(sequence && lie_sequence_close(&sequence,&error)!=LIE_OK) ok=false;
    lie_state_destroy(&state);
    if(model && lie_model_close(&model,&error)!=LIE_OK) ok=false;
#ifdef LIE_QUAL_HC_COMBINE
    }
    if(!lie_qual_hc_destroy(&hc_sink))ok=false;
#endif
#ifdef LIE_QUAL_MOE_INPUT
    }
    if(!lie_qual_mi_destroy(&mi_sink))ok=false;
#ifdef LIE_QUAL_MOE_ROUTED
    }
    if(!lie_qual_mr_destroy(&mr_sink))ok=false;
#endif
#endif
#ifdef LIE_QUAL_HC_FFN
    }
    if(!lie_qual_ffn_destroy(&ffn_sink))ok=false;
#endif
#ifdef LIE_QUAL_GDN_OUTPUT
    }
    if(!lie_qual_go_destroy(&go_sink))ok=false;
#endif
#ifdef LIE_QUAL_GDN_STATE
    }
    if(!lie_qual_gdn_destroy(&gdn_sink))ok=false;
#endif
#ifdef LIE_QUAL_SSM_PROJECTION
    }
    if(!lie_qual_ssm_destroy(&ssm_sink))ok=false;
#endif
#ifdef LIE_QUAL_HC_PRECISION
    }
#endif
#ifdef LIE_QUAL_LAYER0_TRACE
    json_object *layer0=json_object_new_object(),*sources=json_object_new_array();
    number(layer0,"rows",layer0_sink.rows);number(layer0,"physical_position",2047);
    boolean(layer0,"complete",layer0_sink.sealed&&!layer0_sink.failed&&layer0_sink.rows==4);
    boolean(layer0,"pending_copy",layer0_sink.pending);
    for(unsigned i=0;i<LIE_QUAL_L0_COUNT;++i)json_object_array_add(sources,json_object_new_int(layer0_sink.source[i]));
    json_object_object_add(layer0,"source",sources);json_object_object_add(report,"layer0_trace",layer0);
    if(!layer0_sink.sealed||layer0_sink.failed)ok=false;
    if(!lie_qual_layer0_destroy(&layer0_sink))ok=false;
#endif
    boolean(report,"capture_valid",ok); number(report,"completed_arms",completed); boolean(report,"same_geometry_repeats_equal",repeat_equal);
    boolean(report,"interrupted",interrupted!=0); text(report,"provider_error",error.message);
    const char *json=json_object_to_json_string_ext(report,JSON_C_TO_STRING_PRETTY);
    int fd=openat(dir,"capture.json",O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC|O_NOFOLLOW,0600);
    if(fd<0) ok=false; else { if(!write_all(fd,json,strlen(json))) ok=false; if(close(fd)) ok=false; }
    close(dir); json_object_put(report); json_object_put(input); free(prompt); free(prefix);
    free(initial); free(row); free(first); free(single_after); free(forced_frontier); free(warm_tokens);
    for(unsigned i=0;i<3;++i) free(repeat_rows[i]);
    /* No physical tokens, prompts, model text, RNG or provider errors on stdout. */
    printf("{\"capture_valid\":%s,\"completed_arms\":%u,\"quality_qualified\":false,\"performance_qualified\":false}\n",ok?"true":"false",completed);
    return ok?0:1;
}
