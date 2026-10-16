/* SPDX-License-Identifier: MIT */
#include "lie/glm53.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum group { GLOBAL, HC, COMMON, KDA, DSA, DENSE, MOE, MTP };
typedef struct {
    const char *name;
    enum group group;
    uint32_t type, rank;
    uint64_t ne[3];
} role_spec;
static const role_spec roles[] = {
#define GLM_ROLE(id, name, group, type, rank, a, b, c) {name, group, type, rank, {a,b,c}},
#include "lie/glm53_roles.def"
#undef GLM_ROLE
};
struct lie_glm53_model {
    lie_gguf_catalog *catalog;
    lie_glm53_info info;
    const lie_gguf_tensor *globals[LIE_GLM53_ROLE_COUNT];
    const lie_gguf_tensor *layers[LIE_GLM53_LAYERS][LIE_GLM53_ROLE_COUNT];
};
static lie_status invalid(lie_error *error, const char *name) {
    if (error) snprintf(error->message, sizeof(error->message), "Unsupported GLM5.3 contract: %.190s", name);
    return LIE_UNSUPPORTED;
}
static int get_uint(const lie_gguf_catalog *c, const char *key, uint32_t *out) {
    lie_gguf_value v;
    uint64_t n;
    if (!lie_gguf_metadata(c, key, &v) || !lie_gguf_unsigned(&v, &n) || n > UINT32_MAX) return 0;
    *out = (uint32_t)n;
    return 1;
}
static int get_string(const lie_gguf_catalog *c, const char *key, const char *s) {
    lie_gguf_value v;
    return lie_gguf_metadata(c, key, &v) && lie_gguf_string_equal(&v, s);
}
static int kda(uint32_t layer) { return layer < LIE_GLM53_TRUNK && layer % 4 != 3; }
static lie_status config(const lie_gguf_catalog *c, lie_glm53_info *info, lie_error *error) {
    static const struct { const char *key; uint32_t value; } exact[] = {
        {"block_count",46}, {"trunk_block_count",45}, {"nextn_predict_layers",1},
        {"context_length",1048576}, {"embedding_length",4096}, {"vocab_size",154880},
        {"feed_forward_length",12288}, {"expert_feed_forward_length",2048},
        {"expert_count",288}, {"expert_used_count",8}, {"expert_shared_count",1},
        {"leading_dense_block_count",3}, {"attention.head_count",64},
        {"attention.key_length",256}, {"attention.value_length",256},
        {"attention.q_lora_rank",1536}, {"attention.kv_lora_rank",512},
        {"attention.rope_dimension_count",0}, {"attention.indexer.head_count",32},
        {"attention.indexer.key_length",128}, {"attention.indexer.top_k",2048},
        {"attention.indexer.pool_size",4}, {"linear_attention.head_count",64},
        {"linear_attention.head_dimension",128}, {"linear_attention.conv_kernel",4},
        {"hyper_connection.count",4}, {"hyper_connection.sinkhorn_iterations",20}
    };
    if (!get_string(c,"general.architecture","glm5-next")) return invalid(error,"general.architecture");
    for (size_t i = 0; i < sizeof(exact)/sizeof(*exact); ++i) {
        char key[128];
        snprintf(key,sizeof(key),"glm5-next.%s",exact[i].key);
        uint32_t n;
        if (!get_uint(c,key,&n) || n != exact[i].value) return invalid(error,key);
    }
    struct { const char *key; float value; float *out; } floats[] = {
        {"attention.layer_norm_rms_epsilon",1e-5f,&info->rms_epsilon},
        {"hyper_connection.epsilon",1e-6f,&info->hc_epsilon},
        {"expert_weights_scale",2.5f,&info->routed_scale},
        {"swiglu_limit",10.0f,&info->swiglu_limit},
        {"linear_attention.gate_lower_bound",-5.0f,&info->kda_gate_lower_bound}
    };
    for (size_t i = 0; i < sizeof(floats)/sizeof(*floats); ++i) {
        char key[128];
        snprintf(key,sizeof(key),"glm5-next.%s",floats[i].key);
        lie_gguf_value v;
        double x;
        if (!lie_gguf_metadata(c,key,&v) || v.type != 6 || !lie_gguf_float(&v,&x) || x != (double)floats[i].value)
            return invalid(error,key);
        *floats[i].out = (float)x;
    }
    lie_gguf_value v;
    if (!lie_gguf_metadata(c,"glm5-next.expert_weights_norm",&v) || v.type != 7 || v.bytes != 1 || v.data[0] != 1)
        return invalid(error,"expert_weights_norm");
    if (!lie_gguf_metadata(c,"glm5-next.layer_types",&v) || v.type != 9 ||
        (v.element_type != 4 && v.element_type != 5) || v.count != 46 || v.bytes != 46*4)
        return invalid(error,"layer_types");
    for (uint32_t i = 0; i < 46; ++i) {
        const unsigned char *p = v.data+i*4;
        if (p[0] != (kda(i) ? 0 : 1) || p[1] || p[2] || p[3]) return invalid(error,"layer_types order");
    }
    if (!get_string(c,"tokenizer.ggml.model","gpt2") || !get_string(c,"tokenizer.ggml.pre","glm4"))
        return invalid(error,"glm4 tokenizer");
    if (!lie_gguf_metadata(c,"tokenizer.ggml.tokens",&v) || v.type != 9 || v.element_type != 8 || v.count != 154880)
        return invalid(error,"tokenizer.ggml.tokens");
    if (!lie_gguf_metadata(c,"tokenizer.ggml.token_type",&v) || v.type != 9 || v.element_type != 5 || v.count != 154880)
        return invalid(error,"tokenizer.ggml.token_type");
    if (!lie_gguf_metadata(c,"tokenizer.ggml.merges",&v) || v.type != 9 || v.element_type != 8 || !v.count)
        return invalid(error,"tokenizer.ggml.merges");
    if (!lie_gguf_metadata(c,"tokenizer.chat_template",&v) || v.type != 8 || !v.bytes)
        return invalid(error,"tokenizer.chat_template");
    const char *ids[] = {"bos_token_id","padding_token_id","eos_token_id","eot_token_id","eom_token_id"};
    uint32_t *outputs[] = {&info->bos,&info->padding,&info->stop[0],&info->stop[1],&info->stop[2]};
    for (size_t i = 0; i < sizeof(ids)/sizeof(*ids); ++i) {
        char key[80];
        snprintf(key,sizeof(key),"tokenizer.ggml.%s",ids[i]);
        if (!get_uint(c,key,outputs[i]) || *outputs[i] >= 154880) return invalid(error,key);
    }
    if (info->stop[0] == info->stop[1] || info->stop[0] == info->stop[2] || info->stop[1] == info->stop[2])
        return invalid(error,"distinct stop tokens");
    info->contract = LIE_GLM53_CONTRACT;
    info->layers = 46; info->trunk_layers = 45; info->mtp_layers = 1;
    info->kda_layers = 34; info->dsa_layers = 11;
    info->context_tokens = 1048576; info->hidden = 4096; info->vocab = 154880;
    info->experts = 288; info->selected_experts = 8;
    return LIE_OK;
}
static int required(enum group group, uint32_t layer) {
    if (layer == LIE_GLM53_GLOBAL_LAYER) return group == GLOBAL;
    switch (group) {
    case GLOBAL: return 0;
    case COMMON: return 1;
    case HC: return layer < 45;
    case KDA: return kda(layer);
    case DSA: return !kda(layer);
    case DENSE: return layer < 3;
    case MOE: return layer >= 3;
    case MTP: return layer == 45;
    }
    return 0;
}
lie_status lie_glm53_model_admit(lie_gguf_catalog **catalog, lie_glm53_model **out, lie_error *error) {
    if (!out) return invalid(error,"missing model output");
    *out = NULL;
    if (!catalog || !*catalog) return invalid(error,"missing catalog");
    lie_glm53_model *m = calloc(1,sizeof(*m));
    if (!m) { if (error) snprintf(error->message,sizeof(error->message),"Cannot allocate GLM binder"); return LIE_RESOURCE_LIMIT; }
    lie_status status = config(*catalog,&m->info,error);
    uint32_t bound = 0;
    for (uint32_t slot = 0; status == LIE_OK && slot <= 46; ++slot) {
        uint32_t layer = slot == 46 ? LIE_GLM53_GLOBAL_LAYER : slot;
        for (uint32_t role = 0; role < LIE_GLM53_ROLE_COUNT; ++role) {
            const role_spec *s = &roles[role];
            if (!required(s->group,layer)) continue;
            char key[128];
            if (layer == LIE_GLM53_GLOBAL_LAYER) snprintf(key,sizeof(key),"%s",s->name);
            else snprintf(key,sizeof(key),"blk.%u.%s",layer,s->name);
            const lie_gguf_tensor *t = lie_gguf_tensor_find(*catalog,key);
            if (!t || t->type != s->type || t->rank != s->rank || memcmp(t->ne,s->ne,sizeof(s->ne))) {
                status = invalid(error,key);
                break;
            }
            if (layer == LIE_GLM53_GLOBAL_LAYER) m->globals[role] = t;
            else m->layers[layer][role] = t;
            ++bound;
            m->info.all_weights_bytes += t->bytes;
            if (layer != 45) m->info.text_weights_bytes += t->bytes;
        }
    }
    if (status == LIE_OK && bound != lie_gguf_catalog_info(*catalog)->tensor_count)
        status = invalid(error,"unexpected/unbound tensor");
    if (status != LIE_OK) { free(m); return status; }
    /* Admission has bound the full trunk and embedded layer-45 tensor sets.
     * These flags describe schema/weight availability only, never execution. */
    m->info.ar_ready = 1;
    m->info.mtp_ready = 1;
    m->catalog = *catalog;
    *catalog = NULL;
    *out = m;
    return LIE_OK;
}
lie_status lie_glm53_model_close_checked(lie_glm53_model **p,lie_error *error) {
    if (!p || !*p) return LIE_OK;
    lie_glm53_model *m = *p;
    lie_status status=lie_gguf_catalog_close_checked(&m->catalog,error);
    if(status!=LIE_OK)return status;
    free(m);*p=NULL;return LIE_OK;
}
void lie_glm53_model_close(lie_glm53_model **p) {
    if(lie_glm53_model_close_checked(p,NULL)!=LIE_OK)abort();
}
const lie_glm53_info *lie_glm53_model_info(const lie_glm53_model *m) { return m ? &m->info : NULL; }
const lie_gguf_catalog *lie_glm53_model_catalog(const lie_glm53_model *m) { return m ? m->catalog : NULL; }
const lie_gguf_tensor *lie_glm53_weight(const lie_glm53_model *m, uint32_t layer, lie_glm53_role role) {
    if (!m || (unsigned)role >= LIE_GLM53_ROLE_COUNT) return NULL;
    if (layer == LIE_GLM53_GLOBAL_LAYER) return m->globals[role];
    return layer < 46 ? m->layers[layer][role] : NULL;
}
int lie_glm53_is_stop(const lie_glm53_model *m, uint32_t token) {
    return m && (token == m->info.stop[0] || token == m->info.stop[1] || token == m->info.stop[2]);
}
lie_status lie_glm53_require_execution(const lie_glm53_model *m, lie_error *error) {
    return invalid(error,m ? "GPU executor is not connected" : "missing model");
}
lie_status lie_glm53_state_plan(const lie_glm53_model *m, uint32_t context,
                              lie_glm53_state_capacity *out, lie_error *error) {
    if (!m || !out || !context || context > m->info.context_tokens) return invalid(error,"context capacity");
    lie_glm53_state_capacity p = {.context_tokens=context,.pooled_capacity=(context+3)/4};
    p.kda_bytes = UINT64_C(34) * (3*3*64*128 + 64*128*128) * 4;
    p.latent_bytes = UINT64_C(11)*context*512*2;
    p.pooled_bytes = UINT64_C(11)*p.pooled_capacity*128*2;
    p.tail_bytes = UINT64_C(11)*2*4*128*4;
    p.token_logits_bytes = ((uint64_t)context*4 + 7)/8*8 + UINT64_C(154880)*4;
    p.total_bytes = p.kda_bytes+p.latent_bytes+p.pooled_bytes+p.tail_bytes+p.token_logits_bytes;
    *out = p;
    return LIE_OK;
}
static int section(lie_state_layout *l, uint32_t role, uint32_t layer,
                   lie_state_dtype dtype, uint32_t rank, const uint64_t *shape) {
    return lie_state_add(l,role,layer,dtype,rank,shape);
}
lie_status lie_glm53_state_describe(const lie_glm53_model *m, uint64_t domain,
                                  uint32_t tokens, uint32_t context, uint32_t chunk,
                                  lie_state_layout *out, lie_error *error) {
    if (!m || !out || !domain || !tokens || tokens > context || !context ||
        context > m->info.context_tokens || !chunk || chunk > context)
        return invalid(error,"state frontier/domain");
    lie_state_layout l = {.abi_version=LIE_STATE_ABI,.representation_version=LIE_GLM53_STATE_REPRESENTATION,
        .token_count=tokens,.context_tokens=context,.prefill_chunk=chunk,.domain=domain,
        .model_data={LIE_GLM53_CONTRACT,45,34,11,tokens/4,tokens%4,512,128}};
    int ok = section(&l,LIE_STATE_TOKENS,0,LIE_STATE_I32,1,(uint64_t[]){tokens}) &&
             section(&l,LIE_STATE_LOGITS,0,LIE_STATE_F32,1,(uint64_t[]){154880});
    for (uint32_t i = 0; ok && i < 45; ++i) {
        if (kda(i)) {
            ok = section(&l,LIE_STATE_CONV,i,LIE_STATE_F32,4,(uint64_t[]){3,3,64,128}) &&
                 section(&l,LIE_STATE_RECURRENT,i,LIE_STATE_F32,3,(uint64_t[]){64,128,128});
        } else {
            ok = section(&l,LIE_GLM53_STATE_LATENT,i,LIE_STATE_F16,2,(uint64_t[]){tokens,512});
            if (ok && tokens >= 4)
                ok = section(&l,LIE_GLM53_STATE_POOL,i,LIE_STATE_F16,2,(uint64_t[]){tokens/4,128});
            if (ok) ok = section(&l,LIE_GLM53_STATE_TAIL,i,LIE_STATE_F32,3,(uint64_t[]){2,4,128});
        }
    }
    uint64_t bytes;
    if (!ok || !lie_state_validate(&l,&bytes)) return invalid(error,"state layout overflow");
    *out = l;
    return LIE_OK;
}
lie_status lie_glm53_state_accept(const lie_glm53_model *m, uint64_t domain,
                               uint32_t context, uint32_t chunk,
                               const lie_state_layout *source, lie_error *error) {
    if (!source) return invalid(error,"missing state");
    lie_state_layout expected;
    lie_status status = lie_glm53_state_describe(m,domain,source->token_count,context,chunk,&expected,error);
    if (status != LIE_OK) return status;
    uint64_t bytes;
    if (!lie_state_validate(source,&bytes) || !lie_state_layout_equal(&expected,source))
        return invalid(error,"foreign or inconsistent state");
    return LIE_OK;
}
