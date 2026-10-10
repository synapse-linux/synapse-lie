/* SPDX-License-Identifier: MIT */
/* Single-rank ModelOpt catalogue follows pinned qwen4_exp/cuda/weights.py::load.
 * C17 owns metadata and lifetime; this file reads no tensor payload. */
#include "lie/qwen_modelopt_text_weights.h"
#include "qwen_weight_names.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    lie_qwen_modelopt_ple_view view;
    lie_weight_component *table,*scale,*bias;
    lie_qwen_ngram *ngram;
} ple_owner;
struct lie_qwen_modelopt_text_weights {
    const lie_weight_index *index;
    lie_qwen_mlx_config config;
    lie_qwen_modelopt_global_view global;
    lie_qwen_modelopt_layer_view *layer;
    lie_qwen_modelopt_moe_weights **moe;
    ple_owner *ple;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int join(char *dst,size_t cap,const char *stem,const char *suffix) {
    int n=snprintf(dst,cap,"%s%s",stem,suffix);
    return n>=0 && (size_t)n<cap && (size_t)n<=LIE_WEIGHT_NAME_LIMIT;
}
static lie_status component(const lie_weight_index *idx,const char *key,lie_weight_component *out,lie_error *e) {
    size_t i=lie_weight_index_find(idx,key);
    if(i==SIZE_MAX)return fail(e,LIE_INVALID,"Missing ModelOpt text tensor");
    return lie_weight_index_component(idx,i,out,e);
}
static lie_status suffixed(const lie_weight_index *idx,const char *stem,const char *suffix,
                           lie_weight_component *out,lie_error *e) {
    char key[LIE_WEIGHT_NAME_LIMIT+1];
    if(!join(key,sizeof(key),stem,suffix))return fail(e,LIE_INVALID,"ModelOpt text tensor name too long");
    return component(idx,key,out,e);
}
static lie_status raw_linear(const lie_weight_index *idx,const char *stem,
                             lie_weight_component *out,lie_error *e) {
    lie_status st=suffixed(idx,stem,".weight",out,e);if(st!=LIE_OK)return st;
    if(out->info->rank!=2 || !out->info->shape[0] || !out->info->shape[1])
        return fail(e,LIE_INVALID,"Expected rank-2 ModelOpt raw linear");
    return LIE_OK;
}
static lie_status hc(const lie_weight_index *idx,const char *stem,uint32_t inject,
                     lie_qwen_modelopt_hc_view *out,lie_error *e) {
    lie_qwen_modelopt_hc_view h={.has_inject=inject};
    char name[LIE_WEIGHT_NAME_LIMIT+1];lie_status st;
    if(!join(name,sizeof(name),stem,".input_mix_weight_down"))goto bad_name;
    st=raw_linear(idx,name,&h.down,e);if(st!=LIE_OK)return st;
    if(inject) {
        if(!join(name,sizeof(name),stem,".block_inject_weight"))goto bad_name;
        st=raw_linear(idx,name,&h.inject,e);if(st!=LIE_OK)return st;
        if(h.inject.info->shape[1]!=h.down.info->shape[1])
            return fail(e,LIE_INVALID,"ModelOpt HC stacked inputs differ in width");
    }
    if(!join(name,sizeof(name),stem,".input_mix_weight_up"))goto bad_name;
    st=raw_linear(idx,name,&h.up,e);if(st!=LIE_OK)return st;
    st=suffixed(idx,stem,".hc_norm.weight",&h.norm,e);if(st!=LIE_OK)return st;
    *out=h;return LIE_OK;
bad_name:return fail(e,LIE_INVALID,"ModelOpt HC tensor name too long");
}
static lie_status branch(const lie_weight_index *idx,const char *stem,uint32_t kind,
                         lie_qwen_modelopt_branch_view *out,lie_error *e) {
    const char *gdn[]={".in_proj_qkv",".in_proj_z",".in_proj_b",".in_proj_a"};
    const char *attn[]={".q_proj",".k_proj",".v_proj",".indexer.index_qk_proj"};
    const char *gdn_param[]={".conv1d.weight",".A_log",".dt_bias",".norm.weight"};
    const char *attn_param[]={".q_norm.weight",".k_norm.weight",
                              ".indexer.q_layernorm.weight",".indexer.k_layernorm.weight"};
    const char *const *pieces=kind==LIE_QWEN_LINEAR?gdn:attn;
    const char *const *params=kind==LIE_QWEN_LINEAR?gdn_param:attn_param;
    char key[5][LIE_WEIGHT_NAME_LIMIT+1];const char *parts[4];
    lie_qwen_modelopt_branch_view b={0};
    for(uint32_t i=0;i<4;++i) {
        if(!join(key[i],sizeof(key[i]),stem,pieces[i]))return fail(e,LIE_INVALID,"ModelOpt branch name too long");
        parts[i]=key[i];
    }
    lie_status st=lie_qwen_dense_face_bind(idx,parts,4,&b.input,e);if(st!=LIE_OK)return st;
    const char *output=kind==LIE_QWEN_LINEAR?".out_proj":".o_proj";
    if(!join(key[4],sizeof(key[4]),stem,output))return fail(e,LIE_INVALID,"ModelOpt branch output name too long");
    const char *only[]={key[4]};
    st=lie_qwen_dense_face_bind(idx,only,1,&b.output,e);if(st!=LIE_OK)return st;
    for(uint32_t i=0;i<4;++i) {
        st=suffixed(idx,stem,params[i],&b.parameter[i],e);if(st!=LIE_OK)return st;
    }
    *out=b;return LIE_OK;
}
static int one_value(const lie_weight_info *i) {
    if(!i)return 0;
    for(uint32_t d=0;d<i->rank;++d)if(i->shape[d]!=1)return 0;
    return 1;
}
static lie_status table(ple_owner *owner,const lie_weight_index *idx,const lie_qwen_mlx_config *c,
                        const char *stem,const lie_qwen_ngram_info *ng,lie_error *e) {
    lie_qwen_modelopt_ple_view *v=&owner->view;
    v->shards=c->ngram_shards;
    owner->table=calloc(v->shards,sizeof(*owner->table));
    owner->scale=calloc(v->shards,sizeof(*owner->scale));
    owner->bias=calloc(v->shards,sizeof(*owner->bias));
    if(!owner->table || !owner->scale || !owner->bias)
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt n-gram shard catalogue");
    v->table=owner->table;v->scale=owner->scale;v->bias=owner->bias;
    char base[LIE_WEIGHT_NAME_LIMIT+1],key[LIE_WEIGHT_NAME_LIMIT+1];
    if(!join(base,sizeof(base),stem,".ple_embedding.ngram_embedding"))
        return fail(e,LIE_INVALID,"ModelOpt n-gram name too long");
    for(uint32_t shard=0;shard<v->shards;++shard) {
        int n=snprintf(key,sizeof(key),"%s.shard_%u.weight",base,shard);
        if(n<0 || (size_t)n>=sizeof(key))return fail(e,LIE_INVALID,"ModelOpt n-gram shard name too long");
        char selected[LIE_WEIGHT_NAME_LIMIT+1];
        if(lie_weight_index_find(idx,key)!=SIZE_MAX)n=snprintf(selected,sizeof(selected),"%s.shard_%u",base,shard);
        else n=snprintf(selected,sizeof(selected),"%s.shards.%u",base,shard);
        if(n<0 || (size_t)n>=sizeof(selected))return fail(e,LIE_INVALID,"ModelOpt n-gram shard name too long");
        lie_status st=suffixed(idx,selected,".weight",&owner->table[shard],e);if(st!=LIE_OK)return st;
        const lie_weight_info *w=owner->table[shard].info;
        if(w->rank!=2 || !w->shape[0] || w->shape[0]>UINT32_MAX)
            return fail(e,LIE_INVALID,"Invalid ModelOpt n-gram shard rank or rows");
        if(v->rows>UINT64_MAX-w->shape[0])return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt n-gram row count overflows");
        v->rows+=w->shape[0];
        if(!join(key,sizeof(key),selected,".scales"))return fail(e,LIE_INVALID,"ModelOpt n-gram scale name too long");
        size_t si=lie_weight_index_find(idx,key);lie_weight_component candidate={0};
        if(si!=SIZE_MAX) {st=lie_weight_index_component(idx,si,&candidate,e);if(st!=LIE_OK)return st;}
        int affine=candidate.info && candidate.tensor.file==owner->table[shard].tensor.file;
        if(!join(key,sizeof(key),selected,".weight_scale"))return fail(e,LIE_INVALID,"ModelOpt n-gram scale name too long");
        si=lie_weight_index_find(idx,key);candidate=(lie_weight_component){0};
        if(si!=SIZE_MAX) {st=lie_weight_index_component(idx,si,&candidate,e);if(st!=LIE_OK)return st;}
        int block=candidate.info && candidate.tensor.file==owner->table[shard].tensor.file;
        uint32_t kind=affine?LIE_QWEN_PLE_AFFINE4:w->dtype==LIE_WEIGHT_F8_E4M3?LIE_QWEN_PLE_FP8:
                      block?LIE_QWEN_PLE_NVFP4:LIE_QWEN_PLE_BF16;
        if(shard && kind!=v->kind)return fail(e,LIE_INVALID,"ModelOpt n-gram shards mix formats");
        v->kind=kind;
        uint64_t width=kind==LIE_QWEN_PLE_AFFINE4?ng->head_dim/8:
                       kind==LIE_QWEN_PLE_NVFP4?ng->head_dim/2:ng->head_dim;
        lie_weight_dtype dtype=kind==LIE_QWEN_PLE_AFFINE4?LIE_WEIGHT_U32:
                               kind==LIE_QWEN_PLE_FP8?LIE_WEIGHT_F8_E4M3:
                               kind==LIE_QWEN_PLE_NVFP4?LIE_WEIGHT_U8:LIE_WEIGHT_BF16;
        if(w->dtype!=dtype || w->shape[1]!=width)return fail(e,LIE_INVALID,"ModelOpt n-gram shard width or dtype differs");
        if(kind==LIE_QWEN_PLE_AFFINE4) {
            st=suffixed(idx,selected,".scales",&owner->scale[shard],e);if(st!=LIE_OK)return st;
            st=suffixed(idx,selected,".biases",&owner->bias[shard],e);if(st!=LIE_OK)return st;
            if(owner->scale[shard].tensor.file!=owner->table[shard].tensor.file ||
               owner->bias[shard].tensor.file!=owner->table[shard].tensor.file)
                return fail(e,LIE_INVALID,"ModelOpt affine n-gram components must share one shard file");
            const lie_weight_info *s=owner->scale[shard].info,*b=owner->bias[shard].info;
            if(s->dtype!=LIE_WEIGHT_BF16 || b->dtype!=LIE_WEIGHT_BF16 || s->rank!=2 || b->rank!=2 ||
               s->shape[0]!=w->shape[0] || b->shape[0]!=w->shape[0] ||
               s->shape[1]!=ng->head_dim/32 || b->shape[1]!=ng->head_dim/32)
                return fail(e,LIE_INVALID,"Invalid ModelOpt affine n-gram scales/biases");
        } else if(kind==LIE_QWEN_PLE_NVFP4) {
            st=suffixed(idx,selected,".weight_scale",&owner->scale[shard],e);if(st!=LIE_OK)return st;
            if(owner->scale[shard].tensor.file!=owner->table[shard].tensor.file)
                return fail(e,LIE_INVALID,"ModelOpt NVFP4 n-gram scales must share the weight file");
            const lie_weight_info *s=owner->scale[shard].info;
            if(s->dtype!=LIE_WEIGHT_F8_E4M3 || s->rank!=2 || s->shape[0]!=w->shape[0] ||
               s->shape[1]!=ng->head_dim/16)
                return fail(e,LIE_INVALID,"Invalid ModelOpt NVFP4 n-gram block scales");
        }
    }
    if(v->rows!=ng->rows)return fail(e,LIE_INVALID,"ModelOpt n-gram rows differ from derived geometry");
    if(v->kind==LIE_QWEN_PLE_FP8) {
        if(!join(key,sizeof(key),base,".weight_scale"))return fail(e,LIE_INVALID,"ModelOpt FP8 table scale name too long");
        lie_status st=component(idx,key,&v->table_scale,e);if(st!=LIE_OK)return st;
        if(!one_value(v->table_scale.info))return fail(e,LIE_INVALID,"ModelOpt FP8 table scale must be scalar");
    }
    if(v->kind==LIE_QWEN_PLE_NVFP4) {
        if(!join(key,sizeof(key),base,".weight_scale_2"))return fail(e,LIE_INVALID,"ModelOpt table scale name too long");
        lie_status st=component(idx,key,&v->table_scale_2,e);if(st!=LIE_OK)return st;
        if(!one_value(v->table_scale_2.info))return fail(e,LIE_INVALID,"ModelOpt NVFP4 table scale must be scalar");
    }
    return LIE_OK;
}
static lie_status ple(ple_owner *owner,const lie_weight_index *idx,const lie_qwen_mlx_config *c,
                      uint32_t ordinal,const char *stem,lie_error *e) {
    lie_qwen_modelopt_ple_view *v=&owner->view;
    lie_status st=lie_qwen_ngram_create(c,ordinal,&owner->ngram,e);if(st!=LIE_OK)return st;
    v->ngram=owner->ngram;lie_qwen_ngram_info ng;
    st=lie_qwen_ngram_get_info(owner->ngram,&ng,e);if(st!=LIE_OK)return st;
    char key[LIE_WEIGHT_NAME_LIMIT+1];
    const char *linears[]={".key_proj",".value_proj"};
    lie_weight_component *views[]={&v->key,&v->value};
    for(uint32_t i=0;i<2;++i) {
        if(!join(key,sizeof(key),stem,linears[i]))return fail(e,LIE_INVALID,"ModelOpt PLE projection name too long");
        st=raw_linear(idx,key,views[i],e);if(st!=LIE_OK)return st;
        uint64_t rows=i?c->hidden:(uint64_t)c->hidden*c->hc_streams;
        if(views[i]->info->shape[0]!=rows || views[i]->info->shape[1]!=c->ple_dim)
            return fail(e,LIE_INVALID,"ModelOpt PLE projection shape differs from config");
    }
    const char *params[]={".norm_key.weight",".norm_query.weight",".norm_conv.weight",".conv1d.weight"};
    for(uint32_t i=0;i<4;++i) {
        st=suffixed(idx,stem,params[i],&v->parameter[i],e);if(st!=LIE_OK)return st;
    }
    const char *constants[]={".ple_embedding.layer_multipliers",".ple_embedding.ngram_heads_offsets",
                             ".ple_embedding.ngram_heads_vocab_sizes"};
    for(uint32_t i=0;i<3;++i) {
        st=suffixed(idx,stem,constants[i],&v->constant[i],e);if(st!=LIE_OK)return st;
        const lie_weight_info *t=v->constant[i].info;
        if(t->dtype!=LIE_WEIGHT_I64 || t->rank!=1 || t->shape[0]!=(i?ng.heads:ng.n))
            return fail(e,LIE_INVALID,"Invalid ModelOpt PLE hash constants");
    }
    return table(owner,idx,c,stem,&ng,e);
}
void lie_qwen_modelopt_text_weights_close(lie_qwen_modelopt_text_weights **out) {
    if(!out || !*out)return;
    lie_qwen_modelopt_text_weights *w=*out;
    if(w->moe)for(uint32_t i=0;i<w->config.layers;++i)lie_qwen_modelopt_moe_weights_close(&w->moe[i]);
    if(w->ple)for(uint32_t i=0;i<w->config.ple_count;++i) {
        ple_owner *p=&w->ple[i];
        free(p->table);free(p->scale);free(p->bias);lie_qwen_ngram_destroy(&p->ngram);
    }
    free(w->ple);free(w->moe);free(w->layer);free(w);*out=NULL;
}
lie_status lie_qwen_modelopt_text_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,
                                                lie_qwen_modelopt_text_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || c->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !c->layers || c->layers>LIE_QWEN_MLX_LAYERS || c->ple_count>LIE_QWEN_MLX_PLE_LAYERS)
        return fail(e,LIE_INVALID,"Invalid ModelOpt text catalogue request");
    lie_qwen_modelopt_text_weights *w=calloc(1,sizeof(*w));
    if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt text catalogue");
    w->index=idx;w->config=*c;
    w->layer=calloc(c->layers,sizeof(*w->layer));
    w->moe=calloc(c->layers,sizeof(*w->moe));
    w->ple=calloc(c->ple_count?c->ple_count:1,sizeof(*w->ple));
    if(!w->layer || !w->moe || !w->ple) {
        lie_qwen_modelopt_text_weights_close(&w);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt layer catalogue");
    }
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    char stem[LIE_WEIGHT_NAME_LIMIT+1],key[LIE_WEIGHT_NAME_LIMIT+1];lie_status st;
    if(!join(stem,sizeof(stem),names.model,"embed_tokens"))goto bad_name;
    st=raw_linear(idx,stem,&w->global.embedding,e);if(st!=LIE_OK)goto error;
    if(w->global.embedding.info->shape[0]!=c->vocab || w->global.embedding.info->shape[1]!=c->hidden) {
        st=fail(e,LIE_INVALID,"ModelOpt embedding shape differs from config");goto error;
    }
    if(!join(stem,sizeof(stem),names.outer,"lm_head"))goto bad_name;
    /* ModelOpt load() selects an FP8 block head only when weight_scale_inv is
     * present; otherwise weight_bf16() applies _plain's BF16/F16/F32 cast. */
    if(!join(key,sizeof(key),stem,".weight_scale_inv"))goto bad_name;
    w->global.head_block_fp8=lie_weight_index_find(idx,key)!=SIZE_MAX;
    if(w->global.head_block_fp8) {
        st=lie_qwen_dense_weight_bind(idx,stem,&w->global.head,e);if(st!=LIE_OK)goto error;
        if(w->global.head.kind!=LIE_QWEN_DENSE_FP8_BLOCK) {
            st=fail(e,LIE_INVALID,"ModelOpt FP8 block head metadata requires an E4M3 block face");goto error;
        }
    } else {
        st=raw_linear(idx,stem,&w->global.head.weight,e);if(st!=LIE_OK)goto error;
        lie_weight_dtype dtype=w->global.head.weight.info->dtype;
        if(dtype!=LIE_WEIGHT_BF16 && dtype!=LIE_WEIGHT_F16 && dtype!=LIE_WEIGHT_F32) {
            st=fail(e,LIE_UNSUPPORTED,"ModelOpt head without block scales requires BF16/F16/F32");goto error;
        }
        w->global.head.kind=LIE_QWEN_DENSE_PLAIN;
        w->global.head.rows=(uint32_t)w->global.head.weight.info->shape[0];
        w->global.head.columns=(uint32_t)w->global.head.weight.info->shape[1];
    }
    if(w->global.head.rows!=c->vocab || w->global.head.columns!=c->hidden) {
        st=fail(e,LIE_INVALID,"ModelOpt head shape differs from config");goto error;
    }
    for(uint32_t i=0;i<c->layers;++i) {
        lie_qwen_modelopt_layer_view *l=&w->layer[i];
        l->kind=c->layer_types[i];l->ple_ordinal=UINT32_MAX;
        if(l->kind!=LIE_QWEN_LINEAR && l->kind!=LIE_QWEN_ATTENTION) {
            st=fail(e,LIE_INVALID,"Invalid ModelOpt decoder layer kind");goto error;
        }
        int n=snprintf(stem,sizeof(stem),"%slayers.%u",names.model,i);
        if(n<0 || (size_t)n>=sizeof(stem))goto bad_name;
        if(!join(key,sizeof(key),stem,".attn_hyper_connection"))goto bad_name;
        st=hc(idx,key,1,&l->hc[0],e);if(st!=LIE_OK)goto error;
        if(!join(key,sizeof(key),stem,".mlp_hyper_connection"))goto bad_name;
        st=hc(idx,key,1,&l->hc[1],e);if(st!=LIE_OK)goto error;
        if(!join(key,sizeof(key),stem,l->kind==LIE_QWEN_LINEAR?".linear_attn":".self_attn"))goto bad_name;
        st=branch(idx,key,l->kind,&l->branch,e);if(st!=LIE_OK)goto error;
        if(!join(key,sizeof(key),stem,".mlp"))goto bad_name;
        st=lie_qwen_modelopt_moe_weights_open(idx,c,key,&w->moe[i],e);if(st!=LIE_OK)goto error;
        l->moe=w->moe[i];
    }
    for(uint32_t i=0;i<c->ple_count;++i) {
        if(c->ple_layers[i]>=c->layers || (i && c->ple_layers[i]<=c->ple_layers[i-1])) {
            st=fail(e,LIE_INVALID,"ModelOpt PLE layers must be sorted and unique");goto error;
        }
        uint32_t layer=c->ple_layers[i];
        int n=snprintf(stem,sizeof(stem),"%slayers.%u.ple",names.model,layer);
        if(n<0 || (size_t)n>=sizeof(stem))goto bad_name;
        st=ple(&w->ple[i],idx,c,i,stem,e);if(st!=LIE_OK)goto error;
        w->layer[layer].ple_ordinal=i;
    }
    if(!join(stem,sizeof(stem),names.model,"hyper_connection_mixer"))goto bad_name;
    st=hc(idx,stem,0,&w->global.mixer,e);if(st!=LIE_OK)goto error;
    *out=w;return LIE_OK;
bad_name:st=fail(e,LIE_INVALID,"ModelOpt text tensor name too long");
error:lie_qwen_modelopt_text_weights_close(&w);return st;
}
const lie_qwen_mlx_config *lie_qwen_modelopt_text_weights_config(const lie_qwen_modelopt_text_weights *w) {
    return w?&w->config:NULL;
}
const lie_weight_index *lie_qwen_modelopt_text_weights_index(const lie_qwen_modelopt_text_weights *w) {
    return w?w->index:NULL;
}
const lie_qwen_modelopt_global_view *lie_qwen_modelopt_text_weights_global(const lie_qwen_modelopt_text_weights *w) {
    return w?&w->global:NULL;
}
const lie_qwen_modelopt_layer_view *lie_qwen_modelopt_text_weights_layer(const lie_qwen_modelopt_text_weights *w,uint32_t i) {
    return w && i<w->config.layers?&w->layer[i]:NULL;
}
const lie_qwen_modelopt_ple_view *lie_qwen_modelopt_text_weights_ple(const lie_qwen_modelopt_text_weights *w,uint32_t i) {
    return w && i<w->config.ple_count?&w->ple[i].view:NULL;
}
