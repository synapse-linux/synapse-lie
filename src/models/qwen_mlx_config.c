/* SPDX-License-Identifier: MIT */
/* Qwen4-exp MLX configuration; pinned format mapping in TENSORFOLD-EXTRACTION.md. */
#include "lie/qwen_mlx.h"
#include "../model_json.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int text(const mj_value *v,const char *s) { return v && v->kind==MJ_STRING && !strcmp(v->text,s); }
static int text_lower(const mj_value *v,const char *lower) {
    if(!v || v->kind!=MJ_STRING)return 0;
    const unsigned char *at=(const unsigned char *)v->text;
    for(;*at && *lower;++at,++lower) {
        unsigned char c=*at;if(c>='A' && c<='Z')c=(unsigned char)(c+('a'-'A'));
        if(c!=(unsigned char)*lower)return 0;
    }
    return !*at && !*lower;
}
static int uint32(const mj_value *v,uint32_t lo,uint32_t hi,uint32_t *out) {
    if (!v || v->kind!=MJ_NUMBER || !v->is_uint || v->integer<lo || v->integer>hi) return 0;
    *out=(uint32_t)v->integer;return 1;
}
static int real(const mj_value *v,double lo,double hi,double *out) {
    if (!v || v->kind!=MJ_NUMBER || v->number<lo || v->number>hi) return 0;
    *out=v->number;return 1;
}
static int boolean(const mj_value *v,unsigned b) { return v && v->kind==MJ_BOOL && v->integer==b; }
static int falsey(const mj_value *v) {
    if(!v || v->kind==MJ_NULL)return 1;
    if(v->kind==MJ_BOOL)return !v->integer;
    if(v->kind==MJ_NUMBER)return v->number==0.0;
    if(v->kind==MJ_STRING)return !v->text[0];
    return !v->count;
}
static int optional_uint(const mj_document *d,const mj_value *object,const char *key,
                         uint32_t fallback,uint32_t lo,uint32_t hi,uint32_t *out) {
    const mj_value *v=mj_member(d,object,key);
    if(!v) {*out=fallback;return 1;}
    return uint32(v,lo,hi,out);
}
static int optional_real(const mj_document *d,const mj_value *object,const char *key,
                         double fallback,double lo,double hi,double *out) {
    const mj_value *v=mj_member(d,object,key);
    if(!v) {*out=fallback;return 1;}
    return real(v,lo,hi,out);
}
static int quant(const mj_document *d,const mj_value *v,lie_qwen_mlx_config *c) {
    if(v && v->kind!=MJ_NULL && v->kind!=MJ_OBJECT)return 0;
    if(v && v->kind==MJ_OBJECT) {
        if(!optional_uint(d,v,"bits",4,4,4,&c->bits) ||
           !optional_uint(d,v,"group_size",32,32,32,&c->group_size))return 0;
        const mj_value *groups=mj_member(d,v,"config_groups");
        const mj_value *group0=mj_member(d,groups,"group_0");
        const mj_value *weights=mj_member(d,group0,"weights");
        if(!optional_uint(d,weights,"group_size",16,1,256,&c->nvfp4_group))return 0;
        const mj_value *method=mj_member(d,v,"quant_method");
        if(!falsey(method) && !text_lower(method,"mlx"))return 0;
    }
    return 1;
}
static int stops(const mj_document *d,const mj_value *v,lie_qwen_mlx_config *c) {
    if (!v || v->kind==MJ_NULL) return 1;
    uint32_t count=v->kind==MJ_ARRAY?v->count:1;
    if (count>LIE_QWEN_MLX_STOP_IDS) return 0;
    for (uint32_t i=0;i<count;++i) {
        uint32_t token;
        if (!uint32(v->kind==MJ_ARRAY?mj_at(d,v,i):v,0,c->vocab-1,&token)) return 0;
        uint32_t n=0;while (n<c->eos_count && c->eos[n]!=token) ++n;
        if (n==c->eos_count) {
            if (n==LIE_QWEN_MLX_STOP_IDS) return 0;
            c->eos[c->eos_count++]=token;
        }
    }
    return 1;
}
/* Config.read uses defaults for the ModelOpt checkpoint's text_config. Keep
 * them separate from the stricter installed MLX schema and never infer an
 * absent context length from the weights. Metadata admission is not serving. */
static lie_status modelopt(const mj_document *d,const mj_document *g,const mj_value *root,
                           const mj_value *t,const mj_value *quantization,
                           lie_qwen_mlx_config *out,lie_error *e) {
    lie_qwen_mlx_config c={0};const char *field="modelopt";const mj_value *v;
#define NEED(x,label) do {if(!(x)){field=label;goto invalid;}} while(0)
#define MU(key,member,lo,hi) NEED(uint32(mj_member(d,t,key),lo,hi,&c.member),key)
#define OU(key,member,value,lo,hi) NEED(optional_uint(d,t,key,value,lo,hi,&c.member),key)
    c.quant_kind=LIE_QWEN_QUANT_MODELOPT;
    NEED(text(mj_member(d,root,"model_type"),"qwen4_exp"),"model_type");
    v=mj_member(d,t,"model_type");
    NEED(!v || text(v,t==root?"qwen4_exp":"qwen4_exp_text"),"text model_type");
    v=mj_member(d,t,"dtype");NEED(!v || text(v,"bfloat16"),"dtype");
    v=mj_member(d,t,"mamba_ssm_dtype");NEED(!v || text(v,"float32"),"mamba_ssm_dtype");
    v=mj_member(d,t,"hidden_act");NEED(!v || text(v,"silu"),"hidden_act");
    v=mj_member(d,t,"output_gate_type");NEED(!v || text(v,"sigmoid"),"output_gate_type");
    v=mj_member(d,t,"attention_bias");NEED(!v || boolean(v,0),"attention_bias");
    v=mj_member(d,t,"tie_word_embeddings");NEED(!v || boolean(v,0),"tie_word_embeddings");
    NEED(optional_uint(d,quantization,"bits",4,4,4,&c.bits),"bits");
    NEED(optional_uint(d,quantization,"group_size",32,1,256,&c.group_size),"group_size");
    const mj_value *groups=mj_member(d,quantization,"config_groups");
    const mj_value *group0=mj_member(d,groups,"group_0");
    const mj_value *weights=mj_member(d,group0,"weights");
    NEED(optional_uint(d,weights,"group_size",16,1,256,&c.nvfp4_group),"NVFP4 weight group_size");
    MU("hidden_size",hidden,32,65536);MU("num_hidden_layers",layers,1,LIE_QWEN_MLX_LAYERS);
    MU("vocab_size",vocab,1,1048576);OU("max_position_embeddings",context,0,1,16777216);
    MU("num_attention_heads",heads,1,512);MU("num_key_value_heads",kv_heads,1,512);
    uint32_t fallback_head=c.hidden/c.heads;
    v=mj_member(d,t,"head_dim");
    NEED(c.hidden%c.heads==0 && (!v || v->kind==MJ_NULL ||
         (v->kind==MJ_NUMBER && v->is_uint && v->integer==0) ||
         uint32(v,2,4096,&c.head_dim)),"head_dim");
    if(!c.head_dim)c.head_dim=fallback_head;
    NEED(real(mj_member(d,t,"rms_norm_eps"),1e-12,0.01,&c.rms_epsilon),"rms_norm_eps");
    MU("linear_num_key_heads",key_heads,1,512);MU("linear_num_value_heads",value_heads,1,512);
    MU("linear_key_head_dim",key_dim,1,4096);MU("linear_value_head_dim",value_dim,1,4096);
    MU("linear_conv_kernel_dim",conv_kernel,1,32);
    MU("num_experts",experts,1,4096);
    NEED(uint32(mj_member(d,t,"num_experts_per_tok"),1,c.experts,&c.top_k),"num_experts_per_tok");
    MU("moe_intermediate_size",moe_width,32,65536);MU("shared_expert_intermediate_size",shared_width,32,65536);
    OU("hc_count",hc_streams,4,1,64);OU("hc_lowrank",hc_lowrank,320,32,65536);
    OU("indexer_n_heads",index_heads,4,1,512);OU("indexer_kv_heads",index_kv_heads,1,1,512);
    OU("indexer_head_dim",index_dim,128,1,4096);OU("indexer_budget",index_budget,2048,1,16777216);
    OU("indexer_compress_ratio",index_ratio,4,1,128);
    v=mj_member(d,t,"ple_embed_dim");
    NEED(!v || v->kind==MJ_NULL || uint32(v,0,65536,&c.ple_dim),"ple_embed_dim");
    if(!v || v->kind==MJ_NULL || !c.ple_dim)c.ple_dim=c.hidden;
    OU("ple_conv_kernel_size",ple_kernel,4,1,32);
    OU("ngram_size",ngram_size,3,2,8);OU("heads_per_ngram",ngram_heads,8,1,64);
    OU("ngram_vocab_size_base",ngram_vocab_base,20000000,1,UINT32_MAX);
    OU("make_ngram_vocab_size_divisible_by",ngram_divisor,128,1,65536);
    OU("split_ngram_parts",ngram_shards,128,1,4096);OU("seed",ngram_seed,1234,0,UINT32_MAX);
    NEED(c.hidden%32==0 && c.hc_lowrank%32==0 && c.ple_dim%32==0 &&
         c.heads%c.kv_heads==0 && c.value_heads%c.key_heads==0 &&
         c.index_heads%c.index_kv_heads==0 && c.index_budget%c.index_ratio==0,"modelopt dimensions");
    v=mj_member(d,t,"layer_types");NEED(v && v->kind==MJ_ARRAY && v->count==c.layers,"layer_types");
    for(uint32_t i=0;i<c.layers;++i) {
        const mj_value *kind=mj_at(d,v,i);
        if(text(kind,"linear_attention"))c.layer_types[i]=LIE_QWEN_LINEAR;
        else if(text(kind,"full_attention"))c.layer_types[i]=LIE_QWEN_ATTENTION;
        else NEED(0,"layer_types entry");
    }
    v=mj_member(d,t,"ple_layer_ids");
    NEED(!v || (v->kind==MJ_ARRAY && v->count<=LIE_QWEN_MLX_LAYERS),"ple_layer_ids");
    unsigned selected[LIE_QWEN_MLX_LAYERS]={0};
    if(v)for(uint32_t i=0;i<v->count;++i) {
        uint32_t layer;NEED(uint32(mj_at(d,v,i),1,c.layers,&layer),"ple_layer_ids entry");
        selected[layer-1]=1; /* original sorted(set(...)) */
    }
    for(uint32_t i=0;i<c.layers;++i)if(selected[i]) {
        NEED(c.ple_count<LIE_QWEN_MLX_PLE_LAYERS,"PLE layer count");
        c.ple_layers[c.ple_count++]=i;
    }
    const mj_value *rope=mj_member(d,t,"rope_parameters");
    NEED(optional_real(d,rope,"rope_theta",10000000.0,1,1e12,&c.rope_theta),"rope_theta");
    double partial=0.25;NEED(optional_real(d,t,"partial_rotary_factor",partial,1e-6,1,&partial),"partial_rotary_factor");
    NEED(optional_real(d,rope,"partial_rotary_factor",partial,1e-6,1,&c.rotary_factor),"rope partial_rotary_factor");
    double rotary=c.head_dim*c.rotary_factor;
    NEED(floor(rotary)==rotary && rotary>=2 && (uint32_t)rotary%2==0,"rotary dimension");
    c.rotary_dim=(uint32_t)rotary;
    c.mrope_interleaved=1;v=mj_member(d,rope,"mrope_interleaved");
    if(v) {NEED(v->kind==MJ_BOOL,"mrope_interleaved");c.mrope_interleaved=(uint32_t)v->integer;}
    const mj_value *sections=mj_member(d,rope,"mrope_section");
    if(sections) {
        NEED(sections->kind==MJ_ARRAY && sections->count==3,"mrope_section");
        for(uint32_t i=0;i<3;++i)NEED(uint32(mj_at(d,sections,i),0,4096,&c.mrope_sections[i]),"mrope_section entry");
    } else {c.mrope_sections[0]=11;c.mrope_sections[1]=11;c.mrope_sections[2]=10;}
    v=mj_member(d,t,"eos_token_id");if(v && v->kind==MJ_ARRAY)v=mj_at(d,v,0);
    if(v)NEED(uint32(v,0,c.vocab-1,&c.ple_eos),"PLE end token");
    v=mj_member(d,root,"eos_token_id");
    NEED(stops(d,v?v:mj_member(d,t,"eos_token_id"),&c),"end tokens");
    if(g)NEED(stops(g,mj_member(g,&g->values[0],"eos_token_id"),&c),"generation end tokens");
    NEED(c.eos_count,"empty end tokens");
    /* TensorFold Config.read does not derive MTP from config; its loader probes
     * mtp.fc_embedding.weight. Keep zero until the separately owned MTP path. */
    *out=c;return LIE_OK;
invalid:
    if(e)snprintf(e->message,sizeof(e->message),"Invalid or unsupported Qwen ModelOpt configuration: %s",field);
    return LIE_INVALID;
#undef NEED
#undef MU
#undef OU
}
lie_status lie_qwen_mlx_config_parse(const void *raw,size_t bytes,const void *generation,size_t gen_bytes,
                                    lie_qwen_mlx_config *out,lie_error *e) {
    if (!out || (!generation && gen_bytes) || (generation && !gen_bytes)) return LIE_INVALID;
    mj_document d={0},g={0};lie_qwen_mlx_config c={0};
    lie_status status=mj_parse(raw,bytes,&d,e);
    if (status!=LIE_OK) return status;
    if (generation && (status=mj_parse(generation,gen_bytes,&g,e))!=LIE_OK) goto done;
    const mj_value *root=&d.values[0],*t=mj_member(&d,root,"text_config"),*v;
    if(!t || t->kind!=MJ_OBJECT || !t->count)t=root;
    const mj_value *quantization=mj_member(&d,root,"quantization");
    const mj_value *quantization_config=mj_member(&d,root,"quantization_config");
    if(falsey(quantization))quantization=quantization_config;
    if(falsey(quantization))quantization=NULL;
    const mj_value *method=mj_member(&d,quantization,"quant_method");
    if(text_lower(method,"modelopt")) {
        status=modelopt(&d,generation?&g:NULL,root,t?t:root,
                        quantization,out,e);
        goto done;
    }
    const char *field="model type";
#define REQUIRE(x,label) do { if (!(x)) { field=label;goto invalid; } } while (0)
#define U(obj,key,member,lo,hi) REQUIRE(uint32(mj_member(&d,obj,key),lo,hi,&c.member),key)
#define OU(obj,key,member,value,lo,hi) REQUIRE(optional_uint(&d,obj,key,value,lo,hi,&c.member),key)
#define R(obj,key,member,lo,hi) REQUIRE(real(mj_member(&d,obj,key),lo,hi,&c.member),key)
#define S(obj,key,expected) REQUIRE(text(mj_member(&d,obj,key),expected),key)
    S(root,"model_type","qwen4_exp");S(t,"model_type","qwen4_exp_text");
    S(t,"dtype","bfloat16");S(t,"mamba_ssm_dtype","float32");S(t,"hidden_act","silu");S(t,"output_gate_type","sigmoid");
    REQUIRE(boolean(mj_member(&d,t,"attention_bias"),0),"attention_bias");
    REQUIRE(boolean(mj_member(&d,t,"tie_word_embeddings"),0),"tie_word_embeddings");
    c.bits=4;c.group_size=32;c.nvfp4_group=16;
    REQUIRE(quant(&d,quantization,&c),"affine4/group32 quantization");
    U(t,"hidden_size",hidden,32,65536);U(t,"num_hidden_layers",layers,1,LIE_QWEN_MLX_LAYERS);
    U(t,"vocab_size",vocab,1,1048576);U(t,"max_position_embeddings",context,1,16777216);
    U(t,"num_attention_heads",heads,1,512);U(t,"num_key_value_heads",kv_heads,1,512);
    v=mj_member(&d,t,"head_dim");
    if(falsey(v))c.head_dim=c.hidden/c.heads;
    else REQUIRE(uint32(v,2,4096,&c.head_dim),"head_dim");
    R(t,"rms_norm_eps",rms_epsilon,1e-12,0.01);
    U(t,"linear_num_key_heads",key_heads,1,512);U(t,"linear_num_value_heads",value_heads,1,512);
    U(t,"linear_key_head_dim",key_dim,1,4096);U(t,"linear_value_head_dim",value_dim,1,4096);U(t,"linear_conv_kernel_dim",conv_kernel,1,32);
    U(t,"num_experts",experts,1,4096);U(t,"num_experts_per_tok",top_k,1,c.experts);
    U(t,"moe_intermediate_size",moe_width,32,65536);U(t,"shared_expert_intermediate_size",shared_width,32,65536);
    OU(t,"hc_count",hc_streams,4,1,64);OU(t,"hc_lowrank",hc_lowrank,320,32,65536);
    OU(t,"indexer_n_heads",index_heads,4,1,512);OU(t,"indexer_kv_heads",index_kv_heads,1,1,512);
    OU(t,"indexer_head_dim",index_dim,128,1,4096);OU(t,"indexer_budget",index_budget,2048,1,c.context);OU(t,"indexer_compress_ratio",index_ratio,4,1,128);
    v=mj_member(&d,t,"ple_embed_dim");
    if(falsey(v))c.ple_dim=c.hidden;
    else REQUIRE(uint32(v,1,65536,&c.ple_dim),"ple_embed_dim");
    OU(t,"ple_conv_kernel_size",ple_kernel,4,1,32);
    OU(t,"ngram_size",ngram_size,3,2,8);OU(t,"heads_per_ngram",ngram_heads,8,1,64);
    OU(t,"ngram_vocab_size_base",ngram_vocab_base,20000000,1,UINT32_MAX);
    OU(t,"make_ngram_vocab_size_divisible_by",ngram_divisor,128,1,65536);
    OU(t,"split_ngram_parts",ngram_shards,128,1,4096);
    c.ngram_seed=1234;v=mj_member(&d,t,"seed");REQUIRE(!v || uint32(v,0,UINT32_MAX,&c.ngram_seed),"seed");
    REQUIRE(c.hidden%32==0 && c.moe_width%32==0 && c.shared_width%32==0 && c.hc_lowrank%32==0 && c.ple_dim%32==0,"affine matrix dimensions");
    REQUIRE(c.heads%c.kv_heads==0 && c.value_heads%c.key_heads==0 && c.index_heads%c.index_kv_heads==0 && c.index_budget%c.index_ratio==0,"head/group ratios");
    v=mj_member(&d,t,"layer_types");REQUIRE(v && v->kind==MJ_ARRAY && v->count==c.layers,"layer_types");
    for (uint32_t i=0;i<c.layers;++i) {
        const mj_value *kind=mj_at(&d,v,i);
        if (text(kind,"linear_attention")) c.layer_types[i]=LIE_QWEN_LINEAR;
        else if (text(kind,"full_attention")) c.layer_types[i]=LIE_QWEN_ATTENTION;
        else REQUIRE(0,"layer_types entry");
    }
    v=mj_member(&d,t,"ple_layer_ids");
    REQUIRE(falsey(v) || (v->kind==MJ_ARRAY && v->count<=LIE_QWEN_MLX_LAYERS),"ple_layer_ids");
    unsigned selected[LIE_QWEN_MLX_LAYERS]={0};
    if(!falsey(v))for (uint32_t i=0;i<v->count;++i) { uint32_t n;REQUIRE(uint32(mj_at(&d,v,i),1,c.layers,&n),"ple_layer_ids entry");selected[n-1]=1; }
    for (uint32_t i=0;i<c.layers;++i) if (selected[i]) {
        REQUIRE(c.ple_count<LIE_QWEN_MLX_PLE_LAYERS,"ple layer count");
        c.ple_layers[c.ple_count++]=i;
    }
    const mj_value *rope=mj_member(&d,t,"rope_parameters");
    double partial=0.25;v=mj_member(&d,t,"partial_rotary_factor");
    if(v)REQUIRE(real(v,1e-6,1,&partial),"partial_rotary_factor");
    v=mj_member(&d,rope,"partial_rotary_factor");
    c.rotary_factor=partial;if(v)REQUIRE(real(v,1e-6,1,&c.rotary_factor),"rope partial_rotary_factor");
    c.rope_theta=10000000.0;v=mj_member(&d,rope,"rope_theta");
    if(v)REQUIRE(real(v,1,1e12,&c.rope_theta),"rope_theta");
    double rotary=c.head_dim*c.rotary_factor;
    REQUIRE(rotary>=2 && rotary<=4096,"rotary dimension");c.rotary_dim=(uint32_t)rotary;
    c.mrope_interleaved=1;v=mj_member(&d,rope,"mrope_interleaved");
    if(v)REQUIRE(v->kind==MJ_BOOL,"mrope_interleaved");
    if(v)c.mrope_interleaved=(uint32_t)v->integer;
    v=mj_member(&d,rope,"mrope_section");
    if(!v) {c.mrope_sections[0]=11;c.mrope_sections[1]=11;c.mrope_sections[2]=10;}
    else {
        REQUIRE(v->kind==MJ_ARRAY && v->count==3,"mrope_section");
        for(uint32_t i=0;i<3;++i)REQUIRE(uint32(mj_at(&d,v,i),0,4096,&c.mrope_sections[i]),"mrope_section entry");
    }
    c.ple_eos=0;v=mj_member(&d,t,"eos_token_id");
    if(v && v->kind==MJ_ARRAY) {REQUIRE(v->count,"empty PLE end-token list");v=mj_at(&d,v,0);}
    if(v)REQUIRE(uint32(v,0,c.vocab-1,&c.ple_eos),"PLE end token");
    v=mj_member(&d,root,"eos_token_id");REQUIRE(stops(&d,v?v:mj_member(&d,t,"eos_token_id"),&c),"end tokens");
    if (generation) REQUIRE(stops(&g,mj_member(&g,&g.values[0],"eos_token_id"),&c),"generation end tokens");
    REQUIRE(c.eos_count,"empty end tokens");
    U(t,"mtp_num_hidden_layers",mtp_layers,1,4);
    REQUIRE(boolean(mj_member(&d,t,"mtp_use_dedicated_embeddings"),0),"MTP dedicated embeddings");
    const mj_value *mtp=mj_member(&d,t,"mtp");uint32_t count;
    REQUIRE(uint32(mj_member(&d,mtp,"num_hidden_layers"),c.mtp_layers,c.mtp_layers,&count),"MTP layer count");
    REQUIRE(boolean(mj_member(&d,mtp,"hybrid"),1),"MTP hybrid");R(mtp,"rope_theta",mtp_rope_theta,1,1e12);
    v=mj_member(&d,mtp,"layer_types");REQUIRE(v && v->kind==MJ_ARRAY && v->count==c.mtp_layers,"MTP layer types");
    for (uint32_t i=0;i<c.mtp_layers;++i) REQUIRE(text(mj_at(&d,v,i),"full_attention"),"MTP attention type");
    const mj_value *vision=mj_member(&d,root,"vision_config");
    if (vision) {
        c.has_vision=1;S(vision,"model_type","qwen4_exp");S(vision,"hidden_act","gelu_pytorch_tanh");
        U(vision,"depth",vision_depth,1,128);U(vision,"hidden_size",vision_hidden,1,65536);
        U(vision,"num_heads",vision_heads,1,512);U(vision,"intermediate_size",vision_width,1,65536);
        U(vision,"num_position_embeddings",vision_positions,1,1048576);
        U(vision,"in_channels",vision_channels,1,16);U(vision,"patch_size",vision_patch,1,128);
        U(vision,"temporal_patch_size",vision_temporal_patch,1,128);U(vision,"spatial_merge_size",vision_merge,1,16);
        REQUIRE(c.vision_hidden%c.vision_heads==0 && uint32(mj_member(&d,vision,"out_hidden_size"),c.hidden,c.hidden,&count),"vision dimensions");
        v=mj_member(&d,vision,"deepstack_visual_indexes");REQUIRE(v && v->kind==MJ_ARRAY && !v->count,"vision deepstack");
        U(root,"image_token_id",image_token,0,c.vocab-1);U(root,"video_token_id",video_token,0,c.vocab-1);
        U(root,"vision_start_token_id",vision_start,0,c.vocab-1);U(root,"vision_end_token_id",vision_end,0,c.vocab-1);
    }
    *out=c;status=LIE_OK;goto done;
invalid:
    status=LIE_INVALID;if (e) snprintf(e->message,sizeof(e->message),"Invalid or unsupported Qwen MLX configuration: %s",field);
done:
    mj_close(&g);mj_close(&d);return status;
#undef REQUIRE
#undef U
#undef OU
#undef R
#undef S
}
lie_status lie_qwen_mlx_config_load(const lie_weight_index *idx,lie_qwen_mlx_config *out,lie_error *e) {
    const size_t limit=1024u*1024u;size_t config_bytes=0,generation_bytes=0;
    unsigned generation_present=0;
    char *config=malloc(limit),*generation=malloc(limit);
    lie_status status=LIE_RESOURCE_LIMIT;
    if (!config || !generation) goto done;
    status=lie_weight_index_metadata(idx,"config.json",config,limit,&config_bytes,e);
    if (status!=LIE_OK) goto done;
    status=lie_weight_index_metadata_optional(idx,"generation_config.json",generation,limit,&generation_bytes,&generation_present,e);
    if (status==LIE_OK) status=lie_qwen_mlx_config_parse(config,config_bytes,
        generation_present?generation:NULL,generation_present?generation_bytes:0,out,e);
done:
    free(config);free(generation);return status;
}
