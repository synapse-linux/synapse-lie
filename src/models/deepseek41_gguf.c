/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_gguf.h"
#include <stdio.h>
#include <string.h>

#define DS41_ARRAY_COUNT 5u
#define DS41_ARRAY_CAPACITY LIE_DEEPSEEK41_LAYERS

typedef struct {
    const char *key;
    uint64_t *storage;
    size_t capacity;
    lie_metadata_value value;
} array_slot;

typedef struct {
    const lie_gguf_file *file;
    uint64_t values[DS41_ARRAY_COUNT][DS41_ARRAY_CAPACITY];
    array_slot arrays[DS41_ARRAY_COUNT];
} gguf_metadata_view;

static void prepare_array(gguf_metadata_view *view, size_t slot,
                          const char *key, size_t capacity) {
    array_slot *a = &view->arrays[slot];
    a->key = key;
    a->storage = view->values[slot];
    a->capacity = capacity;
    a->value = (lie_metadata_value){.kind=LIE_METADATA_ABSENT};
    const size_t index = lie_gguf_metadata_find(view->file,key);
    if (index == SIZE_MAX) return;
    uint32_t type=0, element_type=0;
    uint64_t count64=0;
    lie_error ignored={0};
    if (lie_gguf_metadata_type(view->file,index,&type,&element_type,&count64,&ignored)!=LIE_OK ||
        type!=LIE_GGUF_ARRAY) {
        a->value.kind=LIE_METADATA_OTHER;
        return;
    }
    if (count64>SIZE_MAX) {
        a->value.kind=LIE_METADATA_OTHER;
        a->value.count=SIZE_MAX;
        return;
    }
    a->value.count=(size_t)count64;
    if (count64>capacity) {
        a->value.kind=LIE_METADATA_OTHER;
        return;
    }
    size_t count=0;
    if (lie_gguf_metadata_array_u64(view->file,key,a->storage,capacity,&count,&ignored)!=LIE_OK ||
        count!=count64) {
        a->value.kind=LIE_METADATA_OTHER;
        return;
    }
    (void)element_type;
    a->value.kind=LIE_METADATA_U64_ARRAY;
    a->value.count=count;
    a->value.value.unsigned_array=a->storage;
}

static void prepare_arrays(gguf_metadata_view *view,const lie_gguf_file *file) {
    memset(view,0,sizeof(*view));
    view->file=file;
    prepare_array(view,0,"deepseek41.kv_source_layer_ids",LIE_DEEPSEEK41_KV_SOURCE_COUNT);
    prepare_array(view,1,"deepseek41.index_source_layer_ids",LIE_DEEPSEEK41_INDEX_SOURCE_COUNT);
    prepare_array(view,2,"deepseek41.engram.layer_ids",LIE_DEEPSEEK41_ENGRAM_COUNT);
    prepare_array(view,3,"deepseek41.engram.rows",LIE_DEEPSEEK41_ENGRAM_COUNT);
    prepare_array(view,4,"deepseek41.compress_ratios",LIE_DEEPSEEK41_LAYERS);
}

static lie_metadata_value metadata_find(const void *context,const char *key,size_t key_bytes) {
    const gguf_metadata_view *view=context;
    lie_metadata_value result={.kind=LIE_METADATA_OTHER};
    if(!view||!view->file||!key||!key_bytes||key_bytes>=256)return result;
    char name[256];memcpy(name,key,key_bytes);name[key_bytes]='\0';
    if(strlen(name)!=key_bytes)return result;
    for(size_t i=0;i<DS41_ARRAY_COUNT;++i)
        if(!strcmp(name,view->arrays[i].key))return view->arrays[i].value;
    const size_t index=lie_gguf_metadata_find(view->file,name);
    if(index==SIZE_MAX)return(lie_metadata_value){.kind=LIE_METADATA_ABSENT};
    uint32_t type=0,element_type=0;uint64_t array_count=0;lie_error ignored={0};
    if(lie_gguf_metadata_type(view->file,index,&type,&element_type,&array_count,&ignored)!=LIE_OK)
        return result;
    (void)element_type;(void)array_count;
    if(type==LIE_GGUF_STRING){
        const char *value=NULL;size_t bytes=0;
        if(lie_gguf_metadata_string(view->file,name,&value,&bytes,&ignored)!=LIE_OK)return result;
        return(lie_metadata_value){.kind=LIE_METADATA_STRING,.count=bytes,.value.string=value};
    }
    if(type==LIE_GGUF_FLOAT32||type==LIE_GGUF_FLOAT64){
        double value=0;
        if(lie_gguf_metadata_f64(view->file,name,&value,&ignored)!=LIE_OK)return result;
        return(lie_metadata_value){.kind=LIE_METADATA_F64,.value.f64=value};
    }
    if(type==LIE_GGUF_BOOL){
        uint32_t value=0;
        if(lie_gguf_metadata_bool(view->file,name,&value,&ignored)!=LIE_OK)return result;
        return(lie_metadata_value){.kind=LIE_METADATA_U64,.value.u64=value};
    }
    if(type==LIE_GGUF_UINT8||type==LIE_GGUF_UINT16||type==LIE_GGUF_UINT32||
       type==LIE_GGUF_UINT64||type==LIE_GGUF_INT8||type==LIE_GGUF_INT16||
       type==LIE_GGUF_INT32||type==LIE_GGUF_INT64){
        uint64_t value=0;
        if(lie_gguf_metadata_u64(view->file,name,&value,&ignored)!=LIE_OK)return result;
        return(lie_metadata_value){.kind=LIE_METADATA_U64,.value.u64=value};
    }
    return result;
}

lie_status lie_deepseek41_gguf_config_read(const lie_gguf_file *file,
                                            lie_deepseek41_config *out,
                                            lie_error *error) {
    if(error)error->message[0]=0;
    if(!file||!out){
        if(error)snprintf(error->message,sizeof(error->message),"Invalid DeepSeek V4.1 GGUF metadata arguments");
        return LIE_INVALID;
    }
    lie_status status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK)return status;
    gguf_metadata_view adapter;
    prepare_arrays(&adapter,file);
    const lie_model_metadata metadata={.abi_version=LIE_MODEL_METADATA_ABI,
        .struct_bytes=sizeof(lie_model_metadata),.context=&adapter,.find=metadata_find};
    lie_deepseek41_config parsed;
    status=lie_deepseek41_config_read(&metadata,&parsed,error);
    if(status!=LIE_OK)return status;
    status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK)return status;
    *out=parsed;
    return LIE_OK;
}

typedef enum { TENSOR_EXACT, TENSOR_DENSE_QUANT, TENSOR_ROUTED_EXPERT } tensor_policy;

static lie_status catalog_error(lie_error *error,const char *name) {
    if(error)snprintf(error->message,sizeof(error->message),
        "DeepSeek V4.1 tensor catalog mismatch: %s",name?name:"catalog contract");
    return LIE_INVALID;
}

static int tensor_type_matches(uint32_t type,tensor_policy policy,uint32_t exact) {
    if(policy==TENSOR_EXACT)return type==exact;
    if(policy==TENSOR_DENSE_QUANT)
        return type==LIE_GGUF_Q8_0||type==LIE_GGUF_Q4_K||type==LIE_GGUF_Q4_0;
    return type==LIE_GGUF_Q8_0||type==LIE_GGUF_IQ2_XXS||type==LIE_GGUF_Q2_K||
        type==LIE_GGUF_Q4_K||type==LIE_GGUF_Q5_K||type==LIE_GGUF_Q6_K||
        type==LIE_GGUF_MXFP4;
}

static lie_status bind_tensor(lie_deepseek41_tensor_lookup_fn lookup,const void *context,
        const char *name,tensor_policy policy,uint32_t exact_type,uint32_t rank,
        const uint64_t dims[3],int required,lie_deepseek41_tensor *out,lie_error *error) {
    size_t index=SIZE_MAX;
    const lie_gguf_tensor_info *info=lookup(context,name,&index);
    if(!info){
        if(index!=SIZE_MAX)return catalog_error(error,name);
        out->index=SIZE_MAX;out->info=NULL;
        return required?catalog_error(error,name):LIE_OK;
    }
    if(index==SIZE_MAX)return catalog_error(error,name);
    size_t name_bytes=strlen(name);
    if(!info->name||info->name_bytes!=name_bytes||memcmp(info->name,name,name_bytes)||
       info->rank!=rank||!tensor_type_matches(info->type,policy,exact_type))
        return catalog_error(error,name);
    for(uint32_t i=0;i<rank;++i)if(info->dimensions[i]!=dims[i])return catalog_error(error,name);
    out->index=index;out->info=info;
    return LIE_OK;
}

static void tensor_clear(lie_deepseek41_tensor *tensor) {
    tensor->index=SIZE_MAX;
    tensor->info=NULL;
}

static void catalog_clear_tensors(lie_deepseek41_gguf_catalog *catalog) {
    lie_deepseek41_tensor *global[]={&catalog->token_embedding,&catalog->output_norm,
        &catalog->output,&catalog->engram_embeddings[0],&catalog->engram_embeddings[1]};
    for(size_t i=0;i<sizeof(global)/sizeof(global[0]);++i)tensor_clear(global[i]);
    for(size_t i=0;i<LIE_DEEPSEEK41_LAYERS;++i){
        lie_deepseek41_layer_tensors *l=&catalog->layers[i];
        lie_deepseek41_tensor *fields[]={
            &l->hc_attn_fn,&l->hc_attn_scale,&l->hc_attn_base,&l->attn_norm,
            &l->attn_q_a,&l->attn_q_a_norm,&l->attn_q_b,&l->attn_kv,&l->attn_kv_a_norm,
            &l->attn_sinks,&l->attn_output_a,&l->attn_output_b,&l->attn_compressor_kv,
            &l->attn_compressor_norm,&l->attn_compressor_gate,&l->indexer_attn_k,
            &l->indexer_k_norm,&l->indexer_attn_q_b,&l->indexer_proj,&l->engram_kv,
            &l->engram_q_norm,&l->engram_k_norm,&l->hc_ffn_fn,&l->hc_ffn_scale,
            &l->hc_ffn_base,&l->ffn_norm,&l->ffn_gate_inp,&l->ffn_exp_probs_b,
            &l->ffn_exp_probs_vl,&l->ffn_gate_exps,&l->ffn_up_exps,&l->ffn_down_exps,
            &l->ffn_gate_shexp,&l->ffn_up_shexp,&l->ffn_down_shexp};
        for(size_t j=0;j<sizeof(fields)/sizeof(fields[0]);++j)tensor_clear(fields[j]);
    }
}

static int config_geometry_valid(const lie_deepseek41_config *c) {
    if(!c||c->abi_version!=LIE_DEEPSEEK41_CONFIG_ABI||c->struct_bytes!=sizeof(*c)||
       c->layers!=LIE_DEEPSEEK41_LAYERS||c->hidden!=LIE_DEEPSEEK41_HIDDEN||
       c->vocabulary!=LIE_DEEPSEEK41_VOCABULARY||c->expert_width!=LIE_DEEPSEEK41_EXPERT_WIDTH||
       c->experts!=384||c->experts_per_token!=6||c->shared_experts!=1||
       c->context!=1048576||c->sliding_window!=128||c->attention_heads!=64||
       c->kv_heads!=1||c->head_dim!=512||c->rotary_dim!=64||c->query_rank!=1280||
       c->output_rank!=1024||c->output_groups!=8||c->hyper_connections!=4||
       c->sinkhorn_iterations!=20||c->index_heads!=32||c->index_head_dim!=128||
       c->index_topk!=512||c->candidate_source_layer!=20||c->candidate_topk_blocks!=2048||
       c->candidate_block_size!=8||c->norm_topk_prob!=1||
       c->rms_epsilon!=(double)1.0e-20f||c->hyper_connection_epsilon!=(double)1.0e-6f||
       c->swiglu_limit!=10.0||c->routed_scaling!=1.5||c->rope_theta!=10000.0||
       c->compressed_rope_theta!=160000.0||c->rope_scale!=16.0||
       c->rope_beta_fast!=32.0||c->rope_beta_slow!=1.0||c->rope_original_context!=65536.0)return 0;
    static const uint32_t kv[]={2,8,14,20};
    static const uint32_t index[]={2,8,14,20,24,28,32,36};
    static const uint32_t engram[]={1,14};
    static const uint64_t rows[]={384006168,384016682};
    for(size_t i=0;i<LIE_DEEPSEEK41_LAYERS;++i){
        uint32_t ratio=i<2?0u:i<20?2u:1u;
        if(c->compression_ratios[i]!=ratio)return 0;
    }
    for(size_t i=0;i<LIE_DEEPSEEK41_KV_SOURCE_COUNT;++i)if(c->kv_source_layers[i]!=kv[i])return 0;
    for(size_t i=0;i<LIE_DEEPSEEK41_INDEX_SOURCE_COUNT;++i)if(c->index_source_layers[i]!=index[i])return 0;
    for(size_t i=0;i<LIE_DEEPSEEK41_ENGRAM_COUNT;++i)
        if(c->engram_layers[i]!=engram[i]||c->engram_rows[i]!=rows[i])return 0;
    return 1;
}

static lie_status bind_layer(lie_deepseek41_tensor_lookup_fn lookup,const void *context,
        uint32_t i,const char *suffix,tensor_policy policy,uint32_t exact_type,
        uint32_t rank,uint64_t d0,uint64_t d1,uint64_t d2,int required,
        lie_deepseek41_tensor *out,lie_error *error) {
    char name[128];
    int n=snprintf(name,sizeof(name),"blk.%u.%s",i,suffix);
    if(n<0||(size_t)n>=sizeof(name))return catalog_error(error,"tensor name");
    const uint64_t dims[3]={d0,d1,d2};
    return bind_tensor(lookup,context,name,policy,exact_type,rank,dims,required,out,error);
}

lie_status lie_deepseek41_tensor_catalog_build(lie_deepseek41_tensor_lookup_fn lookup,
        const void *context,const lie_deepseek41_config *config,
        lie_deepseek41_gguf_catalog *out,lie_error *error) {
    if(error)error->message[0]=0;
    if(!lookup||!config||!out||!config_geometry_valid(config))
        return catalog_error(error,"invalid catalog arguments or V4.1 shape");
    lie_deepseek41_gguf_catalog catalog={.abi_version=LIE_DEEPSEEK41_GGUF_ABI,.struct_bytes=sizeof(catalog),.config=*config};
    catalog_clear_tensors(&catalog);
    const uint64_t embedding_dims[3]={config->hidden,config->vocabulary,0};
    const uint64_t hidden_dims[3]={config->hidden,0,0};
    lie_status s=bind_tensor(lookup,context,"token_embd.weight",TENSOR_EXACT,LIE_GGUF_F16,2,embedding_dims,1,&catalog.token_embedding,error);
    if(s!=LIE_OK)return s;
    s=bind_tensor(lookup,context,"output_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,hidden_dims,1,&catalog.output_norm,error);
    if(s!=LIE_OK)return s;
    s=bind_tensor(lookup,context,"output.weight",TENSOR_DENSE_QUANT,0,2,embedding_dims,1,&catalog.output,error);
    if(s!=LIE_OK)return s;
    const uint64_t engram_dims[3]={264,0,0};
    for(size_t j=0;j<LIE_DEEPSEEK41_ENGRAM_COUNT;++j){
        char name[96];int n=snprintf(name,sizeof(name),"blk.%u.engram_embd.weight",config->engram_layers[j]);
        if(n<0||(size_t)n>=sizeof(name))return catalog_error(error,"Engram tensor name");
        uint64_t dims[3]={engram_dims[0],config->engram_rows[j],0};
        s=bind_tensor(lookup,context,name,TENSOR_EXACT,LIE_GGUF_I8,2,dims,1,&catalog.engram_embeddings[j],error);
        if(s!=LIE_OK)return s;
    }
    const uint32_t h=config->hidden,experts=config->experts,ff=config->expert_width;
    const uint32_t hc=config->hyper_connections;
    const uint64_t hc_dim=(uint64_t)h*hc;
    const uint64_t hc_mix=2u*hc+(uint64_t)hc*hc;
    const uint64_t q_dim=(uint64_t)config->attention_heads*config->head_dim;
    const uint64_t out_low=(uint64_t)config->output_groups*config->output_rank;
    for(uint32_t i=0;i<config->layers;++i){
        lie_deepseek41_layer_tensors *l=&catalog.layers[i];
        const uint32_t ratio=config->compression_ratios[i];
    #define BIND(field,suffix,policy,type,rank,d0,d1,d2,required) do { \
    s=bind_layer(lookup,context,i,suffix,policy,type,rank,d0,d1,d2,required,&l->field,error); \
    if(s!=LIE_OK)return s; \
} while(0)
        BIND(hc_attn_fn,"hc_attn_fn.weight",TENSOR_EXACT,LIE_GGUF_F16,2,hc_dim,hc_mix,0,1);
        BIND(hc_attn_scale,"hc_attn_scale.weight",TENSOR_EXACT,LIE_GGUF_F32,1,3,0,0,1);
        BIND(hc_attn_base,"hc_attn_base.weight",TENSOR_EXACT,LIE_GGUF_F32,1,hc_mix,0,0,1);
        BIND(attn_norm,"attn_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,h,0,0,1);
        BIND(attn_q_a,"attn_q_a.weight",TENSOR_DENSE_QUANT,0,2,h,config->query_rank,0,1);
        BIND(attn_q_a_norm,"attn_q_a_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,config->query_rank,0,0,1);
        BIND(attn_q_b,"attn_q_b.weight",TENSOR_DENSE_QUANT,0,2,config->query_rank,q_dim,0,1);
        BIND(attn_kv,"attn_kv.weight",TENSOR_DENSE_QUANT,0,2,h,config->head_dim,0,1);
        BIND(attn_kv_a_norm,"attn_kv_a_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,config->head_dim,0,0,1);
        BIND(attn_sinks,"attn_sinks.weight",TENSOR_EXACT,LIE_GGUF_F32,1,config->attention_heads,0,0,1);
        BIND(attn_output_a,"attn_output_a.weight",TENSOR_EXACT,LIE_GGUF_Q8_0,2,(uint64_t)config->head_dim*(config->attention_heads/config->output_groups),out_low,0,1);
        BIND(attn_output_b,"attn_output_b.weight",TENSOR_EXACT,LIE_GGUF_Q8_0,2,out_low,h,0,1);
        BIND(hc_ffn_fn,"hc_ffn_fn.weight",TENSOR_EXACT,LIE_GGUF_F16,2,hc_dim,hc_mix,0,1);
        BIND(hc_ffn_scale,"hc_ffn_scale.weight",TENSOR_EXACT,LIE_GGUF_F32,1,3,0,0,1);
        BIND(hc_ffn_base,"hc_ffn_base.weight",TENSOR_EXACT,LIE_GGUF_F32,1,hc_mix,0,0,1);
        BIND(ffn_norm,"ffn_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,h,0,0,1);
        BIND(ffn_gate_inp,"ffn_gate_inp.weight",TENSOR_EXACT,LIE_GGUF_F32,2,h,experts,0,1);
        BIND(ffn_exp_probs_b,"exp_probs_b.bias",TENSOR_EXACT,LIE_GGUF_F32,1,experts,0,0,1);
        BIND(ffn_exp_probs_vl,"exp_probs_b_vl.bias",TENSOR_EXACT,LIE_GGUF_F32,1,experts,0,0,0);
        BIND(ffn_gate_exps,"ffn_gate_exps.weight",TENSOR_ROUTED_EXPERT,0,3,h,ff,experts,1);
        BIND(ffn_up_exps,"ffn_up_exps.weight",TENSOR_ROUTED_EXPERT,0,3,h,ff,experts,1);
        BIND(ffn_down_exps,"ffn_down_exps.weight",TENSOR_ROUTED_EXPERT,0,3,ff,h,experts,1);
        if(l->ffn_gate_exps.info->type!=l->ffn_up_exps.info->type)return catalog_error(error,"routed gate/up type mismatch");
        BIND(ffn_gate_shexp,"ffn_gate_shexp.weight",TENSOR_DENSE_QUANT,0,2,h,ff,0,1);
        BIND(ffn_up_shexp,"ffn_up_shexp.weight",TENSOR_DENSE_QUANT,0,2,h,ff,0,1);
        BIND(ffn_down_shexp,"ffn_down_shexp.weight",TENSOR_DENSE_QUANT,0,2,ff,h,0,1);
        if(i==2||i==8||i==14||i==20){
            BIND(attn_compressor_kv,"attn_compressor_kv.weight",TENSOR_EXACT,LIE_GGUF_F16,2,h,config->head_dim,0,1);
            BIND(attn_compressor_norm,"attn_compressor_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,config->head_dim,0,0,1);
            if(ratio==2)BIND(attn_compressor_gate,"attn_compressor_gate.weight",TENSOR_EXACT,LIE_GGUF_F16,2,h,config->head_dim,0,1);
            BIND(indexer_attn_k,"indexer.attn_k.weight",TENSOR_EXACT,LIE_GGUF_F16,2,config->head_dim,config->index_head_dim,0,1);
            BIND(indexer_k_norm,"indexer.k_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,1,config->index_head_dim,0,0,1);
        }
        if(i==2||i==8||i==14||i==20||i==24||i==28||i==32||i==36){
            BIND(indexer_attn_q_b,"indexer.attn_q_b.weight",TENSOR_EXACT,LIE_GGUF_F16,2,config->query_rank,(uint64_t)config->index_heads*config->index_head_dim,0,1);
            BIND(indexer_proj,"indexer.proj.weight",TENSOR_EXACT,LIE_GGUF_F16,2,h,config->index_heads,0,1);
        }
        if(i==1||i==14){
            BIND(engram_kv,"engram_kv.weight",TENSOR_EXACT,LIE_GGUF_F16,2,24u*256u,(uint64_t)(hc+1u)*h,0,1);
            BIND(engram_q_norm,"engram_q_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,2,h,hc,0,1);
            BIND(engram_k_norm,"engram_k_norm.weight",TENSOR_EXACT,LIE_GGUF_F32,2,h,hc,0,1);
        }
#undef BIND
    }
    *out=catalog;
    return LIE_OK;
}

static const lie_gguf_tensor_info *gguf_tensor_lookup(const void *context,
        const char *name,size_t *index) {
    const lie_gguf_file *file=context;
    size_t found=lie_gguf_file_tensor_find(file,name);
    if(found==SIZE_MAX){*index=SIZE_MAX;return NULL;}
    *index=found;
    return lie_gguf_file_tensor_at(file,found);
}

lie_status lie_deepseek41_gguf_catalog_read(const lie_gguf_file *file,
        lie_deepseek41_gguf_catalog *out,lie_error *error) {
    if(error)error->message[0]=0;
    if(!file||!out){
        if(error)snprintf(error->message,sizeof(error->message),"Invalid DeepSeek V4.1 GGUF catalog arguments");
        return LIE_INVALID;
    }
    lie_status status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_config config;
    status=lie_deepseek41_gguf_config_read(file,&config,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_gguf_catalog catalog;
    status=lie_deepseek41_tensor_catalog_build(gguf_tensor_lookup,file,&config,&catalog,error);
    if(status!=LIE_OK)return status;
    status=lie_gguf_file_check(file,error);
    if(status!=LIE_OK)return status;
    *out=catalog;
    return LIE_OK;
}

static int multiply_u64(uint64_t a,uint64_t b,uint64_t *out){
    if(b&&a>UINT64_MAX/b)return 0;
    *out=a*b;
    return 1;
}

static int add_u64(uint64_t a,uint64_t b,uint64_t *out){
    if(b>UINT64_MAX-a)return 0;
    *out=a+b;
    return 1;
}

lie_status lie_deepseek41_expert_plan(const lie_deepseek41_gguf_catalog *catalog,
        uint32_t key,lie_deepseek41_expert_operand_plan *out,lie_error *error){
    if(error)error->message[0]=0;
    if(!catalog||!out||catalog->abi_version!=LIE_DEEPSEEK41_GGUF_ABI||catalog->struct_bytes!=sizeof(*catalog)||
       !config_geometry_valid(&catalog->config))
        return catalog_error(error,"invalid expert source plan arguments");
    const lie_deepseek41_config *config=&catalog->config;
    const uint64_t source_count=(uint64_t)config->layers*config->experts;
    if(key>=source_count)return catalog_error(error,"expert source key outside dense catalogue");
    const uint32_t layer=key/config->experts,expert=key%config->experts;
    const lie_deepseek41_layer_tensors *weights=&catalog->layers[layer];
    const lie_deepseek41_tensor *tensors[LIE_DEEPSEEK41_EXPERT_PARTS]={
        &weights->ffn_gate_exps,&weights->ffn_up_exps,&weights->ffn_down_exps};
    const uint64_t expected_columns[LIE_DEEPSEEK41_EXPERT_PARTS]={
        config->hidden,config->hidden,config->expert_width};
    const uint64_t expected_rows[LIE_DEEPSEEK41_EXPERT_PARTS]={
        config->expert_width,config->expert_width,config->hidden};
    lie_deepseek41_expert_operand_plan plan={.layer=layer,.expert=expert,
        .part_count=LIE_DEEPSEEK41_EXPERT_PARTS};
    for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_PARTS;++part){
        const lie_gguf_tensor_info *tensor=tensors[part]->info;
        if(!tensor||tensor->rank!=3||tensor->dimensions[0]!=expected_columns[part]||
           tensor->dimensions[1]!=expected_rows[part]||tensor->dimensions[2]!=config->experts||
           !tensor_type_matches(tensor->type,TENSOR_ROUTED_EXPERT,0))
            return catalog_error(error,"routed expert tensor shape or type changed after catalog admission");
        if(part<2&&tensor->type!=tensors[0]->info->type)
            return catalog_error(error,"routed gate/up representation mismatch");
        uint32_t block_elements=0,block_bytes=0;
        lie_status status=lie_gguf_type_geometry(tensor->type,&block_elements,&block_bytes,error);
        if(status!=LIE_OK)return status;
        uint64_t row_bytes=0,plane_bytes=0,total_bytes=0,expert_delta=0,offset=0,end=0,tensor_end=0;
        if(!block_elements||!block_bytes||tensor->dimensions[0]%block_elements||
           !multiply_u64(tensor->dimensions[0]/block_elements,block_bytes,&row_bytes)||
           !multiply_u64(row_bytes,tensor->dimensions[1],&plane_bytes)||!plane_bytes||
           !multiply_u64(plane_bytes,config->experts,&total_bytes))
            return catalog_error(error,"routed expert encoded geometry overflow or misalignment");
        if(total_bytes!=tensor->data_bytes)
            return catalog_error(error,"routed expert encoded extent differs from GGUF tensor");
        if(!multiply_u64(expert,plane_bytes,&expert_delta)||
           !add_u64(tensor->data_offset,expert_delta,&offset)||
           !add_u64(offset,plane_bytes,&end)||
           !add_u64(tensor->data_offset,tensor->data_bytes,&tensor_end)||end>tensor_end)
            return catalog_error(error,"routed expert source byte range overflow");
        plan.part[part]=(lie_deepseek41_expert_part_plan){
            .type=tensor->type,.block_elements=block_elements,.block_bytes=block_bytes,
            .rows=expected_rows[part],.columns=expected_columns[part],
            .offset=offset,.bytes=plane_bytes};
    }
    *out=plan;
    return LIE_OK;
}
