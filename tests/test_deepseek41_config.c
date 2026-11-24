/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_config.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    char key[96];
    lie_metadata_value value;
    uint64_t u64[40];
    int64_t i64[40];
    char string[96];
} item;
typedef struct { item items[64]; size_t count; } fixture;

static item *slot(fixture *f,const char *key) {
    for(size_t i=0;i<f->count;++i)if(!strcmp(f->items[i].key,key))return f->items+i;
    assert(f->count<64);item *x=f->items+f->count++;memset(x,0,sizeof(*x));
    snprintf(x->key,sizeof(x->key),"%s",key);return x;
}
static void u64(fixture *f,const char *key,uint64_t n) {
    item*x=slot(f,key);x->value=(lie_metadata_value){.kind=LIE_METADATA_U64,.value.u64=n};
}
static void f64(fixture *f,const char *key,double n) {
    item*x=slot(f,key);x->value=(lie_metadata_value){.kind=LIE_METADATA_F64,.value.f64=n};
}
static void string(fixture *f,const char *key,const char *s) {
    item*x=slot(f,key);size_t n=strlen(s);assert(n<sizeof(x->string));memcpy(x->string,s,n);
    x->value=(lie_metadata_value){.kind=LIE_METADATA_STRING,.count=n,.value.string=x->string};
}
static void array(fixture *f,const char *key,const uint64_t *values,size_t n) {
    item*x=slot(f,key);assert(n<=40);memcpy(x->u64,values,n*sizeof(*values));
    x->value=(lie_metadata_value){.kind=LIE_METADATA_U64_ARRAY,.count=n,.value.unsigned_array=x->u64};
}
static lie_metadata_value lookup(const void *ctx,const char *key,size_t bytes) {
    const fixture*f=ctx;
    for(size_t i=0;i<f->count;++i)if(strlen(f->items[i].key)==bytes&&!memcmp(key,f->items[i].key,bytes))return f->items[i].value;
    return (lie_metadata_value){.kind=LIE_METADATA_ABSENT};
}
static void make_fixture(fixture*f) {
    memset(f,0,sizeof(*f));
    string(f,"general.architecture","deepseek41");
    static const struct{const char*name;uint64_t value;} ints[]={
        {"vocab_size",129280},{"hidden_size",5120},{"moe_intermediate_size",2304},
        {"num_hidden_layers",40},{"num_attention_heads",64},{"num_key_value_heads",1},
        {"head_dim",512},{"qk_rope_head_dim",64},{"q_lora_rank",1280},
        {"o_lora_rank",1024},{"o_groups",8},{"n_routed_experts",384},
        {"n_shared_experts",1},{"num_experts_per_tok",6},{"max_position_embeddings",1048576},
        {"sliding_window",128},{"index_n_heads",32},{"index_head_dim",128},
        {"index_topk",512},{"candidate_source_layer_id",20},{"candidate_topk_blocks",2048},
        {"candidate_block_size",8},{"hc_mult",4},{"hc_sinkhorn_iters",20},
        {"rope_theta",10000},{"compress_rope_theta",160000},{"engram.compressed_vocab_size",99092}};
    for(size_t i=0;i<sizeof(ints)/sizeof(ints[0]);++i){char key[96];snprintf(key,sizeof(key),"deepseek41.%s",ints[i].name);u64(f,key,ints[i].value);}
    static const struct{const char*name;double value;} floats[]={
        {"rms_norm_eps",1e-20},{"hc_eps",1e-6},{"swiglu_limit",10},
        {"routed_scaling_factor",1.5},{"rope_scaling.factor",16},
        {"rope_scaling.beta_fast",32},{"rope_scaling.beta_slow",1},
        {"rope_scaling.original_max_position_embeddings",65536}};
    for(size_t i=0;i<sizeof(floats)/sizeof(floats[0]);++i){char key[96];snprintf(key,sizeof(key),"deepseek41.%s",floats[i].name);f64(f,key,floats[i].value);}
    string(f,"deepseek41.scoring_func","sqrtsoftplus");
    string(f,"deepseek41.hidden_act","silu");
    string(f,"deepseek41.topk_method","noaux_tc");
    string(f,"deepseek41.engram.encoding","e4m3_e8m0_32_row264");
    u64(f,"deepseek41.norm_topk_prob",1);
    static const uint64_t kv[]={2,8,14,20},index[]={2,8,14,20,24,28,32,36};
    static const uint64_t eng_layers[]={1,14},eng_rows[]={384006168,384016682};
    uint64_t ratios[40];for(unsigned i=0;i<40;++i)ratios[i]=i<2?0:i<20?2:1;
    array(f,"deepseek41.kv_source_layer_ids",kv,4);
    array(f,"deepseek41.index_source_layer_ids",index,8);
    array(f,"deepseek41.engram.layer_ids",eng_layers,2);
    array(f,"deepseek41.engram.rows",eng_rows,2);
    array(f,"deepseek41.compress_ratios",ratios,40);
}
static lie_model_metadata view(fixture*f){return(lie_model_metadata){.abi_version=LIE_MODEL_METADATA_ABI,.struct_bytes=sizeof(lie_model_metadata),.context=f,.find=lookup};}
#define REFUSE(f,out) do{lie_model_metadata v=view(&(f));assert(lie_deepseek41_config_read(&v,&(out),NULL)==LIE_INVALID);}while(0)

static void valid_contract(void) {
    fixture f;make_fixture(&f);lie_model_metadata v=view(&f);lie_deepseek41_config c={0};lie_error e={0};
    assert(lie_deepseek41_config_read(&v,&c,&e)==LIE_OK);
    assert(c.abi_version==LIE_DEEPSEEK41_CONFIG_ABI&&c.struct_bytes==sizeof(c));
    assert(c.layers==40&&c.hidden==5120&&c.vocabulary==129280&&c.experts==384&&c.experts_per_token==6);
    assert(c.compression_ratios[0]==0&&c.compression_ratios[1]==0&&c.compression_ratios[2]==2&&c.compression_ratios[19]==2&&c.compression_ratios[20]==1&&c.compression_ratios[39]==1);
    assert(c.kv_source_layers[3]==20&&c.index_source_layers[7]==36);
    assert(c.engram_layers[0]==1&&c.engram_rows[1]==384016682&&c.norm_topk_prob==1);
    assert(!e.message[0]);
}
static void malformed_contracts(void) {
    fixture f;lie_deepseek41_config c,original;make_fixture(&f);
    c=(lie_deepseek41_config){.hidden=123};original=c;string(&f,"general.architecture","qwen4exp");REFUSE(f,c);assert(!memcmp(&c,&original,sizeof(c)));
    make_fixture(&f);u64(&f,"deepseek41.hidden_size",5121);REFUSE(f,c);assert(!memcmp(&c,&original,sizeof(c)));
    make_fixture(&f);f64(&f,"deepseek41.rms_norm_eps",1e-12);REFUSE(f,c);
    make_fixture(&f);u64(&f,"deepseek41.norm_topk_prob",0);REFUSE(f,c);
    make_fixture(&f);static const uint64_t wrong[]={2,8,14};array(&f,"deepseek41.kv_source_layer_ids",wrong,3);REFUSE(f,c);
    make_fixture(&f);item*a=slot(&f,"deepseek41.kv_source_layer_ids");a->i64[0]=2;a->i64[1]=8;a->i64[2]=14;a->i64[3]=-1;a->value=(lie_metadata_value){.kind=LIE_METADATA_I64_ARRAY,.count=4,.value.signed_array=a->i64};REFUSE(f,c);
    make_fixture(&f);static const uint64_t wrong_ratio[]={0};array(&f,"deepseek41.compress_ratios",wrong_ratio,1);REFUSE(f,c);
    make_fixture(&f);slot(&f,"deepseek41.engram.encoding")->value.kind=LIE_METADATA_OTHER;REFUSE(f,c);
    make_fixture(&f);for(size_t i=0;i<f.count;++i)if(!strcmp(f.items[i].key,"deepseek41.num_hidden_layers")){f.items[i].value.kind=LIE_METADATA_ABSENT;break;}REFUSE(f,c);
}
static void interface_contracts(void) {
    fixture f;make_fixture(&f);lie_model_metadata v=view(&f);lie_deepseek41_config c={.hidden=123},original=c;
    assert(lie_deepseek41_config_read(NULL,&c,NULL)==LIE_INVALID&&!memcmp(&c,&original,sizeof(c)));
    v.abi_version++;assert(lie_deepseek41_config_read(&v,&c,NULL)==LIE_INVALID&&!memcmp(&c,&original,sizeof(c)));
    v=view(&f);v.struct_bytes--;assert(lie_deepseek41_config_read(&v,&c,NULL)==LIE_INVALID&&!memcmp(&c,&original,sizeof(c)));
    v=view(&f);v.find=NULL;assert(lie_deepseek41_config_read(&v,&c,NULL)==LIE_INVALID&&!memcmp(&c,&original,sizeof(c)));
    v=view(&f);assert(lie_deepseek41_config_read(&v,NULL,NULL)==LIE_INVALID);
}
int main(void){valid_contract();malformed_contracts();interface_contracts();puts("DeepSeek V4.1 metadata admission: ok");return 0;}
