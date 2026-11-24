/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/deepseek41_gguf.h"
#include "lie/deepseek41_engram_stage.h"
#include "lie/deepseek41_experts.h"
#include "lie/deepseek41_expert_sources.h"
#include "lie/deepseek41_forward.h"
#include "lie/deepseek41_model.h"
#include "lie/deepseek41_resident.h"
#include "lie/deepseek41_session_layout.h"
#include "deepseek41_expert_sources_internal.h"
#include "deepseek41_runtime.h"
#include "deepseek41_chat.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/eventfd.h>

typedef struct { void *pointer; uint32_t host; } deepseek_cache_allocation;
typedef struct { uint32_t used, complete; } deepseek_cache_event;
typedef struct {
    deepseek_cache_allocation allocations[32];
    deepseek_cache_event events[32];
    uint32_t allocation_count, release_count, copy_count, consumer_count;
} deepseek_cache_transport;

typedef struct { unsigned char bytes[2u*1024u*1024u]; size_t length,tensor_start; uint32_t metadata_count; uint64_t file_bytes; } fixture;
typedef enum { VALID, WRONG_ARCH, WRONG_SHAPE, NEGATIVE_ARRAY } mutation;
typedef struct { char name[64]; lie_gguf_tensor_info info; } tensor_item;
#define TENSOR_CAPACITY 2048u
static tensor_item tensors[TENSOR_CAPACITY];
static size_t tensor_count;
static uint64_t synthetic_data_cursor;

static const char *skip_tensor;
static mutation tensor_mutation;

static void put_bytes(fixture *f,const void *p,size_t n){assert(n<=sizeof(f->bytes)-f->length);memcpy(f->bytes+f->length,p,n);f->length+=n;}
static void put_u32(fixture *f,uint32_t v){unsigned char b[4]={(unsigned char)v,(unsigned char)(v>>8),(unsigned char)(v>>16),(unsigned char)(v>>24)};put_bytes(f,b,4);}
static void put_u64(fixture *f,uint64_t v){unsigned char b[8];for(unsigned i=0;i<8;++i)b[i]=(unsigned char)(v>>(8*i));put_bytes(f,b,8);}
static void put_string(fixture *f,const char *s){size_t n=strlen(s);put_u64(f,n);put_bytes(f,s,n);}
static void key(fixture *f,const char *k,uint32_t type){put_string(f,k);put_u32(f,type);++f->metadata_count;}
static void scalar_u32(fixture *f,const char *k,uint32_t v){key(f,k,LIE_GGUF_UINT32);put_u32(f,v);}
static void scalar_f32(fixture *f,const char *k,float v){uint32_t bits;memcpy(&bits,&v,sizeof(bits));key(f,k,LIE_GGUF_FLOAT32);put_u32(f,bits);}
static void scalar_bool(fixture *f,const char *k,uint8_t v){key(f,k,LIE_GGUF_BOOL);put_bytes(f,&v,1);}
static void scalar_string(fixture *f,const char *k,const char *v){key(f,k,LIE_GGUF_STRING);put_string(f,v);}
static void array_u32(fixture *f,const char *k,const uint32_t *v,size_t n){key(f,k,LIE_GGUF_ARRAY);put_u32(f,LIE_GGUF_UINT32);put_u64(f,n);for(size_t i=0;i<n;++i)put_u32(f,v[i]);}
static void array_i32_bad(fixture *f,const char *k){key(f,k,LIE_GGUF_ARRAY);put_u32(f,LIE_GGUF_INT32);put_u64(f,4);put_u32(f,2);put_u32(f,8);put_u32(f,14);put_u32(f,UINT32_MAX);}

#define TEST_DEEPSEEK41_VOCAB 129280u
static void engram_arrays(fixture *f) {
    static const uint64_t multipliers[] = {1,3,5,7,11,13,17,19};
    uint32_t primes[48];
    for (size_t j = 0; j < 48; ++j)
        primes[j] = 16000001;
    primes[23] = 384006168 - 23 * 16000001;
    primes[47] = 384016682 - 23 * 16000001;
    scalar_u32(f, "deepseek41.engram.pad_id", 99);
    array_u32(f, "deepseek41.engram.primes", primes, 48);
    key(f, "deepseek41.engram.multipliers", LIE_GGUF_ARRAY);
    put_u32(f, LIE_GGUF_UINT64);
    put_u64(f, 8);
    for (size_t j = 0; j < 8; ++j)
        put_u64(f, multipliers[j]);
    key(f, "deepseek41.engram.token_map", LIE_GGUF_ARRAY);
    put_u32(f, LIE_GGUF_UINT32);
    put_u64(f, TEST_DEEPSEEK41_VOCAB);
    for (uint32_t id = 0; id < TEST_DEEPSEEK41_VOCAB; ++id)
        put_u32(f, id % 100u);
}
static int gpt2_fixture_visible(unsigned b){return (b>=33u&&b<=126u)||(b>=161u&&b<=172u)||b>=174u;}
static size_t gpt2_fixture_byte(unsigned b,unsigned char out[4]){
    uint32_t cp=b;if(!gpt2_fixture_visible(b)){uint32_t n=0;for(unsigned i=0;i<b;++i)if(!gpt2_fixture_visible(i))++n;cp=256u+n;}
    if(cp<=0x7fu){out[0]=(unsigned char)cp;return 1;}
    if(cp<=0x7ffu){out[0]=(unsigned char)(0xc0u|(cp>>6));out[1]=(unsigned char)(0x80u|(cp&63u));return 2;}
    if(cp<=0xffffu){out[0]=(unsigned char)(0xe0u|(cp>>12));out[1]=(unsigned char)(0x80u|((cp>>6)&63u));out[2]=(unsigned char)(0x80u|(cp&63u));return 3;}
    out[0]=(unsigned char)(0xf0u|(cp>>18));out[1]=(unsigned char)(0x80u|((cp>>12)&63u));out[2]=(unsigned char)(0x80u|((cp>>6)&63u));out[3]=(unsigned char)(0x80u|(cp&63u));return 4;
}
static void tokenizer_arrays(fixture *f){
    static const char *const special[]={"<｜begin▁of▁sentence｜>","<｜end▁of▁sentence｜>","<｜User｜>","<｜Assistant｜>","<think>","</think>","｜DSML｜","<｜System｜>"};
    scalar_string(f,"tokenizer.ggml.model","gpt2");scalar_string(f,"tokenizer.ggml.pre","joyai-llm");
    key(f,"tokenizer.ggml.tokens",LIE_GGUF_ARRAY);put_u32(f,LIE_GGUF_STRING);put_u64(f,TEST_DEEPSEEK41_VOCAB);
    for(unsigned byte=0;byte<256;++byte){unsigned char raw[4];char spelling[5];size_t n=gpt2_fixture_byte(byte,raw);memcpy(spelling,raw,n);spelling[n]=0;put_string(f,spelling);}
    for(size_t i=0;i<sizeof(special)/sizeof(special[0]);++i)put_string(f,special[i]);
    for(uint32_t i=0;i<TEST_DEEPSEEK41_VOCAB-256u-LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT;++i){uint32_t n=i;char filler[4];for(unsigned d=0;d<3;++d){filler[d]=(char)(33u+n%94u);n/=94u;}filler[3]=0;put_string(f,filler);}
    key(f,"tokenizer.ggml.merges",LIE_GGUF_ARRAY);put_u32(f,LIE_GGUF_STRING);put_u64(f,0);
}
static void build_metadata_internal(fixture *f,mutation m,int with_tokenizer){
    memset(f,0,sizeof(*f));f->length=24;memcpy(f->bytes,"GGUF",4);f->bytes[4]=3;f->bytes[8]=1;
    scalar_string(f,"general.architecture",m==WRONG_ARCH?"qwen4exp":"deepseek41");
    static const struct{const char*k;uint32_t v;} ints[]={
        {"vocab_size",129280},{"hidden_size",5120},{"moe_intermediate_size",2304},
        {"num_hidden_layers",40},{"num_attention_heads",64},{"num_key_value_heads",1},
        {"head_dim",512},{"qk_rope_head_dim",64},{"q_lora_rank",1280},{"o_lora_rank",1024},
        {"o_groups",8},{"n_routed_experts",384},{"n_shared_experts",1},{"num_experts_per_tok",6},
        {"max_position_embeddings",1048576},{"sliding_window",128},{"index_n_heads",32},
        {"index_head_dim",128},{"index_topk",512},{"candidate_source_layer_id",20},
        {"candidate_topk_blocks",2048},{"candidate_block_size",8},{"hc_mult",4},
        {"hc_sinkhorn_iters",20},{"rope_theta",10000},{"compress_rope_theta",160000},
        {"engram.compressed_vocab_size",99092}};
    for(size_t i=0;i<sizeof(ints)/sizeof(ints[0]);++i){char k[96];snprintf(k,sizeof(k),"deepseek41.%s",ints[i].k);uint32_t v=ints[i].v;if(m==WRONG_SHAPE&&!strcmp(ints[i].k,"hidden_size"))++v;scalar_u32(f,k,v);}
    static const struct{const char*k;float v;} floats[]={
        {"rms_norm_eps",1e-20f},{"hc_eps",1e-6f},{"swiglu_limit",10},
        {"routed_scaling_factor",1.5f},{"rope_scaling.factor",16},
        {"rope_scaling.beta_fast",32},{"rope_scaling.beta_slow",1},
        {"rope_scaling.original_max_position_embeddings",65536}};
    for(size_t i=0;i<sizeof(floats)/sizeof(floats[0]);++i){char k[96];snprintf(k,sizeof(k),"deepseek41.%s",floats[i].k);scalar_f32(f,k,floats[i].v);}
    scalar_string(f,"deepseek41.scoring_func","sqrtsoftplus");scalar_string(f,"deepseek41.hidden_act","silu");
    scalar_string(f,"deepseek41.topk_method","noaux_tc");scalar_string(f,"deepseek41.engram.encoding","e4m3_e8m0_32_row264");
    scalar_bool(f,"deepseek41.norm_topk_prob",1);
    static const uint32_t kv[]={2,8,14,20},index[]={2,8,14,20,24,28,32,36};
    static const uint32_t eng_layers[]={1,14},eng_rows[]={384006168,384016682};uint32_t ratios[40];
    for(unsigned i=0;i<40;++i)ratios[i]=i<2?0:i<20?2:1;
    if(m==NEGATIVE_ARRAY)array_i32_bad(f,"deepseek41.kv_source_layer_ids");else array_u32(f,"deepseek41.kv_source_layer_ids",kv,4);
    array_u32(f,"deepseek41.index_source_layer_ids",index,8);array_u32(f,"deepseek41.engram.layer_ids",eng_layers,2);
    array_u32(f,"deepseek41.engram.rows",eng_rows,2);array_u32(f,"deepseek41.compress_ratios",ratios,40);
    if(with_tokenizer){tokenizer_arrays(f);engram_arrays(f);}
    f->tensor_start=f->length;
    put_u64(f,10);put_bytes(f,"meta.probe",10);put_u32(f,1);put_u64(f,1);put_u32(f,LIE_GGUF_F32);put_u64(f,0);
    for(size_t i=0;i<8;++i)f->bytes[16+i]=(unsigned char)((uint64_t)f->metadata_count>>(8*i));
    size_t data_offset=(f->length+31u)&~(size_t)31u;assert(data_offset+4<=sizeof(f->bytes));
    memset(f->bytes+f->length,0,data_offset-f->length+4);f->length=data_offset+4;f->file_bytes=f->length;
}
static void build_metadata(fixture *f,mutation m){build_metadata_internal(f,m,0);}
static void build_model_metadata(fixture *f){build_metadata_internal(f,VALID,1);}

static void add_tensor(const char *name,uint32_t type,uint32_t rank,uint64_t d0,uint64_t d1,uint64_t d2){
    assert(tensor_count<TENSOR_CAPACITY&&strlen(name)<sizeof(tensors[0].name));
    tensor_item *item=&tensors[tensor_count++];memset(item,0,sizeof(*item));
    strcpy(item->name,name);item->info.name=item->name;item->info.name_bytes=strlen(item->name);
    item->info.type=type;item->info.rank=rank;item->info.dimensions[0]=d0;
    item->info.dimensions[1]=d1;item->info.dimensions[2]=d2;
    uint32_t elements=0,bytes=0;lie_error error={{0}};
    assert(lie_gguf_type_geometry(type,&elements,&bytes,&error)==LIE_OK&&elements&&bytes&&d0%elements==0);
    uint64_t extent=(d0/elements)*bytes;
    if(rank>1)extent*=d1;
    if(rank>2)extent*=d2;
    synthetic_data_cursor=(synthetic_data_cursor+31u)&~UINT64_C(31);
    item->info.data_offset=synthetic_data_cursor;item->info.data_bytes=extent;
    assert(extent<=UINT64_MAX-synthetic_data_cursor-32u);
    synthetic_data_cursor+=extent+32u;
}
static void add_layer_tensor(uint32_t layer,const char *suffix,uint32_t type,uint32_t rank,uint64_t d0,uint64_t d1,uint64_t d2){
    char name[64];int n=snprintf(name,sizeof(name),"blk.%u.%s",layer,suffix);assert(n>0&&(size_t)n<sizeof(name));add_tensor(name,type,rank,d0,d1,d2);
}
static void make_tensor_inventory_formats(mutation m,int omit_optional,bool native){
    tensor_count=0;synthetic_data_cursor=32;skip_tensor=m==1?"blk.39.ffn_down_shexp.weight":NULL;tensor_mutation=m;
    const uint32_t dense0 = native ? LIE_GGUF_Q8_0 : LIE_GGUF_Q4_0;
    const uint32_t dense1 = native ? LIE_GGUF_Q8_0 : LIE_GGUF_Q4_K;
    add_tensor("token_embd.weight",LIE_GGUF_F16,2,5120,129280,0);
    add_tensor("output_norm.weight",LIE_GGUF_F32,1,5120,0,0);
    add_tensor("output.weight",dense0,2,5120,129280,0);
    uint64_t hc_dim=5120u*4u,hc_mix=24u,q_dim=64u*512u,out_low=8u*1024u;
    for(uint32_t i=0;i<40;++i){
#define ADD(suffix,type,rank,d0,d1,d2) add_layer_tensor(i,suffix,type,rank,d0,d1,d2)
        ADD("hc_attn_fn.weight",LIE_GGUF_F16,2,hc_dim,hc_mix,0);ADD("hc_attn_scale.weight",LIE_GGUF_F32,1,3,0,0);ADD("hc_attn_base.weight",LIE_GGUF_F32,1,hc_mix,0,0);
        ADD("attn_norm.weight",LIE_GGUF_F32,1,5120,0,0);ADD("attn_q_a.weight",dense0,2,5120,1280,0);ADD("attn_q_a_norm.weight",LIE_GGUF_F32,1,1280,0,0);
        ADD("attn_q_b.weight",dense1,2,1280,q_dim,0);ADD("attn_kv.weight",LIE_GGUF_Q8_0,2,5120,512,0);ADD("attn_kv_a_norm.weight",LIE_GGUF_F32,1,512,0,0);
        ADD("attn_sinks.weight",LIE_GGUF_F32,1,64,0,0);ADD("attn_output_a.weight",LIE_GGUF_Q8_0,2,4096,out_low,0);ADD("attn_output_b.weight",LIE_GGUF_Q8_0,2,out_low,5120,0);
        ADD("hc_ffn_fn.weight",LIE_GGUF_F16,2,hc_dim,hc_mix,0);ADD("hc_ffn_scale.weight",LIE_GGUF_F32,1,3,0,0);ADD("hc_ffn_base.weight",LIE_GGUF_F32,1,hc_mix,0,0);
        ADD("ffn_norm.weight",LIE_GGUF_F32,1,5120,0,0);ADD("ffn_gate_inp.weight",LIE_GGUF_F32,2,5120,384,0);ADD("exp_probs_b.bias",LIE_GGUF_F32,1,384,0,0);
        if(!omit_optional&&i==0)ADD("exp_probs_b_vl.bias",LIE_GGUF_F32,1,384,0,0);
        ADD("ffn_gate_exps.weight",LIE_GGUF_IQ2_XXS,3,5120,2304,384);ADD("ffn_up_exps.weight",LIE_GGUF_IQ2_XXS,3,5120,2304,384);ADD("ffn_down_exps.weight",LIE_GGUF_Q2_K,3,2304,5120,384);
        ADD("ffn_gate_shexp.weight",dense0,2,5120,2304,0);ADD("ffn_up_shexp.weight",dense1,2,5120,2304,0);ADD("ffn_down_shexp.weight",LIE_GGUF_Q8_0,2,2304,5120,0);
        if(i==2||i==8||i==14||i==20){
            ADD("attn_compressor_kv.weight",LIE_GGUF_F16,2,5120,512,0);ADD("attn_compressor_norm.weight",LIE_GGUF_F32,1,512,0,0);
            if(i<20)ADD("attn_compressor_gate.weight",LIE_GGUF_F16,2,5120,512,0);
            ADD("indexer.attn_k.weight",LIE_GGUF_F16,2,512,128,0);ADD("indexer.k_norm.weight",LIE_GGUF_F32,1,128,0,0);
        }
        if(i==2||i==8||i==14||i==20||i==24||i==28||i==32||i==36){ADD("indexer.attn_q_b.weight",LIE_GGUF_F16,2,1280,4096,0);ADD("indexer.proj.weight",LIE_GGUF_F16,2,5120,32,0);}
        if(i==1||i==14){ADD("engram_kv.weight",LIE_GGUF_F16,2,6144,25600,0);ADD("engram_q_norm.weight",LIE_GGUF_F32,2,5120,4,0);ADD("engram_k_norm.weight",LIE_GGUF_F32,2,5120,4,0);}
#undef ADD
    }
    add_tensor("blk.1.engram_embd.weight",LIE_GGUF_I8,2,264,384006168,0);
    add_tensor("blk.14.engram_embd.weight",LIE_GGUF_I8,2,264,384016682,0);
    if(m==2){for(size_t i=0;i<tensor_count;++i)if(!strcmp(tensors[i].name,"blk.0.attn_output_a.weight"))tensors[i].info.type=LIE_GGUF_F16;}
    if(m==3){for(size_t i=0;i<tensor_count;++i)if(!strcmp(tensors[i].name,"blk.0.attn_q_b.weight"))tensors[i].info.dimensions[1]++;}
}
static void make_tensor_inventory(mutation m,int omit_optional){
    make_tensor_inventory_formats(m,omit_optional,false);
}
static void build_sparse_catalog_fixture(fixture *f, bool misalign){
    build_model_metadata(f);f->length=f->tensor_start;make_tensor_inventory_formats(VALID,0,true);
    assert(tensor_count==1007u);
    for(unsigned i=0;i<8;++i)f->bytes[8+i]=(unsigned char)((uint64_t)tensor_count>>(8*i));
    size_t directory_end = f->length;
    for (size_t i = 0; i < tensor_count; ++i)
        directory_end += 24u + tensors[i].info.name_bytes + 8u * tensors[i].info.rank;
    size_t data_start = (directory_end + 31u) & ~(size_t)31u;
    const long page = sysconf(_SC_PAGESIZE);
    assert(page > 32 && page % 32 == 0);
    size_t first_engram = tensor_count - LIE_DEEPSEEK41_ENGRAM_COUNT;
    uint64_t start = data_start + tensors[first_engram].info.data_offset;
    uint64_t padding = ((uint64_t)page - start % (uint64_t)page) % (uint64_t)page;
    if (misalign) padding += 32;
    for (size_t i = first_engram; i < tensor_count; ++i)
        tensors[i].info.data_offset += padding;
    synthetic_data_cursor += padding;
    for(size_t i=0;i<tensor_count;++i){
        const lie_gguf_tensor_info *info=&tensors[i].info;
        put_string(f,info->name);put_u32(f,info->rank);
        for(uint32_t d=0;d<info->rank;++d)put_u64(f,info->dimensions[d]);
        put_u32(f,info->type);put_u64(f,info->data_offset);
    }
    assert(f->length == directory_end);
    size_t data_offset=data_start;
    assert(data_offset<=sizeof(f->bytes)&&synthetic_data_cursor<=UINT64_MAX-data_offset);
    memset(f->bytes+f->length,0,data_offset-f->length);f->length=data_offset;
    f->file_bytes=(uint64_t)data_offset+synthetic_data_cursor;
}
static void write_sparse_catalog_fixture(char path[64], bool misalign){
    fixture f;build_sparse_catalog_fixture(&f, misalign);strcpy(path,"/tmp/lie-deepseek41-model-XXXXXX");
    int fd=mkstemp(path);assert(fd>=0);size_t done=0;
    while(done<f.length){ssize_t n=write(fd,f.bytes+done,f.length-done);if(n<0&&errno==EINTR)continue;assert(n>0);done+=(size_t)n;}
    assert(ftruncate(fd,(off_t)f.file_bytes)==0);
    static const unsigned char embedding_prefix[] = {0x18, 0x3a, 0x11, 0xff, 0x73, 0x10, 0x65, 0x80};
    assert(!strcmp(tensors[0].name, "token_embd.weight"));
    assert(pwrite(fd, embedding_prefix, sizeof(embedding_prefix),
                  (off_t)(f.length + tensors[0].info.data_offset)) == (ssize_t)sizeof(embedding_prefix));
    uint8_t encoded[2][LIE_DEEPSEEK41_ENGRAM_ROW_BYTES] = {{0}};
    for (size_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        const size_t tensor = tensor_count - LIE_DEEPSEEK41_ENGRAM_COUNT + t;
        const off_t offset = (off_t)(f.length + tensors[tensor].info.data_offset);
        encoded[0][0] = t ? 0x40u : 0x38u;
        encoded[0][1] = 0x80u;
        encoded[0][33] = 0xb8u;
        memset(encoded[0] + LIE_DEEPSEEK41_ENGRAM_WIDTH, 127, 8);
        encoded[0][LIE_DEEPSEEK41_ENGRAM_WIDTH + 1] = 128;
        encoded[1][255] = 0x7fu;
        assert(pwrite(fd, encoded, sizeof(encoded), offset) == (ssize_t)sizeof(encoded));
    }
    assert(close(fd)==0);
}

static const lie_gguf_tensor_info *tensor_lookup(const void *context,const char *name,size_t *index){
    (void)context;for(size_t i=0;i<tensor_count;++i)if(!strcmp(name,tensors[i].name)){
        if(skip_tensor&&!strcmp(skip_tensor,name)){*index=SIZE_MAX;return NULL;}
        *index=i;return &tensors[i].info;
    }*index=SIZE_MAX;return NULL;
}
static void test_expert_source_plan(const lie_deepseek41_config *config);
static void test_expert_source_owner(const lie_deepseek41_config *config);
static void test_route_keys(const lie_deepseek41_config *config){
    const uint32_t ids[6]={383,0,17,42,128,255};
    uint32_t keys[6];lie_error error={{0}};
    memset(keys,0x5a,sizeof(keys));
    assert(lie_deepseek41_route_keys(config,2,ids,6,keys,6,&error)==LIE_OK);
    const uint32_t expected[6]={1151,768,785,810,896,1023};
    assert(memcmp(keys,expected,sizeof(keys))==0);
    uint32_t before[6];memcpy(before,keys,sizeof(before));
    assert(lie_deepseek41_route_keys(config,2,ids,6,keys,5,&error)==LIE_BUFFER_SMALL);
    assert(memcmp(keys,before,sizeof(keys))==0);
    assert(lie_deepseek41_route_keys(config,40,ids,6,keys,6,&error)==LIE_INVALID);
    assert(memcmp(keys,before,sizeof(keys))==0);
    assert(lie_deepseek41_route_keys(config,2,ids,5,keys,6,&error)==LIE_INVALID);
    assert(memcmp(keys,before,sizeof(keys))==0);
    uint32_t bad_ids[6]={383,0,17,42,128,384};
    assert(lie_deepseek41_route_keys(config,2,bad_ids,6,keys,6,&error)==LIE_INVALID);
    assert(memcmp(keys,before,sizeof(keys))==0);
    uint32_t duplicate_ids[6]={383,0,17,42,128,17};
    assert(lie_deepseek41_route_keys(config,2,duplicate_ids,6,keys,6,&error)==LIE_INVALID);
    assert(memcmp(keys,before,sizeof(keys))==0);
    lie_deepseek41_config incompatible=*config;
    incompatible.experts=256;
    assert(lie_deepseek41_route_keys(&incompatible,2,ids,6,keys,6,&error)==LIE_UNSUPPORTED);
    assert(memcmp(keys,before,sizeof(keys))==0);
    incompatible=*config;incompatible.abi_version++;
    assert(lie_deepseek41_route_keys(&incompatible,2,ids,6,keys,6,&error)==LIE_INVALID);
    assert(memcmp(keys,before,sizeof(keys))==0);
}
static void test_tensor_catalog(const lie_deepseek41_config *config){
    lie_deepseek41_gguf_catalog catalog,original;lie_error error={{0}};
    memset(&catalog,0x5a,sizeof(catalog));memcpy(&original,&catalog,sizeof(catalog));
    lie_deepseek41_config wrong_config=*config;wrong_config.context++;
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,&wrong_config,&catalog,&error)==LIE_INVALID);
    assert(!memcmp(&catalog,&original,sizeof(catalog)));
    make_tensor_inventory(VALID,0);
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_OK);
    test_route_keys(config);
    test_expert_source_plan(config);
    test_expert_source_owner(config);
    assert(catalog.abi_version==LIE_DEEPSEEK41_GGUF_ABI&&catalog.struct_bytes==sizeof(catalog));
    assert(catalog.token_embedding.index==0&&catalog.output.index==2);
    assert(catalog.layers[2].attn_compressor_gate.info&&catalog.layers[20].attn_compressor_gate.index==SIZE_MAX);
    assert(catalog.layers[36].indexer_proj.info&&catalog.layers[14].engram_kv.info);
    assert(catalog.layers[0].ffn_exp_probs_vl.info&&catalog.layers[1].ffn_exp_probs_vl.index==SIZE_MAX);
    make_tensor_inventory(VALID,1);
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_OK);
    assert(catalog.layers[0].ffn_exp_probs_vl.index==SIZE_MAX);
    make_tensor_inventory(1,0);memset(&catalog,0x5a,sizeof(catalog));memcpy(&original,&catalog,sizeof(catalog));
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_INVALID);
    assert(!memcmp(&catalog,&original,sizeof(catalog))&&strstr(error.message,"ffn_down_shexp"));
    make_tensor_inventory(2,0);memset(&catalog,0x5a,sizeof(catalog));memcpy(&original,&catalog,sizeof(catalog));
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_INVALID);
    assert(!memcmp(&catalog,&original,sizeof(catalog))&&strstr(error.message,"attn_output_a"));
    make_tensor_inventory(3,0);memset(&catalog,0x5a,sizeof(catalog));memcpy(&original,&catalog,sizeof(catalog));
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_INVALID);
    assert(!memcmp(&catalog,&original,sizeof(catalog))&&strstr(error.message,"attn_q_b"));
}

static void test_expert_source_plan(const lie_deepseek41_config *config){
    make_tensor_inventory(VALID,0);lie_deepseek41_gguf_catalog catalog;lie_error error={{0}};
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_OK);
    const uint32_t key=2u*config->experts+(config->experts-1u);
    lie_deepseek41_expert_operand_plan plan,untouched;memset(&plan,0x5a,sizeof(plan));memcpy(&untouched,&plan,sizeof(plan));
    assert(lie_deepseek41_expert_plan(&catalog,key,&plan,&error)==LIE_OK);
    memcpy(&untouched,&plan,sizeof(plan));
    assert(plan.layer==2&&plan.expert==383&&plan.part_count==3);
    const lie_deepseek41_tensor *parts[]={&catalog.layers[2].ffn_gate_exps,
        &catalog.layers[2].ffn_up_exps,&catalog.layers[2].ffn_down_exps};
    assert(plan.part[0].type==LIE_GGUF_IQ2_XXS&&plan.part[1].type==LIE_GGUF_IQ2_XXS&&
           plan.part[2].type==LIE_GGUF_Q2_K);
    for(unsigned i=0;i<3;++i){
        const lie_gguf_tensor_info *tensor=parts[i]->info;
        assert(plan.part[i].rows==tensor->dimensions[1]&&plan.part[i].columns==tensor->dimensions[0]);
        assert(plan.part[i].bytes*config->experts==tensor->data_bytes);
        assert(plan.part[i].offset==tensor->data_offset+(uint64_t)plan.expert*plan.part[i].bytes);
    }
    assert(plan.part[0].rows==2304&&plan.part[0].columns==5120&&
           plan.part[2].rows==5120&&plan.part[2].columns==2304);
    uint32_t slots[]={2};const uint64_t domain=UINT64_C(0x4151);
    lie_expert_view view={.slots=slots,.count=1,.part_count=3,.model_domain=domain};
    uint64_t arena_bytes[3];uintptr_t base[3]={UINT64_C(0x10000000),UINT64_C(0x20000000),UINT64_C(0x30000000)};
    for(unsigned i=0;i<3;++i){
        view.parts[i]=(void *)base[i];view.stride[i]=plan.part[i].bytes+256u;
        arena_bytes[i]=(uint64_t)slots[0]*view.stride[i]+plan.part[i].bytes;
    }
    lie_deepseek41_expert_operand operand,operand_untouched;memset(&operand,0x5a,sizeof(operand));
    memcpy(&operand_untouched,&operand,sizeof(operand));
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,0,arena_bytes,&operand,&error)==LIE_OK);
    memcpy(&operand_untouched,&operand,sizeof(operand));
    assert(operand.layer==2&&operand.expert==383&&operand.slot==2);
    for(unsigned i=0;i<3;++i){
        assert((uintptr_t)operand.part[i]==base[i]+(uintptr_t)slots[0]*view.stride[i]);
        assert(operand.format[i].type==plan.part[i].type&&operand.format[i].bytes==plan.part[i].bytes);
    }
    assert(lie_deepseek41_expert_operand_project(&catalog,domain+1,key,&view,0,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,1,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));
    uint64_t saved_bytes=arena_bytes[0];arena_bytes[0]--;
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,0,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));arena_bytes[0]=saved_bytes;
    uint64_t saved_stride=view.stride[0];view.stride[0]=plan.part[0].bytes-1;
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,0,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));view.stride[0]=saved_stride;
    void *saved_part=view.parts[0];view.parts[0]=(void *)(UINTPTR_MAX-4u);
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,0,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));view.parts[0]=saved_part;
    uint64_t saved_overflow_stride=view.stride[0];view.stride[0]=UINT64_MAX/2u+1u;
    assert(lie_deepseek41_expert_operand_project(&catalog,domain,key,&view,0,arena_bytes,&operand,&error)==LIE_INVALID);
    assert(!memcmp(&operand,&operand_untouched,sizeof(operand)));view.stride[0]=saved_overflow_stride;
    lie_deepseek41_expert_operand_plan last;
    assert(lie_deepseek41_expert_plan(&catalog,39u*384u+383u,&last,&error)==LIE_OK);
    assert(last.layer==39&&last.expert==383&&last.part_count==3);
    assert(lie_deepseek41_expert_plan(&catalog,40u*384u,&plan,&error)==LIE_INVALID);
    assert(!memcmp(&plan,&untouched,sizeof(plan)));
    lie_gguf_tensor_info *gate=(lie_gguf_tensor_info *)catalog.layers[2].ffn_gate_exps.info;
    const uint64_t bytes=gate->data_bytes;gate->data_bytes--;
    assert(lie_deepseek41_expert_plan(&catalog,key,&plan,&error)==LIE_INVALID);
    assert(!memcmp(&plan,&untouched,sizeof(plan)));gate->data_bytes=bytes;
    lie_gguf_tensor_info *up=(lie_gguf_tensor_info *)catalog.layers[2].ffn_up_exps.info;
    const uint32_t up_type=up->type;up->type=LIE_GGUF_Q2_K;
    assert(lie_deepseek41_expert_plan(&catalog,key,&plan,&error)==LIE_INVALID);
    assert(!memcmp(&plan,&untouched,sizeof(plan)));up->type=up_type;
    lie_gguf_tensor_info *down=(lie_gguf_tensor_info *)catalog.layers[2].ffn_down_exps.info;
    const uint64_t offset=down->data_offset;down->data_offset=UINT64_MAX;
    assert(lie_deepseek41_expert_plan(&catalog,key,&plan,&error)==LIE_INVALID);
    assert(!memcmp(&plan,&untouched,sizeof(plan)));down->data_offset=offset;
}

static deepseek_cache_event *deepseek_cache_new_event(deepseek_cache_transport *t){
    for(unsigned i=0;i<32;++i)if(!t->events[i].used){
        t->events[i]=(deepseek_cache_event){.used=1,.complete=1};return &t->events[i];
    }
    assert(!"DeepSeek cache test event capacity exhausted");return NULL;
}
static lie_status deepseek_cache_allocate(void *context,uint64_t bytes,uint32_t host,
    void **out,lie_error *error){
    (void)error;deepseek_cache_transport *t=context;assert(bytes&&bytes<=SIZE_MAX);*out=NULL;
    void *pointer=NULL;if(posix_memalign(&pointer,4096,(size_t)bytes)!=0)return LIE_RESOURCE_LIMIT;
    memset(pointer,0,(size_t)bytes);
    for(unsigned i=0;i<32;++i)if(!t->allocations[i].pointer){
        t->allocations[i]=(deepseek_cache_allocation){pointer,host};*out=pointer;
        ++t->allocation_count;return LIE_OK;
    }
    free(pointer);assert(!"DeepSeek cache test allocation capacity exhausted");return LIE_RESOURCE_LIMIT;
}
static lie_status deepseek_cache_release(void *context,void *pointer,uint32_t host,
    lie_error *error){
    (void)error;deepseek_cache_transport *t=context;
    for(unsigned i=0;i<32;++i)if(t->allocations[i].pointer==pointer){
        assert(t->allocations[i].host==host);free(pointer);
        t->allocations[i]=(deepseek_cache_allocation){0};++t->release_count;return LIE_OK;
    }
    assert(!"Unknown DeepSeek cache test allocation");return LIE_INVALID;
}
static lie_status deepseek_cache_copy(void *context,void *device,const void *host,
    size_t bytes,void **event,lie_error *error){
    (void)error;deepseek_cache_transport *t=context;assert(bytes&&device&&host);
    memcpy(device,host,bytes);*event=deepseek_cache_new_event(t);++t->copy_count;return LIE_OK;
}
static lie_status deepseek_cache_record(void *context,uintptr_t queue,void **event,
    lie_error *error){
    (void)error;deepseek_cache_transport *t=context;assert(queue);
    *event=deepseek_cache_new_event(t);++t->consumer_count;return LIE_OK;
}
static lie_status deepseek_cache_poll(void *context,void *event,uint32_t *complete,
    lie_error *error){
    (void)context;(void)error;deepseek_cache_event *v=event;assert(v&&v->used&&complete);
    *complete=v->complete;return LIE_OK;
}
static lie_status deepseek_cache_release_event(void *context,void **event,
    lie_error *error){
    (void)context;(void)error;deepseek_cache_event *v=*event;assert(v&&v->used&&v->complete);
    *v=(deepseek_cache_event){0};*event=NULL;return LIE_OK;
}
static lie_status deepseek_cache_drain(void *context,lie_error *error){
    (void)error;deepseek_cache_transport *t=context;
    for(unsigned i=0;i<32;++i)if(t->events[i].used)t->events[i].complete=1;
    return LIE_OK;
}
static lie_expert_cache_backend deepseek_cache_backend(deepseek_cache_transport *t){
    return (lie_expert_cache_backend){.abi_version=LIE_EXPERT_CACHE_ABI,
        .struct_bytes=sizeof(lie_expert_cache_backend),.context=t,
        .allocate=deepseek_cache_allocate,.release=deepseek_cache_release,
        .copy=deepseek_cache_copy,.record_consumer=deepseek_cache_record,
        .poll=deepseek_cache_poll,.release_event=deepseek_cache_release_event,
        .drain=deepseek_cache_drain};
}

static void test_expert_source_owner(const lie_deepseek41_config *config){
    make_tensor_inventory(VALID,0);
    lie_deepseek41_gguf_catalog catalog;lie_error error={{0}};
    assert(lie_deepseek41_tensor_catalog_build(tensor_lookup,NULL,config,&catalog,&error)==LIE_OK);
    for(uint32_t layer=0;layer<config->layers;++layer){
        lie_deepseek41_tensor *routed[]={&catalog.layers[layer].ffn_gate_exps,
            &catalog.layers[layer].ffn_up_exps,&catalog.layers[layer].ffn_down_exps};
        for(unsigned part=0;part<3;++part)((lie_gguf_tensor_info *)routed[part]->info)->data_offset=0;
    }
    lie_gguf_stats stats={.version=3,.file_bytes=UINT64_C(1600000000)};
    for(uint32_t layer=0;layer<config->layers;++layer){
        lie_deepseek41_expert_operand_plan plan;
        assert(lie_deepseek41_expert_plan(&catalog,layer*config->experts,&plan,&error)==LIE_OK);
        for(unsigned part=0;part<3;++part){
            uint64_t bytes=plan.part[part].bytes*config->experts;
            assert(bytes<=UINT64_MAX-stats.encoded_tensor_bytes);
            stats.encoded_tensor_bytes+=bytes;
        }
    }
    stats.encoded_tensor_bytes+=4096;
    char path[]="/tmp/lie-deepseek41-sources-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
    assert(ftruncate(fd,(off_t)stats.file_bytes)==0);assert(unlink(path)==0);
    lie_deepseek41_expert_sources *sources=NULL;
    const uint64_t domain=UINT64_C(0x44533431),budget=UINT64_C(64)*1024u*1024u;
    assert(lie_deepseek41_expert_sources_build(&catalog,&stats,fd,domain,budget,&sources,&error)==LIE_OK);
    lie_deepseek41_expert_sources_info info={0};
    assert(lie_deepseek41_expert_sources_snapshot(sources,&info,&error)==LIE_OK);
    assert(info.abi_version==LIE_DEEPSEEK41_EXPERT_SOURCES_ABI&&info.struct_bytes==sizeof(info));
    assert(info.model_domain==domain&&info.file_bytes==stats.file_bytes);
    assert(info.layers==40&&info.experts_per_layer==384&&info.top_k==6);
    assert(info.source_count==40u*384u&&info.part_count==3&&info.representation_count==1);
    assert(info.routed_encoded_bytes+info.other_encoded_bytes==stats.encoded_tensor_bytes);
    assert(info.other_encoded_bytes==4096&&info.descriptor_metadata_bytes<budget);
    const lie_expert_source *first=&info.sources[0],*last=&info.sources[info.source_count-1];
    assert(first->layer==0&&first->expert==0&&first->representation==1);
    assert(last->layer==39&&last->expert==383&&last->representation==1);
    assert(info.representations[0].part[0].type==LIE_GGUF_IQ2_XXS);
    assert(info.representations[0].part[1].type==LIE_GGUF_IQ2_XXS);
    assert(info.representations[0].part[2].type==LIE_GGUF_Q2_K);
    uint64_t expected_device_bytes=0;
    for(unsigned part=0;part<3;++part){
        const uint64_t bytes=info.representations[0].part[part].bytes;
        assert(first->part[part].offset==0&&first->part[part].bytes==bytes);
        assert(last->part[part].offset==UINT64_C(383)*bytes&&last->part[part].bytes==bytes);
        assert(first->part[part].file==last->part[part].file);
        const uint64_t stride=(bytes+15u)&~UINT64_C(15);
        assert(stride<= (UINT64_MAX-expected_device_bytes)/6u);
        expected_device_bytes+=6u*stride;
    }
    /* The V4.1 source owner feeds the existing common cache planner without
     * adapting its three original encoded parts or changing the 384-expert key
     * catalogue. Planning itself performs no cache, I/O or device work. */
    lie_expert_cache_options cache={.abi_version=LIE_EXPERT_CACHE_ABI,
        .struct_bytes=sizeof(cache),.slots=6,.max_requests=8,.max_routes=96,
        .piece_bytes=64u*1024u,.part_count=info.part_count,
        .topology=LIE_EXPERT_TOPOLOGY_UNIFIED,.model_domain=domain,
        .metadata_budget_bytes=UINT64_C(64)*1024u*1024u,
        .device_budget_bytes=UINT64_MAX,.staging_budget_bytes=UINT64_C(1)*1024u*1024u};
    lie_expert_cache_sizes cache_sizes={0};
    assert(lie_expert_cache_plan(&cache,info.sources,info.source_count,
        &cache_sizes,&error)==LIE_OK);
    assert(cache_sizes.device_bytes==expected_device_bytes);
    assert(cache_sizes.metadata_bytes<cache.metadata_budget_bytes);
    assert(cache_sizes.staging_bytes<cache.staging_budget_bytes);
    const lie_expert_cache_sizes planned_cache_sizes=cache_sizes;
    lie_expert_cache_sizes cache_untouched;memset(&cache_untouched,0x5a,sizeof(cache_untouched));
    cache_sizes=cache_untouched;cache.device_budget_bytes=expected_device_bytes-1u;
    assert(lie_expert_cache_plan(&cache,info.sources,info.source_count,
        &cache_sizes,&error)==LIE_RESOURCE_LIMIT);
    assert(!memcmp(&cache_sizes,&cache_untouched,sizeof(cache_sizes)));
    cache.device_budget_bytes=UINT64_MAX;
    cache.metadata_budget_bytes=planned_cache_sizes.metadata_bytes-1u;
    assert(lie_expert_cache_plan(&cache,info.sources,info.source_count,
        &cache_sizes,&error)==LIE_RESOURCE_LIMIT);
    assert(!memcmp(&cache_sizes,&cache_untouched,sizeof(cache_sizes)));
    cache.metadata_budget_bytes=UINT64_C(64)*1024u*1024u;
    cache.staging_budget_bytes=planned_cache_sizes.staging_bytes-1u;
    assert(lie_expert_cache_plan(&cache,info.sources,info.source_count,
        &cache_sizes,&error)==LIE_RESOURCE_LIMIT);
    assert(!memcmp(&cache_sizes,&cache_untouched,sizeof(cache_sizes)));
    lie_gguf_stats short_encoded=stats;short_encoded.encoded_tensor_bytes=info.routed_encoded_bytes-1;
    lie_deepseek41_expert_sources *too_short=NULL;
    assert(lie_deepseek41_expert_sources_build(&catalog,&short_encoded,fd,domain,budget,
        &too_short,&error)==LIE_INVALID&&!too_short);
    lie_deepseek41_expert_sources *too_small=NULL;
    assert(lie_deepseek41_expert_sources_build(&catalog,&stats,fd,domain,
        info.descriptor_metadata_bytes-1,&too_small,&error)==LIE_RESOURCE_LIMIT&&!too_small);
    lie_deepseek41_expert_sources *unchanged=sources;
    assert(lie_deepseek41_expert_sources_build(&catalog,&stats,fd,domain,budget,&unchanged,&error)==LIE_INVALID&&unchanged==sources);
    assert(close(fd)==0);
    assert(lie_deepseek41_expert_sources_snapshot(sources,&info,&error)==LIE_OK);
    lie_deepseek41_expert_sources_close(&sources);assert(!sources);
    lie_deepseek41_expert_sources_close(&sources);
}

static void test_engram_rows(lie_deepseek41_engram *engram) {
    enum { TOKENS = 5, COLS = LIE_DEEPSEEK41_ENGRAM_COLUMNS };
    static const uint32_t tokens[TOKENS] = {9,6,200,3,1};
    static const uint8_t text[TOKENS] = {1,1,0,1,1};
    static const uint32_t hashes[2][TOKENS][3] = {
        {{288,207,634},{29,498,839},{330,165,528},{298,197,624},{8,487,850}},
        {{1380,1015,1198},{55,1700,509},{326,2005,140},{1318,949,1260},{44,1727,486}}
    };
    lie_deepseek41_engram_history batch, split;
    lie_deepseek41_engram_history_reset(&batch);
    split = batch;
    uint32_t rows[2][TOKENS][COLS], scratch[2][COLS];
    uint32_t bad[TOKENS] = {9,6,200,3,TEST_DEEPSEEK41_VOCAB};
    memset(rows, 0x5a, sizeof(rows));
    assert(lie_deepseek41_engram_rows(engram, &batch, bad, text, TOKENS, &rows[0][0][0],
                                    2 * TOKENS * COLS) == LIE_INVALID);
    assert(rows[0][0][0] == UINT32_C(0x5a5a5a5a) && !memcmp(&batch, &split, sizeof(batch)));
    assert(lie_deepseek41_engram_rows(engram, &batch, tokens, text, TOKENS, &rows[0][0][0],
                                    2 * TOKENS * COLS - 1) == LIE_BUFFER_SMALL);
    assert(lie_deepseek41_engram_rows(engram, &batch, tokens, text, TOKENS, &rows[0][0][0],
                                    2 * TOKENS * COLS) == LIE_OK);
    for (size_t i = 0; i < TOKENS; ++i) {
        assert(lie_deepseek41_engram_rows(engram, &split, tokens + i, text + i, 1,
                                        &scratch[0][0], 2 * COLS) == LIE_OK);
        for (size_t t = 0; t < 2; ++t) {
            assert(!memcmp(scratch[t], rows[t][i], sizeof(scratch[t])));
            for (size_t c = 0; c < COLS; ++c)
                assert(rows[t][i][c] == hashes[t][i][c / 8] + c * 16000001u);
        }
    }
    assert(!memcmp(&batch, &split, sizeof(batch)));
}

static void test_engram_reader(lie_deepseek41_engram *engram) {
    /* Both requests run after metadata close. Each reader owns the pinned inode. */
    const uint32_t ids[] = {0,0};
    float output[2 * LIE_DEEPSEEK41_ENGRAM_WIDTH] = {0};
    for (uint32_t table = 0; table < 2; ++table) {
        lie_row_reader *reader = lie_deepseek41_engram_reader(engram, table);
        lie_row_ticket ticket;
        lie_row_completion done;
        assert(reader && lie_row_reader_admits(reader, 2));
        assert(lie_row_reader_submit(reader, ids, 2, output, 2 * LIE_DEEPSEEK41_ENGRAM_WIDTH,
                                    LIE_ROW_DEMAND, table, &ticket) == LIE_ROW_OK);
        assert(lie_row_reader_wait(reader, ticket, &done) == LIE_ROW_OK &&
               done.status == LIE_ROW_OK && done.tag == table);
        assert(output[0] == (table ? 2.0f : 1.0f) && output[33] == -2.0f);
        uint32_t negative_zero;
        memcpy(&negative_zero, output + 1, sizeof(negative_zero));
        assert(negative_zero == UINT32_C(0x80000000));
        assert(!memcmp(output, output + LIE_DEEPSEEK41_ENGRAM_WIDTH, sizeof(output) / 2));
        const uint32_t invalid = 1;
        for (int i = 0; i < 2; ++i) {
            assert(lie_row_reader_submit(reader, &invalid, 1, output, LIE_DEEPSEEK41_ENGRAM_WIDTH,
                                        LIE_ROW_DEMAND, 9, &ticket) == LIE_ROW_OK);
            assert(lie_row_reader_wait(reader, ticket, &done) == LIE_ROW_OK &&
                   done.status == LIE_ROW_IO);
            assert(output[0] == (table ? 2.0f : 1.0f) && output[33] == -2.0f);
        }
    }
    assert(!lie_deepseek41_engram_reader(engram, 2));
}

static void test_engram_stage(const lie_deepseek41_gguf_catalog *catalog) {
    lie_deepseek41_engram_stage_plan plan, unchanged;
    assert(lie_deepseek41_engram_stage_plan_make(1, &plan));
    for (unsigned i = 0; i < LIE_DEEPSEEK41_ENGRAM_COUNT; ++i) {
        const lie_deepseek41_layer_tensors *layer = catalog->layers + catalog->config.engram_layers[i];
        assert(plan.bytes[LIE_ENGRAM_PROJECTION] == layer->engram_kv.info->data_bytes);
        assert(plan.bytes[LIE_ENGRAM_Q_NORM] == layer->engram_q_norm.info->data_bytes);
        assert(plan.bytes[LIE_ENGRAM_K_NORM] == layer->engram_k_norm.info->data_bytes);
    }
    assert(plan.singleton.x == 800 && plan.singleton.threads == 1024);
    assert(plan.gate.x == 1 && plan.gate.threads == 128 && !plan.bytes[LIE_ENGRAM_HALF_INPUT]);
    assert(lie_deepseek41_engram_stage_plan_make(2048, &plan));
    assert(plan.gate.x == 2048 && plan.convert.x == 49152);
    assert(plan.bytes[LIE_ENGRAM_EMBEDDINGS] == 2048u * 24u * 256u * sizeof(float));
    lie_deepseek41_engram_buffers buffers = {0};
    uintptr_t address = 4096;
    for (size_t i = 0; i < LIE_ENGRAM_STAGE_FIELD_COUNT; ++i) {
        buffers.field[i] = (lie_deepseek41_engram_span){(void *)address, plan.bytes[i]};
        address += (plan.bytes[i] + 4095u) & ~(uintptr_t)4095u;
    }
    assert(lie_deepseek41_engram_stage_bind(2048, &buffers, &plan));
    unchanged = plan;
    --buffers.field[LIE_ENGRAM_PROJECTED].bytes;
    assert(!lie_deepseek41_engram_stage_bind(2048, &buffers, &plan));
    ++buffers.field[LIE_ENGRAM_PROJECTED].bytes;
    buffers.field[LIE_ENGRAM_RESIDUAL].data = buffers.field[LIE_ENGRAM_PROJECTED].data;
    assert(!lie_deepseek41_engram_stage_bind(2048, &buffers, &plan));
    assert(!lie_deepseek41_engram_stage_plan_make(8193, &plan));
    assert(memcmp(&plan, &unchanged, sizeof(plan)) == 0);
}

typedef struct {
    uintptr_t begin;
    unsigned copies;
} resident_receipt;

static lie_status fail_resident_copy(void *context, void *dst, const void *src, size_t bytes, lie_error *error) {
    resident_receipt *r = context;
    static const unsigned char want[] = {0x18, 0x3a, 0x11, 0xff, 0x73, 0x10, 0x65, 0x80};
    assert(bytes == 4u && r->copies < 2u);
    assert((uintptr_t)dst == r->begin + r->copies * bytes);
    assert(memcmp(src, want + r->copies * bytes, bytes) == 0);
    if (++r->copies == 2u) {
        strcpy(error->message, "injected copy failure");
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}

static void test_fixed_resident(const lie_deepseek41_model_metadata *owner,
    const lie_deepseek41_model_metadata_info *info, const lie_deepseek41_weight_layout *layout) {
    lie_error error = {0};
    lie_deepseek41_resident_plan *plan = NULL;
    assert(lie_deepseek41_resident_plan_open(owner, &plan, &error) == LIE_OK && plan);
    const lie_deepseek41_resident_sizes sizes = lie_deepseek41_resident_plan_sizes(plan);
    assert(sizes.tensors == info->gguf.tensor_count - 40u * 3u - 2u);
    assert(sizes.payload_bytes == info->expert_sources.other_encoded_bytes -
        layout->engram[0].bytes - layout->engram[1].bytes);
    assert(sizes.arena_bytes >= sizes.payload_bytes && sizes.arena_bytes % LIE_DEEPSEEK41_RESIDENT_ALIGNMENT == 0u);
    size_t bytes, offset;
    assert(lie_deepseek41_resident_plan_range(plan, info->catalog->token_embedding.index, &offset, &bytes));
    assert(offset == 0u && bytes == info->catalog->token_embedding.info->data_bytes);
    for (size_t i = 0; i < LIE_DEEPSEEK41_ENGRAM_COUNT; ++i)
        assert(!lie_deepseek41_resident_plan_range(plan, info->catalog->engram_embeddings[i].index, &offset, &bytes));
    for (size_t i = 0; i < LIE_DEEPSEEK41_LAYERS; ++i) {
        const lie_deepseek41_layer_tensors *l = &info->catalog->layers[i];
        assert(lie_deepseek41_resident_plan_range(plan, l->attn_q_a.index, &offset, &bytes));
        assert(offset % LIE_DEEPSEEK41_RESIDENT_ALIGNMENT == 0u && bytes == l->attn_q_a.info->data_bytes);
        assert(!lie_deepseek41_resident_plan_range(plan, l->ffn_gate_exps.index, &offset, &bytes));
        assert(!lie_deepseek41_resident_plan_range(plan, l->ffn_up_exps.index, &offset, &bytes));
        assert(!lie_deepseek41_resident_plan_range(plan, l->ffn_down_exps.index, &offset, &bytes));
    }
    const uintptr_t base = UINT64_C(0x10000000000);
    lie_deepseek41_device_span arena = {(void *)base, sizes.arena_bytes};
    unsigned char stage[4];
    resident_receipt receipt = {.begin = base};
    lie_deepseek41_resident_binding binding = {0};
    --arena.bytes;
    assert(lie_deepseek41_resident_load(plan, arena, stage, sizeof(stage), fail_resident_copy, &receipt,
        &binding, &error) == LIE_BUFFER_SMALL && receipt.copies == 0u && !binding.plan);
    ++arena.bytes;
    assert(lie_deepseek41_resident_load(plan, arena, arena.data, sizeof(stage), fail_resident_copy, &receipt,
        &binding, &error) == LIE_INVALID && receipt.copies == 0u);
    assert(lie_deepseek41_resident_load(plan, arena, stage, sizeof(stage), fail_resident_copy, &receipt,
        &binding, &error) == LIE_BACKEND_FAILED);
    assert(receipt.copies == 2u && !binding.plan && !binding.arena.data && strstr(error.message, "injected"));
    lie_deepseek41_resident_plan_close(&plan);
    assert(!plan);
}

#if LIE_DS41_DEVICE_FIXTURE
void test_deepseek41_device_transport(const lie_deepseek41_model_metadata *,
    const lie_deepseek41_model_metadata_info *);
void test_deepseek41_native_provider(const char *);
void test_deepseek41_shared_core(const char *);
#endif

static void test_session_layout(const lie_deepseek41_model_metadata *owner,
    const lie_deepseek41_gguf_catalog *c, bool original) {
    lie_error error = {0};
    lie_deepseek41_resident_plan *fixed = NULL;
    assert(lie_deepseek41_resident_plan_open(owner, &fixed, &error) == LIE_OK);
    const size_t fixed_bytes = lie_deepseek41_resident_plan_sizes(fixed).arena_bytes;
    lie_deepseek41_runtime_plan runtime;
    assert(lie_deepseek41_runtime_plan_make(&c->config, fixed, 1048576u, 2048u, &runtime, &error) == LIE_OK);
    assert(runtime.fixed_bytes == fixed_bytes && runtime.session.max_rows == 2048u &&
           runtime.session.routed_capacity == 96u && runtime.engram.max_rows == 2048u * 24u &&
           runtime.engram.max_output_bytes == 2048u * 24u * 256u * sizeof(float) &&
           runtime.transfer_bytes >= 2u * runtime.engram.max_output_bytes &&
           runtime.reserved_bytes >= runtime.fixed_bytes + runtime.transfer_bytes +
               runtime.session.kv_bytes + runtime.session.scratch_bytes + runtime.blas_workspace_bytes);
    if (original)
        printf("Original header: runtime 1M/chunk2048 reserved %ju bytes, transfer %zu bytes.\n",
               (uintmax_t)runtime.reserved_bytes, runtime.transfer_bytes);
    assert(lie_deepseek41_runtime_plan_make(&c->config, fixed, 16384u, 8193u, &runtime, &error) == LIE_UNSUPPORTED);
    assert(runtime.session.max_rows == 2048u && runtime.session.routed_capacity == 96u);
    static const struct { uint32_t context, rows, routes; } cases[] = {
        {1u, 1u, 0u}, {511u, 7u, 3u}, {1025u, 33u, 13u}, {16385u, 33u, 1u},
        {32769u, 65u, 13u}, {1048576u, 2048u, 96u}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        const uint32_t context = cases[i].context, rows = cases[i].rows, routes = cases[i].routes;
        lie_deepseek41_session_layout p;
        assert(lie_deepseek41_session_layout_make(&c->config, context, rows, 1u, routes, &p));
        const size_t compressed = 3u * (context / 2u) + context;
        const size_t kv_bytes = 40u * 128u * 2048u + compressed * 2560u + 3u * 2u * 2048u;
        assert(p.kv_bytes == kv_bytes);
        assert(p.attention.query_rank.offset == p.ffn.logits.offset &&
               p.attention.query_rank.offset == p.engram.rows.offset &&
               p.attention.query_rank.offset == p.logits.offset);
        /* The calculations are address-only; they perform no payload load,
         * allocation, device or kernel work. */
        lie_deepseek41_session_arenas a = {
            .kv = {(void *)(uintptr_t)UINT64_C(0x10000000000), p.kv_bytes},
            .scratch = {(void *)(uintptr_t)UINT64_C(0x20000000000), p.scratch_bytes},
            .fixed = {fixed, {(void *)(uintptr_t)UINT64_C(0x30000000000), fixed_bytes}}
        };
        lie_deepseek41_embed_buffers embed;
        lie_deepseek41_readout_buffers readout;
        assert(lie_deepseek41_session_embed_bind(c, &p, &a, rows, &embed));
        assert(lie_deepseek41_session_readout_bind(c, &p, &a, rows - 1u, 1u, &readout));
        assert((uintptr_t)readout.hc.residual.data ==
               (uintptr_t)embed.residual.data + (size_t)(rows - 1u) * 20480u * sizeof(float));
        for (uint32_t layer = 0; layer < LIE_DEEPSEEK41_LAYERS; ++layer) {
            uint32_t starts[] = {0u, context - rows, context - 1u};
            for (uint32_t phase = 0; phase < sizeof(starts) / sizeof(*starts); ++phase) {
                const lie_deepseek41_attention_layer_request r = {
                    layer, context, starts[phase], phase == 2u ? 1u : rows, 64u, phase != 2u
                };
                lie_deepseek41_session_layer_buffers b;
                if (!lie_deepseek41_session_layer_bind(c, &p, &a, &r, false, &b)) {
                    fprintf(stderr, "DeepSeek layer binding failed: context %u rows %u layer %u start %u prefill %u\n",
                            context, r.rows, layer, r.start, (unsigned)r.prefill);
                    assert(false);
                }
                assert(b.attention.hc.residual.data == embed.residual.data);
                assert(b.attention.output_residual.data == b.ffn.hc.residual.data);
                assert(b.attention.hc.split.data == b.ffn.hc.prior.data);
                assert(b.ffn.output_residual.data == embed.residual.data);
                assert(b.add_engram == (layer == 1u || layer == 14u));
                if (layer == 3u)
                    assert((uintptr_t)b.attention.attention.layer.publish.compressed_cache.data ==
                           (p.kv[0].latent.bytes ? (uintptr_t)a.kv.data + p.kv[0].latent.offset : 0u));
            }
        }
        a.scratch.bytes -= 1u;
        assert(!lie_deepseek41_session_embed_bind(c, &p, &a, rows, &embed));
        a.scratch.bytes += 1u;
        a.kv.data = a.scratch.data;
        assert(!lie_deepseek41_session_readout_bind(c, &p, &a, 0u, 1u, &readout));
        if (original)
            printf("Original header: context %u block %u routes %u, KV %zu bytes, scratch %zu bytes.\n",
                   context, rows, routes, p.kv_bytes, p.scratch_bytes);
    }
    lie_deepseek41_resident_plan_close(&fixed);
}

typedef struct {
    lie_expert_view view;
    unsigned submitted[LIE_DS41_READOUT + 1u], engram_stages, polls;
    bool fail_poll, fail_drain;
} forward_recorder;

static lie_status record_forward(void *ptr, const lie_deepseek41_forward_launch *l, lie_error *error) {
    (void)error;
    forward_recorder *r = ptr;
    r->submitted[l->stage]++;
    r->polls = 0;
    switch (l->stage) {
    case LIE_DS41_INPUT:
        assert(l->tokens[0] == 9);
        assert(l->embed.residual.data);
        break;
    case LIE_DS41_LAYER_PREPARE:
        assert((l->engram_rows != NULL) == (l->request.layer == 1u || l->request.layer == 14u));
        r->engram_stages += l->engram_rows != NULL;
        for (uint32_t i = 0; i < l->request.rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN; ++i)
            l->selected[i] = (int32_t)((l->request.layer + i) % LIE_DEEPSEEK41_EXPERTS);
        break;
    case LIE_DS41_ROUTED:
        for (uint32_t i = 0; i < l->count; ++i) {
            assert((uintptr_t)l->slots[i].gate ==
                   (uintptr_t)r->view.parts[0] + r->view.slots[i] * r->view.stride[0]);
            assert((uintptr_t)l->slots[i].up ==
                   (uintptr_t)r->view.parts[1] + r->view.slots[i] * r->view.stride[1]);
            assert((uintptr_t)l->slots[i].down ==
                   (uintptr_t)r->view.parts[2] + r->view.slots[i] * r->view.stride[2]);
        }
        break;
    case LIE_DS41_LAYER_EXPAND:
        assert(l->layer->ffn.output_residual.data);
        break;
    case LIE_DS41_READOUT:
        assert(l->readout.logits.data);
        l->logits[0] = 42.0f;
        break;
    }
    return LIE_OK;
}

static lie_status poll_forward(void *ptr, bool *done, lie_error *error) {
    (void)error;
    forward_recorder *r = ptr;
    if (r->fail_poll)
        return LIE_BACKEND_FAILED;
    *done = r->polls++ != 0u;
    return LIE_OK;
}

static lie_status drain_forward(void *ptr, lie_error *error) {
    (void)error;
    return ((forward_recorder *)ptr)->fail_drain ? LIE_BACKEND_FAILED : LIE_OK;
}

static void complete_forward_window(lie_deepseek41_forward **op, uint64_t serial, uint32_t start,
    uint32_t count, const lie_expert_view *view) {
    assert(lie_deepseek41_forward_submit(*op, serial, start, count, view, NULL) == LIE_OK);
    assert(lie_deepseek41_forward_advance(*op, serial, start, count, NULL) == LIE_INVALID);
    assert(lie_deepseek41_forward_close(op, NULL) == LIE_INVALID && *op);
    bool done = true;
    assert(lie_deepseek41_forward_poll(*op, serial, start, &done, NULL) == LIE_OK && !done);
    for (unsigned retry = 0; !done && retry < 1000u; ++retry) {
        assert(lie_deepseek41_forward_poll(*op, serial, start, &done, NULL) == LIE_OK);
        if (!done) {
            const struct timespec delay = {0, 1000000};
            (void)nanosleep(&delay, NULL);
        }
    }
    assert(done);
    assert(lie_deepseek41_forward_advance(*op, serial, start, count, NULL) == LIE_OK);
}

static void test_forward(const lie_deepseek41_model_metadata *owner,
    const lie_deepseek41_model_metadata_info *info, const lie_deepseek41_engram *engram) {
    enum { ROWS = 3u, CAPACITY = 4u, ROUTES = ROWS * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN };
    lie_deepseek41_resident_plan *fixed = NULL;
    assert(lie_deepseek41_resident_plan_open(owner, &fixed, NULL) == LIE_OK);
    const lie_deepseek41_gguf_catalog *catalog = info->catalog;
    lie_deepseek41_session_layout layout;
    assert(lie_deepseek41_session_layout_make(&catalog->config, 16u, ROWS, 1u, CAPACITY, &layout));
    const uint32_t slots[] = {3u, 0u, 2u, 1u};
    forward_recorder recorder = {
        .view = {.slots = slots, .part_count = LIE_DEEPSEEK41_EXPERT_PARTS, .model_domain = info->model_domain}
    };
    lie_deepseek41_forward_config config = {
        .catalog = catalog, .layout = &layout, .engram = engram, .model_domain = info->model_domain,
        .arenas = {
            .kv = {(void *)(uintptr_t)UINT64_C(0x10000000000), layout.kv_bytes},
            .scratch = {(void *)(uintptr_t)UINT64_C(0x20000000000), layout.scratch_bytes},
            .fixed = {fixed, {(void *)(uintptr_t)UINT64_C(0x30000000000),
                             lie_deepseek41_resident_plan_sizes(fixed).arena_bytes}}
        },
        .device = {&recorder, 7u, record_forward, poll_forward, drain_forward}
    };
    lie_deepseek41_expert_operand_plan expert;
    assert(lie_deepseek41_expert_plan(catalog, 0, &expert, NULL) == LIE_OK);
    for (uint32_t i = 0; i < LIE_DEEPSEEK41_EXPERT_PARTS; ++i) {
        recorder.view.parts[i] = (void *)(uintptr_t)(UINT64_C(0x40000000000) + i * UINT64_C(0x10000000000));
        recorder.view.stride[i] = (expert.part[i].bytes + 255u) & ~UINT64_C(255);
        config.expert_arena_bytes[i] = CAPACITY * recorder.view.stride[i];
    }
    const size_t host_bytes = lie_deepseek41_forward_host_bytes(ROWS, CAPACITY);
    void *host = malloc(host_bytes);
    assert(host);
    const int32_t ids[ROWS] = {9, 6, 200};
    lie_deepseek41_frontier frontier;
    lie_deepseek41_frontier_init(&frontier);
    lie_deepseek41_forward *op = NULL;
    lie_region_region region;
    assert(lie_deepseek41_forward_begin(&config, &frontier, ids, ROWS, true,
                                        host, host_bytes - 1u, &op, NULL) == LIE_BUFFER_SMALL);
    assert(!op && !frontier.busy);
    assert(lie_deepseek41_forward_begin(&config, &frontier, ids, ROWS, true,
                                        host, host_bytes, &op, NULL) == LIE_OK);
    uint64_t serial = 1u;
    assert(lie_deepseek41_forward_next(op, &region, NULL) == LIE_OK && region.serial == serial &&
           !region.complete && !region.count && region.consumer_queue == 7u);
    complete_forward_window(&op, serial++, 0u, 0u, NULL);
    for (uint32_t layer = 0; layer < LIE_DEEPSEEK41_LAYERS; ++layer) {
        complete_forward_window(&op, serial++, 0u, 0u, NULL);
        for (uint32_t start = 0; start < ROUTES; start += CAPACITY) {
            assert(lie_deepseek41_forward_next(op, &region, NULL) == LIE_OK &&
                   region.serial == serial && !region.complete && region.count == ROUTES);
            for (uint32_t i = 0; i < ROUTES; ++i)
                assert(region.keys[i] == layer * LIE_DEEPSEEK41_EXPERTS +
                       (layer + i) % LIE_DEEPSEEK41_EXPERTS);
            recorder.view.count = ROUTES - start < CAPACITY ? ROUTES - start : CAPACITY;
            complete_forward_window(&op, serial, start, recorder.view.count, &recorder.view);
        }
        ++serial;
        complete_forward_window(&op, serial++, 0u, 0u, NULL);
    }
    complete_forward_window(&op, serial++, 0u, 0u, NULL);
    assert(lie_deepseek41_forward_next(op, &region, NULL) == LIE_OK && region.serial == serial &&
           region.complete && !region.keys && !region.count && !region.consumer_queue);
    assert(recorder.submitted[LIE_DS41_INPUT] == 1u && recorder.submitted[LIE_DS41_READOUT] == 1u);
    assert(recorder.submitted[LIE_DS41_LAYER_PREPARE] == LIE_DEEPSEEK41_LAYERS &&
           recorder.submitted[LIE_DS41_LAYER_EXPAND] == LIE_DEEPSEEK41_LAYERS &&
           recorder.submitted[LIE_DS41_ROUTED] == LIE_DEEPSEEK41_LAYERS * ((ROUTES + CAPACITY - 1u) / CAPACITY));
    assert(recorder.engram_stages == LIE_DEEPSEEK41_ENGRAM_COUNT);
    assert(frontier.position == 0u && frontier.busy);
    const float *logits = NULL;
    assert(lie_deepseek41_forward_finish(op, &logits, NULL) == LIE_OK && logits[0] == 42.0f);
    assert(lie_deepseek41_forward_finish(op, &logits, NULL) == LIE_INVALID);
    assert(lie_deepseek41_forward_close(&op, NULL) == LIE_OK && !op);
    assert(frontier.position == ROWS && !frontier.busy && frontier.usable);
    const lie_deepseek41_engram_history committed = frontier.history;

    assert(lie_deepseek41_forward_begin(&config, &frontier, ids, 1u, false,
                                        host, host_bytes, &op, NULL) == LIE_OK);
    complete_forward_window(&op, 1u, 0u, 0u, NULL);
    assert(lie_deepseek41_forward_submit(op, 2u, 0u, 0u, NULL, NULL) == LIE_OK);
    recorder.fail_poll = recorder.fail_drain = true;
    bool done = false;
    assert(lie_deepseek41_forward_poll(op, 2u, 0u, &done, NULL) == LIE_BACKEND_FAILED);
    assert(lie_deepseek41_forward_drain(op, NULL) == LIE_BACKEND_FAILED);
    assert(lie_deepseek41_forward_close(&op, NULL) == LIE_INVALID && frontier.busy);
    recorder.fail_drain = false;
    assert(lie_deepseek41_forward_drain(op, NULL) == LIE_OK);
    assert(lie_deepseek41_forward_close(&op, NULL) == LIE_OK && !op);
    assert(frontier.position == ROWS && !frontier.busy && !frontier.usable);
    assert(!memcmp(&committed, &frontier.history, sizeof(committed)));
    free(host);
    lie_deepseek41_resident_plan_close(&fixed);
}

static void test_model_metadata_owner(void){
    char path[64];write_sparse_catalog_fixture(path, false);lie_error error={{0}};
    lie_deepseek41_model_metadata *owner=NULL;
    assert(lie_deepseek41_model_metadata_open(path,UINT64_C(0x44533431),1,&owner,&error)==LIE_RESOURCE_LIMIT);
    assert(!owner&&error.message[0]);
    assert(lie_deepseek41_model_metadata_open(path,UINT64_C(0x44533431),
        UINT64_C(64)*1024u*1024u,&owner,&error)==LIE_OK&&owner);
    lie_deepseek41_model_metadata_info info;lie_deepseek41_model_metadata_info_init(&info);
    assert(lie_deepseek41_model_metadata_snapshot(owner,&info,&error)==LIE_OK);
    assert(info.abi_version==LIE_DEEPSEEK41_MODEL_METADATA_ABI&&info.struct_bytes==sizeof(info));
    assert(info.model_domain==UINT64_C(0x44533431));
    assert(info.config.hidden==5120&&info.config.layers==40&&info.config.experts==384);
    assert(info.config.vocabulary==TEST_DEEPSEEK41_VOCAB);
    assert(info.gguf.version==3&&info.gguf.tensor_count==1007&&info.catalog);
    lie_deepseek41_tokenizer *tokenizer=NULL;
    assert(lie_deepseek41_model_tokenizer_open(owner,1,&tokenizer,&error)==LIE_RESOURCE_LIMIT&&!tokenizer);
    assert(lie_deepseek41_model_tokenizer_open(owner,UINT64_C(64)*1024u*1024u,
        &tokenizer,&error)==LIE_OK&&tokenizer);
    assert(lie_deepseek41_tokenizer_vocab_size(tokenizer)==TEST_DEEPSEEK41_VOCAB);
    assert(info.catalog->token_embedding.info&&
        info.catalog->token_embedding.info->name_bytes==strlen("token_embd.weight")&&
        !memcmp(info.catalog->token_embedding.info->name,"token_embd.weight",
            sizeof("token_embd.weight")-1u));
    assert(info.expert_sources.source_count==40u*384u&&info.expert_sources.part_count==3);
    test_engram_stage(info.catalog);
    assert(info.expert_sources.file_bytes==info.gguf.file_bytes&&
        info.expert_sources.descriptor_metadata_bytes<UINT64_C(64)*1024u*1024u);
    lie_deepseek41_weight_layout layout = {0};
    assert(lie_deepseek41_model_weight_layout(owner, &layout, &error) == LIE_OK);
    assert(layout.resident_limit == info.catalog->engram_embeddings[0].info->data_offset);
    assert(layout.engram[0].rows == info.config.engram_rows[0] &&
           layout.engram[1].rows == info.config.engram_rows[1]);
    assert(layout.engram[1].offset >= layout.engram[0].offset + layout.engram[0].bytes);
    test_fixed_resident(owner, &info, &layout);
    test_session_layout(owner, info.catalog, false);
#if LIE_DS41_DEVICE_FIXTURE
    test_deepseek41_device_transport(owner, &info);
    test_deepseek41_native_provider(path);
    test_deepseek41_shared_core(path);
#endif
    lie_row_reader_options row_options;
    lie_row_reader_options_init(&row_options);
    row_options.readers = 1;
    row_options.cache_bytes = 4096;
    row_options.io = LIE_ROW_BUFFERED;
    lie_deepseek41_engram *engram = NULL;
    assert(lie_deepseek41_model_engram_open(owner, &row_options, &engram, &error) == LIE_OK);
    test_engram_rows(engram);
    test_forward(owner, &info, engram);
    char misaligned_path[64];
    write_sparse_catalog_fixture(misaligned_path, true);
    lie_deepseek41_model_metadata *misaligned = NULL;
    assert(lie_deepseek41_model_metadata_open(misaligned_path, UINT64_C(0x44533431),
        UINT64_C(64) * 1024u * 1024u, &misaligned, &error) == LIE_OK);
    lie_deepseek41_weight_layout untouched_layout = layout;
    assert(lie_deepseek41_model_weight_layout(misaligned, &layout, &error) == LIE_INVALID);
    assert(!memcmp(&layout, &untouched_layout, sizeof(layout)));
    lie_deepseek41_engram *rejected_engram = NULL;
    assert(lie_deepseek41_model_engram_open(misaligned, &row_options, &rejected_engram,
                                        &error) == LIE_INVALID && !rejected_engram);
    lie_deepseek41_model_metadata_close(&misaligned);
    assert(unlink(misaligned_path) == 0);
    deepseek_cache_transport transport={0};
    lie_region_resources admission={.abi_version=LIE_REGION_EXECUTION_ABI,
        .struct_bytes=sizeof(admission),.max_keys=6,.max_calls=1,
        .minimum_live_bundles=6,.topology=LIE_EXPERT_TOPOLOGY_UNIFIED,
        .recommended_bytes=UINT64_C(1)<<30,.available_bytes=UINT64_C(1)<<30,
        .host_metadata_budget=UINT64_C(64)*1024u*1024u,
        .host_staging_budget=UINT64_C(128)*1024u*1024u,
        .memory=deepseek_cache_backend(&transport)};
    lie_region_resources bound={0},bound_untouched;
    memset(&bound,0x5a,sizeof(bound));bound_untouched=bound;
    assert(lie_deepseek41_region_resources_bind(&info.expert_sources,&admission,
        &bound,&error)==LIE_OK);
    assert(bound.catalogue==info.expert_sources.sources&&
        bound.source_count==info.expert_sources.source_count&&
        bound.model_domain==info.model_domain&&bound.part_count==3);
    bound_untouched=bound;lie_deepseek41_expert_sources_info bad_sources=info.expert_sources;
    --bad_sources.top_k;error=(lie_error){{0}};
    assert(lie_deepseek41_region_resources_bind(&bad_sources,&admission,&bound,
        &error)==LIE_INVALID);
    assert(!memcmp(&bound,&bound_untouched,sizeof(bound)));
    assert(!transport.allocation_count);
    lie_deepseek41_model_metadata *same_owner=owner;
    assert(lie_deepseek41_model_metadata_open(path,UINT64_C(0x44533431),
        UINT64_C(64)*1024u*1024u,&owner,&error)==LIE_INVALID&&owner==same_owner);
    lie_deepseek41_model_metadata_info untouched=info;untouched.abi_version=0;
    untouched.model_domain=UINT64_C(0xaaaaaaaaaaaaaaaa);
    lie_deepseek41_model_metadata_info rejected=untouched;
    assert(lie_deepseek41_model_metadata_snapshot(owner,&rejected,&error)==LIE_INVALID);
    assert(!memcmp(&rejected,&untouched,sizeof(rejected)));
    lie_deepseek41_model_metadata_close(&owner);assert(!owner);
    lie_deepseek41_model_metadata_close(&owner);
    test_engram_reader(engram);
    assert(lie_deepseek41_engram_close(&engram, NULL) == LIE_ROW_OK && !engram);
    const char rendered_prompt[]="<｜User｜>abc";
    const size_t user_marker_bytes=strlen("<｜User｜>");
    const lie_prompt_span content_span={user_marker_bytes,3};
    int32_t prompt_ids[8];size_t prompt_count=0;
    assert(lie_deepseek41_tokenize_prompt(tokenizer,rendered_prompt,
        sizeof(rendered_prompt)-1,&content_span,1,0,sizeof(rendered_prompt)-1,
        prompt_ids,8,&prompt_count,&error)==LIE_OK);
    assert(prompt_count==4&&prompt_ids[0]==lie_deepseek41_tokenizer_special_id(
        tokenizer,LIE_DEEPSEEK41_TOKEN_USER));
    assert(prompt_ids[1]=='a'&&prompt_ids[2]=='b'&&prompt_ids[3]=='c');
    const lie_deepseek41_chat_message user_message={LIE_DEEPSEEK41_CHAT_USER,"abc",3};
    int32_t sequence_ids[8];size_t sequence_count=0;
    assert(lie_deepseek41_tokenize_chat_sequence(tokenizer,&user_message,1,1,
        sequence_ids,8,&sequence_count,&error)==LIE_OK&&sequence_count==7);
    assert(sequence_ids[0]==lie_deepseek41_tokenizer_special_id(tokenizer,LIE_DEEPSEEK41_TOKEN_BOS));
    assert(sequence_ids[1]==lie_deepseek41_tokenizer_special_id(tokenizer,LIE_DEEPSEEK41_TOKEN_USER));
    assert(sequence_ids[2]=='a'&&sequence_ids[3]=='b'&&sequence_ids[4]=='c');
    assert(sequence_ids[5]==lie_deepseek41_tokenizer_special_id(tokenizer,LIE_DEEPSEEK41_TOKEN_ASSISTANT));
    assert(sequence_ids[6]==lie_deepseek41_tokenizer_special_id(tokenizer,LIE_DEEPSEEK41_TOKEN_THINK_END));
    int32_t token_ids[4];size_t token_count=0;
    assert(lie_deepseek41_tokenize(tokenizer,"abc",3,0,token_ids,4,&token_count,&error)==LIE_OK);
    assert(token_count==3&&token_ids[0]=='a'&&token_ids[1]=='b'&&token_ids[2]=='c');
    lie_deepseek41_tokenizer_close(&tokenizer);assert(!tokenizer);
    assert(unlink(path)==0);
}

static void write_all(int fd,const void*data,size_t bytes){const unsigned char*p=data;while(bytes){ssize_t n=write(fd,p,bytes);assert(n>0);p+=(size_t)n;bytes-=(size_t)n;}}
static void run_metadata(mutation m){
    fixture data;build_metadata(&data,m);char path[]="/tmp/lie-deepseek41-gguf-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
    write_all(fd,data.bytes,data.length);assert(close(fd)==0);lie_gguf_file*file=NULL;lie_error error={{0}};
    assert(lie_gguf_open(path,&file,&error)==LIE_OK);lie_deepseek41_config config,original;memset(&config,0x5a,sizeof(config));memcpy(&original,&config,sizeof(config));
    lie_status status=lie_deepseek41_gguf_config_read(file,&config,&error);
    if(m==VALID){assert(status==LIE_OK&&config.hidden==5120&&config.layers==40&&config.engram_rows[1]==384016682&&config.compression_ratios[20]==1);test_tensor_catalog(&config);
        lie_deepseek41_gguf_catalog catalog,untouched;memset(&catalog,0x5a,sizeof(catalog));memcpy(&untouched,&catalog,sizeof(catalog));
        assert(lie_deepseek41_gguf_catalog_read(file,&catalog,&error)==LIE_INVALID);
        assert(!memcmp(&catalog,&untouched,sizeof(catalog))&&strstr(error.message,"token_embd.weight"));
    }else{assert(status==LIE_INVALID&&memcmp(&config,&original,sizeof(config))==0&&error.message[0]);}
    lie_gguf_close(&file);assert(unlink(path)==0);
}
int main(int argc, char **argv) {
    assert(argc <= 2);
    if (argc == 2) {
        lie_error error = {0};
        lie_deepseek41_model_metadata *owner = NULL;
        assert(lie_deepseek41_model_metadata_open(argv[1], 1u, UINT64_C(64) * 1024u * 1024u, &owner, &error) == LIE_OK);
        lie_deepseek41_model_metadata_info info;
        lie_deepseek41_model_metadata_info_init(&info);
        assert(lie_deepseek41_model_metadata_snapshot(owner, &info, &error) == LIE_OK);
        test_session_layout(owner, info.catalog, true);
        lie_deepseek41_tokenizer *tokenizer = NULL;
        assert(lie_deepseek41_model_tokenizer_open(owner, UINT64_C(64) * 1024u * 1024u, &tokenizer, &error) == LIE_OK);
        const lie_chat_message turn = {LIE_CHAT_USER, "Hello", 5};
        const lie_chat_template chat = {.messages = &turn, .count = 1u,
            .reasoning = {.mode = LIE_THINKING_ON, .effort = LIE_REASONING_HIGH}};
        int32_t ids[128];
        size_t n = 0;
        assert(lie_deepseek41_chat_tokens(tokenizer, &chat, ids, 128u, &n, &error) == LIE_OK && n > 5u);
        assert(ids[1] == lie_deepseek41_tokenizer_special_id(tokenizer, LIE_DEEPSEEK41_TOKEN_SYSTEM) &&
               ids[n - 1u] == lie_deepseek41_tokenizer_special_id(tokenizer, LIE_DEEPSEEK41_TOKEN_THINK_START));
        lie_deepseek41_tokenizer_close(&tokenizer);
        lie_deepseek41_model_metadata_close(&owner);
    } else {
        run_metadata(VALID);
        run_metadata(WRONG_ARCH);
        run_metadata(WRONG_SHAPE);
        run_metadata(NEGATIVE_ARRAY);
        test_model_metadata_owner();
        puts("DeepSeek V4.1 metadata owner and session layout passed host checks");
    }
    return 0;
}
