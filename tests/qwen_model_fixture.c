/* SPDX-License-Identifier: MIT */
/* Synthetic checkpoint bytes only, never a CPU original-weight forward. */
#include "qwen_model_fixture.h"
#include <assert.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef struct { size_t offset,bytes;unsigned pattern; } fill;
typedef struct { char header[65536],index[65536];size_t hlen,ilen,total;unsigned count;fill fills[300]; } builder;
static void append(char *p,size_t *at,const char *fmt,...) {
    va_list ap;va_start(ap,fmt);int n=vsnprintf(p+*at,65536-*at,fmt,ap);va_end(ap);assert(n>0 && (size_t)n<65536-*at);*at+=(size_t)n;
}
static size_t tensor(builder *b,const char *name,const char *dtype,const char *shape,size_t bytes,unsigned pattern) {
    size_t at=b->total;assert(b->count<300);
    append(b->header,&b->hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%zu,%zu]}",b->count?",":"",name,dtype,shape,at,at+bytes);
    append(b->index,&b->ilen,"%s\"%s\":\"all.safetensors\"",b->count?",":"",name);
    b->fills[b->count++]=(fill){at,bytes,pattern};b->total+=bytes;return at;
}
static void matrix(builder *b,const char *stem,unsigned experts,unsigned rows,unsigned cols) {
    for(unsigned j=0;j<3;++j) {
        char name[320],shape[64];int written=snprintf(name,sizeof(name),"%s.%s",stem,j==0?"weight":j==1?"scales":"biases");
        assert(written>0 && (size_t)written<sizeof(name));
        if(experts)snprintf(shape,sizeof(shape),"%u,%u,%u",experts,rows,cols/(j?32:8));
        else snprintf(shape,sizeof(shape),"%u,%u",rows,cols/(j?32:8));
        unsigned value=j==0?0x76543210u^(b->count*257u):j==1?0x3b803b80u:0xbc00bc00u;
        tensor(b,name,j?"BF16":"U32",shape,(size_t)(experts?experts:1)*rows*cols/(j?16:2),value);
    }
}
static void vector(builder *b,const char *stem,const char *name,unsigned n) {
    char full[256],shape[32];snprintf(full,sizeof(full),"%s.%s",stem,name);snprintf(shape,sizeof(shape),"%u",n);tensor(b,full,"BF16",shape,n*2u,0x3f803f80u);
}
static void hc(builder *b,const char *stem,unsigned inject) {
    const char *names[]={"input_mix_weight_down","block_inject_weight","input_mix_weight_up"};
    for(unsigned i=0;i<3;++i) { if(i==1 && !inject)continue;char name[256];snprintf(name,sizeof(name),"%s.%s",stem,names[i]);matrix(b,name,0,i==0?32:i==1?1:512,i==2?32:512); }
    vector(b,stem,"hc_norm.weight",512);
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while(n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static void create_fixture(qwen_model_fixture *f,unsigned ple_layer,unsigned mtp,unsigned bf16_ple) {
    assert(ple_layer<2);
    memset(f,0,sizeof(*f));strcpy(f->directory,"qwen-model-XXXXXX");assert(mkdtemp(f->directory));
    f->fd=open(f->directory,O_RDONLY|O_DIRECTORY);assert(f->fd>=0);
    f->config=(lie_qwen_mlx_config){.hidden=512,.layers=2,.vocab=129,.layer_types={LIE_QWEN_LINEAR,LIE_QWEN_ATTENTION},.heads=24,.kv_heads=2,.head_dim=256,.rotary_dim=64,.rope_theta=1e7,
        .rms_epsilon=1e-6,.key_heads=8,.value_heads=24,.key_dim=128,.value_dim=128,.conv_kernel=4,.experts=2,.top_k=1,.moe_width=32,.shared_width=32,.hc_streams=1,.hc_lowrank=32,
        .index_heads=4,.index_kv_heads=1,.index_dim=128,.index_budget=2048,.index_ratio=4,.bits=4,.group_size=32,
        .ple_count=1,.ple_layers={ple_layer},.ple_eos=99,.ple_dim=64,.ple_kernel=4,.ngram_size=3,.ngram_heads=1,.ngram_vocab_base=17,.ngram_divisor=4,.ngram_seed=1234,.ngram_shards=2};
    f->config.mtp_layers=mtp;
    builder *b=calloc(1,sizeof(*b));assert(b);append(b->header,&b->hlen,"{");append(b->index,&b->ilen,"{\"weight_map\":{");
    matrix(b,"language_model.model.embed_tokens",0,129,512);matrix(b,"language_model.lm_head",0,129,512);hc(b,"language_model.model.hyper_connection_mixer",0);
    for(unsigned layer=0;layer<2;++layer) {
        char stem[192],name[256];
        for(unsigned i=0;i<2;++i) { snprintf(stem,sizeof(stem),"language_model.model.layers.%u.%s_hyper_connection",layer,i?"mlp":"attn");hc(b,stem,1); }
        snprintf(stem,sizeof(stem),"language_model.model.layers.%u.%s",layer,layer?"self_attn":"linear_attn");
        const char *gn[]={"in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"};const unsigned gr[]={5120,3072,24,24,512};
        const char *an[]={"q_proj","k_proj","v_proj","indexer.index_qk_proj","o_proj"};const unsigned ar[]={12288,512,512,640,512};
        for(unsigned i=0;i<5;++i) { snprintf(name,sizeof(name),"%s.%s",stem,layer?an[i]:gn[i]);matrix(b,name,0,layer?ar[i]:gr[i],i==4?(layer?6144:3072):512); }
        if(layer) { vector(b,stem,"q_norm.weight",256);vector(b,stem,"k_norm.weight",256);vector(b,stem,"indexer.q_layernorm.weight",128);vector(b,stem,"indexer.k_layernorm.weight",128); }
        else { snprintf(name,sizeof(name),"%s.conv1d.weight",stem);tensor(b,name,"BF16","5120,4,1",40960,0x3b803b80u);vector(b,stem,"A_log",24);vector(b,stem,"dt_bias",24);vector(b,stem,"norm.weight",128); }
        snprintf(stem,sizeof(stem),"language_model.model.layers.%u.mlp",layer);
        const char *parts[]={"gate","up","down"};
        for(unsigned shared=0;shared<2;++shared)for(unsigned m=0;m<3;++m) { snprintf(name,sizeof(name),"%s.%s.%s_proj",stem,shared?"shared_expert":"switch_mlp",parts[m]);matrix(b,name,shared?0:2,m==2?512:32,m==2?32:512); }
        snprintf(name,sizeof(name),"%s.gate.weight",stem);tensor(b,name,"BF16","2,512",2048,0x3b803b80u);
        snprintf(name,sizeof(name),"%s.shared_expert_gate",stem);matrix(b,name,0,1,512);
    }
    if(mtp) {
        matrix(b,"language_model.mtp.fc_embedding",0,512,512);matrix(b,"language_model.mtp.fc_hidden",0,512,512);
        vector(b,"language_model.mtp","pre_fc_norm_embedding.weight",512);vector(b,"language_model.mtp","pre_fc_norm_hidden.weight",512);
        hc(b,"language_model.mtp.layers.0.attn_hyper_connection",1);hc(b,"language_model.mtp.layers.0.mlp_hyper_connection",1);
        const char *att[]={"q_proj","k_proj","v_proj","indexer.index_qk_proj","o_proj"};const unsigned ar[]={12288,512,512,640,512};
        char name[256];
        for(unsigned i=0;i<5;++i) { snprintf(name,sizeof(name),"language_model.mtp.layers.0.self_attn.%s",att[i]);matrix(b,name,0,ar[i],i==4?6144:512); }
        vector(b,"language_model.mtp.layers.0.self_attn","q_norm.weight",256);vector(b,"language_model.mtp.layers.0.self_attn","k_norm.weight",256);
        vector(b,"language_model.mtp.layers.0.self_attn","indexer.q_layernorm.weight",128);vector(b,"language_model.mtp.layers.0.self_attn","indexer.k_layernorm.weight",128);
        const char *parts[]={"gate","up","down"};
        for(unsigned shared=0;shared<2;++shared)for(unsigned m=0;m<3;++m) {
            snprintf(name,sizeof(name),"language_model.mtp.layers.0.mlp.%s.%s_proj",shared?"shared_expert":"switch_mlp",parts[m]);
            matrix(b,name,shared?0:2,m==2?512:32,m==2?32:512);
        }
        tensor(b,"language_model.mtp.layers.0.mlp.gate.weight","BF16","2,512",2048,0x3b803b80u);
        matrix(b,"language_model.mtp.layers.0.mlp.shared_expert_gate",0,1,512);hc(b,"language_model.mtp.hyper_connection_mixer",0);
    }
    char stem[64],name[256];snprintf(stem,sizeof(stem),"language_model.model.layers.%u.ple",ple_layer);
    for(unsigned j=0;j<2;++j) { snprintf(name,sizeof(name),"%s.%s_proj",stem,j?"value":"key");matrix(b,name,0,512,64); }
    size_t constants[3];const char *cn[]={"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"};
    for(unsigned j=0;j<3;++j) { snprintf(name,sizeof(name),"%s.ple_embedding.%s",stem,cn[j]);constants[j]=tensor(b,name,"I64",j?"2":"3",j?16:24,0); }
    vector(b,stem,"norm_key.weight",512);vector(b,stem,"norm_query.weight",512);vector(b,stem,"norm_conv.weight",512);
    snprintf(name,sizeof(name),"%s.conv1d.weight",stem);tensor(b,name,"BF16","512,4,1",4096,0x3b803b80u);
    size_t table_offsets[2]={0};
    for(unsigned j=0;j<2;++j) {
        snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.shard_%u",stem,j);
        if(bf16_ple) {
            char key[280];snprintf(key,sizeof(key),"%s.weight",name);
            table_offsets[j]=tensor(b,key,"BF16",j?"29,32":"7,32",(j?29:7)*64,0);
        } else matrix(b,name,0,j?29:7,32);
    }
    append(b->header,&b->hlen,"}");append(b->index,&b->ilen,"}}");
    f->shard=openat(f->fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(f->shard>=0);
    unsigned char prefix[8],buffer[32768];for(unsigned j=0;j<8;++j)prefix[j]=(unsigned char)((uint64_t)b->hlen>>(j*8));write_all(f->shard,prefix,8);write_all(f->shard,b->header,b->hlen);
    for(unsigned i=0;i<b->count;++i) {
        fill *p=&b->fills[i];for(unsigned k=0;k<sizeof(buffer);++k)buffer[k]=(unsigned char)(p->pattern>>((k%4)*8));
        for(size_t n=p->bytes;n;) { size_t part=n<sizeof(buffer)?n:sizeof(buffer);write_all(f->shard,buffer,part);n-=part; }
    }
    if(bf16_ple)for(unsigned j=0;j<2;++j) {
        unsigned rows=j?29:7;
        for(unsigned row=0;row<rows;++row)for(unsigned col=0;col<32;++col) {
            uint16_t value=(uint16_t)(0x3e00+j*2048+row*32+col);size_t at=((size_t)row*32+col)*2;
            buffer[at]=(unsigned char)value;buffer[at+1]=(unsigned char)(value>>8);
        }
        assert(pwrite(f->shard,buffer,rows*64,(off_t)(8+b->hlen+table_offsets[j]))==(ssize_t)(rows*64));
    }
    lie_qwen_ngram *plan=NULL;lie_qwen_ngram_info ni;lie_error e={0};assert(lie_qwen_ngram_create(&f->config,0,&plan,&e)==LIE_OK);assert(lie_qwen_ngram_get_info(plan,&ni,&e)==LIE_OK);
    const uint64_t *cv[]={ni.multipliers,ni.offsets,ni.sizes};
    for(unsigned j=0;j<3;++j) { size_t n=j?2:3;for(size_t k=0;k<n*8;++k)buffer[k]=(unsigned char)(cv[j][k/8]>>((k%8)*8));assert(pwrite(f->shard,buffer,n*8,(off_t)(8+b->hlen+constants[j]))==(ssize_t)(n*8)); }
    lie_qwen_ngram_destroy(&plan);int map=openat(f->fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,b->index,b->ilen);assert(!close(map));f->payload_bytes=b->total;free(b);
}
void qwen_model_fixture_create_ple_at(qwen_model_fixture *f,unsigned layer) { create_fixture(f,layer,0,0); }
void qwen_model_fixture_create(qwen_model_fixture *f) { create_fixture(f,0,0,0); }
void qwen_model_fixture_create_bf16_ple(qwen_model_fixture *f) { create_fixture(f,0,0,1); }
void qwen_model_fixture_create_mtp(qwen_model_fixture *f) { create_fixture(f,0,1,0); }
void qwen_model_fixture_close(qwen_model_fixture *f) {
    assert(!close(f->shard));assert(!unlinkat(f->fd,"all.safetensors",0));assert(!unlinkat(f->fd,"model.safetensors.index.json",0));assert(!close(f->fd));assert(!rmdir(f->directory));
}
