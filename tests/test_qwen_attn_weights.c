/* SPDX-License-Identifier: MIT */
/* Synthetic model-shaped tensor bytes only; no CPU model forward. */
#include "lie/qwen_attn_weights.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads;
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { ++reads;return __real_pread(fd,p,n,at); }
static char header[8192],index_json[8192];static size_t hlen,ilen,total;static unsigned tensors;
static size_t lengths[19];
static void append(char *out,size_t *at,const char *format,...) {
    va_list ap;va_start(ap,format);int n=vsnprintf(out+*at,8192-*at,format,ap);va_end(ap);
    assert(n>0 && (size_t)n<8192-*at);*at+=(size_t)n;
}
static void tensor(const char *name,const char *dtype,const char *shape,size_t bytes) {
    append(header,&hlen,"%s\"language_model.model.layers.0.self_attn.%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,dtype,shape,total,total+bytes);
    append(index_json,&ilen,"%s\"language_model.model.layers.0.self_attn.%s\":\"all.safetensors\"",tensors?",":"",name);
    lengths[tensors++]=bytes;total+=bytes;
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while (n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static void filled(const unsigned char *p,size_t n,unsigned value) { for (size_t i=0;i<n;++i) assert(p[i]==value); }
int main(void) {
    char dir[]="attn-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *names[]={"q_proj","k_proj","v_proj","indexer.index_qk_proj","o_proj"};unsigned ns[]={12288,512,512,640,32};
    for (unsigned i=0;i<5;++i) for (unsigned j=0;j<3;++j) {
        char name[64],shape[64];unsigned k=i==4?6144:32;snprintf(name,sizeof(name),"%s.%s",names[i],j==0?"weight":j==1?"scales":"biases");
        snprintf(shape,sizeof(shape),"[%u,%u]",ns[i],k/(j?32:8));tensor(name,j?"BF16":"U32",shape,(size_t)ns[i]*k/(j?16:2));
    }
    size_t norms=total;tensor("q_norm.weight","BF16","[256]",512);tensor("k_norm.weight","BF16","[256]",512);
    tensor("indexer.q_layernorm.weight","BF16","[128]",256);tensor("indexer.k_layernorm.weight","BF16","[128]",256);
    append(header,&hlen,"}");append(index_json,&ilen,"}}");
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)hlen>>(8*i));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);size_t at=0;unsigned normbits[]={0x3f80,0xbf00,0,0x4000};
    for (unsigned i=0;i<tensors;++i) {
        if (i<15) memset(payload+at,(int)i+1,lengths[i]);
        else for (size_t j=0;j<lengths[i];j+=2) { payload[at+j]=(unsigned char)normbits[i-15];payload[at+j+1]=(unsigned char)(normbits[i-15]>>8); }
        at+=lengths[i];
    }
    write_all(shard,payload,total);free(payload);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_error e={0};lie_weight_index *idx=NULL;assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
    lie_qwen_mlx_config c={.hidden=32,.layers=1,.layer_types={LIE_QWEN_ATTENTION},.heads=24,.kv_heads=2,.head_dim=256,.rotary_dim=64,.rope_theta=65536,
        .index_heads=4,.index_kv_heads=1,.index_dim=128,.index_budget=2048,.index_ratio=4,.bits=4,.group_size=32};
    lie_qwen_attn_weights *w=NULL;size_t before=reads;assert(lie_qwen_attn_weights_open_named(idx,&c,"language_model.model.layers.0.self_attn",&w,&e)==LIE_OK && reads==before);
    lie_qwen_attn_weight_layout l;assert(lie_qwen_attn_weights_layout(w,&l,&e)==LIE_OK && l.payload_bytes==total && l.parameter_bytes==3200 && l.input_raw.rows==13952);
    unsigned char *raw=malloc(l.input_raw.bytes+16);assert(raw);memset(raw,0xa5,l.input_raw.bytes+16);
    assert(lie_qwen_attn_weights_matrix(w,0,raw,l.input_raw.bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_attn_weights_matrix(w,0,raw,l.input_raw.bytes,&e)==LIE_OK);
    size_t offsets[]={0,l.input_raw.scales_offset,l.input_raw.biases_offset};
    for (unsigned j=0;j<3;++j) { size_t offset=offsets[j];for (unsigned i=0;i<4;++i) { filled(raw+offset,lengths[3*i+j],3*i+j+1);offset+=lengths[3*i+j]; } }
    filled(raw+l.input_raw.bytes,16,0xa5);free(raw);raw=malloc(l.output_raw.bytes);assert(raw);
    assert(lie_qwen_attn_weights_matrix(w,1,raw,l.output_raw.bytes,&e)==LIE_OK);
    filled(raw,l.output_raw.words_bytes,13);filled(raw+l.output_raw.scales_offset,lengths[13],14);filled(raw+l.output_raw.biases_offset,lengths[14],15);free(raw);
    raw=malloc(l.parameter_bytes+17);assert(raw);memset(raw,0xa5,l.parameter_bytes+17);
    before=reads;assert(lie_qwen_attn_weights_parameters(w,LIE_QWEN_NORM_SCALE,raw+1,l.parameter_bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    const size_t off[]={l.q_offset,l.k_offset,l.iq_offset,l.ik_offset};float values[]={1,-0.5f,0,2};
    for (unsigned mode=1;mode<=2;++mode) {
        assert(lie_qwen_attn_weights_parameters(w,(lie_qwen_norm_mode)mode,raw+1,l.parameter_bytes,&e)==LIE_OK);
        for (unsigned i=0;i<4;++i) for (unsigned j=0;j<(i<2?256u:128u);++j) {
            const unsigned char *p=raw+1+off[i]+j*4;uint32_t u=(uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);float v;memcpy(&v,&u,4);assert(v==values[i]+(mode==2));
        }
        for (unsigned i=0;i<32;++i) { float v;memcpy(&v,raw+1+l.inv_offset+i*4,4);assert(v==(float)ldexp(i%2?0x1.6a09e667f3bcdp-1:1.0,-(int)(i/2))); }
        assert(raw[0]==0xa5);filled(raw+1+l.parameter_bytes,16,0xa5);
    }
    assert(lie_qwen_attn_weights_parameters(w,(lie_qwen_norm_mode)0,raw+1,l.parameter_bytes,&e)==LIE_INVALID);
    lie_qwen_attn_weights_close(&w);lie_qwen_attn_weights_close(&w);
    c.hidden=64;assert(lie_qwen_attn_weights_open(idx,&c,0,&w,&e)==LIE_INVALID && !w);c.hidden=32;
    c.layer_types[0]=LIE_QWEN_LINEAR;assert(lie_qwen_attn_weights_open(idx,&c,0,&w,&e)==LIE_INVALID && !w);c.layer_types[0]=LIE_QWEN_ATTENTION;
    c.rope_theta=NAN;assert(lie_qwen_attn_weights_open_named(idx,&c,"language_model.model.layers.0.self_attn",&w,&e)==LIE_INVALID && !w);c.rope_theta=65536;
    assert(lie_qwen_attn_weights_open(idx,&c,1,&w,&e)==LIE_INVALID && !w);
    lie_weight_index_close(&idx);unsigned char nan[]={0xc0,0x7f};assert(pwrite(shard,nan,2,(off_t)(8+hlen+norms))==2);
    assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);assert(lie_qwen_attn_weights_open_named(idx,&c,"language_model.model.layers.0.self_attn",&w,&e)==LIE_OK);
    assert(lie_qwen_attn_weights_parameters(w,LIE_QWEN_NORM_SCALE,raw,l.parameter_bytes,&e)==LIE_INVALID);
    assert(!ftruncate(shard,0));assert(lie_qwen_attn_weights_parameters(w,LIE_QWEN_NORM_SCALE,raw,l.parameter_bytes,&e)==LIE_BACKEND_FAILED);
    free(raw);lie_qwen_attn_weights_close(&w);lie_weight_index_close(&idx);assert(!close(shard));assert(!unlinkat(fd,"all.safetensors",0));assert(!unlinkat(fd,"model.safetensors.index.json",0));assert(!close(fd)&&!rmdir(dir));
    puts("Qwen attention weight binding, exact stacked bytes, norms and rotary parameters: PASS (CPU ONLY)");return 0;
}
