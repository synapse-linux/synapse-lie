/* SPDX-License-Identifier: MIT */
/* Synthetic model-shaped tensor bytes only; no CPU model forward. */
#include "lie/qwen_gdn_weights.h"
#include <assert.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads;
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { ++reads;return __real_pread(fd,p,n,at); }
static char header[8192],index_json[8192];static size_t hlen,ilen,total;static unsigned tensors;
static size_t lengths[20];
static void append(char *out,size_t *at,const char *format,...) {
    va_list ap;va_start(ap,format);int n=vsnprintf(out+*at,8192-*at,format,ap);va_end(ap);
    assert(n>0 && (size_t)n<8192-*at);*at+=(size_t)n;
}
static void tensor(const char *name,const char *dtype,const char *shape,size_t bytes) {
    append(header,&hlen,"%s\"language_model.model.layers.0.linear_attn.%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,dtype,shape,total,total+bytes);
    append(index_json,&ilen,"%s\"language_model.model.layers.0.linear_attn.%s\":\"all.safetensors\"",tensors?",":"",name);
    lengths[tensors++]=bytes;total+=bytes;
}
static void model_prefix_marker(void) {
    append(header,&hlen,"%s\"language_model.model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[%zu,%zu]}",tensors?",":"",total,total+2);
    append(index_json,&ilen,"%s\"language_model.model.embed_tokens.weight\":\"all.safetensors\"",tensors?",":"");
    lengths[tensors++]=2;total+=2;
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while (n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static void filled(const unsigned char *p,size_t n,unsigned value) { for (size_t i=0;i<n;++i) assert(p[i]==value); }
int main(void) {
    char dir[]="gdn-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *names[]={"in_proj_qkv","in_proj_z","in_proj_b","in_proj_a","out_proj"};unsigned ns[]={10240,6144,48,48,32};
    for (unsigned i=0;i<5;++i) for (unsigned j=0;j<3;++j) {
        char name[64],shape[64];unsigned k=i==4?6144:32;snprintf(name,sizeof(name),"%s.%s",names[i],j==0?"weight":j==1?"scales":"biases");
        snprintf(shape,sizeof(shape),"[%u,%u]",ns[i],k/(j?32:8));tensor(name,j?"BF16":"U32",shape,(size_t)ns[i]*k/(j?16:2));
    }
    tensor("conv1d.weight","BF16","[10240,4,1]",81920);tensor("A_log","BF16","[48]",96);
    tensor("dt_bias","BF16","[48]",96);tensor("norm.weight","BF16","[128]",256);model_prefix_marker();
    append(header,&hlen,"}");append(index_json,&ilen,"}}");
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)hlen>>(8*i));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);size_t at=0;
    for (unsigned i=0;i<tensors;++i) { memset(payload+at,(int)i+1,lengths[i]);at+=lengths[i]; }write_all(shard,payload,total);free(payload);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_error e={0};lie_weight_index *idx=NULL;assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
    lie_qwen_mlx_config c={.hidden=32,.layers=1,.layer_types={LIE_QWEN_LINEAR},.key_heads=16,.value_heads=48,.key_dim=128,.value_dim=128,.conv_kernel=4,.bits=4,.group_size=32};
    lie_qwen_gdn_weights *w=NULL;size_t before=reads;lie_status open_status=lie_qwen_gdn_weights_open(idx,&c,0,&w,&e);
    if(open_status!=LIE_OK || reads!=before)fprintf(stderr,"GDN open status=%u reads=%zu before=%zu error=%s\n",(unsigned)open_status,reads,before,e.message);
    assert(open_status==LIE_OK && reads==before);
    lie_qwen_gdn_weight_layout l;assert(lie_qwen_gdn_weights_layout(w,&l,&e)==LIE_OK && l.payload_bytes==total-2 && l.parameter_bytes==82560);
    unsigned char *raw=malloc(l.input_raw.bytes+16);assert(raw);memset(raw,0xa5,l.input_raw.bytes+16);
    assert(lie_qwen_gdn_weights_matrix(w,0,raw,l.input_raw.bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_gdn_weights_matrix(w,0,raw,l.input_raw.bytes,&e)==LIE_OK);
    size_t offsets[]={0,l.input_raw.scales_offset,l.input_raw.biases_offset};
    for (unsigned j=0;j<3;++j) { size_t offset=offsets[j];for (unsigned i=0;i<4;++i) { filled(raw+offset,lengths[3*i+j],3*i+j+1);offset+=lengths[3*i+j]; } }
    filled(raw+l.input_raw.bytes,16,0xa5);free(raw);raw=malloc(l.output_raw.bytes);assert(raw);
    assert(lie_qwen_gdn_weights_matrix(w,1,raw,l.output_raw.bytes,&e)==LIE_OK);
    filled(raw,l.output_raw.words_bytes,13);filled(raw+l.output_raw.scales_offset,lengths[13],14);filled(raw+l.output_raw.biases_offset,lengths[14],15);free(raw);
    raw=malloc(l.parameter_bytes+16);assert(raw);memset(raw,0xa5,l.parameter_bytes+16);
    assert(lie_qwen_gdn_weights_parameters(w,raw,l.parameter_bytes,&e)==LIE_OK);filled(raw,81920,16);filled(raw+l.norm_offset,256,19);
    for (unsigned j=0;j<48;++j) for (unsigned i=0;i<4;++i) {
        assert(raw[l.a_log_offset+4*j+i]==(i<2?0:17));assert(raw[l.dt_bias_offset+4*j+i]==(i<2?0:18));
    }
    filled(raw+l.parameter_bytes,16,0xa5);free(raw);lie_qwen_gdn_weights_close(&w);lie_qwen_gdn_weights_close(&w);
    c.hidden=64;assert(lie_qwen_gdn_weights_open(idx,&c,0,&w,&e)==LIE_INVALID && !w);c.hidden=32;
    c.layer_types[0]=LIE_QWEN_ATTENTION;assert(lie_qwen_gdn_weights_open(idx,&c,0,&w,&e)==LIE_INVALID && !w);c.layer_types[0]=LIE_QWEN_LINEAR;
    assert(lie_qwen_gdn_weights_open(idx,&c,1,&w,&e)==LIE_INVALID && !w);
    assert(!ftruncate(shard,0));assert(lie_qwen_gdn_weights_open(idx,&c,0,&w,&e)==LIE_OK);raw=malloc(l.parameter_bytes);assert(raw);
    assert(lie_qwen_gdn_weights_parameters(w,raw,l.parameter_bytes,&e)==LIE_BACKEND_FAILED);free(raw);lie_qwen_gdn_weights_close(&w);
    lie_weight_index_close(&idx);assert(!close(shard));assert(!unlinkat(fd,"all.safetensors",0));assert(!unlinkat(fd,"model.safetensors.index.json",0));assert(!close(fd)&&!rmdir(dir));
    puts("Qwen DeltaNet weight binding, exact stacked bytes and parameter expansion: PASS (CPU ONLY)");return 0;
}
