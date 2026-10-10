/* SPDX-License-Identifier: MIT */
/* Synthetic checkpoint byte binding only; no CPU model forward. */
#include "lie/qwen_moe_weights.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads,fail_at;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if (++reads==fail_at) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
static char header[16384],index_json[16384];static size_t hlen,ilen,total;static unsigned tensors;
static size_t lengths[22];static unsigned planes[22];
static const char *stem="language_model.model.layers.0.mlp";
static void append(char *out,size_t *at,const char *fmt,...) {
    va_list ap;va_start(ap,fmt);int n=vsnprintf(out+*at,16384-*at,fmt,ap);va_end(ap);
    assert(n>0 && (size_t)n<16384-*at);*at+=(size_t)n;
}
static void tensor(const char *name,const char *dtype,const char *shape,size_t bytes,unsigned count) {
    append(header,&hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,dtype,shape,total,total+bytes);
    append(index_json,&ilen,"%s\"%s\":\"all.safetensors\"",tensors?",":"",name);
    lengths[tensors]=bytes;planes[tensors++]=count;total+=bytes;
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while (n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static void filled(const unsigned char *p,size_t n,unsigned v) { for (size_t i=0;i<n;++i) assert(p[i]==v); }
int main(void) {
    char dir[]="moe-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");const char *parts[]={"gate","up","down"};
    for (unsigned shared=0;shared<2;++shared) for (unsigned mat=0;mat<3;++mat) for (unsigned j=0;j<3;++j) {
        unsigned rows=mat==2?64:32,cols=mat==2?32:64,count=shared?1:2;char name[256],shape[64];
        snprintf(name,sizeof(name),"%s.%s.%s_proj.%s",stem,shared?"shared_expert":"switch_mlp",parts[mat],j==0?"weight":j==1?"scales":"biases");
        if (shared) snprintf(shape,sizeof(shape),"[%u,%u]",rows,cols/(j?32:8));else snprintf(shape,sizeof(shape),"[2,%u,%u]",rows,cols/(j?32:8));
        tensor(name,j?"BF16":"U32",shape,(size_t)count*rows*cols/(j?16:2),count);
    }
    char name[256];snprintf(name,sizeof(name),"%s.gate.weight",stem);tensor(name,"BF16","[2,64]",256,1);
    for (unsigned j=0;j<3;++j) {
        char shape[32];snprintf(name,sizeof(name),"%s.shared_expert_gate.%s",stem,j==0?"weight":j==1?"scales":"biases");
        snprintf(shape,sizeof(shape),"[1,%u]",64/(j?32:8));tensor(name,j?"BF16":"U32",shape,64/(j?16:2),1);
    }
    append(header,&hlen,"}");append(index_json,&ilen,"}}");assert(tensors==22);
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)hlen>>(8*i));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);size_t offset=0;
    for (unsigned i=0;i<tensors;++i) { for (unsigned j=0;j<planes[i];++j) memset(payload+offset+j*lengths[i]/planes[i],(int)(i+1+j*64),lengths[i]/planes[i]);offset+=lengths[i]; }
    write_all(shard,payload,total);free(payload);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_moe_weights *w=NULL;
    lie_qwen_mlx_config c={.hidden=64,.experts=2,.top_k=2,.moe_width=32,.shared_width=32,.bits=4,.group_size=32};
    assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);size_t before=reads;
    assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_OK && reads==before);
    lie_qwen_moe_weight_layout l;assert(lie_qwen_moe_weights_layout(w,&l,&e)==LIE_OK && l.experts==3 && l.payload_bytes==total && l.router_source_bytes==256 && l.router_bytes==384);
    assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_INVALID && reads==before);
    for (unsigned expert=0;expert<3;++expert) for (unsigned mat=0;mat<3;++mat) {
        lie_affine4_layout raw=mat==2?l.down_raw:l.gate_raw;unsigned char *p=malloc(raw.bytes+16);assert(p);memset(p,0xa5,raw.bytes+16);
        before=reads;assert(lie_qwen_moe_weights_expert(w,expert,mat,p,raw.bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
        assert(lie_qwen_moe_weights_expert(w,expert,mat,p,raw.bytes,&e)==LIE_OK);
        size_t at[]={0,raw.scales_offset,raw.biases_offset};unsigned first=(expert==2?9:0)+3*mat;
        for (unsigned j=0;j<3;++j) filled(p+at[j],lengths[first+j]/planes[first+j],first+j+1+(expert==1?64:0));
        filled(p+raw.bytes,16,0xa5);free(p);
    }
    unsigned char p[512];memset(p,0xa5,sizeof(p));before=reads;
    assert(lie_qwen_moe_weights_expert(w,3,0,p,sizeof(p),&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_moe_weights_expert(w,0,3,p,sizeof(p),&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_moe_weights_router(w,p,255,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_moe_weights_router(w,NULL,256,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_moe_weights_router(w,p,256,&e)==LIE_OK);filled(p,256,19);filled(p+256,256,0xa5);
    assert(lie_qwen_moe_weights_shared_gate(w,p,l.shared_gate_raw.bytes,&e)==LIE_OK);
    filled(p,l.shared_gate_raw.words_bytes,20);filled(p+l.shared_gate_raw.scales_offset,4,21);filled(p+l.shared_gate_raw.biases_offset,4,22);
    fail_at=reads+2;assert(lie_qwen_moe_weights_shared_gate(w,p,sizeof(p),&e)==LIE_BACKEND_FAILED);fail_at=0;
    lie_qwen_moe_weights_close(&w);lie_qwen_moe_weights_close(&w);before=reads;
    c.experts=1;c.top_k=1;assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_INVALID && !w);c.experts=2;c.top_k=2;
    c.hidden=96;assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_INVALID && !w);c.hidden=64;
    c.shared_width=64;assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_INVALID && !w);c.shared_width=32;
    assert(lie_qwen_moe_weights_open(idx,&c,"missing",&w,&e)==LIE_INVALID && !w && reads==before);
    assert(lie_qwen_moe_weights_open(idx,&c,stem,&w,&e)==LIE_OK);assert(!ftruncate(shard,0));
    assert(lie_qwen_moe_weights_router(w,p,sizeof(p),&e)==LIE_BACKEND_FAILED);
    assert(lie_qwen_moe_weights_shared_gate(w,p,sizeof(p),&e)==LIE_BACKEND_FAILED);
    lie_qwen_moe_weights_close(&w);lie_weight_index_close(&idx);assert(!close(shard));
    assert(!unlinkat(fd,"all.safetensors",0));assert(!unlinkat(fd,"model.safetensors.index.json",0));assert(!close(fd)&&!rmdir(dir));
    puts("Qwen MoE routed/shared plane binding, exact bytes and loading failures: PASS (CPU ONLY)");return 0;
}
