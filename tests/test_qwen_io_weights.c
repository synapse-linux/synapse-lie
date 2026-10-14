/* SPDX-License-Identifier: MIT */
/* Synthetic checkpoint bytes only; no CPU original-weight forward. */
#include "lie/qwen_io_weights.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads,fail_at;
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if(++reads==fail_at) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
static char header[4096],index_json[4096];static size_t hlen,ilen,total;static unsigned tensors;
static void append(char *p,size_t *at,const char *fmt,...) { va_list ap;va_start(ap,fmt);int n=vsnprintf(p+*at,4096-*at,fmt,ap);va_end(ap);assert(n>0 && (size_t)n<4096-*at);*at+=(size_t)n; }
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while(n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
int main(void) {
    char dir[]="io-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *stem[]={"language_model.model.embed_tokens","language_model.lm_head"};
    for(unsigned i=0;i<2;++i)for(unsigned j=0;j<3;++j) {
        char name[128];snprintf(name,sizeof(name),"%s.%s",stem[i],j==0?"weight":j==1?"scales":"biases");size_t n=129*64/(j?16:2);
        append(header,&hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[129,%u],\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,j?"BF16":"U32",64/(j?32:8),total,total+n);
        append(index_json,&ilen,"%s\"%s\":\"all.safetensors\"",tensors?",":"",name);++tensors;total+=n;
    }
    append(header,&hlen,"}");append(index_json,&ilen,"}}");
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for(unsigned i=0;i<8;++i)prefix[i]=(unsigned char)((uint64_t)hlen>>(8*i));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);for(size_t i=0;i<total;++i)payload[i]=(unsigned char)(i*73+i/61);write_all(shard,payload,total);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_error e={0};lie_weight_index *idx=NULL;assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
    lie_qwen_mlx_config c={.hidden=64,.vocab=129,.bits=4,.group_size=32};lie_qwen_io_weights *w=NULL;size_t before=reads;
    assert(lie_qwen_io_weights_open(idx,&c,&w,&e)==LIE_OK && reads==before);
    lie_qwen_io_weight_layout l;assert(lie_qwen_io_weights_layout(w,&l,&e)==LIE_OK && l.payload_bytes==total && l.head_frag.padded_rows==256);
    unsigned char raw[256];
    for(unsigned head=0;head<2;++head)for(unsigned first=0;first<=128;first+=128) {
        memset(raw,0xa5,sizeof(raw));assert(lie_qwen_io_weights_read(w,head,first,1,raw+1,40,&e)==LIE_OK);
        size_t base=head*l.head_raw.bytes;assert(!memcmp(raw+1,payload+base+first*32,32));
        assert(!memcmp(raw+33,payload+base+l.head_raw.scales_offset+first*4,4));assert(!memcmp(raw+37,payload+base+l.head_raw.biases_offset+first*4,4));
        assert(raw[0]==0xa5 && raw[41]==0xa5);
    }
    before=reads;assert(lie_qwen_io_weights_read(w,0,129,1,raw,sizeof(raw),&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_io_weights_read(w,0,128,2,raw,sizeof(raw),&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_io_weights_read(w,0,0,1,raw,39,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_io_weights_read(w,2,0,1,raw,sizeof(raw),&e)==LIE_INVALID && reads==before);
    fail_at=reads+2;assert(lie_qwen_io_weights_read(w,0,0,1,raw,sizeof(raw),&e)==LIE_BACKEND_FAILED);fail_at=0;
    lie_qwen_io_weights_close(&w);lie_qwen_io_weights_close(&w);
    c.vocab=128;assert(lie_qwen_io_weights_open(idx,&c,&w,&e)==LIE_INVALID && !w);c.vocab=129;
    c.hidden=32;assert(lie_qwen_io_weights_open(idx,&c,&w,&e)==LIE_INVALID && !w);c.hidden=64;
    c.bits=8;assert(lie_qwen_io_weights_open(idx,&c,&w,&e)==LIE_INVALID && !w);c.bits=4;
    assert(lie_qwen_io_weights_open(idx,&c,&w,&e)==LIE_OK);assert(!ftruncate(shard,0));assert(lie_qwen_io_weights_read(w,1,128,1,raw,sizeof(raw),&e)==LIE_BACKEND_FAILED);
    lie_qwen_io_weights_close(&w);lie_weight_index_close(&idx);free(payload);assert(!close(shard));assert(!unlinkat(fd,"all.safetensors",0));assert(!unlinkat(fd,"model.safetensors.index.json",0));assert(!close(fd)&&!rmdir(dir));
    puts("Independent embedding/head bindings, boundary rows and read failures: PASS (CPU ONLY)");return 0;
}
