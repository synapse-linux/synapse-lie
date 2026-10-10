/* SPDX-License-Identifier: MIT */
/* Synthetic checkpoint bytes and calibration only; no CPU model forward. */
#include "lie/qwen_hc_weights.h"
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
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if (++reads==fail_at) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
static char header[16384],index_json[16384];static size_t hlen,ilen,total;static unsigned tensors;
static size_t lengths[20],norm_offset;
static const char *stem="language_model.model.layers.0.attn_hyper_connection";
static void append(char *out,size_t *at,const char *format,...) {
    va_list ap;va_start(ap,format);int n=vsnprintf(out+*at,16384-*at,format,ap);va_end(ap);
    assert(n>0 && (size_t)n<16384-*at);*at+=(size_t)n;
}
static void tensor(const char *name,const char *dtype,const char *shape,size_t bytes) {
    append(header,&hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,dtype,shape,total,total+bytes);
    append(index_json,&ilen,"%s\"%s\":\"all.safetensors\"",tensors?",":"",name);
    lengths[tensors++]=bytes;total+=bytes;
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while (n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static void filled(const unsigned char *p,size_t n,unsigned value) { for (size_t i=0;i<n;++i) assert(p[i]==value); }
static void norms(int fd,uint16_t value,uint16_t last) {
    unsigned char raw[4096];
    for (unsigned layer=0;layer<10;++layer) {
        unsigned v=layer==9?last:value;for (unsigned i=0;i<sizeof(raw);i+=2) { raw[i]=(unsigned char)v;raw[i+1]=(unsigned char)(v>>8); }
        assert(pwrite(fd,raw,sizeof(raw),(off_t)(8+hlen+norm_offset+layer*sizeof(raw)))==(ssize_t)sizeof(raw));
    }
}
int main(void) {
    char dir[]="hc-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *names[]={"input_mix_weight_down","block_inject_weight","input_mix_weight_up"};unsigned rows[]={32,4,2048},cols[]={2048,2048,32};
    for (unsigned i=0;i<3;++i) for (unsigned j=0;j<3;++j) {
        char name[256],shape[64];snprintf(name,sizeof(name),"%s.%s.%s",stem,names[i],j==0?"weight":j==1?"scales":"biases");
        snprintf(shape,sizeof(shape),"[%u,%u]",rows[i],cols[i]/(j?32:8));tensor(name,j?"BF16":"U32",shape,(size_t)rows[i]*cols[i]/(j?16:2));
    }
    norm_offset=total;
    for (unsigned i=0;i<10;++i) { char name[256];snprintf(name,sizeof(name),"language_model.model.layers.%u.attn_hyper_connection.hc_norm.weight",i);tensor(name,"BF16","[2048]",4096); }
    tensor("language_model.model.embed_tokens.weight","BF16","[1,1]",2);
    append(header,&hlen,"}");append(index_json,&ilen,"}}");
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)hlen>>(8*i));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);size_t offset=0;
    for (unsigned i=0;i<tensors;++i) { memset(payload+offset,(int)i+1,lengths[i]);offset+=lengths[i]; }write_all(shard,payload,total);free(payload);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_hc_weights *w=NULL;
    lie_qwen_mlx_config c={.hidden=512,.layers=10,.hc_streams=4,.hc_lowrank=32,.bits=4,.group_size=32};
    norms(shard,0x3f80,0);assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
    size_t before=reads;assert(lie_qwen_hc_weights_open(idx,&c,stem,1,&w,&e)==LIE_OK && reads==before);
    lie_qwen_hc_weight_layout l;assert(lie_qwen_hc_weights_layout(w,&l,&e)==LIE_OK && l.payload_bytes==norm_offset+4096 && l.scale_bytes==8192);
    unsigned char *raw=malloc(l.down_raw.bytes+16);assert(raw);memset(raw,0xa5,l.down_raw.bytes+16);
    assert(lie_qwen_hc_weights_matrix(w,0,raw,l.down_raw.bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_hc_weights_matrix(w,0,raw,l.down_raw.bytes,&e)==LIE_OK);
    size_t offsets[]={0,l.down_raw.scales_offset,l.down_raw.biases_offset};
    for (unsigned j=0;j<3;++j) { size_t at=offsets[j];for (unsigned i=0;i<2;++i) { filled(raw+at,lengths[3*i+j],3*i+j+1);at+=lengths[3*i+j]; } }
    filled(raw+l.down_raw.bytes,16,0xa5);free(raw);raw=malloc(l.up_raw.bytes);assert(raw);
    assert(lie_qwen_hc_weights_matrix(w,1,raw,l.up_raw.bytes,&e)==LIE_OK);
    filled(raw,l.up_raw.words_bytes,7);filled(raw+l.up_raw.scales_offset,lengths[7],8);filled(raw+l.up_raw.biases_offset,lengths[8],9);free(raw);
    lie_qwen_norm_convention detected={0};lie_status detect_status=lie_qwen_norm_detect(idx,&c,&detected,&e);
    if(detect_status!=LIE_OK || detected.mode!=LIE_QWEN_NORM_SCALE || detected.payload_bytes!=40960 || detected.median!=1)
        fprintf(stderr,"HC norm status=%u mode=%u bytes=%llu median=%g min=%g max=%g error=%s\n",(unsigned)detect_status,(unsigned)detected.mode,(unsigned long long)detected.payload_bytes,detected.median,detected.minimum_mean,detected.maximum_mean,e.message);
    assert(detect_status==LIE_OK && detected.mode==LIE_QWEN_NORM_SCALE && detected.payload_bytes==40960 && detected.median==1);
    raw=malloc(l.scale_bytes+2);assert(raw);memset(raw,0xa5,l.scale_bytes+2);
    for (unsigned m=1;m<=2;++m) {
        assert(lie_qwen_hc_weights_scale(w,(lie_qwen_norm_mode)m,raw+1,l.scale_bytes,&e)==LIE_OK);
        uint32_t bits=m==1?0x3f800000:0x40000000;
        for (unsigned i=0;i<2048;++i) for (unsigned j=0;j<4;++j) assert(raw[1+4*i+j]==(unsigned char)(bits>>(8*j)));
        assert(raw[0]==0xa5 && raw[l.scale_bytes+1]==0xa5);
    }
    before=reads;assert(lie_qwen_hc_weights_scale(w,0,raw,l.scale_bytes,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_hc_weights_scale(w,LIE_QWEN_NORM_SCALE,raw,l.scale_bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    fail_at=reads+1;assert(lie_qwen_hc_weights_scale(w,LIE_QWEN_NORM_SCALE,raw,l.scale_bytes,&e)==LIE_BACKEND_FAILED);fail_at=0;free(raw);
    lie_qwen_hc_weights_close(&w);lie_qwen_hc_weights_close(&w);
    assert(lie_qwen_hc_weights_open(idx,&c,stem,0,&w,&e)==LIE_OK);assert(lie_qwen_hc_weights_layout(w,&l,&e)==LIE_OK && l.down_raw.rows==32);lie_qwen_hc_weights_close(&w);
    c.hidden=1024;assert(lie_qwen_hc_weights_open(idx,&c,stem,1,&w,&e)==LIE_INVALID && !w);c.hidden=512;
    c.layers=11;before=reads;assert(lie_qwen_norm_detect(idx,&c,&detected,&e)==LIE_INVALID && reads==before);c.layers=10;
    lie_weight_index_close(&idx);
    const uint16_t values[]={0,0x3f00,0x3f40,0x7fc0};
    for (unsigned t=0;t<4;++t) {
        norms(shard,values[t],t?values[t]:0x3f80);assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
        detected=(lie_qwen_norm_convention){.mode=LIE_QWEN_NORM_SCALE,.layers=99};lie_qwen_norm_convention saved=detected;
        lie_status status=lie_qwen_norm_detect(idx,&c,&detected,&e);
        if (!t) { assert(status==LIE_OK && detected.mode==LIE_QWEN_NORM_DELTA && detected.median==0); }
        else assert(status==LIE_INVALID && !memcmp(&saved,&detected,sizeof(saved)));
        if (t==3) {
            assert(lie_qwen_hc_weights_open(idx,&c,stem,1,&w,&e)==LIE_OK);raw=malloc(8192);assert(raw);
            assert(lie_qwen_hc_weights_scale(w,LIE_QWEN_NORM_SCALE,raw,8192,&e)==LIE_INVALID);free(raw);lie_qwen_hc_weights_close(&w);
        }
        lie_weight_index_close(&idx);
    }
    norms(shard,0x3f80,0x3f80);assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);assert(lie_qwen_hc_weights_open(idx,&c,stem,1,&w,&e)==LIE_OK);
    assert(!ftruncate(shard,0));raw=malloc(8192);assert(raw);assert(lie_qwen_hc_weights_scale(w,LIE_QWEN_NORM_SCALE,raw,8192,&e)==LIE_BACKEND_FAILED);free(raw);
    lie_qwen_hc_weights_close(&w);lie_weight_index_close(&idx);assert(!close(shard));assert(!unlinkat(fd,"all.safetensors",0));assert(!unlinkat(fd,"model.safetensors.index.json",0));assert(!close(fd)&&!rmdir(dir));
    puts("Qwen HC byte binding, scale conversion and conservative convention detection: PASS (CPU ONLY)");return 0;
}
