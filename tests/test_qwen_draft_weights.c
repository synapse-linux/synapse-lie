/* SPDX-License-Identifier: MIT */
/* Sparse checkpoint byte/ID/ownership controls only; no model arithmetic. */
#include "lie/qwen_draft_weights.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads,fail_read;
static unsigned fail_alloc;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if(++reads==fail_read) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t bytes) { if(fail_alloc && --fail_alloc==0)return NULL;return __real_calloc(n,bytes); }
static char header[4096],index_json[4096];static size_t hlen,ilen,total;
static void append(char *p,size_t *at,const char *fmt,...) {
    va_list ap;va_start(ap,fmt);int n=vsnprintf(p+*at,4096-*at,fmt,ap);va_end(ap);assert(n>0 && (size_t)n<4096-*at);*at+=(size_t)n;
}
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while(n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
int main(int argc,char **argv) {
    if(argc==3 && !strcmp(argv[1],"--ids")) {
        char *end=NULL;unsigned long value=strtoul(argv[2],&end,10);assert(end && !*end && value<=1048576);
        uint32_t vocab=(uint32_t)value;
        for(uint32_t i=0;i<lie_qwen_draft_default_count(vocab);++i) { uint32_t id;assert(lie_qwen_draft_default_id(vocab,i,&id,NULL)==LIE_OK);printf("%u\n",id); }
        return 0;
    }
    assert(argc==1);lie_error e={0};uint32_t id=123;
    assert(!lie_qwen_draft_default_count(0) && !lie_qwen_draft_default_count(1048577));
    assert(lie_qwen_draft_default_count(249344)==79591);
    assert(lie_qwen_draft_default_id(249344,73620,&id,&e)==LIE_OK && id==73623);
    assert(lie_qwen_draft_default_id(249344,79590,&id,&e)==LIE_OK && id==248076);
    id=123;assert(lie_qwen_draft_default_id(0,0,&id,&e)==LIE_INVALID && id==123);
    const uint32_t vocab=73630,columns=32;
    char dir[]="draft-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *stems[]={"language_model.model.embed_tokens","language_model.lm_head"};
    for(unsigned mat=0;mat<2;++mat)for(unsigned plane=0;plane<3;++plane) {
        char name[128];snprintf(name,sizeof(name),"%s.%s",stems[mat],plane==0?"weight":plane==1?"scales":"biases");
        size_t n=(size_t)vocab*columns/(plane?16:2);
        append(header,&hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[%zu,%zu]}",total?",":"",name,plane?"BF16":"U32",vocab,columns/(plane?32:8),total,total+n);
        append(index_json,&ilen,"%s\"%s\":\"all.safetensors\"",total?",":"",name);total+=n;
    }
    append(header,&hlen,"}");append(index_json,&ilen,"}}");
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);
    unsigned char prefix[8];for(unsigned b=0;b<8;++b)prefix[b]=(unsigned char)((uint64_t)hlen>>(8*b));write_all(shard,prefix,8);write_all(shard,header,hlen);
    unsigned char *payload=malloc(total);assert(payload);
    for(size_t i=0;i<total;++i)payload[i]=(unsigned char)(i*73u+(i>>8)+(i>>16)*17u);
    write_all(shard,payload,total);int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);
    write_all(map,index_json,ilen);assert(!close(map));
    lie_weight_index *idx=NULL;lie_qwen_io_weights *io=NULL;lie_qwen_draft_weights *w=NULL;
    assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);
    lie_qwen_mlx_config c={.hidden=columns,.vocab=vocab,.bits=4,.group_size=32};size_t before=reads;
    assert(lie_qwen_io_weights_open(idx,&c,&io,&e)==LIE_OK && reads==before);
    for(unsigned at=1;at<=3;++at) { fail_alloc=at;assert(lie_qwen_draft_weights_open(io,&w,&e)==LIE_RESOURCE_LIMIT && !w && reads==before);fail_alloc=0; }
    assert(lie_qwen_draft_weights_open(io,&w,&e)==LIE_OK && reads==before);
    lie_qwen_draft_weight_view v;assert(lie_qwen_draft_weights_view(w,&v,&e)==LIE_OK);
    assert(v.raw.rows<vocab && v.raw.rows>73620 && v.fragment.padded_rows%128==0 && v.ids_bytes==(size_t)v.raw.rows*8);
    unsigned char *raw=malloc(v.raw.bytes),*scratch=malloc(v.scratch_bytes),*ids=malloc(v.ids_bytes),*packed=malloc(v.fragment.bytes);assert(raw && scratch && ids && packed);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes-1,scratch,v.scratch_bytes,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,scratch,v.scratch_bytes-1,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,raw,v.scratch_bytes,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_draft_weights_read(w,(char*)w+sizeof(void*),v.raw.bytes,scratch,v.scratch_bytes,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,(char*)w+sizeof(void*),v.scratch_bytes,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_draft_weights_ids(w,ids,v.ids_bytes-1,&e)==LIE_BUFFER_SMALL);
    assert(lie_qwen_draft_weights_ids(w,w,v.ids_bytes,&e)==LIE_INVALID);
    assert(lie_qwen_draft_weights_ids(w,(void*)(UINTPTR_MAX-3),v.ids_bytes,&e)==LIE_INVALID);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,scratch,v.scratch_bytes,&e)==LIE_OK);
    assert(lie_qwen_draft_weights_ids(w,ids,v.ids_bytes,&e)==LIE_OK);
    lie_qwen_io_weight_layout full;assert(lie_qwen_io_weights_layout(io,&full,&e)==LIE_OK);
    const size_t full_offsets[]={0,full.head_raw.scales_offset,full.head_raw.biases_offset};
    const size_t offsets[]={0,v.raw.scales_offset,v.raw.biases_offset};
    for(uint32_t row=0;row<v.raw.rows;++row) {
        assert(lie_qwen_draft_default_id(vocab,row,&id,&e)==LIE_OK);
        for(unsigned b=0;b<8;++b)assert(ids[(size_t)row*8+b]==(b<4?(unsigned char)(id>>(8*b)):0));
        for(unsigned plane=0;plane<3;++plane) {
            size_t n=columns/(plane?16:2);
            assert(!memcmp(raw+offsets[plane]+(size_t)row*n,payload+full.head_raw.bytes+full_offsets[plane]+(size_t)id*n,n));
        }
    }
    assert(lie_affine4_pack(v.raw.rows,columns,raw,v.raw.bytes,packed,v.fragment.bytes,&e)==LIE_OK);
    /* Original fragment layout zero-pads vocabulary tails, without a new ID. */
    for(uint32_t row=v.raw.rows;row<v.fragment.padded_rows;++row) {
        for(unsigned lane=0;lane<4;++lane) {
            size_t word=((size_t)(row/64)*8+(row%64)/8)*32+(row%8)*4+lane;
            assert(!memcmp(packed+word*4,"\0\0\0\0",4));
        }
        assert(!memcmp(packed+v.fragment.scales_offset+(size_t)row*2,"\0\0",2));
        assert(!memcmp(packed+v.fragment.biases_offset+(size_t)row*2,"\0\0",2));
    }
    for(unsigned at=1;at<=3;++at) { fail_read=reads+at;assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,scratch,v.scratch_bytes,&e)==LIE_BACKEND_FAILED);fail_read=0; }
    lie_qwen_draft_weights *saved=w;assert(lie_qwen_draft_weights_open(io,&w,&e)==LIE_INVALID && w==saved);
    lie_qwen_draft_weights_close(&w);lie_qwen_draft_weights_close(&w);
    const int64_t custom[]={9,3,9,0,(int64_t)vocab+5,3};
    lie_qwen_draft_selection selection={1,sizeof(selection),LIE_QWEN_DRAFT_IDS,0,custom,6,SIZE_MAX};
    before=reads;assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_OK && reads==before);
    assert(lie_qwen_draft_weights_view(w,&v,&e)==LIE_OK && v.raw.rows==3);
    assert(lie_qwen_draft_weights_read(w,raw,v.raw.bytes,scratch,v.scratch_bytes,&e)==LIE_OK);
    assert(lie_qwen_draft_weights_ids(w,ids,v.ids_bytes,&e)==LIE_OK);
    const uint32_t selected[]={0,3,9};const uint32_t *loan=NULL;uint32_t selected_count=0;
    assert(lie_qwen_draft_weights_map_host(w,&loan,&selected_count,&e)==LIE_OK && selected_count==3 && !memcmp(loan,selected,sizeof(selected)));
    for(uint32_t row=0;row<3;++row) {
        assert(lie_qwen_draft_weights_id(w,row,&id,&e)==LIE_OK && id==selected[row]);
        for(unsigned b=0;b<8;++b)assert(ids[(size_t)row*8+b]==(b<4?(unsigned char)(id>>(8*b)):0));
        const size_t selected_offsets[]={0,v.raw.scales_offset,v.raw.biases_offset};
        for(unsigned plane=0;plane<3;++plane) {
            size_t bytes=columns/(plane?16:2);
            assert(!memcmp(raw+selected_offsets[plane]+(size_t)row*bytes,payload+full.head_raw.bytes+full_offsets[plane]+(size_t)id*bytes,bytes));
        }
    }
    lie_qwen_draft_weights_close(&w);
    selection.kind=LIE_QWEN_DRAFT_PREFIX;selection.prefix=7;
    assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_OK);
    assert(lie_qwen_draft_weights_view(w,&v,&e)==LIE_OK && v.raw.rows==7);
    for(uint32_t i=0;i<7;++i)assert(lie_qwen_draft_weights_id(w,i,&id,&e)==LIE_OK && id==i);
    lie_qwen_draft_weights_close(&w);selection.prefix=0;before=reads;
    assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_OK && !w && reads==before);
    selection.kind=LIE_QWEN_DRAFT_ALL;
    assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_OK && !w && reads==before);
    const int64_t negative[]={-1,0};selection.kind=LIE_QWEN_DRAFT_IDS;selection.ids=negative;selection.count=2;
    assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_UNSUPPORTED && !w && reads==before);
    selection.kind=LIE_QWEN_DRAFT_PREFIX;selection.prefix=7;selection.metadata_budget_bytes=1;
    assert(lie_qwen_draft_weights_open_selected(io,&selection,&w,&e)==LIE_RESOURCE_LIMIT && !w);
    lie_qwen_io_weights_close(&io);lie_weight_index_close(&idx);
    free(payload);free(raw);free(scratch);free(ids);free(packed);assert(!close(shard));
    assert(!unlinkat(fd,"all.safetensors",0) && !unlinkat(fd,"model.safetensors.index.json",0) && !close(fd) && !rmdir(dir));
    puts("Default/custom/prefix draft-head bytes, maps, ALL alias admission and ownership faults PASS (HOST BYTES ONLY)");return 0;
}
