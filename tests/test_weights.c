/* SPDX-License-Identifier: MIT */
/* Synthetic bytes only: no model forward, GPU or performance measurement. */
#include "lie/weights.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

static size_t read_bytes, read_calls, short_limit;
static uint64_t last_end;
static int interrupts, force_eof, change_fd=-1, change_after;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd, void *out, size_t n, off_t offset) {
    ++read_calls;
    if (interrupts) { --interrupts; errno=EINTR; return -1; }
    if (force_eof) return 0;
    if (short_limit && n>short_limit) n=short_limit;
    ssize_t got=__real_pread(fd,out,n,offset);
    if (got>0) { read_bytes+=(size_t)got; last_end=(uint64_t)offset+(uint64_t)got; }
    if (change_fd>=0) {
        if (!change_after) { assert(!ftruncate(change_fd,0)); change_fd=-1; }
        else --change_after;
    }
    return got;
}
typedef struct { char path[64]; int fd; size_t start; } fixture;
static lie_error error;
static unsigned maps,unmaps;static int fail_map,fail_unmap,change_on_map=-1;
void *__real_mmap(void *,size_t,int,int,int,off_t);
void *__wrap_mmap(void *p,size_t bytes,int prot,int flags,int fd,off_t at) {
    ++maps;assert(prot==PROT_READ && flags==MAP_PRIVATE && at==0);
    if(fail_map) { fail_map=0;errno=ENOMEM;return MAP_FAILED; }
    void *m=__real_mmap(p,bytes,prot,flags,fd,at);
    if(change_on_map>=0) { assert(!ftruncate(change_on_map,0));change_on_map=-1; }
    return m;
}
int __real_munmap(void *,size_t);
int __wrap_munmap(void *p,size_t bytes) { ++unmaps;if(fail_unmap) { fail_unmap=0;errno=EIO;return -1; }return __real_munmap(p,bytes); }
static void *foreign_mapping_close(void *arg) {
    lie_weight_mapping *m=arg,*saved=m;lie_error e={0};
    assert(lie_weight_mapping_check(m,&e)==LIE_OK && lie_weight_mapping_close(&m,&e)==LIE_WRONG_OWNER && m==saved);return NULL;
}
static void write_all(int fd, const void *data, size_t n) {
    const unsigned char *p=data;
    while (n) { ssize_t got=write(fd,p,n); assert(got>0); p+=got; n-=(size_t)got; }
}
static fixture make(const char *header, const void *data, size_t n) {
    fixture f={.path="weights-fixture-XXXXXX",.fd=-1};
    f.fd=mkstemp(f.path); assert(f.fd>=0);
    size_t bytes=(strlen(header)+7)/8*8; unsigned char prefix[8];
    for (unsigned i=0;i<8;++i) prefix[i]=(unsigned char)((uint64_t)bytes>>(8*i));
    write_all(f.fd,prefix,8); write_all(f.fd,header,strlen(header));
    for (size_t i=strlen(header);i<bytes;++i) write_all(f.fd," ",1);
    write_all(f.fd,data,n); f.start=8+bytes;
    return f;
}
static void drop(fixture *f) { assert(!close(f->fd)); assert(!unlink(f->path)); f->fd=-1; }
static lie_weight_file *open_fixture(fixture *f) {
    lie_weight_file *w=NULL;
    read_bytes=read_calls=0;
    assert(lie_weight_open(f->path,&w,&error)==LIE_OK && w);
    assert(read_bytes==f->start && last_end==f->start); /* No payload at open. */
    return w;
}
static void bad(const char *header, size_t bytes) {
    unsigned char payload[32]={0}; assert(bytes<=sizeof(payload));
    fixture f=make(header,payload,bytes); lie_weight_file *w=NULL;
    assert(lie_weight_open(f.path,&w,&error)!=LIE_OK && !w);
    drop(&f);
}
static void headers(void) {
    const char *invalid[]={
        "[]", "{", "{} x", " {}", "{\"x\":null}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0],\"extra\":0}}",
        "{\"x\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]},\"\\u0078\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"BAD\",\"shape\":[0],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[01],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[0.0],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[0e0],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"F32\",\"shape\":[NaN],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[18446744073709551616],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[9223372036854775807,3],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[0,1,1,1,1,1,1,1,1],\"data_offsets\":[0,0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[1,0]}}",
        "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0,0]}}",
        "{\"__metadata__\":{\"a\":1}}",
        "{\"__metadata__\":{\"a\":\"1\",\"\\u0061\":\"2\"}}",
        "{\"__metadata__\":{},\"__metadata__\":{}}",
        "{\"\\ud800\":{}}", "{\"\\udc00\":{}}", "{\"\\u0000\":{}}",
        "{\"\xc0\x80\":{}}", "{\"\xed\xa0\x80\":{}}", "{\"\xf4\x90\x80\x80\":{}}"
    };
    for (size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i) bad(invalid[i],0);
    bad("{}",1); /* Unindexed payload. */
    bad("{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}}",2); /* Hole. */
    bad("{\"x\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,2]}}",2);
    bad("{\"a\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"b\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}",3);
    fixture f=make("{\"\\ud83d\\ude00\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]},\"__metadata__\":{\"format\":\"pt\"}}",NULL,0);
    lie_weight_file *w=open_fixture(&f);
    assert(lie_weight_find(w,"\xf0\x9f\x98\x80")!=SIZE_MAX);
    lie_weight_close(&w); lie_weight_close(&w); drop(&f);
    f=make("{}",NULL,0);
    unsigned char huge[]={1,0,64,0,0,0,0,0}; assert(pwrite(f.fd,huge,8,0)==8);
    assert(lie_weight_open(f.path,&w,&error)==LIE_RESOURCE_LIMIT && !w); drop(&f);
    f=make("{}",NULL,0); assert(!ftruncate(f.fd,7));
    assert(lie_weight_open(f.path,&w,&error)==LIE_INVALID && !w); drop(&f);
    assert(lie_weight_open("/dev/null",&w,&error)==LIE_INVALID && !w);
    assert(lie_weight_open(NULL,&w,&error)==LIE_INVALID);
    char long_header[700], name[LIE_WEIGHT_NAME_LIMIT+2];
    memset(name,'x',sizeof(name)-1); name[sizeof(name)-1]=0;
    snprintf(long_header,sizeof(long_header),"{\"%s\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}",name);
    bad(long_header,0);
    name[LIE_WEIGHT_NAME_LIMIT]=0;
    snprintf(long_header,sizeof(long_header),"{\"%s\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}",name);
    f=make(long_header,NULL,0); w=open_fixture(&f);
    assert(lie_weight_find(w,name)==0); lie_weight_close(&w); drop(&f);
    puts("Strict bounded Safetensors grammar/extents: PASS");
}
static void io(void) {
    unsigned char data[]={7,8,9,10}, out[6]={0};
    fixture f=make("{\"z\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[2,4]},\"a\":{\"dtype\":\"U16\",\"shape\":[],\"data_offsets\":[0,2]}}",data,4);
    interrupts=1; short_limit=3;
    lie_weight_file *w=open_fixture(&f); short_limit=0;
    assert(lie_weight_count(w)==2 && lie_weight_find(w,"a")==0 && lie_weight_find(w,"z")==1);
    assert(lie_weight_find(w,"absent")==SIZE_MAX && !lie_weight_at(w,2));
    assert(lie_weight_at(w,0)->rank==0 && lie_weight_at(w,0)->bytes==2);
    size_t before=read_bytes;
    assert(lie_weight_read(w,1,1,out+1,1,&error)==LIE_OK && out[1]==10 && out[0]==0 && out[2]==0);
    assert(read_bytes==before+1 && last_end==f.start+4);
    assert(lie_weight_read(w,1,UINT64_MAX,out,1,&error)==LIE_INVALID);
    assert(lie_weight_read(w,1,1,out,2,&error)==LIE_INVALID);
    assert(lie_weight_read(w,1,0,NULL,1,&error)==LIE_INVALID);
    assert(lie_weight_read(w,SIZE_MAX,0,out,1,&error)==LIE_INVALID);
    assert(lie_weight_read(w,1,2,NULL,0,&error)==LIE_OK);
    force_eof=1; assert(lie_weight_read(w,0,0,out,2,&error)==LIE_BACKEND_FAILED); force_eof=0;
    interrupts=2; short_limit=1;
    assert(lie_weight_read(w,0,0,out,2,&error)==LIE_OK && out[0]==7 && out[1]==8); short_limit=0;
    change_fd=f.fd;
    assert(lie_weight_read(w,0,0,out,2,&error)==LIE_BACKEND_FAILED); /* Mutation after read. */
    before=read_calls;
    assert(lie_weight_read(w,0,0,out,2,&error)==LIE_BACKEND_FAILED && read_calls==before);
    lie_weight_close(&w); drop(&f);
    f=make("{\"x\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[0,4]}}",data,4);
    char link[80]; snprintf(link,sizeof(link),"%s-link",f.path); assert(!symlink(f.path,link));
    assert(lie_weight_open(link,&w,&error)==LIE_OK);
    assert(!unlink(link) && !symlink("missing-fixture",link));
    assert(lie_weight_read(w,0,0,out,4,&error)==LIE_OK && !memcmp(out,data,4));
    assert(!unlink(link)); lie_weight_close(&w); drop(&f);
    puts("Metadata-only open, pinned FD, range reads, EINTR/short reads and mutation: PASS");
}
static fixture tensor_file(const char *dtype, unsigned n, unsigned width, const void *p, size_t bytes) {
    char header[256];
    snprintf(header,sizeof(header),"{\"t\":{\"dtype\":\"%s\",\"shape\":[%u,%u],\"data_offsets\":[0,%zu]}}",dtype,n,width,bytes);
    return make(header,p,bytes);
}
static void rows(void) {
    unsigned char words[96], scales[12], biases[12];
    for (unsigned i=0;i<sizeof(words);++i) words[i]=(unsigned char)(i*73);
    for (unsigned i=0;i<sizeof(scales);++i) { scales[i]=(unsigned char)(i+100); biases[i]=(unsigned char)(i+200); }
    fixture f[]={tensor_file("U32",3,8,words,96),tensor_file("BF16",3,2,scales,12),tensor_file("BF16",3,2,biases,12)};
    lie_weight_file *w[3]; for (unsigned i=0;i<3;++i) w[i]=open_fixture(&f[i]);
    lie_affine4 *a=NULL;
    assert(lie_affine4_bind(w[0],0,w[1],0,w[2],0,&a,&error)==LIE_OK);
    assert(lie_affine4_rows(a)==3 && lie_affine4_columns(a)==64);
    unsigned char out[80]; memset(out,0xab,sizeof(out)); size_t before=read_bytes;
    assert(lie_affine4_read_rows(a,1,1,out,sizeof(out),&error)==LIE_OK);
    assert(read_bytes-before==40 && !memcmp(out,words+32,32) && !memcmp(out+32,scales+4,4) && !memcmp(out+36,biases+4,4));
    assert(out[40]==0xab); before=read_calls;
    assert(lie_affine4_read_rows(a,0,2,out,79,&error)==LIE_BUFFER_SMALL && read_calls==before);
    assert(lie_affine4_read_rows(a,UINT32_MAX,1,out,80,&error)==LIE_INVALID);
    assert(lie_affine4_read_rows(a,3,1,out,80,&error)==LIE_INVALID);
    assert(lie_affine4_read_rows(a,0,0,out,80,&error)==LIE_INVALID);
    const lie_affine4 *stack[]={a,a};lie_affine4_layout joined;
    assert(lie_affine4_stack_plan(stack,2,&joined,&error)==LIE_OK && joined.rows==6 && joined.bytes==240);
    unsigned char combined[241];memset(combined,0xa5,sizeof(combined));before=read_calls;
    assert(lie_affine4_stack_read(stack,2,combined,239,&error)==LIE_BUFFER_SMALL && read_calls==before);
    assert(lie_affine4_stack_read(stack,2,combined,sizeof(combined),&error)==LIE_OK);
    assert(!memcmp(combined,words,96) && !memcmp(combined+96,words,96));
    assert(!memcmp(combined+192,scales,12) && !memcmp(combined+204,scales,12));
    assert(!memcmp(combined+216,biases,12) && !memcmp(combined+228,biases,12) && combined[240]==0xa5);
    assert(lie_affine4_stack_plan(stack,0,&joined,&error)==LIE_INVALID);
    assert(lie_affine4_stack_plan(stack,65,&joined,&error)==LIE_INVALID);
    const lie_affine4 *missing[]={a,NULL};assert(lie_affine4_stack_plan(missing,2,&joined,&error)==LIE_INVALID);
    change_fd=f[0].fd; change_after=2;
    assert(lie_affine4_read_rows(a,0,1,out,80,&error)==LIE_BACKEND_FAILED); /* Earlier shard changed during third read. */
    lie_affine4_close(&a); lie_affine4_close(&a);
    assert(lie_affine4_bind(w[1],0,w[1],0,w[2],0,&a,&error)==LIE_INVALID && !a);
    assert(lie_affine4_bind(w[0],0,w[1],SIZE_MAX,w[2],0,&a,&error)==LIE_INVALID && !a);
    for (unsigned i=0;i<3;++i) { lie_weight_close(&w[i]); drop(&f[i]); }
    puts("Cross-shard affine4 binding and bounded row staging: PASS");
}
static void packing(void) {
    const unsigned char linear[]={0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe,0x80,0x3f,0,0xbf};
    const unsigned char golden[]={0x80,0x80,0x91,0x91,0xa2,0xa2,0xb3,0xb3,0xc4,0xc4,0xd5,0xd5,0xe6,0xe6,0xf7,0xf7};
    unsigned char one[2560];
    assert(lie_affine4_pack(1,32,linear,sizeof(linear),one,sizeof(one),&error)==LIE_OK);
    assert(!memcmp(one,golden,sizeof(golden)) && one[2048]==0x80 && one[2049]==0x3f && one[2304]==0 && one[2305]==0xbf);
    const unsigned ns[]={1,8,63,64,65,127,128,129};
    for (unsigned ni=0;ni<sizeof(ns)/sizeof(*ns);++ni) for (unsigned k=32;k<=96;k+=32) {
        unsigned n=ns[ni]; lie_affine4_layout in,out;
        assert(lie_affine4_plan(n,k,0,&in,&error)==LIE_OK && lie_affine4_plan(n,k,1,&out,&error)==LIE_OK);
        unsigned char *raw=malloc(in.bytes+2),*packed=malloc(out.bytes+2);
        assert(raw && packed); unsigned char *src=raw+1,*dst=packed+1; /* Unaligned. */
        raw[0]=raw[in.bytes+1]=packed[0]=packed[out.bytes+1]=0x5a;
        uint32_t random=0x2134567;
        for (size_t i=0;i<in.bytes;++i) { random^=random<<13; random^=random>>17; random^=random<<5; src[i]=(unsigned char)random; }
        assert(lie_affine4_pack(n,k,src,in.bytes,dst,out.bytes,&error)==LIE_OK);
        /* Independent inverse address calculation from each original (row,K).
         * Exercise all lane nibbles, tile boundaries, ragged N and zero padding. */
        for (unsigned row=0;row<out.padded_rows;++row) for (unsigned col=0;col<k;++col) {
            unsigned group=col/32, local=col%32, lane=(local%8)/2;
            unsigned slot=(local/8)+(local%2)*4;
            size_t word=((size_t)(row/64)*(k/32)+group)*256+(row%64)*4+lane;
            unsigned got=(dst[word*4+slot/2]>>(4*(slot%2)))&15;
            unsigned want=row<n?(src[(size_t)row*(k/2)+col/2]>>(4*(col%2)))&15:0;
            assert(got==want);
        }
        for (unsigned row=0;row<out.padded_rows;++row) for (unsigned g=0;g<k/32;++g) for (unsigned byte=0;byte<2;++byte) {
            size_t from=((size_t)row*(k/32)+g)*2+byte, to=((size_t)g*out.padded_rows+row)*2+byte;
            assert(dst[out.scales_offset+to]==(row<n?src[in.scales_offset+from]:0));
            assert(dst[out.biases_offset+to]==(row<n?src[in.biases_offset+from]:0));
        }
        assert(raw[0]==0x5a && raw[in.bytes+1]==0x5a && packed[0]==0x5a && packed[out.bytes+1]==0x5a);
        memset(dst,0x42,out.bytes);
        assert(lie_affine4_pack(n,k,src,in.bytes-1,dst,out.bytes,&error)==LIE_BUFFER_SMALL && dst[0]==0x42);
        assert(lie_affine4_pack(n,k,src,in.bytes,dst,out.bytes-1,&error)==LIE_BUFFER_SMALL && dst[0]==0x42);
        assert(lie_affine4_pack(n,k,dst,out.bytes,dst,out.bytes,&error)==LIE_INVALID && dst[0]==0x42);
        free(raw); free(packed);
    }
    lie_affine4_layout plan;
    assert(lie_affine4_plan(1,31,0,&plan,&error)==LIE_INVALID);
    assert(lie_affine4_plan(0,32,0,&plan,&error)==LIE_INVALID);
    assert(lie_affine4_plan(UINT32_MAX,32,1,&plan,&error)==LIE_INVALID);
    assert(lie_affine4_plan(1,32,2,&plan,&error)==LIE_INVALID);
    puts("24 affine32 fragment shapes, inverse nibble identity, BF16 bits and bounds: PASS");
}
static void planes(void) {
    unsigned char raw[192],params[24],out[80];
    for (unsigned i=0;i<sizeof(raw);++i) raw[i]=(unsigned char)i;
    for (unsigned i=0;i<sizeof(params);++i) params[i]=(unsigned char)(i+100);
    fixture files[]={make("{\"t\":{\"dtype\":\"U32\",\"shape\":[2,3,8],\"data_offsets\":[0,192]}}",raw,192),
        make("{\"t\":{\"dtype\":\"BF16\",\"shape\":[2,3,2],\"data_offsets\":[0,24]}}",params,24)};
    lie_weight_file *w=open_fixture(&files[0]),*s=open_fixture(&files[1]);lie_affine4 *a=NULL;
    assert(lie_affine4_bind(w,0,s,0,s,0,&a,&error)==LIE_INVALID && !a);
    assert(lie_affine4_bind_plane(w,0,s,0,s,0,2,&a,&error)==LIE_INVALID && !a);
    assert(lie_affine4_bind_plane(w,0,s,0,s,0,1,&a,&error)==LIE_OK);
    assert(lie_affine4_rows(a)==3 && lie_affine4_columns(a)==64);
    assert(lie_affine4_read_rows(a,1,2,out,sizeof(out),&error)==LIE_OK);
    assert(!memcmp(out,raw+128,64) && !memcmp(out+64,params+16,8) && !memcmp(out+72,params+16,8));
    lie_affine4_close(&a);lie_weight_close(&w);lie_weight_close(&s);drop(&files[0]);drop(&files[1]);
}
static void mapping(void) {
    unsigned char payload[240];for(size_t i=0;i<sizeof(payload);++i)payload[i]=(unsigned char)(i*73+i/7);
    fixture f=make("{\"w\":{\"dtype\":\"U32\",\"shape\":[2,3,8],\"data_offsets\":[0,192]},\"s\":{\"dtype\":\"BF16\",\"shape\":[2,3,2],\"data_offsets\":[192,216]},\"b\":{\"dtype\":\"BF16\",\"shape\":[2,3,2],\"data_offsets\":[216,240]}}",payload,sizeof(payload));
    lie_weight_file *w=open_fixture(&f);lie_weight_mapping *m=NULL;size_t before=read_calls;
    assert(lie_weight_mapping_storage()>0 && lie_weight_mapping_extent(w)==f.start+sizeof(payload));
    fail_map=1;assert(lie_weight_mapping_open(w,&m,&error)==LIE_RESOURCE_LIMIT && !m && read_calls==before);
    assert(lie_weight_mapping_open(w,&m,&error)==LIE_OK && read_calls==before && lie_weight_mapping_file(m)==w);
    const void *view=NULL;size_t wi=lie_weight_find(w,"w");
    assert(lie_weight_mapping_view(m,wi,128,64,&view,&error)==LIE_OK && !memcmp(view,payload+128,64));
    const void *saved=view;assert(lie_weight_mapping_view(m,wi,190,3,&view,&error)==LIE_INVALID && view==saved);
    assert(lie_weight_mapping_view(m,SIZE_MAX,0,1,&view,&error)==LIE_INVALID && view==saved);
    lie_affine4 *a=NULL;assert(lie_affine4_bind_plane(w,wi,w,lie_weight_find(w,"s"),w,lie_weight_find(w,"b"),1,&a,&error)==LIE_OK);
    lie_row_source rows;assert(lie_affine4_shared_file(a)==w && lie_affine4_mapped_rows(a,m,7,&rows,&error)==LIE_OK && rows.group==7 && rows.rows==3);
    assert(!memcmp(rows.planes[0],payload+96,96) && !memcmp(rows.planes[1],payload+204,12) && !memcmp(rows.planes[2],payload+228,12));
    pthread_t t;assert(!pthread_create(&t,NULL,foreign_mapping_close,m) && !pthread_join(t,NULL));
    fail_unmap=1;lie_weight_mapping *handle=m;assert(lie_weight_mapping_close(&m,&error)==LIE_BACKEND_FAILED && m==handle && !memcmp(rows.planes[0],payload+96,96));
    lie_affine4_close(&a);assert(lie_weight_mapping_close(&m,&error)==LIE_OK && !m);
    assert(lie_weight_mapping_open(w,&m,&error)==LIE_OK);assert(!ftruncate(f.fd,0));
    assert(lie_weight_mapping_check(m,&error)==LIE_BACKEND_FAILED && lie_weight_mapping_view(m,wi,0,1,&view,&error)==LIE_BACKEND_FAILED);
    assert(lie_weight_mapping_close(&m,&error)==LIE_OK);assert(lie_weight_mapping_open(w,&m,&error)==LIE_BACKEND_FAILED && !m);
    lie_weight_close(&w);drop(&f);
    f=make("{\"x\":{\"dtype\":\"U8\",\"shape\":[240],\"data_offsets\":[0,240]}}",payload,sizeof(payload));w=open_fixture(&f);
    change_on_map=f.fd;fail_unmap=1;assert(lie_weight_mapping_open(w,&m,&error)==LIE_BACKEND_FAILED && m);
    assert(lie_weight_mapping_close(&m,&error)==LIE_OK && !m);lie_weight_close(&w);drop(&f);
    assert(maps==4 && unmaps==5);
    puts("Read-only FD maps: no eager read, mapped plane offsets, bounds, foreign close, mutation and failed unmap retirement PASS (HOST ONLY)");
}
int main(void) {
    headers(); io(); rows(); packing();planes();mapping();
    puts("C17 weight loading/packing: PASS (NOT-INFERENCE)");
    return 0;
}
