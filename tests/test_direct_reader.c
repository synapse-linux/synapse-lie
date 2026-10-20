/* SPDX-License-Identifier: MIT */
/* Byte I/O and deferred-copy lifetime controls, never CPU model inference. */
#define _GNU_SOURCE 1
#include "lie/direct_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>
typedef struct {void *dst;const void *src;size_t bytes;} job;
typedef struct {
    job jobs[8];uint64_t issued,done,target[2];unsigned count,recorded[2];
    unsigned allocs,pinned_allocs,copies,records,waits,drains,releases,max_pending;
    unsigned fail_copy,fail_record,fail_wait,fail_release;
    char trace[128];unsigned trace_n;
} backend;
static unsigned io_calls,io_refuse,io_error,io_intr;
ssize_t __real_preadv(int,const struct iovec *,int,off_t);
ssize_t __wrap_preadv(int fd,const struct iovec *v,int count,off_t at) {
    assert(count==1 && !(at%LIE_DIRECT_READ_ALIGN) && !((uintptr_t)v->iov_base%LIE_DIRECT_READ_ALIGN) && !(v->iov_len%LIE_DIRECT_READ_ALIGN));
    ++io_calls;if(io_calls==io_refuse) {errno=EINVAL;return -1;}
    if(io_calls==io_error) {errno=EIO;return -1;}
    if(io_calls==io_intr) {errno=EINTR;return -1;}
    return __real_preadv(fd,v,count,at);
}
static void trace(backend *b,char c,unsigned slot) {
    assert(b->trace_n+2<sizeof(b->trace));b->trace[b->trace_n++]=c;b->trace[b->trace_n++]=(char)('0'+slot);b->trace[b->trace_n]=0;
}
static void retire(backend *b,uint64_t target) {
    assert(target<=b->issued);
    while(b->done<target) {assert(b->count);job j=b->jobs[0];memcpy(j.dst,j.src,j.bytes);--b->count;++b->done;memmove(b->jobs,b->jobs+1,b->count*sizeof(job));}
}
static lie_status allocate(void *ctx,size_t n,uint32_t pinned,void **out,lie_error *e) {
    (void)e;backend *b=ctx;*out=malloc(n);assert(*out);++b->allocs;b->pinned_allocs+=pinned;return LIE_OK;
}
static lie_status release(void *ctx,void *p,uint32_t pinned,lie_error *e) {
    (void)pinned;(void)e;backend *b=ctx;++b->releases;if(b->releases==b->fail_release)return LIE_BACKEND_FAILED;
    assert(!b->count);free(p);--b->allocs;return LIE_OK;
}
static lie_status copy(void *ctx,void *dst,const void *src,size_t n,uint32_t blocking,uint32_t slot,lie_error *e) {
    (void)e;backend *b=ctx;assert(b->count<8);++b->copies;
    b->jobs[b->count++]=(job){dst,src,n};++b->issued;if(b->count>b->max_pending)b->max_pending=b->count;
    if(!blocking) {assert(slot<2);b->recorded[slot]=0;trace(b,'C',slot);}
    else assert(slot==UINT32_MAX);
    if(b->copies==b->fail_copy)return LIE_BACKEND_FAILED; /* Already submitted. */
    if (blocking) {
        retire(b, b->issued);
    }
    return LIE_OK;
}
static lie_status record(void *ctx,uint32_t slot,lie_error *e) {
    (void)e;backend *b=ctx;++b->records;trace(b,'R',slot);
    if(b->records==b->fail_record)return LIE_BACKEND_FAILED;
    b->recorded[slot]=1;b->target[slot]=b->issued;return LIE_OK;
}
static lie_status wait(void *ctx,uint32_t slot,lie_error *e) {
    (void)e;backend *b=ctx;++b->waits;trace(b,'W',slot);
    if(b->waits==b->fail_wait)return LIE_BACKEND_FAILED;
    retire(b,b->recorded[slot]?b->target[slot]:b->issued);return LIE_OK;
}
static lie_status drain(void *ctx,lie_error *e) {(void)e;backend *b=ctx;++b->drains;retire(b,b->issued);return LIE_OK;}
static lie_error error;
static lie_direct_reader_sizes plan;
static lie_direct_reader *create(backend *b,size_t fallback) {
    lie_direct_reader_backend api={1,sizeof(api),b,allocate,release,copy,record,wait,drain};lie_direct_reader *r=NULL;
    assert(lie_direct_reader_create(&api,plan.total_bytes+fallback,&r,&error)==LIE_OK);return r;
}
static void reset_io(void) {io_calls=io_refuse=io_error=io_intr=0;}
typedef struct {lie_direct_reader *reader;lie_weight_source source;lie_direct_host *host;lie_status result;} foreign;
static void *host_thread(void *ctx) {
    foreign *f=ctx;f->result=lie_direct_reader_host(f->reader,&f->source,0,16384,&f->host,&error);return NULL;
}
static void host_controls(const lie_weight_source *whole,const unsigned char *gold) {
    lie_weight_source small=*whole;small.offset+=1;small.bytes=13;
    backend b={0};lie_direct_reader *r=create(&b,(size_t)whole->bytes);lie_direct_host *h=NULL;
    assert(lie_direct_reader_host(r,&small,0,1,&h,&error)==LIE_RESOURCE_LIMIT && !h && !b.allocs);
    assert(lie_direct_reader_host(r,&small,0,16384,&h,&error)==LIE_OK && !lie_direct_host_pinned(h));
    assert(!((uintptr_t)lie_direct_host_data(h)%8) && lie_direct_host_bytes(h)==13 && !memcmp(lie_direct_host_data(h),gold+1,13));
    assert(b.allocs==1 && b.releases==1); /* Original unpinned alignment clone. */
    assert(lie_direct_reader_close(&r,&error)==LIE_INVALID && r);
    b.fail_release=b.releases+1;assert(lie_direct_host_close(&h,&error)==LIE_BACKEND_FAILED && h && b.allocs==1);
    b.fail_release=0;assert(lie_direct_host_close(&h,&error)==LIE_OK && !h);
    foreign f={.reader=r,.source=small};pthread_t thread;
    assert(!pthread_create(&thread,NULL,host_thread,&f) && !pthread_join(thread,NULL));assert(f.result==LIE_WRONG_OWNER && !f.host);
    assert(lie_direct_reader_pin(r,&error)==LIE_OK);
    assert(!pthread_create(&thread,NULL,host_thread,&f) && !pthread_join(thread,NULL));assert(f.result==LIE_OK && f.host);
    assert(lie_direct_reader_unpin(r,&error)==LIE_OK && lie_direct_reader_close(&r,&error)==LIE_INVALID);
    assert(lie_direct_host_close(&f.host,&error)==LIE_OK);
    assert(lie_direct_reader_host(r,&small,1,16384,&h,&error)==LIE_OK && lie_direct_host_pinned(h));
    assert(!memcmp(lie_direct_host_data(h),gold+1,13) && b.pinned_allocs==1 && !b.copies && !b.records);
    assert(lie_direct_host_close(&h,&error)==LIE_OK && lie_direct_reader_close(&r,&error)==LIE_OK && !b.allocs);
    reset_io();b=(backend){0};r=create(&b,(size_t)whole->bytes);io_refuse=1;
    assert(lie_direct_reader_host(r,&small,1,16384,&h,&error)==LIE_OK && !lie_direct_host_pinned(h));
    assert(!memcmp(lie_direct_host_data(h),gold+1,13));lie_direct_reader_state state;
    assert(lie_direct_reader_snapshot(r,&state,&error)==LIE_OK && !state.direct && state.direct_refusals==1 && state.buffered_pieces==1);
    assert(lie_direct_host_close(&h,&error)==LIE_OK && lie_direct_reader_close(&r,&error)==LIE_OK && !b.allocs);
}
int main(void) {
    assert(lie_direct_reader_plan(&plan,&error)==LIE_OK && plan.pinned_bytes==2ull*LIE_DIRECT_READ_SLOT_BYTES);
    size_t n=2ull*LIE_DIRECT_READ_PIECE+17;char path[]="direct-reader-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
    char header[256];memset(header,' ',sizeof(header));char json[256];
    int len=snprintf(json,sizeof(json),"{\"raw\":{\"dtype\":\"U8\",\"shape\":[%zu],\"data_offsets\":[0,%zu]}}",n,n);assert(len>0 && (size_t)len<sizeof(header));memcpy(header,json,(size_t)len);
    unsigned char prefix[8]={0,1,0,0,0,0,0,0};assert(write(fd,prefix,8)==8 && write(fd,header,sizeof(header))==(ssize_t)sizeof(header));
    assert(!ftruncate(fd,(off_t)(264+n)));unsigned char markers[64];for(unsigned i=0;i<64;++i)markers[i]=(unsigned char)(i+1);
    assert(pwrite(fd,markers,64,264)==64 && pwrite(fd,markers,64,(off_t)(264+LIE_DIRECT_READ_PIECE-31))==64);
    assert(pwrite(fd,markers,17,(off_t)(264+n-17))==17 && !close(fd));
    lie_weight_file *file=NULL;assert(lie_weight_open(path,&file,&error)==LIE_OK);lie_weight_source source;
    assert(lie_weight_source_tensor(file,0,0,n,&source,&error)==LIE_OK && source.offset==264 && source.bytes==n);
    unsigned char *gold=malloc(n),*output=malloc(n);assert(gold && output);
    assert(lie_weight_source_read(&source,0,gold,n,&error)==LIE_OK);
    backend b={0};lie_direct_reader *r=create(&b,0);reset_io();
    assert(lie_direct_reader_device(r,&source,output,n,&error)==LIE_RESOURCE_LIMIT && !b.allocs && !io_calls);
    assert(lie_direct_reader_close(&r,&error)==LIE_OK);
    r=create(&b,n);io_intr=1;
    assert(lie_direct_reader_device(r,&source,output,n,&error)==LIE_OK && b.pinned_allocs==2 && b.max_pending==2 && b.count==2);
    assert(!strcmp(b.trace,"C0R0C1R1W0C0R0"));lie_direct_reader_state state;
    assert(lie_direct_reader_snapshot(r,&state,&error)==LIE_OK && state.direct && state.pending_slots==2 && state.direct_pieces==3 && state.source_bytes==n);
    assert(lie_direct_reader_close(&r,&error)==LIE_OK && !b.allocs && !b.count && !memcmp(gold,output,n));
    assert(!strcmp(b.trace,"C0R0C1R1W0C0R0W0W1"));
    for(unsigned at=1;at<=2;++at) {
        b=(backend){0};r=create(&b,n);reset_io();io_refuse=at;
        assert(lie_direct_reader_device(r,&source,output,n,&error)==LIE_OK && !memcmp(gold,output,n));
        assert(lie_direct_reader_snapshot(r,&state,&error)==LIE_OK && !state.direct && state.direct_refusals==1 && state.buffered_pieces==3);
        unsigned called=io_calls;lie_weight_source small=source;small.bytes=17;
        assert(lie_direct_reader_device(r,&small,output,n,&error)==LIE_OK && io_calls==called); /* Sticky fallback. */
        assert(lie_direct_reader_close(&r,&error)==LIE_OK && !b.allocs);
    }
    for(unsigned kind=0;kind<3;++kind) {
        b=(backend){0};r=create(&b,n);reset_io();if(!kind)b.fail_copy=1;else if(kind==1)b.fail_record=1;else io_error=1;
        assert(lie_direct_reader_device(r,&source,output,n,&error)==LIE_BACKEND_FAILED);
        assert(lie_direct_reader_snapshot(r,&state,&error)==LIE_OK && state.failed && !state.direct_refusals && !state.buffered_pieces);
        if(kind<2) {b.fail_wait=b.waits+1;unsigned held=b.allocs;assert(lie_direct_reader_close(&r,&error)==LIE_BACKEND_FAILED && r && b.allocs==held && b.count==1);b.fail_wait=0;}
        assert(lie_direct_reader_close(&r,&error)==LIE_OK && !b.allocs && !b.count);
    }
    reset_io();host_controls(&source,gold);free(gold);free(output);lie_weight_close(&file);assert(!unlink(path));
    puts("Original 64 MiB O_DIRECT pieces, two deferred slots, EINVAL fallback and borrowed host ownership: PASS (HOST ONLY)");return 0;
}
