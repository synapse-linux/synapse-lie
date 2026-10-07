/* SPDX-License-Identifier: MIT */
/* Sparse synthetic file and actual bounded I/O owners; no neural forward.
 * mlock/munlock are deterministic HOST controls, not RAM-fit evidence. */
#include "lie/table_pages.h"
#include "lie/qwen_ple_host.h"
#include "lie/io_pool.h"
#include "lie/io.h"
#include "qwen_model_fixture.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static lie_error error;
static unsigned lock_calls,unlock_calls,refuse_lock,refuse_unlock;
static atomic_uint preads;
static atomic_uint_fast64_t bytes_read;
static uint64_t read_fail_offset;
int __wrap_mlock(const void *p,size_t n) {
    assert(p && n);++lock_calls;
    if(lock_calls==refuse_lock) {errno=ENOMEM;return -1;}
    return 0;
}
int __wrap_munlock(const void *p,size_t n) {
    assert(p && n);++unlock_calls;
    if(unlock_calls==refuse_unlock) {errno=EIO;return -1;}
    return 0;
}
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) {
    atomic_fetch_add(&preads,1);atomic_fetch_add(&bytes_read,n);
    if(read_fail_offset && (uint64_t)at==read_fail_offset) {errno=EIO;return -1;}
    return __real_pread(fd,p,n,at);
}
static void ok(lie_status r) {
    if(r!=LIE_OK)fprintf(stderr,"Status %u: %s\n",(unsigned)r,error.message);
    assert(r==LIE_OK);
}
typedef struct {
    const lie_table_page_range *ranges;uint32_t count,readers;
    void *scratch;size_t bytes;const lie_io_batch *batch;
} request;
static lie_status run(const lie_io_task *task,void *arg,size_t bytes,lie_error *e) {
    assert(bytes==sizeof(request));request *r=arg;
    if(lie_io_task_cancelled(task))return LIE_CANCELLED;
    return lie_table_pages_prefetch(r->ranges,r->count,r->readers,r->scratch,r->bytes,r->batch,e);
}
static void wait_notice(lie_wake *wake) {
    struct pollfd fd={lie_wake_fd(wake,LIE_WAKE_NOTICE),POLLIN,0};
    int r;do {r=poll(&fd,1,5000);} while(r<0 && errno==EINTR);
    assert(r==1 && (fd.revents&POLLIN));
}
static void drain(lie_wake *wake) {
    lie_wake_events events;ok(lie_wake_drain(wake,&events,&error));
}
static lie_status submit(lie_io *io,lie_wake *wake,const request *r) {
    lie_io_ticket t;assert(lie_io_submit(io,run,r,sizeof(*r),&t)==LIE_IO_OK);
    for(;;) {
        drain(wake);lie_io_result c;lie_io_status s=lie_io_take_ticket(io,t,&c);
        assert(s==LIE_IO_OK || s==LIE_IO_WOULD_BLOCK);
        if(s==LIE_IO_OK) {
            lie_status result=c.status;assert(!c.cancelled);
            assert(lie_io_release(io,t)==LIE_IO_OK);return result;
        }
        wait_notice(wake);
    }
}
static lie_status omit(void *arg,uint32_t n,lie_io_item f,void *ctx,lie_error *e) {
    (void)arg;(void)n;(void)f;(void)ctx;(void)e;return LIE_OK;
}
static lie_status duplicate(void *arg,uint32_t n,lie_io_item f,void *ctx,lie_error *e) {
    (void)arg;assert(n);lie_status r=f(ctx,0,e);assert(r==LIE_OK);return f(ctx,0,e);
}
static void mapped_ranges(lie_weight_mapping *m,const void *data,size_t n,uint64_t data_offset) {
    lie_table_page_range ranges[9]={{m,data,n}};
    for(uint32_t i=1;i<9;++i)ranges[i]=(lie_table_page_range){m,(const char*)data+32*i,17+i};
    lie_table_page_sizes s;ok(lie_table_pages_plan(ranges,9,8,&s,&error));
    assert(s.jobs==10 && s.readers==8 && s.source_bytes==n+172);
    assert(s.scratch_bytes>=8u*(size_t)LIE_TABLE_PREFETCH_READ_BYTES);
    void *scratch=malloc(s.scratch_bytes);assert(scratch);
    lie_table_page_sizes unchanged=s;
    assert(lie_table_pages_plan(ranges,9,0,&s,&error)==LIE_INVALID && !memcmp(&s,&unchanged,sizeof(s)));
    unsigned before=atomic_load(&preads);
    assert(lie_table_pages_prefetch(ranges,9,8,scratch,s.scratch_bytes-1,NULL,&error)==LIE_BUFFER_SMALL);
    assert(lie_table_pages_prefetch(ranges,9,8,scratch,s.scratch_bytes,NULL,&error)==LIE_INVALID);
    _Alignas(uint32_t) unsigned char bad_alignment[16];
    assert(lie_weight_mapping_lock_span(m,data,4,(uint32_t *)(bad_alignment+1),&error)==LIE_INVALID);
    assert(lie_weight_mapping_lock_span(m,data,4,(uint32_t *)data,&error)==LIE_INVALID);
    assert(lie_weight_mapping_read_span(m,data,4,(void *)m,&error)==LIE_INVALID);
    assert(atomic_load(&preads)==before);
    lie_io_batch no_work={NULL,omit},repeated={NULL,duplicate};
    assert(lie_table_pages_prefetch(ranges,9,8,scratch,s.scratch_bytes,&no_work,&error)==LIE_BACKEND_FAILED);
    assert(lie_table_pages_prefetch(ranges,9,8,scratch,s.scratch_bytes,&repeated,&error)==LIE_INVALID);
    lie_wake *wake=NULL;lie_wake_options wo={8,lie_wake_storage()};ok(lie_wake_create(&wo,&wake,&error));
    lie_io_pool *pool=NULL;lie_io_pool_options po={8,SIZE_MAX};ok(lie_io_pool_create_sized(&po,s.jobs,wake,&pool,&error));
    lie_io *io=NULL;lie_io_options qo={4,sizeof(request),SIZE_MAX,1};assert(lie_io_create_notified(&qo,wake,&io)==LIE_IO_OK);
    request r={ranges,9,8,scratch,s.scratch_bytes,lie_io_pool_batch(pool)};
    atomic_store(&preads,0);atomic_store(&bytes_read,0);ok(submit(io,wake,&r));
    assert(atomic_load(&preads)==10 && atomic_load(&bytes_read)==s.source_bytes);
    /* A failed first span still drains every other invoked span. */
    atomic_store(&preads,0);atomic_store(&bytes_read,0);read_fail_offset=data_offset;
    assert(submit(io,wake,&r)==LIE_BACKEND_FAILED);
    assert(atomic_load(&preads)==10 && atomic_load(&bytes_read)==s.source_bytes);
    read_fail_offset=0;
    lie_table_page_locks locks={0};uint32_t locked=2;
    lock_calls=unlock_calls=0;refuse_lock=4;
    ok(lie_table_pages_lock(ranges,9,&locks,&locked,&error));
    assert(!locked && !locks.held && lock_calls==4 && unlock_calls==3 && !lie_weight_mapping_locked_views(m));
    lock_calls=unlock_calls=0;refuse_lock=4;refuse_unlock=1;
    assert(lie_table_pages_lock(ranges,9,&locks,&locked,&error)==LIE_BACKEND_FAILED);
    assert(!locked && locks.held==3 && lie_weight_mapping_locked_views(m)==3);
    lie_weight_mapping *borrowed=m;assert(lie_weight_mapping_close(&borrowed,&error)==LIE_INVALID && borrowed==m);
    refuse_unlock=0;ok(lie_table_pages_unlock(&locks,&error));assert(!lie_weight_mapping_locked_views(m));
    refuse_lock=0;ok(lie_table_pages_lock(ranges,9,&locks,&locked,&error));assert(locked && locks.complete && locks.held==9);
    ok(lie_table_pages_unlock(&locks,&error));
    assert(lie_io_stop(io)==LIE_IO_OK);
    for(;;) {drain(wake);lie_status x=lie_io_pool_close(&pool,&error);if(x==LIE_OK)break;assert(x==LIE_INVALID);wait_notice(wake);}
    for(;;) {drain(wake);lie_io_status x=lie_io_close(&io);if(x==LIE_IO_OK)break;assert(x==LIE_IO_BUSY);wait_notice(wake);}
    ok(lie_wake_close(&wake,&error));free(scratch);
}
static void ple_array_order(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);
    lie_weight_index *index=NULL;lie_qwen_ple_weights *w=NULL;lie_qwen_ple_host *host=NULL;
    ok(lie_weight_index_open(f.directory,&index,&error));ok(lie_qwen_ple_weights_open(index,&f.config,0,&w,&error));
    ok(lie_qwen_ple_weights_check(w,&error));ok(lie_qwen_ple_host_create(w,16,UINT64_MAX,&host,&error));
    lie_table_page_range ranges[6];memset(ranges,0,sizeof(ranges));uint32_t count=77;
    assert(lie_qwen_ple_host_page_ranges(host,ranges,5,&count,&error)==LIE_BUFFER_SMALL && count==77 && !ranges[0].data);
    ok(lie_qwen_ple_host_page_ranges(host,ranges,6,&count,&error));assert(count==6);
    assert(ranges[0].bytes==7*16 && ranges[1].bytes==29*16);
    for(unsigned i=2;i<6;++i)assert(ranges[i].bytes==(i%2?29u:7u)*2);
    lie_qwen_ple_weight_layout l;ok(lie_qwen_ple_weights_layout(w,&l,&error));
    lie_table_page_sizes s;ok(lie_table_pages_plan(ranges,6,8,&s,&error));assert(s.source_bytes==l.table_bytes && s.jobs==6);
    lie_table_page_locks locks={0};uint32_t locked;ok(lie_table_pages_lock(ranges,6,&locks,&locked,&error));assert(locked);
    assert(lie_qwen_ple_host_close(&host,&error)==LIE_INVALID && host);
    ok(lie_table_pages_unlock(&locks,&error));ok(lie_qwen_ple_host_close(&host,&error));
    lie_qwen_ple_weights_close(&w);lie_weight_index_close(&index);qwen_model_fixture_close(&f);
}
int main(void) {
    atomic_init(&preads,0);atomic_init(&bytes_read,0);
    char path[]="table-pages-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
    size_t n=LIE_TABLE_PREFETCH_READ_BYTES+37;char header[256];
    int len=snprintf(header,sizeof(header),"{\"bytes\":{\"dtype\":\"U8\",\"shape\":[%zu],\"data_offsets\":[0,%zu]}}",n,n);
    assert(len>0 && (size_t)len<sizeof(header));unsigned char prefix[8];
    for(unsigned i=0;i<8;++i)prefix[i]=(unsigned char)((uint64_t)len>>(8*i));
    assert(write(fd,prefix,8)==8 && write(fd,header,(size_t)len)==len);
    assert(ftruncate(fd,8+len+(off_t)n)==0);
    lie_weight_file *file=NULL;lie_weight_mapping *mapping=NULL;const void *data=NULL;
    ok(lie_weight_open(path,&file,&error));ok(lie_weight_mapping_open(file,&mapping,&error));
    ok(lie_weight_mapping_view(mapping,0,0,n,&data,&error));mapped_ranges(mapping,data,n,8+(uint64_t)len);
    ok(lie_weight_mapping_close(&mapping,&error));lie_weight_close(&file);assert(close(fd)==0 && unlink(path)==0);
    ple_array_order();return 0;
}
