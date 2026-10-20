/* SPDX-License-Identifier: MIT */
/* Sparse synthetic file and actual bounded I/O owners; no neural forward.
 * mlock/munlock are deterministic HOST controls, not RAM-fit evidence. */
#include "lie/table_pages.h"
#include "lie/qwen_ple_host.h"
#include "lie/qwen_ple_pipeline.h"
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
static atomic_uint fail_once,gate_reads;
static pthread_mutex_t gate_mutex=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_changed=PTHREAD_COND_INITIALIZER;
static unsigned gate_entered;
static uint32_t refuse_release;
lie_io_status __real_lie_io_release(lie_io *,lie_io_ticket);
lie_io_status __wrap_lie_io_release(lie_io *io,lie_io_ticket ticket) {
    if(refuse_release) {refuse_release=0;return LIE_IO_FAILED;}
    return __real_lie_io_release(io,ticket);
}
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
    if(atomic_load(&gate_reads)) {
        assert(!pthread_mutex_lock(&gate_mutex));++gate_entered;assert(!pthread_cond_broadcast(&gate_changed));
        while(atomic_load(&gate_reads))assert(!pthread_cond_wait(&gate_changed,&gate_mutex));
        assert(!pthread_mutex_unlock(&gate_mutex));
    }
    if(atomic_exchange(&fail_once,0)) {errno=EIO;return -1;}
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
static void gate_begin(void) {assert(!pthread_mutex_lock(&gate_mutex));gate_entered=0;atomic_store(&gate_reads,1);assert(!pthread_mutex_unlock(&gate_mutex));}
static void gate_wait(unsigned n) {assert(!pthread_mutex_lock(&gate_mutex));while(gate_entered<n)assert(!pthread_cond_wait(&gate_changed,&gate_mutex));assert(!pthread_mutex_unlock(&gate_mutex));}
static void gate_end(void) {assert(!pthread_mutex_lock(&gate_mutex));atomic_store(&gate_reads,0);assert(!pthread_cond_broadcast(&gate_changed));assert(!pthread_mutex_unlock(&gate_mutex));}
static lie_status peer(const lie_io_task *task,void *copy,size_t bytes,lie_error *e) {(void)task;(void)e;assert(copy && bytes==4);return LIE_OK;}
static void close_queue(lie_io **io,lie_wake *wake) {
    assert(lie_io_stop(*io)==LIE_IO_OK);
    for(;;) {drain(wake);lie_io_status r=lie_io_close(io);if(r==LIE_IO_OK)break;assert(r==LIE_IO_BUSY);wait_notice(wake);}
}
static void async_pages(lie_weight_mapping *m,const void *data,size_t n) {
    lie_table_page_range range={m,data,n};lie_table_page_sizes shape={0},mapped;
    ok(lie_table_pages_shape_add(&shape,n,&error));ok(lie_table_pages_shape_finish(&shape,8,&error));
    ok(lie_table_pages_plan(&range,1,8,&mapped,&error));assert(!memcmp(&shape,&mapped,sizeof(shape)));
    lie_table_pages_io_sizes s;ok(lie_table_pages_io_plan(&shape,&s,&error));
    lie_wake *wake=NULL;lie_wake_options wo={8,lie_wake_storage()};ok(lie_wake_create(&wo,&wake,&error));
    lie_io *io=NULL;lie_io_options qo={2,128,SIZE_MAX,1};assert(lie_io_create_notified(&qo,wake,&io)==LIE_IO_OK);
    lie_table_pages_io *p=NULL;unsigned before=atomic_load(&preads);
    assert(lie_table_pages_io_create(&range,1,8,io,s.total_bytes-1,&p,&error)==LIE_RESOURCE_LIMIT && !p);
    ok(lie_table_pages_io_create(&range,1,8,io,s.total_bytes,&p,&error));assert(atomic_load(&preads)==before);
    uint32_t argument=77;lie_io_ticket other;assert(lie_io_submit(io,peer,&argument,4,&other)==LIE_IO_OK);
    gate_begin();ok(lie_table_pages_io_start(p,&error));gate_wait(2);
    lie_table_pages_io_state state;ok(lie_table_pages_io_snapshot(p,&state,&error));assert(state.started && state.pending && !state.done && state.live_scratch_bytes==shape.scratch_bytes);
    assert(lie_table_pages_io_start(p,&error)==LIE_INVALID);
    assert(lie_table_pages_io_close(&p,&error)==LIE_INVALID && p);
    lie_io_state q;assert(lie_io_snapshot(io,&q)==LIE_IO_OK && !q.stopping);
    refuse_release=1;gate_end();uint32_t release_failed=0;
    for(;;) {drain(wake);lie_status r=lie_table_pages_io_step(p,&error);
        if(r==LIE_BACKEND_FAILED) {assert(!refuse_release && !release_failed++ && p);assert(lie_io_snapshot(io,&q)==LIE_IO_OK && q.borrowed==1);continue;}
        ok(r);ok(lie_table_pages_io_snapshot(p,&state,&error));if(state.done)break;wait_notice(wake);}
    assert(release_failed==1);
    assert(state.status==LIE_OK && !state.pending && !state.retiring && !state.live_scratch_bytes);
    lie_io_result result;assert(lie_io_take_ticket(io,other,&result)==LIE_IO_OK && result.status==LIE_OK && *(const uint32_t*)result.arguments==77);
    assert(lie_io_release(io,other)==LIE_IO_OK);ok(lie_table_pages_io_close(&p,&error));assert(!p);
    close_queue(&io,wake);ok(lie_wake_close(&wake,&error));
}
static void pipeline_startup(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *index=NULL;lie_qwen_model_weights *model=NULL;
    ok(lie_weight_index_open(f.directory,&index,&error));ok(lie_qwen_model_weights_bind(index,&f.config,&model,&error));ok(lie_qwen_model_weights_verify(model,&error));
    lie_qwen_ple_startup_sizes sizes;ok(lie_qwen_ple_pipeline_startup_plan(model,&sizes,&error));assert(sizes.tables==1 && sizes.readers==6 && sizes.source_bytes==720);
    for(unsigned mode=0;mode<7;++mode) {
        lie_wake *wake=NULL;lie_wake_options wo={8,lie_wake_storage()};ok(lie_wake_create(&wo,&wake,&error));
        lie_io *direct=NULL;lie_io_options qo={2,128,SIZE_MAX,1};assert(lie_io_create_notified(&qo,wake,&direct)==LIE_IO_OK);
        lie_qwen_ple_pipeline *p=NULL;lie_qwen_ple_pipeline_options o={8,4,4,UINT64_MAX};
        uint32_t deferred=(mode&1) || mode==6;
        ok(deferred?lie_qwen_ple_pipeline_create_deferred(model,direct,wake,&o,&p,&error):lie_qwen_ple_pipeline_create(model,direct,wake,&o,&p,&error));
        assert(lie_qwen_ple_pipeline_startup_enable(p,sizes.total_bytes-1,&error)==LIE_RESOURCE_LIMIT);
        ok(lie_qwen_ple_pipeline_startup_enable(p,sizes.total_bytes,&error));
        ok(deferred?lie_qwen_ple_pipeline_startup_bind_deferred(p,model,&error):lie_qwen_ple_pipeline_startup_bind(p,model,&error));
        assert(lie_qwen_ple_pipeline_startup_start(p,1,&error)==LIE_INVALID);
        unsigned before=atomic_load(&preads);ok(lie_qwen_ple_pipeline_startup_map(p,0,&error));
        lie_qwen_ple_startup_state mapped;ok(lie_qwen_ple_pipeline_startup_snapshot(p,&mapped,&error));
        assert(!mapped.started && !mapped.pending && atomic_load(&preads)==before);
        assert(lie_qwen_ple_pipeline_startup_map(p,0,&error)==LIE_INVALID);
        if(mode==6) {
            /* A scale read/conversion can fail with maps live and no prefetch.
             * Sealing failure must retain and then close those exact owners. */
            ok(lie_qwen_ple_pipeline_startup_seal(p,0,&error));
            for(;;) {drain(wake);lie_status r=lie_qwen_ple_pipeline_close(&p,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID);wait_notice(wake);}
            assert(atomic_load(&preads)==before);close_queue(&direct,wake);ok(lie_wake_close(&wake,&error));continue;
        }
        atomic_store(&preads,0);atomic_store(&bytes_read,0);if(mode==1)atomic_store(&fail_once,1);
        gate_begin();ok(lie_qwen_ple_pipeline_startup_start(p,0,&error));gate_wait(6);
        assert(lie_qwen_ple_pipeline_pin(p,model,direct,8,&error)==LIE_INVALID);
        ok(lie_qwen_ple_pipeline_startup_seal(p,mode!=5,&error));
        if(mode==5)assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && p);
        gate_end();uint32_t ready=0;
        for(;;) {drain(wake);ok(lie_qwen_ple_pipeline_startup_poll(p,&ready,&error));if(ready)break;wait_notice(wake);}
        lie_qwen_ple_startup_state state;ok(lie_qwen_ple_pipeline_startup_snapshot(p,&state,&error));
        assert(state.started==1 && state.complete==1 && !state.pending && !state.live_scratch_bytes);
        assert(atomic_load(&preads)==6 && atomic_load(&bytes_read)==sizes.source_bytes);
        if(mode==1)assert(lie_qwen_ple_pipeline_startup_ready(p,&error)==LIE_BACKEND_FAILED);
        else if(mode==5)assert(lie_qwen_ple_pipeline_startup_ready(p,&error)==LIE_INVALID);
        else {
            ok(lie_qwen_ple_pipeline_startup_ready(p,&error));lock_calls=unlock_calls=0;refuse_lock=mode==2 || mode==3?4:0;refuse_unlock=mode==3?1:0;
            lie_status r=lie_qwen_ple_pipeline_startup_lock(p,720,mode==4?1:0,&error);
            assert(r==(mode==3?LIE_BACKEND_FAILED:LIE_OK));
            ok(lie_qwen_ple_pipeline_startup_snapshot(p,&state,&error));
            assert(state.locked_tables==(mode==0?1u:0u));assert(state.retained_locks==(mode==0?6u:mode==3?3u:0u));
            if(mode==4)assert(!lock_calls);
            if(mode==3) {refuse_unlock=unlock_calls+1;assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_BACKEND_FAILED && p);refuse_unlock=0;}
            else {
                unsigned calls=lock_calls;ok(lie_qwen_ple_pipeline_startup_lock(p,720,0,&error));assert(lock_calls==calls);
                ok(lie_qwen_ple_pipeline_pin(p,model,direct,8,&error));assert(lie_qwen_ple_pipeline_close(&p,&error)==LIE_INVALID && p);ok(lie_qwen_ple_pipeline_unpin(p,&error));
            }
        }
        refuse_lock=refuse_unlock=0;
        for(;;) {drain(wake);lie_status r=lie_qwen_ple_pipeline_close(&p,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID);wait_notice(wake);}
        close_queue(&direct,wake);ok(lie_wake_close(&wake,&error));
    }
    lie_qwen_model_weights_close(&model);lie_weight_index_close(&index);qwen_model_fixture_close(&f);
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
    unsigned actual_reads=atomic_load(&preads);uint64_t actual_bytes=atomic_load(&bytes_read);
    assert(actual_reads==10 && actual_bytes==s.source_bytes);
    /* Failure stops unclaimed jobs but waits for every invoked reader. */
    atomic_store(&preads,0);atomic_store(&bytes_read,0);read_fail_offset=data_offset;
    assert(submit(io,wake,&r)==LIE_BACKEND_FAILED);
    actual_reads=atomic_load(&preads);actual_bytes=atomic_load(&bytes_read);
    assert(actual_reads>0 && actual_reads<=s.jobs && actual_bytes>0 && actual_bytes<=s.source_bytes);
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
    lie_table_page_sizes shape;uint32_t planned;ok(lie_qwen_ple_host_page_plan(w,&shape,&planned,&error));assert(planned==count && !memcmp(&shape,&s,sizeof(s)));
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
    async_pages(mapping,data,n);
    ok(lie_weight_mapping_close(&mapping,&error));lie_weight_close(&file);assert(close(fd)==0 && unlink(path)==0);
    ple_array_order();pipeline_startup();puts("Whole-table asynchronous owner, exact shapes, queue loans, six cold/error/lock retirement controls PASS (HOST ONLY)");return 0;
}
