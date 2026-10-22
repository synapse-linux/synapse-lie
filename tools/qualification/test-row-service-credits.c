/* SPDX-License-Identifier: MIT */
/* Real C17 workers on private files. Functional/lifetime checks, no model or GPU. */
#define _GNU_SOURCE 1
#include "lie/row_service_credits.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { DIM=160, ROW_BYTES=320, BASE=13, FILE_ROWS=8192, UNIQUE=2048,
       GATHER=32768, GUARD=16, DEMAND_ROW=6000 };
static pthread_mutex_t gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static bool hold_initial, only_first, hold_second, hold_all;
static unsigned initial_entered, second_entered, all_entered;
static atomic_int creates, joins, fail_create, fail_join, interrupts, short_reads, read_error;
static unsigned demand_entered;
static pthread_t owner;
static bool clock_error;
int __real_clock_gettime(clockid_t, struct timespec *);
int __wrap_clock_gettime(clockid_t clock, struct timespec *out) {
    /* Service clocks run in workers; keep owner/timed-wait clocks intact. */
    if (clock_error && clock == CLOCK_MONOTONIC && !pthread_equal(owner, pthread_self())) {
        pthread_mutex_lock(&gate);
        bool held = hold_initial || hold_second;
        pthread_mutex_unlock(&gate);
        if (held) {
            errno = EIO;
            return -1;
        }
    }
    return __real_clock_gettime(clock, out);
}
int __real_pthread_create(pthread_t *,const pthread_attr_t *,void *(*)(void *),void *);
int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void *(*fn)(void *),void *p) {
    int n=atomic_load(&creates)+1;
    if (atomic_load(&fail_create)==n) return EAGAIN;
    int rc=__real_pthread_create(t,a,fn,p);
    if (!rc) atomic_fetch_add(&creates,1);
    return rc;
}
int __real_pthread_join(pthread_t,void **);
int __wrap_pthread_join(pthread_t t,void **p) {
    if (atomic_exchange(&fail_join,0)) return EBUSY;
    int rc=__real_pthread_join(t,p);
    if (!rc) atomic_fetch_add(&joins,1);
    return rc;
}
long __real_sysconf(int);
long __wrap_sysconf(int name) {
    return name==_SC_NPROCESSORS_ONLN ? 32 : __real_sysconf(name);
}
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) {
    if (atomic_exchange(&interrupts,0)) { errno=EINTR; return -1; }
    if (atomic_load(&read_error)) { errno=EIO; return -1; }
    assert(at>=BASE);
    unsigned row=(unsigned)((at-BASE)/ROW_BYTES);
    pthread_mutex_lock(&gate);
    if (row==DEMAND_ROW) { ++demand_entered; pthread_cond_broadcast(&changed); }
    if (hold_all) {
        ++all_entered; pthread_cond_broadcast(&changed);
        while (hold_all) pthread_cond_wait(&changed,&gate);
    }
    if (row<256 && hold_initial && !(only_first && row<8)) {
        ++initial_entered; pthread_cond_broadcast(&changed);
        while (hold_initial && !(only_first && row<8)) pthread_cond_wait(&changed,&gate);
    }
    if (row>=256 && row<UNIQUE && hold_second) {
        ++second_entered; pthread_cond_broadcast(&changed);
        while (hold_second) pthread_cond_wait(&changed,&gate);
    }
    pthread_mutex_unlock(&gate);
    if (atomic_load(&short_reads) && n>37) n=37;
    return __real_pread(fd,p,n,at);
}
static void reached(unsigned *value,unsigned count) {
    struct timespec until; assert(!clock_gettime(CLOCK_REALTIME,&until)); until.tv_sec+=5;
    pthread_mutex_lock(&gate);
    while (*value<count) assert(!pthread_cond_timedwait(&changed,&gate,&until));
    pthread_mutex_unlock(&gate);
}
static void delay(void) {
    struct timespec t={.tv_nsec=3000000};
    while (nanosleep(&t,&t)) assert(errno==EINTR);
}
static void release_all(void) {
    pthread_mutex_lock(&gate); hold_initial=hold_second=hold_all=false;
    pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
}
static uint16_t stored(unsigned row,unsigned dim) {
    return (uint16_t)((row*37u+dim*541u)^0xa5c3u);
}
static float *output(size_t n) {
    float *p=malloc((n*DIM+2*GUARD)*sizeof(*p)); assert(p);
    memset(p,0xa5,(n*DIM+2*GUARD)*sizeof(*p)); return p+GUARD;
}
static void guards(const float *p,size_t n) {
    const unsigned char *before=(const unsigned char *)(p-GUARD);
    const unsigned char *after=(const unsigned char *)(p+n*DIM);
    for (unsigned i=0;i<GUARD*sizeof(float);++i) assert(before[i]==0xa5 && after[i]==0xa5);
}
static void exact(const float *p,const uint32_t *ids,size_t n) {
    for (size_t i=0;i<n;++i) for (unsigned d=0;d<DIM;++d) {
        uint32_t got; memcpy(&got,p+i*DIM+d,4);
        assert(got==(uint32_t)stored(ids[i],d)<<16);
    }
    guards(p,n);
}
static lie_row_service_credit_info info(lie_row_reader *r) {
    lie_row_service_credit_info i;
    assert(lie_row_reader_service_credit_describe(r,&i)==LIE_ROW_OK);
    assert(i.issued_readers<=i.maximum_readers && i.peak_issued_readers<=i.maximum_readers);
    return i;
}
static lie_row_completion wait_result(lie_row_reader *r,lie_row_ticket t,lie_row_status want) {
    lie_row_completion c;
    assert(lie_row_reader_wait(r,t,&c)==LIE_ROW_OK && c.status==want);
    assert(c.submitted_ns && c.ready_ns>=c.submitted_ns);
    return c;
}
static void pending(lie_row_reader *r,lie_row_ticket t) {
    lie_row_completion c,old; memset(&c,0x5a,sizeof(c)); old=c;
    assert(lie_row_reader_collect(r,t,&c)==LIE_ROW_PENDING && !memcmp(&c,&old,sizeof(c)));
}
static void close_reader(lie_row_reader **r) {
    assert(lie_row_reader_close(r,NULL)==LIE_ROW_OK && !*r);
    assert(atomic_load(&creates)==atomic_load(&joins));
}
typedef struct { lie_row_reader **owner; atomic_bool started,done; lie_row_status status; } closer;
static void *close_held(void *p) {
    closer *c=p; atomic_store(&c->started,true);
    c->status=lie_row_reader_close(c->owner,NULL); atomic_store(&c->done,true); return NULL;
}
int main(int argc,char **argv) {
    assert(argc==2); const char *which=argv[1];
    owner = pthread_self();
    clock_error = !strcmp(which, "clock-failure");
    char name[]="/tmp/lie-service-credits-XXXXXX"; int fd=mkstemp(name);
    assert(fd>=0 && !unlink(name));
    uint16_t *bytes=malloc(FILE_ROWS*ROW_BYTES); assert(bytes);
    for (unsigned row=0;row<FILE_ROWS;++row) for(unsigned d=0;d<DIM;++d) bytes[row*DIM+d]=stored(row,d);
    assert(write(fd,"qualification",BASE)==BASE);
    assert(write(fd,bytes,FILE_ROWS*ROW_BYTES)==FILE_ROWS*ROW_BYTES); free(bytes);
    int caller_flags=fcntl(fd,F_GETFL); off_t caller_position=lseek(fd,0,SEEK_CUR);
    lie_row_reader_options o; lie_row_reader_options_init(&o);
    o.descriptor=fd; o.offset=BASE; o.rows=FILE_ROWS; o.elements=DIM;
    o.io=LIE_ROW_BUFFERED; o.cache_bytes=0;
    lie_row_service_credit_policy policy={32,64,GATHER,1000000};
    lie_row_reader *r=NULL; bool disabled=!strcmp(which,"disabled");
    if (!strcmp(which,"limits")) {
        for (unsigned k=0;k<7;++k) {
            lie_row_service_credit_policy bad=policy;
            if(k==0)bad.initial_readers=0;
            if(k==1)bad.maximum_readers=31;
            if(k==2)bad.maximum_readers=129;
            if(k==3)bad.request_rows=0;
            if(k==4)bad.request_rows=o.max_rows+1;
            if(k==5)bad.slow_batch_ns=0;
            if(k==6)o.readers=2;
            lie_row_reader *sentinel=(lie_row_reader *)(uintptr_t)0x1230;
            assert(lie_row_reader_create_service_credits(&o,&bad,&sentinel)==LIE_ROW_INVALID);
            assert(sentinel==(lie_row_reader *)(uintptr_t)0x1230 && !atomic_load(&creates));
            o.readers=0;
        }
        assert(lie_row_reader_create_service_credits(&o,NULL,&r)==LIE_ROW_INVALID && !r);
        goto done;
    }
    if (!strcmp(which,"create-failure")) {
        fail_create=34;
        assert(lie_row_reader_create_service_credits(&o,&policy,&r)==LIE_ROW_LIMIT && !r);
        assert(creates==33 && joins==33); goto done;
    }
    assert((disabled?lie_row_reader_create(&o,&r):lie_row_reader_create_service_credits(&o,&policy,&r))==LIE_ROW_OK);
    lie_row_service_credit_info initial=info(r);
    assert(initial.enabled==!disabled && initial.initial_readers==32 && initial.maximum_readers==(disabled?32u:64u));
    if (!strcmp(which,"budget")) {
        lie_row_reader_info owned; assert(lie_row_reader_describe(r,&owned)==LIE_ROW_OK);
        close_reader(&r); int created=creates; o.max_owned_bytes=owned.owned_bytes-1;
        lie_row_reader *sentinel=(lie_row_reader *)(uintptr_t)0x1230;
        assert(lie_row_reader_create_service_credits(&o,&policy,&sentinel)==LIE_ROW_LIMIT);
        assert(sentinel==(lie_row_reader *)(uintptr_t)0x1230 && creates==created); goto done;
    }
    if (!strcmp(which,"join-failure")) {
        lie_row_reader *saved=r; int detail=0; fail_join=1;
        assert(lie_row_reader_close(&r,&detail)==LIE_ROW_IO && detail==EBUSY && r==saved && joins==0);
        lie_row_service_credit_info untouched={0}; assert(lie_row_reader_service_credit_describe(r,&untouched)==LIE_ROW_CLOSED);
        close_reader(&r); goto done;
    }
    bool small=!strcmp(which,"small"), other=!strcmp(which,"other-shape");
    bool priority=!strcmp(which,"priority"), global=!strcmp(which,"global-cap");
    bool cancel=!strcmp(which,"cancel"), closing=!strcmp(which,"close-held");
    bool short_case=!strcmp(which,"short"), error_case=!strcmp(which,"error");
    size_t n=small?16:other?UNIQUE:GATHER;
    uint32_t *ids=malloc(n*sizeof(*ids)); float *out=output(n); assert(ids);
    for(size_t i=0;i<n;++i)ids[i]=(uint32_t)((i*73)%UNIQUE);
    if(short_case) { short_reads=1; interrupts=1; }
    if(error_case)read_error=1;
    hold_initial=!disabled&&!small&&!global&&!short_case&&!error_case;
    hold_second=hold_initial; hold_all=global;
    lie_row_ticket t; assert(lie_row_reader_submit(r,ids,n,out,n*DIM,LIE_ROW_PREFETCH,1,&t)==LIE_ROW_OK);
    if(global) {
        reached(&all_entered,32); assert(info(r).issued_readers==32);
        uint32_t *second=malloc(n*sizeof(*second)); float *out2=output(n); assert(second);
        for(size_t i=0;i<n;++i)second[i]=4096+(uint32_t)((i*73)%UNIQUE);
        lie_row_ticket d; assert(lie_row_reader_submit(r,second,n,out2,n*DIM,LIE_ROW_DEMAND,2,&d)==LIE_ROW_OK);
        delay(); assert(info(r).issued_readers==32 && info(r).peak_issued_readers==32);
        pthread_mutex_lock(&gate); assert(all_entered==32); pthread_mutex_unlock(&gate);
        assert(lie_row_reader_cancel(r,d)==LIE_ROW_OK); wait_result(r,d,LIE_ROW_CANCELLED);
        assert(lie_row_reader_cancel(r,t)==LIE_ROW_OK); pending(r,t); release_all(); wait_result(r,t,LIE_ROW_CANCELLED);
        assert(info(r).expansions==0 && info(r).issued_readers==0); guards(out,n); guards(out2,n);
        free(second); free(out2-GUARD);
    } else if(hold_initial) {
        reached(&initial_entered,32); assert(info(r).issued_readers==32 && info(r).expansions==0); delay();
        if(priority) {
            uint32_t id=DEMAND_ROW; float d[DIM]; lie_row_ticket dt;
            assert(lie_row_reader_submit(r,&id,1,d,DIM,LIE_ROW_DEMAND,2,&dt)==LIE_ROW_OK);
            pthread_mutex_lock(&gate); only_first=true; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
            reached(&demand_entered,1); wait_result(r,dt,LIE_ROW_OK);
            for(unsigned k=0;k<DIM;++k){uint32_t bits;memcpy(&bits,d+k,4);assert(bits==(uint32_t)stored(id,k)<<16);}
            assert(info(r).expansions==0);
        }
        pthread_mutex_lock(&gate); hold_initial=false; pthread_cond_broadcast(&changed); pthread_mutex_unlock(&gate);
        reached(&second_entered,other||clock_error?32:64);
        lie_row_service_credit_info at=info(r);
        assert(at.issued_readers==(other||clock_error?32u:64u) && at.expansions==(other||clock_error?0u:1u));
        if(other) { assert(at.sampled_batches==0); delay(); assert(info(r).peak_issued_readers==32); }
        if(clock_error) assert(at.clock_failures && !at.slow_batches);
        if(closing) {
            closer c={.owner=&r}; pthread_t thread;
            assert(!__real_pthread_create(&thread,NULL,close_held,&c));
            while (!atomic_load(&c.started))
                sched_yield();
            delay();
            assert(!atomic_load(&c.done));
            release_all(); assert(!__real_pthread_join(thread,NULL));
            assert(c.status==LIE_ROW_OK && atomic_load(&c.done) && !r && creates==joins);
        } else {
            if(cancel) { assert(lie_row_reader_cancel(r,t)==LIE_ROW_OK); pending(r,t); }
            release_all(); wait_result(r,t,cancel?LIE_ROW_CANCELLED:LIE_ROW_OK);
            if(!cancel)exact(out,ids,n); else guards(out,n);
            assert(info(r).issued_readers==0);
        }
    } else {
        lie_row_completion c=wait_result(r,t,error_case?LIE_ROW_IO:LIE_ROW_OK);
        if(error_case){assert(c.io_errno==EIO && info(r).expansions==0);guards(out,n);}
        else exact(out,ids,n);
        if(small||disabled)assert(info(r).sampled_batches==0 && info(r).expansions==0);
        if(small)assert(info(r).peak_issued_readers<=16);
    }
    if (!strcmp(which, "ticket-reuse")) {
        /* A completed expanded ticket must not widen its reused slot. */
        uint64_t expansions = info(r).expansions;
        pthread_mutex_lock(&gate);
        initial_entered = second_entered = 0;
        hold_initial = true;
        pthread_mutex_unlock(&gate);
        lie_row_ticket next;
        assert(lie_row_reader_submit(r, ids, n, out, n*DIM, LIE_ROW_PREFETCH, 3, &next)==LIE_ROW_OK);
        assert(next.instance==t.instance && next.generation!=t.generation);
        reached(&initial_entered, 32);
        delay();
        assert(info(r).issued_readers==32 && info(r).expansions==expansions);
        assert(lie_row_reader_cancel(r, next)==LIE_ROW_OK);
        pending(r, next);
        release_all();
        wait_result(r, next, LIE_ROW_CANCELLED);
        assert(info(r).expansions==expansions);
    }
    if(r) {
        lie_row_service_credit_info final=info(r); assert(!final.issued_readers);
        assert(clock_error ? final.clock_failures>0 : final.clock_failures==0);
        printf("%s: pool=%u peak=%u samples=%llu expansions=%llu; NOT-INFERENCE\n",which,final.maximum_readers,final.peak_issued_readers,(unsigned long long)final.sampled_batches,(unsigned long long)final.expansions);
        close_reader(&r);
    }
    free(ids); free(out-GUARD);
 done:
    assert(fcntl(fd,F_GETFL)==caller_flags && lseek(fd,0,SEEK_CUR)==caller_position);
    assert(!close(fd)); assert(!pthread_cond_destroy(&changed)); assert(!pthread_mutex_destroy(&gate));
    return 0;
}
