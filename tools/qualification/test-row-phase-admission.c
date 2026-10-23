/* SPDX-License-Identifier: MIT */
/* Private-file encoded-bit, admission, borrow and failure oracles. No model/GPU. */
#define _GNU_SOURCE 1
#include "lie/row_phase_admission.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH=160, ROWS=4096, COUNT=1024, CUT=2048, GUARD=16 };
static atomic_int io_error, interruptions, shortened;
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static bool held, entered;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *out,size_t n,off_t at) {
    pthread_mutex_lock(&mutex);
    if (held) {
        entered=true; pthread_cond_broadcast(&changed);
        while (held) pthread_cond_wait(&changed,&mutex);
    }
    pthread_mutex_unlock(&mutex);
    int failure=atomic_load(&io_error);
    if (failure) { errno=failure; return -1; }
    if (atomic_exchange(&interruptions,0)) { errno=EINTR; return -1; }
    if (atomic_load(&shortened) && n>7) n=7;
    return __real_pread(fd,out,n,at);
}
static uint16_t bits(uint32_t row,unsigned dim) {
    return (uint16_t)(row*1039u+dim*73u);
}
static int fixture(void) {
    char path[]="/tmp/lie-row-phase-XXXXXX";
    int fd=mkstemp(path); assert(fd>=0 && !unlink(path));
    unsigned char encoded[WIDTH*2];
    for (uint32_t row=0;row<ROWS;++row) {
        for (unsigned d=0;d<WIDTH;++d) {
            uint16_t v=bits(row,d); encoded[2*d]=(unsigned char)v;
            encoded[2*d+1]=(unsigned char)(v>>8);
        }
        assert(write(fd,encoded,sizeof(encoded))==(ssize_t)sizeof(encoded));
    }
    return fd;
}
static lie_row_reader_options options(int fd,unsigned workers,size_t slots) {
    lie_row_reader_options o; lie_row_reader_options_init(&o);
    o.descriptor=fd;o.rows=ROWS;o.elements=WIDTH;o.readers=workers;
    o.io=LIE_ROW_BUFFERED;o.cache_bytes=slots*WIDTH*2;
    return o;
}
static lie_row_phase_admission_info policy(lie_row_reader *r) {
    lie_row_phase_admission_info i;
    assert(lie_row_reader_phase_admission_describe(r,&i)==LIE_ROW_OK);return i;
}
static lie_row_reader_info describe(lie_row_reader *r) {
    lie_row_reader_info i;assert(lie_row_reader_describe(r,&i)==LIE_ROW_OK);return i;
}
static lie_row_reader *create(int fd,unsigned workers,size_t slots,bool enabled) {
    lie_row_reader_options o=options(fd,workers,slots),before=o;
    lie_row_reader *r=NULL;assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK);
    assert(!memcmp(&o,&before,sizeof(o)));
    if (enabled) {
        lie_row_reader_info a=describe(r);
        lie_row_phase_admission_policy p={COUNT,CUT};
        assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_OK);
        lie_row_reader_info b=describe(r);
        assert(a.owned_bytes==b.owned_bytes && a.peak_owned_bytes==b.peak_owned_bytes);
        p.row_end=1; /* The reader copied its immutable values. */
        assert(policy(r).policy.row_end==CUT);
    }
    assert(policy(r).enabled==enabled);return r;
}
static void exact(const uint32_t *ids,size_t n,const float *out) {
    for (size_t i=0;i<n;++i) for (unsigned d=0;d<WIDTH;++d) {
        uint32_t v;memcpy(&v,out+i*WIDTH+d,4);
        assert(v==(uint32_t)bits(ids[i],d)<<16);
    }
}
static void gather(lie_row_reader *r,const uint32_t *ids,size_t n,
                   lie_row_priority priority,lie_row_status expected) {
    size_t total=n*WIDTH+2*GUARD;
    float *storage=malloc(total*sizeof(float));assert(storage);
    memset(storage,0x35,total*sizeof(float));float *out=storage+GUARD;
    lie_row_ticket t;
    assert(lie_row_reader_submit(r,ids,n,out,n*WIDTH,priority,19,&t)==LIE_ROW_OK);
    lie_row_completion completion;
    assert(lie_row_reader_wait(r,t,&completion)==LIE_ROW_OK && completion.status==expected);
    if (expected==LIE_ROW_OK) exact(ids,n,out);
    const unsigned char *bytes=(const unsigned char *)storage;
    for (size_t j=0;j<GUARD*sizeof(float);++j) {
        assert(bytes[j]==0x35 && bytes[(GUARD+n*WIDTH)*sizeof(float)+j]==0x35);
    }
    assert(lie_row_reader_collect(r,t,&completion)==LIE_ROW_STALE);
    assert(!describe(r).active && !describe(r).output_bytes);free(storage);
}
static void ids(uint32_t *out) {
    /* Unsorted, distinct low/high rows with intentionally colliding keys. */
    for (unsigned i=0;i<COUNT/2;++i) {out[2*i]=CUT+COUNT/2-1-i;out[2*i+1]=COUNT/2-1-i;}
}
static void admission(int fd,bool enabled,unsigned workers,lie_row_priority priority) {
    lie_row_reader *r=create(fd,workers,64,enabled);
    uint32_t input[COUNT];ids(input);gather(r,input,COUNT,priority,LIE_ROW_OK);
    lie_row_phase_admission_info a=policy(r);
    if (workers==1) assert(a.published_rows==(enabled?512:1024));
    assert(a.bypassed_rows==(enabled?512:0));
    if (enabled && workers==1) {
        uint32_t low[64],high[64];for(unsigned k=0;k<64;++k){low[k]=448+k;high[k]=2496+k;}
        lie_row_reader_info before=describe(r);gather(r,low,64,LIE_ROW_DEMAND,LIE_ROW_OK);
        assert(describe(r).read_calls==before.read_calls); /* Kept low rows, exact bits. */
        gather(r,high,64,LIE_ROW_DEMAND,LIE_ROW_OK); /* Small high misses still publish. */
        before=describe(r);gather(r,high,64,LIE_ROW_DEMAND,LIE_ROW_OK);
        assert(describe(r).read_calls==before.read_calls);
    }
    lie_row_phase_admission_policy p={COUNT,CUT};
    assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);
}
static void cached_high(int fd) {
    lie_row_reader *r=create(fd,1,4096,true);uint32_t input[COUNT];ids(input);
    uint32_t high=CUT;gather(r,&high,1,LIE_ROW_DEMAND,LIE_ROW_OK);
    lie_row_reader_info a=describe(r);gather(r,input,COUNT,LIE_ROW_DEMAND,LIE_ROW_OK);
    lie_row_reader_info b=describe(r);
    assert(b.cache_hits-a.cache_hits==1 && policy(r).bypassed_rows==511);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
}
static void nonmatching(int fd,bool duplicates) {
    lie_row_reader *r=create(fd,1,64,true);uint32_t input[2*COUNT];
    size_t n=duplicates?COUNT:2*COUNT;
    for (size_t k=0;k<n;++k) input[k]=duplicates?CUT+(uint32_t)(k%32):(uint32_t)k+1024;
    gather(r,input,n,LIE_ROW_DEMAND,LIE_ROW_OK);
    assert(policy(r).bypassed_rows==0 && policy(r).published_rows>0);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
}
static void failures(int fd) {
    lie_row_reader *r=create(fd,1,64,false);lie_row_phase_admission_info before=policy(r),after;
    lie_row_phase_admission_policy p={COUNT,CUT};
    assert(lie_row_reader_phase_admission_configure(NULL,&p)==LIE_ROW_INVALID);
    assert(lie_row_reader_phase_admission_configure(r,NULL)==LIE_ROW_INVALID);
    assert(lie_row_reader_phase_admission_describe(NULL,&after)==LIE_ROW_INVALID);
    assert(lie_row_reader_phase_admission_describe(r,NULL)==LIE_ROW_INVALID);
    p.request_rows=1023;assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    p.request_rows=1048577;assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    p.request_rows=COUNT;p.row_end=0;assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    p.row_end=ROWS+1;assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    after=policy(r);assert(after.enabled==before.enabled && !after.bypassed_rows && !after.published_rows);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
    r=create(fd,1,0,false);p.row_end=CUT;
    assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
    r=create(fd,1,64,true);size_t base=describe(r).owned_bytes;
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
    lie_row_reader_options o=options(fd,1,64);o.max_owned_bytes=base-1;
    assert(lie_row_reader_create(&o,&r)==LIE_ROW_LIMIT && !r);
}
static void cancelled(int fd) {
    lie_row_reader *r=create(fd,1,64,true);uint32_t input[COUNT];ids(input);
    float *out=malloc(COUNT*WIDTH*sizeof(float));assert(out);
    pthread_mutex_lock(&mutex);held=true;entered=false;pthread_mutex_unlock(&mutex);
    lie_row_ticket t;
    assert(lie_row_reader_submit(r,input,COUNT,out,COUNT*WIDTH,LIE_ROW_DEMAND,1,&t)==LIE_ROW_OK);
    struct timespec until;assert(!clock_gettime(CLOCK_REALTIME,&until));until.tv_sec+=5;
    pthread_mutex_lock(&mutex);
    while(!entered)assert(!pthread_cond_timedwait(&changed,&mutex,&until));
    pthread_mutex_unlock(&mutex);
    lie_row_phase_admission_policy p={COUNT,1};
    assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    assert(policy(r).policy.row_end==CUT);
    assert(lie_row_reader_cancel(r,t)==LIE_ROW_OK);
    pthread_mutex_lock(&mutex);held=false;pthread_cond_broadcast(&changed);pthread_mutex_unlock(&mutex);
    lie_row_completion c;assert(lie_row_reader_wait(r,t,&c)==LIE_ROW_OK && c.status==LIE_ROW_CANCELLED);
    assert(lie_row_reader_phase_admission_configure(r,&p)==LIE_ROW_INVALID);
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK && !r);free(out);
}
int main(int argc,char **argv) {
    assert(argc==2);int fd=fixture();int flags=fcntl(fd,F_GETFL);off_t position=lseek(fd,0,SEEK_CUR);
    if(!strcmp(argv[1],"native"))admission(fd,false,1,LIE_ROW_DEMAND);
    else if(!strcmp(argv[1],"phase"))admission(fd,true,1,LIE_ROW_DEMAND);
    else if(!strcmp(argv[1],"prefetch"))admission(fd,true,1,LIE_ROW_PREFETCH);
    else if(!strcmp(argv[1],"concurrent"))admission(fd,true,8,LIE_ROW_DEMAND);
    else if(!strcmp(argv[1],"cached-high"))cached_high(fd);
    else if(!strcmp(argv[1],"other-shape"))nonmatching(fd,false);
    else if(!strcmp(argv[1],"duplicates"))nonmatching(fd,true);
    else if(!strcmp(argv[1],"limits"))failures(fd);
    else if(!strcmp(argv[1],"cancel"))cancelled(fd);
    else if(!strcmp(argv[1],"short-interrupted") || !strcmp(argv[1],"io-error")) {
        lie_row_reader *r=create(fd,1,64,true);uint32_t input[COUNT];ids(input);
        bool error=!strcmp(argv[1],"io-error");atomic_store(&io_error,error?EIO:0);
        atomic_store(&interruptions,error?0:1);atomic_store(&shortened,error?0:1);
        gather(r,input,COUNT,LIE_ROW_DEMAND,error?LIE_ROW_IO:LIE_ROW_OK);
        assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK);
    } else assert(!"Unknown private fixture case");
    assert(fcntl(fd,F_GETFL)==flags && lseek(fd,0,SEEK_CUR)==position && !close(fd));
    assert(lie_row_reader_close(NULL,NULL)==LIE_ROW_OK);
    puts("Private row phase-admission bit/lifetime oracle passed; no model or GPU run.");return 0;
}
