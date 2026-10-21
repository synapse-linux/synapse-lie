/* SPDX-License-Identifier: MIT */
/* Synthetic file/byte preparation only; no model forward or GPU. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

bool lie_row_service_begin(void);
void lie_row_service_end(lie_row_ticket,const lie_row_completion *);
ssize_t __wrap_pread(int,void *,size_t,off_t);
lie_weight_status __wrap_lie_weight_decode_f32(lie_weight_encoding,const void *,
    size_t,size_t,float *,size_t);
static pthread_mutex_t gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static bool hold,entered;
static uint64_t stamp(void) {
    struct timespec t;assert(!clock_gettime(CLOCK_MONOTONIC,&t));
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
ssize_t __real_pread(int fd,void *p,size_t n,off_t at) {
    pthread_mutex_lock(&gate);
    if(hold){entered=true;pthread_cond_broadcast(&changed);while(hold)pthread_cond_wait(&changed,&gate);}
    pthread_mutex_unlock(&gate);
    return syscall(SYS_pread64,fd,p,n,at);
}
lie_weight_status __real_lie_weight_decode_f32(lie_weight_encoding e,const void *p,
    size_t n,size_t m,float *out,size_t cap) {
    return lie_weight_decode_f32(e,p,n,m,out,cap);
}
static int descriptor(void) {
    char path[]="/tmp/lie-row-service-XXXXXX";int fd=mkstemp(path);assert(fd>=0&&!unlink(path));
    unsigned char bytes[320];
    for(unsigned i=0;i<160;++i){uint16_t b=(uint16_t)(0x3000+i*13);bytes[2*i]=(unsigned char)b;bytes[2*i+1]=(unsigned char)(b>>8);}
    assert(write(fd,bytes,sizeof(bytes))==(ssize_t)sizeof(bytes));return fd;
}
static void finish(uint64_t submitted,uint64_t generation) {
    lie_row_completion c={.rows=1024,.elements=163840,.status=LIE_ROW_OK,
        .submitted_ns=submitted,.ready_ns=stamp()};
    lie_row_service_end((lie_row_ticket){7,generation,1},&c);
}
static void *read_thread(void *context) {
    unsigned char bytes[320];int fd=*(int *)context;
    assert(__wrap_pread(fd,bytes,320,0)==320);return NULL;
}
int main(int argc,char **argv) {
    int fd=descriptor();unsigned char bytes[320];float out[160];
    errno=ENOTTY;assert(__wrap_pread(fd,bytes,320,0)==320&&errno==ENOTTY);
    assert(lie_row_service_begin());uint64_t submitted=stamp();
    if(argc==2&&!strcmp(argv[1],"--overlap")) {
        pthread_mutex_lock(&gate);hold=true;pthread_mutex_unlock(&gate);
        pthread_t t;assert(!pthread_create(&t,NULL,read_thread,&fd));
        pthread_mutex_lock(&gate);while(!entered)pthread_cond_wait(&changed,&gate);pthread_mutex_unlock(&gate);
        assert(!lie_row_service_begin());
        pthread_mutex_lock(&gate);hold=false;pthread_cond_broadcast(&changed);pthread_mutex_unlock(&gate);
        assert(!pthread_join(t,NULL));finish(submitted,11);assert(!lie_row_service_begin());
        assert(access(getenv("LIE_DIAG_ROW_SERVICE_EVENTS"),F_OK)<0&&errno==ENOENT);
        assert(!close(fd));return 0;
    }
    assert(argc==1);
    errno=ENOTTY;assert(__wrap_pread(fd,bytes,320,0)==320&&errno==ENOTTY);
    assert(__wrap_lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16,bytes,320,160,out,160)==LIE_WEIGHT_OK);
    for(unsigned i=0;i<160;++i){uint32_t got;memcpy(&got,out+i,4);assert(got==(uint32_t)(0x3000+i*13)<<16);}
    errno=0;assert(__wrap_pread(-1,bytes,320,0)==-1&&errno==EBADF);
    assert(__wrap_pread(fd,bytes,320,320)==0); /* Preserve EOF rather than invent data. */
    float saved[160];memcpy(saved,out,sizeof(out));
    assert(__wrap_lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16,bytes,319,160,out,160)==LIE_WEIGHT_INVALID);
    assert(!memcmp(saved,out,sizeof(out)));finish(submitted,11);
    assert(lie_row_service_begin());submitted=stamp();
    assert(__wrap_pread(fd,bytes,320,0)==320);
    assert(__wrap_lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16,bytes,320,160,out,160)==LIE_WEIGHT_OK);
    finish(submitted,12);assert(!close(fd));return 0;
}
