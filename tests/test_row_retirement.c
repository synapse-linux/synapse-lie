/* SPDX-License-Identifier: MIT */
/* Synthetic files and owned pthreads only; no GPU/model forward. */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include "lie/row_stage.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static atomic_int join_fault, fd_fault, condition_fault, mutex_fault, create_fault;
static atomic_int cancel_fault, wait_fault;
static int creates, joins, descriptor_calls, closed_number;
int __real_pthread_create(pthread_t *,const pthread_attr_t *,void *(*)(void *),void *);
int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void *(*fn)(void *),void *p) {
    if(atomic_load(&create_fault)&&creates==1)return EAGAIN;
    int rc=__real_pthread_create(t,a,fn,p);if(!rc)++creates;return rc;
}
int __real_pthread_join(pthread_t,void **);
int __wrap_pthread_join(pthread_t t,void **out) {
    if(atomic_exchange(&join_fault,0))return EBUSY;
    int rc=__real_pthread_join(t,out);if(!rc)++joins;return rc;
}
int __real_close(int);
int __wrap_close(int fd) {
    ++descriptor_calls;int rc=__real_close(fd);
    if(atomic_exchange(&fd_fault,0)){closed_number=fd;errno=EIO;return -1;}
    return rc;
}
int __real_pthread_cond_destroy(pthread_cond_t *);
int __wrap_pthread_cond_destroy(pthread_cond_t *p) {
    return atomic_exchange(&condition_fault,0)?EBUSY:__real_pthread_cond_destroy(p);
}
int __real_pthread_mutex_destroy(pthread_mutex_t *);
int __wrap_pthread_mutex_destroy(pthread_mutex_t *p) {
    return atomic_exchange(&mutex_fault,0)?EBUSY:__real_pthread_mutex_destroy(p);
}
lie_row_status __real_lie_row_reader_cancel(lie_row_reader *,lie_row_ticket);
lie_row_status __wrap_lie_row_reader_cancel(lie_row_reader *r,lie_row_ticket t) {
    return atomic_exchange(&cancel_fault,0)?LIE_ROW_STALE:__real_lie_row_reader_cancel(r,t);
}
lie_row_status __real_lie_row_reader_wait(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r,lie_row_ticket t,lie_row_completion *c) {
    return atomic_exchange(&wait_fault,0)?LIE_ROW_PENDING:__real_lie_row_reader_wait(r,t,c);
}
static lie_row_reader_options options(int fd) {
    lie_row_reader_options o;lie_row_reader_options_init(&o);
    o.descriptor=fd;o.rows=2;o.elements=32;o.encoding=LIE_WEIGHT_ENCODING_BF16;
    o.io=LIE_ROW_BUFFERED;o.readers=2;o.requests=2;o.cache_bytes=0;return o;
}
int main(void) {
    char path[]="/tmp/lie-row-retire-XXXXXX";int fd=mkstemp(path);
    assert(fd>=0&&!unlink(path)&&!ftruncate(fd,128));
    for(unsigned which=0;which<4;++which) {
        creates=joins=0;lie_row_reader *r=NULL;lie_row_reader_options o=options(fd);
        assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK&&r&&creates==2);
        if(which==0)join_fault=1;
        if(which==1)fd_fault=1;
        if(which==2)condition_fault=1;
        if(which==3)mutex_fault=1;
        lie_row_reader *saved=r;int detail=0,before=descriptor_calls;
        assert(lie_row_reader_close(&r,&detail)==LIE_ROW_IO&&r==saved);
        assert(detail==(which==1?EIO:EBUSY));
        if(which==0)assert(!joins&&descriptor_calls==before);
        else assert(joins==2);
        lie_row_reader_info info;
        assert(lie_row_reader_describe(r,&info)==LIE_ROW_CLOSED);
        int reused=-1;
        if(which==1){reused=dup(fd);assert(reused==closed_number);}
        assert(lie_row_reader_close(&r,&detail)==LIE_ROW_OK&&!r&&!detail&&joins==2);
        if(reused>=0){assert(fcntl(reused,F_GETFD)>=0);assert(!close(reused));}
    }
    creates=joins=0;create_fault=join_fault=1;
    lie_row_reader_options o=options(fd);lie_row_reader *r=NULL;
    assert(lie_row_reader_create(&o,&r)==LIE_ROW_LIMIT&&r&&creates==1&&!joins);
    create_fault=0;
    assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK&&!r&&joins==1);
    assert(lie_row_reader_close(NULL,NULL)==LIE_ROW_OK);
    for(unsigned which=0;which<2;++which) {
        creates=joins=0;assert(lie_row_reader_create(&o,&r)==LIE_ROW_OK);
        lie_row_stage_options stage_options;lie_row_stage_options_init(&stage_options);
        stage_options.reader=r;stage_options.slots=1;
        lie_row_stage *stage=NULL;
        assert(lie_row_stage_create(&stage_options,&stage)==LIE_ROW_OK);
        const uint32_t row=0;lie_row_ticket ticket;
        const lie_row_stage_key key={1,1,1,1,0,1};
        assert(lie_row_stage_submit(stage,&key,&row,1,&ticket)==LIE_ROW_OK);
        lie_row_stage *saved=stage;
        if(which==0)cancel_fault=1;else wait_fault=1;
        assert(lie_row_stage_close(&stage)==(which?LIE_ROW_PENDING:LIE_ROW_STALE)&&stage==saved);
        lie_row_stage_info info;assert(lie_row_stage_describe(stage,&info)==LIE_ROW_OK&&info.active==1);
        assert(lie_row_stage_close(&stage)==LIE_ROW_OK&&!stage);
        assert(lie_row_reader_close(&r,NULL)==LIE_ROW_OK&&!r&&joins==creates);
    }
    assert(!close(fd));
    puts("CPU checked row retirement: failed join/FD/condition/mutex, partial open and FD reuse PASS; NOT-INFERENCE");
}
