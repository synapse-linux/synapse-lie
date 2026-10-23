/* SPDX-License-Identifier: MIT */
/* Synthetic forwarding/lifetime fixture only. No GPU or model execution. */
#define _POSIX_C_SOURCE 200809L
#include "lie/row_stage.h"
#include <hip/hip_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <string.h>
#include <time.h>
static int identity;
static lie_row_reader *reader=(lie_row_reader *)&identity;
static lie_row_ticket ticket={7,11,1};
static lie_row_status outcome=LIE_ROW_OK;
static unsigned wait_calls,submit_calls,stage_calls,hip_calls;
_Alignas(16) static unsigned char source[32768],destination[32768];
lie_row_status __wrap_lie_row_reader_submit(lie_row_reader *,const uint32_t *,size_t,float *,size_t,lie_row_priority,uint64_t,lie_row_ticket *);
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __wrap_lie_row_stage_copy_finish(lie_row_stage *,lie_row_ticket,bool,lie_row_completion *);
void *__wrap_memcpy(void *,const void *,size_t);
hipError_t __wrap_hipMemcpyAsync(void *,const void *,size_t,hipMemcpyKind,hipStream_t);
void *__real_memcpy(void *d,const void *s,size_t n){void *p=memcpy(d,s,n);errno=ERANGE;return p;}
lie_row_status lie_row_reader_describe(lie_row_reader *r,lie_row_reader_info *o){assert(r==reader);*o=(lie_row_reader_info){.readers=4,.read_calls=12,.read_bytes=1024,.unique_rows=10,.cache_hits=2};errno=EBADF;return LIE_ROW_OK;}
lie_row_status __real_lie_row_reader_submit(lie_row_reader *r,const uint32_t *ids,size_t n,float *out,size_t cap,lie_row_priority priority,uint64_t tag,lie_row_ticket *t){
 assert(r==reader&&ids&&n==1024&&out==(float *)destination&&cap==8192&&priority==LIE_ROW_DEMAND&&tag==9);++submit_calls;if(outcome==LIE_ROW_OK)*t=ticket;errno=ERANGE;return outcome;
}
lie_row_status __real_lie_row_reader_wait(lie_row_reader *r,lie_row_ticket t,lie_row_completion *o){
 assert(r==reader&&t.instance==7&&t.generation==11&&t.slot==1);++wait_calls;
 if(outcome==LIE_ROW_OK){struct timespec v;assert(clock_gettime(CLOCK_MONOTONIC,&v)==0);uint64_t n=(uint64_t)v.tv_sec*1000000000+(uint64_t)v.tv_nsec;*o=(lie_row_completion){.tag=9,.rows=1024,.elements=8192,.status=LIE_ROW_OK,.submitted_ns=n-1000,.ready_ns=n-500};}errno=ERANGE;return outcome;
}
lie_row_status __real_lie_row_stage_copy_finish(lie_row_stage *s,lie_row_ticket t,bool wait,lie_row_completion *o){
 assert(s==(lie_row_stage *)&identity&&wait);++stage_calls;lie_row_status rc=__wrap_lie_row_reader_wait(reader,t,o);assert(errno==ERANGE);if(rc==LIE_ROW_OK)__wrap_memcpy(destination,source,sizeof(source));errno=ERANGE;return rc;
}
hipError_t __real_hipMemcpyAsync(void *d,const void *s,size_t n,hipMemcpyKind kind,hipStream_t stream){
 assert(d==destination&&s==source&&n==sizeof(source)&&kind==hipMemcpyHostToDevice&&stream==NULL);++hip_calls;errno=ENOSPC;return hipErrorInvalidValue;
}
int main(void){
 for(size_t i=0;i<sizeof(source);++i)source[i]=(unsigned char)(i*17+9);
 uint32_t id=1;lie_row_ticket got={0};lie_row_completion c={0};
 assert(__wrap_lie_row_reader_submit(reader,&id,1024,(float *)destination,8192,LIE_ROW_DEMAND,9,&got)==LIE_ROW_OK&&got.instance==7);
 assert(errno==ERANGE);
 assert(__wrap_lie_row_reader_wait(reader,ticket,&c)==LIE_ROW_OK&&c.rows==1024&&c.elements==8192);
 assert(errno==ERANGE);
 assert(__wrap_hipMemcpyAsync(destination,source,sizeof(source),hipMemcpyHostToDevice,NULL)==hipErrorInvalidValue);
 assert(errno==ENOSPC);
 assert(__wrap_lie_row_stage_copy_finish((lie_row_stage *)&identity,ticket,true,&c)==LIE_ROW_OK&&memcmp(source,destination,sizeof(source))==0);
 assert(errno==ERANGE);
 assert(__wrap_hipMemcpyAsync(destination,source,sizeof(source),hipMemcpyHostToDevice,NULL)==hipErrorInvalidValue);
 assert(errno==ENOSPC);
 outcome=LIE_ROW_PENDING;memset(&c,0xa5,sizeof(c));lie_row_completion before=c;
 assert(__wrap_lie_row_reader_wait(reader,ticket,&c)==LIE_ROW_PENDING&&memcmp(&c,&before,sizeof(c))==0);
 assert(errno==ERANGE);
 assert(__wrap_lie_row_stage_copy_finish((lie_row_stage *)&identity,ticket,true,&c)==LIE_ROW_PENDING&&memcmp(&c,&before,sizeof(c))==0);
 assert(errno==ERANGE);
 got=(lie_row_ticket){99,99,99};lie_row_ticket previous=got;
 assert(__wrap_lie_row_reader_submit(reader,&id,1024,(float *)destination,8192,LIE_ROW_DEMAND,9,&got)==LIE_ROW_PENDING&&memcmp(&got,&previous,sizeof(got))==0);
 assert(errno==ERANGE);
 assert(submit_calls==2&&wait_calls==4&&stage_calls==2&&hip_calls==2);return 0;
}
