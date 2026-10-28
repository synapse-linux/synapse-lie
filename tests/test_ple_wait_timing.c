/* SPDX-License-Identifier: MIT */
/* Host ABI recorder only: __real functions below never access a GPU/model. */
#include "lie/row_reader.h"
#include "lie/row_stage.h"
#include <hip/hip_runtime_api.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *,lie_row_ticket,lie_row_completion *);
lie_row_status __wrap_lie_row_stage_copy_finish(lie_row_stage *,lie_row_ticket,bool,lie_row_completion *);
hipError_t __wrap_hipMemcpyAsync(void *,const void *,size_t,hipMemcpyKind,hipStream_t);
static const lie_row_ticket ticket={11,13,1};
static unsigned row_calls,stage_calls,copy_calls,pushes,pops;
#ifndef LIE_PLE_TIMING_REAL_MARKERS
static unsigned depth;
#endif
static int failure,io_failure,overflow;
static size_t rows=2048;
static hipError_t upload_rc=hipSuccess;
static uint64_t now(void){struct timespec t;assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);return (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;}
static void check_ticket(lie_row_ticket t){assert(t.instance==11&&t.generation==13&&t.slot==1);}
#ifndef LIE_PLE_TIMING_REAL_MARKERS
int roctxRangePushA(const char *name){assert(name&&strncmp(name,"LIE_PLE_",8)==0);++pushes;return (int)++depth;}
int roctxRangePop(void){assert(depth);++pops;return (int)--depth;}
#endif
lie_row_status __real_lie_row_reader_wait(lie_row_reader *reader,lie_row_ticket t,lie_row_completion *out){
 assert(reader==(lie_row_reader*)(uintptr_t)0x1000);check_ticket(t);++row_calls;
 if(failure)return LIE_ROW_STALE;
 const uint64_t stamp=now();*out=(lie_row_completion){.tag=17,.rows=rows,.elements=rows*2,
  .status=io_failure?LIE_ROW_IO:LIE_ROW_OK,.io_errno=io_failure?EIO:0,.submitted_ns=stamp-1000000,.ready_ns=stamp};return LIE_ROW_OK;
}
lie_row_status __real_lie_row_stage_copy_finish(lie_row_stage *stage,lie_row_ticket t,bool wait,lie_row_completion *out){
 assert(stage==(lie_row_stage*)(uintptr_t)0x2000);check_ticket(t);++stage_calls;
 if(!wait)return LIE_ROW_PENDING;
 if(overflow)assert(__wrap_lie_row_reader_wait((lie_row_reader*)(uintptr_t)0x1000,t,out)==LIE_ROW_OK);
 return __wrap_lie_row_reader_wait((lie_row_reader*)(uintptr_t)0x1000,t,out);
}
hipError_t __real_hipMemcpyAsync(void *dst,const void *src,size_t bytes,hipMemcpyKind kind,hipStream_t stream){
 assert(dst==(void*)(uintptr_t)0x3000&&src==(void*)(uintptr_t)0x4000&&stream==(hipStream_t)(uintptr_t)0x5000);
 assert(bytes==rows*2*sizeof(float)||bytes==4);assert(kind==hipMemcpyHostToDevice||kind==hipMemcpyDeviceToDevice);++copy_calls;return upload_rc;
}
static hipError_t upload(size_t bytes,hipMemcpyKind kind){return __wrap_hipMemcpyAsync((void*)(uintptr_t)0x3000,(void*)(uintptr_t)0x4000,bytes,kind,(hipStream_t)(uintptr_t)0x5000);}
int main(int argc,char **argv){
 assert(argc==2);lie_row_completion c;memset(&c,0x5a,sizeof(c));
 const char *mode=argv[1];
 if(strcmp(mode,"refuse")==0){failure=1;assert(__wrap_lie_row_reader_wait((lie_row_reader*)(uintptr_t)0x1000,ticket,(lie_row_completion*)(uintptr_t)1)==LIE_ROW_STALE);}
 else if(strcmp(mode,"nonblocking")==0){assert(__wrap_lie_row_stage_copy_finish((lie_row_stage*)(uintptr_t)0x2000,ticket,false,(lie_row_completion*)(uintptr_t)1)==LIE_ROW_PENDING);assert(!row_calls&&!pushes&&!pops);}
 else {
  if(strcmp(mode,"small")==0)rows=16;
  if(strcmp(mode,"io")==0)io_failure=1;
  if(strcmp(mode,"overflow")==0)overflow=1;
  if(strcmp(mode,"stage")==0||overflow){assert(__wrap_lie_row_stage_copy_finish((lie_row_stage*)(uintptr_t)0x2000,ticket,true,&c)==LIE_ROW_OK);assert(stage_calls==1);}
  else assert(__wrap_lie_row_reader_wait((lie_row_reader*)(uintptr_t)0x1000,ticket,&c)==LIE_ROW_OK);
  assert(c.tag==17&&c.rows==rows&&c.elements==rows*2&&c.io_errno==(io_failure?EIO:0));
  assert(c.status==(io_failure?LIE_ROW_IO:LIE_ROW_OK));
  if(!io_failure){
   if(strcmp(mode,"mismatch")==0){assert(upload(4,hipMemcpyHostToDevice)==hipSuccess);assert(upload(rows*2*sizeof(float),hipMemcpyDeviceToDevice)==hipSuccess);}
   if(strcmp(mode,"overwrite")==0)assert(__wrap_lie_row_reader_wait((lie_row_reader*)(uintptr_t)0x1000,ticket,&c)==LIE_ROW_OK);
   if(strcmp(mode,"failed-upload")==0)upload_rc=hipErrorInvalidValue;
   assert(upload(rows*2*sizeof(float),hipMemcpyHostToDevice)==upload_rc);
   assert(copy_calls==(strcmp(mode,"mismatch")==0?3u:1u));
  }
 }
#ifndef LIE_PLE_TIMING_REAL_MARKERS
 assert(pushes==pops&&!depth);
#endif
 printf("{\"CPU_fixture\":true,\"GPU_used\":false,\"row_calls\":%u,\"stage_calls\":%u,\"copy_calls\":%u}\n",row_calls,stage_calls,copy_calls);
 return 0;
}
