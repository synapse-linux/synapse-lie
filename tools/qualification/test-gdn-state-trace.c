/* SPDX-License-Identifier: MIT */
/* HOST pointer/transport/lifetime fixture; no numerical model operation. */
#include "gdn_state_trace.h"
#include "lie/hip_qwen_recurrent.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static unsigned tests,native_calls;
static lie_qual_gdn_trace trace;
static lie_qwen_gdn_bindings binding;
static unsigned copies,drains,writes,fail_copy,fail_drain,fail_write,reenter;
static bool native_ok=true;
static void *expected_stream;
static void *address(unsigned n){return(void *)(uintptr_t)((size_t)(n+1)*0x10000000);}
static const void *source(unsigned r){
 const void *p[]={binding.state,binding.conv_state,binding.conv_scratch,binding.qn,binding.kn,
 binding.raw,binding.state,binding.alpha_beta,binding.a,binding.dt,binding.norm_w,
 (const void *)((uintptr_t)binding.z+(size_t)2047*16384*4),
 (const void *)((uintptr_t)binding.out_half+(size_t)2047*6144*2),binding.conv_state};return p[r];
}
static bool before(void){return lie_qual_gdn_before(&trace,&binding,2048,16,48,128,4,true,true,NULL);}
static uint32_t copy(void *c,void *dst,const void *src,size_t n,void *s){
 (void)c;unsigned r=copies++;assert(r<LIE_QUAL_GDN_ROLES&&src==source(r)&&n==lie_qual_gdn_bytes((enum lie_qual_gdn_role)r));
 assert(dst==trace.scratch&&s==expected_stream);unsigned char *p=dst;p[0]=(unsigned char)(r+1);p[n-1]=(unsigned char)(r+1);
 if(reenter==1){assert(!before()&&!lie_qual_gdn_destroy(&trace));}
 return fail_copy==r+1;
}
static uint32_t drain(void *c,void *s){
 (void)c;assert(s==expected_stream);++drains;
 if(reenter==2){assert(!before()&&!lie_qual_gdn_retire(&trace)&&!lie_qual_gdn_destroy(&trace));}
 return fail_drain==drains;
}
static bool write(void *c,enum lie_qual_gdn_role r,const void *data,size_t n){
 (void)c;assert((unsigned)r==writes++&&n==lie_qual_gdn_bytes(r)&&copies==drains&&drains==writes);
 const unsigned char *p=data;assert(p==trace.scratch&&p[0]==(unsigned)r+1&&p[n-1]==(unsigned)r+1);
 if(reenter==3){assert(!before()&&!lie_qual_gdn_destroy(&trace));}
 return fail_write!=(unsigned)r+1;
}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t n,void *s){return copy(NULL,to,from,n,s);}
uint32_t hipStreamSynchronize(void *s){return drain(NULL,s);}
bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *b,uint32_t rows,uint32_t kh,
 uint32_t vh,uint32_t d,uint32_t taps,bool split,bool convolved,void *s){
 assert(b==&binding&&rows==2048&&kh==16&&vh==48&&d==128&&taps==4&&split&&convolved&&s==NULL);
 ++native_calls;return native_ok;
}
extern bool __wrap_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *);
static bool wrapped(void){return __wrap_lie_hip_qwen_gdn(&binding,2048,16,48,128,4,true,true,NULL);}
static void init(void){
 memset(&trace,0,sizeof trace);memset(&binding,0,sizeof binding);
 binding.state=address(0);binding.conv_state=address(1);binding.conv_scratch=address(2);
 binding.qn=address(3);binding.kn=address(4);binding.raw=address(5);binding.alpha_beta=address(6);
 binding.a=address(7);binding.dt=address(8);binding.norm_w=address(9);binding.z=address(10);
 binding.out_half=address(11);binding.qkv_stride=16384;binding.z_stride=16384;binding.eps=1e-6f;
 copies=drains=writes=fail_copy=fail_drain=fail_write=reenter=native_calls=0;native_ok=true;
 expected_stream=NULL;
 assert(lie_qual_gdn_init(&trace,copy,drain,write,NULL));assert(trace.scratch_bytes==83886080);
 assert(!lie_qual_gdn_init(&trace,copy,drain,write,NULL));lie_qual_gdn_wrap_bind(&trace);++tests;
}
static void finish(void){
 if(trace.pending){assert(!lie_qual_gdn_destroy(&trace));fail_drain=0;assert(lie_qual_gdn_retire(&trace));}
 assert(lie_qual_gdn_destroy(&trace));lie_qual_gdn_wrap_bind(NULL);
}
int main(void){
 init();assert(wrapped()&&native_calls==1&&trace.sealed&&!trace.failed&&trace.records==14);
 size_t sum=0;for(unsigned i=0;i<14;++i)sum+=lie_qual_gdn_bytes((enum lie_qual_gdn_role)i);
 assert(trace.bytes_written==sum&&wrapped()&&native_calls==2&&copies==14);finish();
 for(unsigned r=1;r<=14;++r)for(unsigned kind=0;kind<3;++kind){
  init();if(kind==0)fail_copy=r;else if(kind==1)fail_drain=r;else fail_write=r;
  assert(wrapped()&&native_calls==1&&trace.failed&&!trace.sealed);assert(copies==r);finish();
 }
 for(unsigned mode=1;mode<=3;++mode){init();reenter=mode;assert(wrapped()&&native_calls==1&&trace.failed);finish();}
 init();native_ok=false;assert(!wrapped()&&native_calls==1&&trace.failed&&trace.records==2);finish();
 init();lie_qual_gdn_wrap_bind(NULL);assert(wrapped()&&native_calls==1&&copies==0);native_ok=false;
 assert(!wrapped()&&native_calls==2&&copies==0);finish();
 for(unsigned mode=0;mode<8;++mode){
  init();if(mode==7)expected_stream=address(12);assert(!lie_qual_gdn_before(&trace,&binding,mode==0?1:2048,mode==1?1:16,
   mode==2?1:48,mode==3?64:128,mode==4?3:4,mode!=5,mode!=6,mode==7?address(12):NULL) || mode==7);
  if(mode==7){assert(lie_qual_gdn_after(&trace,&binding,address(12),true));}else assert(trace.failed&&copies==0);
  finish();
 }
 for(unsigned mode=0;mode<7;++mode){
  init();if(mode==0)binding.out_half=NULL;else if(mode==1)binding.out_q8=address(12);
  else if(mode==2)binding.z_stride=6144;else if(mode==3)binding.eps=NAN;
  else if(mode==4)binding.state_snapshots.rows[0]=address(12);
  else if(mode==5)binding.conv_snapshots.rows[6]=address(12);else binding.state=(void *)(UINTPTR_MAX-4);
  if(mode==6){/* Span overflow is refused before any transfer. */assert(!before()&&trace.failed&&copies==0);}
  else assert(!before()&&trace.failed&&copies==0);finish();
 }
 init();assert(before());binding.qn=address(13);assert(!lie_qual_gdn_after(&trace,&binding,NULL,true)&&trace.failed);finish();
 init();assert(before());assert(!lie_qual_gdn_after(&trace,&binding,address(12),true)&&trace.failed);finish();
 assert(!lie_qual_gdn_filename((enum lie_qual_gdn_role)14)&&!lie_qual_gdn_bytes((enum lie_qual_gdn_role)14));
 printf("HOST passive GDN transport/lifetime:%u cases PASS; NOT INFERENCE\n",tests);return 0;
}
