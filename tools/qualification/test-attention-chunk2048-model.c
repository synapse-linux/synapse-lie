/* SPDX-License-Identifier: MIT */
/* Device-free recording test of the real shared request/view/submit owner. */
#include "attention-chunk2048-model.h"
#include "attention-chunk2048.h"
#include "lie/hip_qwen_attention.h"
#include "lie/kernel_plan.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char calls[8];
static unsigned count,accepted,rejected,sticky;
static bool parent_ok,chunk_ok;
static int parent_code,chunk_code;
static lie_qwen_attention_view expected;
static void *expected_stream;
static void add(char c){assert(count<sizeof(calls));calls[count++]=c;}
static void reset(lie_qwen_attention_view *v,void *stream){
 memset(calls,0,sizeof(calls));count=0;parent_ok=chunk_ok=true;
 parent_code=chunk_code=0;expected_stream=stream;if(v)expected=*v;
}
bool lie_hip_qwen_attention_tagged_resident(bool late){assert(late==(expected.start_pos>=65536));add('P');return parent_ok;}
bool lie_hip_qwen_attention_chunk2048_resident(bool late){assert(late==(expected.start_pos>=65536));add('R');return chunk_ok;}
int lie_diag_attention_qk_tagged_submit(const lie_qwen_attention_view *v,void *stream){
 assert(stream==expected_stream&&!memcmp(v,&expected,sizeof(*v)));add('T');return parent_code;
}
int lie_diag_attention_chunk2048_submit(const lie_qwen_attention_view *v,void *stream){
 assert(stream==expected_stream&&!memcmp(v,&expected,sizeof(*v)));add('C');return chunk_code;
}
bool lie_hip_qwen_attention_wmma(const float*q,const float*g,const void*k,const void*v,
 const uint32_t*m,uint32_t w,float*out,uint32_t rows,uint32_t start,uint32_t heads,
 uint32_t kh,uint32_t d,uint32_t ratio,void*stream,bool last,lie_attention_refusal*refusal){
 (void)q;(void)g;(void)k;(void)v;(void)m;(void)w;(void)out;(void)rows;(void)start;
 (void)heads;(void)kh;(void)d;(void)ratio;(void)stream;(void)last;(void)refusal;
 assert(!"Native generic producer must not replace either tagged arm");return false;
}
static lie_qwen_attention_model_request request(uint32_t start){
 return(lie_qwen_attention_model_request){.rows=2048,.start_pos=start,.heads=24,
 .kv_heads=2,.head_dim=256,.ratio=4,.mask_words=2050,.scratch_rows=2048,
 .context_capacity=262144,.sparse=true,.ordinary_prefill=true};
}
static lie_qwen_attention_view view(const lie_qwen_attention_model_request*r){
 size_t q=(size_t)r->rows*6144*4,kv=((size_t)r->start_pos+r->rows)*512*2;
 return(lie_qwen_attention_view){.q=(float*)UINT64_C(0x1000000000),
 .gate=(float*)UINT64_C(0x2000000000),.k=(void*)UINT64_C(0x3000000000),
 .v=(void*)UINT64_C(0x4000000000),.mask=(uint32_t*)UINT64_C(0x5000000000),
 .out=(float*)UINT64_C(0x6000000000),.q_bytes=q,.gate_bytes=q,.k_bytes=kv,.v_bytes=kv,
 .mask_bytes=(size_t)r->rows*r->mask_words*4,.out_bytes=q,.rows=r->rows,
 .start_pos=r->start_pos,.mask_words=r->mask_words,.last_only=r->last_only};
}
static void refuse(lie_qwen_attention_model_request *r,lie_qwen_attention_view *v){
 for(unsigned arm=0;arm<2;++arm){reset(v,NULL);assert(!lie_qwen_attention_chunk2048_model_submit(r,v,arm!=0,NULL));assert(!count);++rejected;}
 reset(v,NULL);assert(!lie_qwen_attention_tagged_model_submit_automatic(r,v,NULL));assert(!count);++rejected;
}
int main(void){
 const uint32_t starts[]={0,1,6144,65535,65536,65537,129024,260096};
 const uint32_t pitches[]={2048,2050};
 for(unsigned i=0;i<8;++i)for(unsigned pitch=0;pitch<2;++pitch)
 for(unsigned gate=0;gate<2;++gate)for(unsigned stream=0;stream<2;++stream){
  lie_qwen_attention_model_request r=request(starts[i]);r.mask_words=pitches[pitch];
  lie_qwen_attention_view v=view(&r);if(!gate){v.gate=NULL;v.gate_bytes=0;}
  void*s=stream?(void*)(uintptr_t)0x123400:NULL;
  for(unsigned arm=0;arm<2;++arm){reset(&v,s);assert(lie_qwen_attention_chunk2048_model_submit(&r,&v,arm!=0,s));assert(count==3&&!memcmp(calls,arm?"PRC":"PRT",3));++accepted;}
  reset(&v,s);assert(lie_qwen_attention_tagged_model_submit_automatic(&r,&v,s));
  bool arm=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_ATTENTION_CHUNK2048"));
  assert(count==3&&!memcmp(calls,arm?"PRC":"PRT",3));++accepted;
 }
 lie_qwen_attention_model_request r=request(65536),bad;lie_qwen_attention_view v=view(&r),changed;
 refuse(NULL,&v);refuse(&r,NULL);
#define BAD_R(field,value) do{bad=r;bad.field=(value);refuse(&bad,&v);}while(0)
 BAD_R(ordinary_prefill,false);BAD_R(sparse,false);BAD_R(last_only,true);
 const uint32_t rows[]={0,1,2,4,16,128,2047,2049,UINT32_MAX};
 for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)BAD_R(rows,rows[i]);
 BAD_R(start_pos,260097);BAD_R(start_pos,UINT32_MAX);BAD_R(scratch_rows,2047);
 BAD_R(context_capacity,67583);BAD_R(heads,12);BAD_R(kv_heads,1);BAD_R(head_dim,128);
 BAD_R(ratio,1);BAD_R(mask_words,0);BAD_R(mask_words,527);BAD_R(mask_words,2051);
#define BAD_V(field,value) do{changed=v;changed.field=(value);refuse(&r,&changed);}while(0)
 BAD_V(rows,2047);BAD_V(start_pos,65537);BAD_V(last_only,true);BAD_V(mask_words,2048);
 BAD_V(q,NULL);BAD_V(k,NULL);BAD_V(v,NULL);BAD_V(mask,NULL);BAD_V(out,NULL);
 BAD_V(q_bytes,v.q_bytes-1);BAD_V(gate_bytes,v.gate_bytes-1);BAD_V(k_bytes,v.k_bytes-1);
 BAD_V(v_bytes,v.v_bytes-1);BAD_V(mask_bytes,v.mask_bytes-1);BAD_V(out_bytes,v.out_bytes-1);
 BAD_V(q,(float*)((uintptr_t)v.q+4));BAD_V(k,(void*)((uintptr_t)v.k+2));
 BAD_V(out,(float*)v.q);BAD_V(out,(float*)v.k);BAD_V(out,(float*)v.mask);
 BAD_V(out,(float*)&changed);BAD_V(q,(float*)(UINTPTR_MAX-15));
 changed=v;changed.gate=NULL;refuse(&r,&changed);
 for(unsigned arm=0;arm<2;++arm){
  reset(&v,NULL);parent_ok=false;assert(!lie_qwen_attention_chunk2048_model_submit(&r,&v,arm!=0,NULL));assert(count==1&&calls[0]=='P');++sticky;
  reset(&v,NULL);chunk_ok=false;assert(!lie_qwen_attention_chunk2048_model_submit(&r,&v,arm!=0,NULL));assert(count==2&&!memcmp(calls,"PR",2));++sticky;
  reset(&v,NULL);parent_code=chunk_code=-3;assert(!lie_qwen_attention_chunk2048_model_submit(&r,&v,arm!=0,NULL));assert(count==3&&!memcmp(calls,arm?"PRC":"PRT",3));++sticky;
 }
 printf("Complete-chunk shared C17 model owner: %u accepted, %u refused, %u sticky failures; GPU used: false\n",accepted,rejected,sticky);
}
