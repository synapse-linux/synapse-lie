/* SPDX-License-Identifier: MIT */
#include "gdn_state_trace.h"
#include "lie/hip_qwen_recurrent.h"
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);
static _Thread_local lie_qual_gdn_trace *sink;
void lie_qual_gdn_wrap_bind(lie_qual_gdn_trace *p){sink=p;}
uint32_t lie_qual_gdn_hip_copy(void *ctx,void *to,const void *from,size_t n,void *s){
 (void)ctx;return hipMemcpyDtoHAsync(to,(void *)from,n,s);
}
uint32_t lie_qual_gdn_hip_drain(void *ctx,void *s){(void)ctx;return hipStreamSynchronize(s);}
extern bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *,uint32_t,uint32_t,
 uint32_t,uint32_t,uint32_t,bool,bool,void *);
bool __wrap_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *b,uint32_t rows,uint32_t kh,
 uint32_t vh,uint32_t d,uint32_t taps,bool split,bool convolved,void *s){
 if(sink&&!sink->sealed)(void)lie_qual_gdn_before(sink,b,rows,kh,vh,d,taps,split,convolved,s);
 /* Observe, never change the native status or trigger a fallback/retry. */
 bool native=__real_lie_hip_qwen_gdn(b,rows,kh,vh,d,taps,split,convolved,s);
 if(sink&&!sink->sealed)(void)lie_qual_gdn_after(sink,b,s,native);
 return native;
}
