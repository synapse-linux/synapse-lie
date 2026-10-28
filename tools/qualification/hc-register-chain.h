/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_REGISTER_CHAIN_H
#define LIE_QUALIFY_HC_REGISTER_CHAIN_H
#include "hc-register-epilogue-probe.h"
#include "lie/qwen_hc_moe_next.h"
#include <string.h>
enum {LIE_HCR_DOWN_W,LIE_HCR_UP_W,LIE_HCR_LOW,LIE_HCR_LOW_HALF,
      LIE_HCR_MIX,LIE_HCR_EXTRA_COUNT};
typedef struct {
  lie_qwen_hc_moe_next_binding producer;
  lie_qwen_hmp_span extra[LIE_HCR_EXTRA_COUNT];
} lie_hcr_binding;
/* Exact selected ordinary-prefill envelope. Both injection inputs and outputs
 * are the same original allocation. The normalized half arena is reused only
 * after down retires; its prefix becomes the mixer's half publication. */
static inline bool lie_hcr_valid(const lie_hcr_binding *b) {
  if(!b||!lie_qwen_hc_moe_register_even_shape(&b->producer)||
     !lie_qwen_hc_moe_next_plan(&b->producer)||
     b->producer.buffer[LIE_QWEN_HMN_NEXT].data!=
       b->producer.buffer[LIE_QWEN_HMN_INJECT].data)return false;
  const uintptr_t low=(uintptr_t)b->extra[LIE_HCR_LOW_HALF].data;
  if(low>UINTPTR_MAX-2048u*320u*4u||
     (uintptr_t)b->producer.buffer[LIE_QWEN_HMN_SCALES].data!=
        low+2048u*320u*4u)return false;
  const size_t n=2048,d=10240,h=2560,k=320;
  const size_t need[]={k*d*2,d*k*2,n*k*4,n*k*2,n*h*4};
  const size_t pneed[]={n*d*4,n*10*h*2,n*10*4,n*h*4,
    ((n-1)*513+1)*4,n*12*4,d*4,n*4*4,n*d*2,4*d*4,n*12*4};
  const uintptr_t gate_end=low+n*k*4+n*4*4;
  for(unsigned j=0;j<LIE_QWEN_HMN_BUFFERS;++j)if(j!=LIE_QWEN_HMN_SCALES) {
    const uintptr_t other=(uintptr_t)b->producer.buffer[j].data;
    if(low<other+pneed[j]&&other<gate_end)return false;
  }
  for(unsigned i=0;i<LIE_HCR_EXTRA_COUNT;++i) {
    const uintptr_t at=(uintptr_t)b->extra[i].data;
    if(!at||at%16||b->extra[i].bytes<need[i]||at>UINTPTR_MAX-need[i])return false;
    if(i!=LIE_HCR_LOW_HALF&&low<at+need[i]&&at<gate_end)return false;
    for(unsigned j=0;j<i;++j) {
      const uintptr_t other=(uintptr_t)b->extra[j].data;
      if(at<other+need[j]&&other<at+need[i])return false;
    }
    for(unsigned j=0;j<LIE_QWEN_HMN_BUFFERS;++j) {
      const uintptr_t other=(uintptr_t)b->producer.buffer[j].data;
      if(at<other+pneed[j]&&other<at+need[i])return false;
    }
  }
  return true;
}
static inline bool lie_hcr_down(const lie_hcr_binding *b,
                                lie_qwen_hc_down_chain_bindings *out) {
  if(!out||!lie_hcr_valid(b))return false;
  const lie_qwen_hc_down_chain_bindings value={
    b->extra[LIE_HCR_DOWN_W].data,b->producer.buffer[LIE_QWEN_HMN_HALF].data,
    (float*)b->extra[LIE_HCR_LOW].data,b->extra[LIE_HCR_LOW_HALF].data,
    320u*10240u*2u,2048u*10240u*2u,
    2048u*320u*4u,2048u*320u*2u,2048,320,10240,4};
  *out=value;return true;
}
static inline bool lie_hcr_mix(const lie_hcr_binding *b,lie_qwen_hmp_binding *out) {
  if(!out||!lie_hcr_valid(b))return false;
  lie_qwen_hmp_binding v={0};v.rows=2048;v.deferred=true;
  v.span[LIE_QWEN_HMP_UP]=b->extra[LIE_HCR_UP_W];
  v.span[LIE_QWEN_HMP_LOW]=b->extra[LIE_HCR_LOW_HALF];
  v.span[LIE_QWEN_HMP_MIX]=b->extra[LIE_HCR_MIX];
  const unsigned dst[]={LIE_QWEN_HMP_NORM,LIE_QWEN_HMP_SCALES,
    LIE_QWEN_HMP_GAMMA,LIE_QWEN_HMP_HALF};
  const unsigned src[]={LIE_QWEN_HMN_RES,LIE_QWEN_HMN_SCALES,
    LIE_QWEN_HMN_GAMMA,LIE_QWEN_HMN_HALF};
  for(unsigned i=0;i<4;++i) {
    v.span[dst[i]].data=b->producer.buffer[src[i]].data;
    v.span[dst[i]].bytes=b->producer.buffer[src[i]].bytes;
  }
  v.span[LIE_QWEN_HMP_HALF].bytes=2048u*2560u*2u;
  if(!lie_hc_deferred_surface_valid(&v))return false;
  *out=v;return true;
}
/* Frozen argument values, not device dereferences. Each row is independently
 * tied to the actual function symbol by the GPU observer before this check. */
static inline unsigned lie_hcr_argc(unsigned stage) {
  return stage==0?16u:stage==1?10u:stage==2?11u:0u;
}
static inline unsigned lie_hcr_arg_width(unsigned stage,unsigned index) {
  if(index>=lie_hcr_argc(stage))return 0;
  if(stage==0)return(index==5||index==6||index==8||index==11||index==12)?4u:8u;
  if(stage==1)return(index>=3&&index<=7)||index==9?4u:8u;
  return 8;
}
static inline bool lie_hcr_graph_node(const lie_hcr_binding *b,unsigned stage,
    const void *const *args,size_t count,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  if(!lie_hcr_valid(b)||!args||!grid||!block||stage>2||
     count!=lie_hcr_argc(stage)||dynamic_lds||grid[2]!=1||block[1]!=1||block[2]!=1)
    return false;
  const unsigned gx[]={2048,5,16},gy[]={1,64,40},threads[]={256,256,512};
  if(grid[0]!=gx[stage]||grid[1]!=gy[stage]||block[0]!=threads[stage])return false;
  uint64_t expected[16]={0};
  if(stage==0) {
    const unsigned slots[]={0,1,2,3,4,5,6,7,8,9,10};
    const unsigned indices[]={0,1,2,3,4,7,9,10,13,14,15};
    for(unsigned i=0;i<11;++i)expected[indices[i]]=(uintptr_t)b->producer.buffer[slots[i]].data;
    expected[5]=513;expected[6]=10;expected[8]=3;expected[11]=2560;
    const float eps=1e-6f;uint32_t bits;memcpy(&bits,&eps,4);expected[12]=bits;
  } else if(stage==1) {
    expected[0]=(uintptr_t)b->extra[LIE_HCR_DOWN_W].data;
    expected[1]=(uintptr_t)b->producer.buffer[LIE_QWEN_HMN_HALF].data;
    expected[2]=(uintptr_t)b->extra[LIE_HCR_LOW].data;
    expected[3]=320;expected[4]=10240;expected[5]=2048;
    expected[6]=10240;expected[7]=10240;
    expected[8]=(uintptr_t)b->extra[LIE_HCR_LOW_HALF].data;
    expected[9]=0x3e800000u; /* original0.25f */
  } else {
    lie_qwen_hmp_binding mix;if(!lie_hcr_mix(b,&mix))return false;
    expected[0]=(uintptr_t)mix.span[LIE_QWEN_HMP_UP].data;
    expected[1]=(uintptr_t)mix.span[LIE_QWEN_HMP_LOW].data;
    expected[2]=(uintptr_t)mix.span[LIE_QWEN_HMP_MIX].data;
    expected[3]=2048;expected[4]=10240;expected[5]=320;
    expected[6]=(uintptr_t)mix.span[LIE_QWEN_HMP_NORM].data;
    expected[7]=(uintptr_t)mix.span[LIE_QWEN_HMP_HALF].data;
    expected[8]=0;expected[9]=(uintptr_t)mix.span[LIE_QWEN_HMP_SCALES].data;
    expected[10]=(uintptr_t)mix.span[LIE_QWEN_HMP_GAMMA].data;
  }
  for(unsigned i=0;i<count;++i) {
    uint64_t actual=0;if(!args[i])return false;
    memcpy(&actual,args[i],lie_hcr_arg_width(stage,i));
    if(actual!=expected[i])return false;
  }
  return true;
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_register_chain(const lie_hcr_binding*,bool,void*);
#ifdef __cplusplus
}
#endif
#endif
