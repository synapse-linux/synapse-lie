/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_STAGE_PROBE_H
#define LIE_QUALIFY_HC_MOE_STAGE_PROBE_H
#include "hc-moe-next-probe.h"
enum { LIE_HMS_MARKS=6,LIE_HMS_WAVES=8,LIE_HMS_MAX_ROWS=2049,
       LIE_HMS_WORDS=LIE_HMS_MAX_ROWS*LIE_HMS_WAVES*LIE_HMS_MARKS };
static inline bool lie_hms_valid(const lie_hmn_binding* b,const uint64_t* stamps,size_t words){
 if(!lie_hmn_plan(b)||b->rows>LIE_HMS_MAX_ROWS||!stamps||
    (uintptr_t)stamps%8||words<(size_t)b->rows*LIE_HMS_WAVES*LIE_HMS_MARKS||
    words>LIE_HMS_WORDS)return false;
 const uintptr_t at=(uintptr_t)stamps;
 const size_t bytes=words*sizeof(uint64_t);
 if(at>UINTPTR_MAX-bytes)return false;
 for(unsigned i=0;i<LIE_HMN_BUFFERS;++i){
  const uintptr_t other=(uintptr_t)b->buffer[i].data;
  const size_t extent=b->buffer[i].bytes;
  if(other>UINTPTR_MAX-extent||!(at+bytes<=other||other+extent<=at))return false;
 }
 return true;
}
#ifdef __cplusplus
extern "C" {
#endif
/* Private issued-work markers; no new barrier, fence or model selection. */
bool lie_qualify_hc_moe_stages(const lie_hmn_binding*,bool instrumented,void*,uint64_t*,size_t);
const void* lie_qualify_hc_moe_stages_kernel(bool instrumented);
bool lie_qualify_hc_moe_clock(uint64_t*,size_t,uint32_t,void*);
#ifdef __cplusplus
}
#endif
#endif
