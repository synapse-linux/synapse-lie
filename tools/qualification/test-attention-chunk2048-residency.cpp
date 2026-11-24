// SPDX-License-Identifier: MIT
// Compile the actual reused bridge under CPU interception, including null keys.
#include <cassert>
#include <cstdio>
#include <initializer_list>
struct hipFuncAttributes{unsigned unused;};
constexpr int hipSuccess=0;
static unsigned calls;
static int status;
#if LIE_TEST_CHUNK_NULL_EARLY
extern "C" const void *const lie_attn_chunk2048_early_handle=nullptr;
#else
extern "C" const void *const lie_attn_chunk2048_early_handle=reinterpret_cast<void*>(0x4120);
#endif
#if LIE_TEST_CHUNK_NULL_LATE
extern "C" const void *const lie_attn_chunk2048_late_handle=nullptr;
#else
extern "C" const void *const lie_attn_chunk2048_late_handle=reinterpret_cast<void*>(0x8420);
#endif
static const void *const *wanted;
static int hipFuncGetAttributes(hipFuncAttributes*a,const void*f){
 assert(a&&f==static_cast<const void*>(wanted)&&f!=*wanted);++calls;return status;
}
#define LIE_ATTN_TAGGED_CPU_INTERCEPT 1
#include "attention-chunk2048-model-residency.hip"
int main(){
 for(bool late:{false,true}){
  wanted=late?&lie_attn_chunk2048_late_handle:&lie_attn_chunk2048_early_handle;
  status=0;unsigned before=calls;
  assert(lie_hip_qwen_attention_chunk2048_resident(late)==(*wanted!=nullptr));
  assert(calls==before+(*wanted!=nullptr));
  if(!*wanted)continue;
  for(int code:{1,-1}){status=code;before=calls;
   assert(!lie_hip_qwen_attention_chunk2048_resident(late)&&calls==before+1);}
 }
 std::puts("Actual complete-chunk residency bridge: early/late object addresses, null keys and both errors checked; CPU only");
}
