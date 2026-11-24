// SPDX-License-Identifier: MIT
#include "lie/qwen_ssm_tap_cache.h"
#include "lie/kernel_plan.h"
#include "ssm-q8-tap-cache-probe.h"
#if defined(LIE_TEST_SSM_GRID4_FIXED)
#include "lie/qwen_ssm_component.h"
#include "ssm-grid4-fixed-probe.h"
#define lie_qualify_ssm_q8_tap_cache_candidate lie_qualify_ssm_grid4_fixed
#define lie_qwen_ssm_tap_cache_plan lie_qwen_ssm_prefill_component_plan
#define LIE_PRIVATE_SSM_ENV "LIE_DIAG_SSM_GRID4_FIXED"
#elif defined(LIE_TEST_SSM_LDS_COLOUR)
#include "lie/qwen_ssm_component.h"
#include "ssm-lds-colour-probe.h"
#define lie_qualify_ssm_q8_tap_cache_candidate lie_qualify_ssm_lds_colour
#define lie_qwen_ssm_tap_cache_plan lie_qwen_ssm_prefill_component_plan
#define LIE_PRIVATE_SSM_ENV "LIE_DIAG_SSM_LDS_COLOUR"
#else
#include "ssm-q8-tap-cache-probe.h"
#define LIE_PRIVATE_SSM_ENV "LIE_DIAG_SSM_TAP_CACHE"
#endif
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static unsigned native_calls,candidate_calls;
static bool native_ok=true,candidate_ok=true,seen_tile;
static std::array<uintptr_t,12>seen{};
#define ARGS const void*w,const void*x,const float*cw,const float*h,float*q,float*c,uint32_t n,uint32_t m,uint32_t k,uint32_t nc,uint32_t t,void*s
#define SAVE() seen={(uintptr_t)w,(uintptr_t)x,(uintptr_t)cw,(uintptr_t)h,(uintptr_t)q,(uintptr_t)c,n,m,k,nc,t,(uintptr_t)s}
extern "C" bool lie_hip_qwen_f16_ssm_variant_retained(bool tile,ARGS){++native_calls;seen_tile=tile;SAVE();return native_ok;}
extern "C" bool lie_qualify_ssm_q8_tap_cache_candidate(ARGS){++candidate_calls;seen_tile=false;SAVE();return candidate_ok;}
#undef ARGS
#undef SAVE
#if defined(LIE_TEST_SSM_GRID4_FIXED)
#include "ssm-grid4-fixed-model-entry.cpp"
#elif defined(LIE_TEST_SSM_LDS_COLOUR)
#include "ssm-lds-colour-model-entry.cpp"
#else
#include "ssm-tap-cache-model-entry.cpp"
#endif
int main(){
 const auto ptr=[](uintptr_t x){return reinterpret_cast<void *>(x);};
 const bool enabled=lie_kernel_variant_enabled(false,std::getenv(LIE_PRIVATE_SSM_ENV));
 const std::array<uintptr_t,12>good={0x100000000ULL,0x200000000ULL,0x300000000ULL,
   0x400000000ULL,0x500000000ULL,0x600000000ULL,2048,16384,2560,10240,4,0x700000000ULL};
 unsigned calls=0,aliases=0,refusals=0;
 auto call=[&](auto a,bool tile,bool chosen){
  const unsigned n=native_calls,c=candidate_calls;
  bool ok=lie_hip_qwen_f16_ssm_variant(tile,ptr(a[0]),ptr(a[1]),(const float*)ptr(a[2]),
    (const float*)ptr(a[3]),(float*)ptr(a[4]),(float*)ptr(a[5]),a[6],a[7],a[8],a[9],a[10],ptr(a[11]));
  assert(seen==a&&seen_tile==tile);assert(native_calls-n==unsigned(!chosen));
  assert(candidate_calls-c==unsigned(chosen));assert(ok==(chosen?candidate_ok:native_ok));++calls;
 };
 for(bool tile:{false,true})for(uint32_t n:{0u,1u,32u,1023u,1024u,1025u,2047u,2048u,2049u,8192u,UINT32_MAX})
  for(unsigned phase=0;phase<16;++phase){auto a=good;a[0]+=phase;a[6]=n;call(a,tile,enabled&&!tile&&n==2048&&phase%2==0);}
 for(unsigned i=0;i<6;++i)for(uintptr_t value:{uintptr_t(0),uintptr_t(3),UINTPTR_MAX-1}){
  auto a=good;a[i]=value;call(a,false,false);++refusals;
 }
 for(unsigned i=0;i<6;++i)for(unsigned j=0;j<6;++j)if(i!=j){auto a=good;a[i]=a[j];call(a,false,false);++aliases;}
 for(unsigned i=7;i<=10;++i){auto a=good;++a[i];call(a,false,false);++refusals;}
 for(bool flag:{false,true}){
  lie_qwen_f16_projection_plan p,untouched;std::memset(&p,0xa5,sizeof p);untouched=p;
  const auto&a=good;
  bool ok=lie_qwen_ssm_tap_cache_plan(flag,false,ptr(a[0]),ptr(a[1]),(float*)ptr(a[2]),(float*)ptr(a[3]),(float*)ptr(a[4]),(float*)ptr(a[5]),2048,16384,2560,10240,4,&p);
  assert(ok==flag);if(!ok)assert(!std::memcmp(&p,&untouched,sizeof p));
  assert(!lie_qwen_ssm_tap_cache_plan(flag,false,ptr(a[0]),ptr(a[1]),(float*)ptr(a[2]),(float*)ptr(a[3]),(float*)ptr(a[4]),(float*)ptr(a[5]),2048,16384,2560,10240,4,nullptr));
  lie_qwen_f16_projection_plan original{};
  assert(lie_qualify_ssm_q8_tap_cache_plan(ptr(a[0]),ptr(a[1]),ptr(a[2]),ptr(a[3]),ptr(a[4]),ptr(a[5]),2048,16384,2560,10240,4,&original));
  if(flag)assert(!std::memcmp(&p,&original,sizeof p));
 }
 native_ok=candidate_ok=false;call(good,false,enabled);auto tail=good;tail[6]=2047;call(tail,false,false);
 std::printf("{\"GPU_used\":false,\"calls\":%u,\"overlap_refusals\":%u,\"invalid_field_refusals\":%u,\"sticky_failures\":2,\"enabled\":%s}\n",calls,aliases,refusals,enabled?"true":"false");
}
