// SPDX-License-Identifier: MIT
// Same file/span owner as legacy SSM;short first-fetch intervals may be unresolved.
#include "kernel-stage-capture.hpp"
struct SsmCurrentStageProtocol {
 static constexpr const char *schema="lie.ssm-current-stage-samples.v1";
 static constexpr unsigned marks=LIE_SSM_CURRENT_STAGE_MARKS;
 static constexpr std::size_t capacity_words=LIE_SSM_CURRENT_STAGE_WORDS;
 static constexpr bool strict_order=false;
 static std::size_t active_words(unsigned rows){return std::size_t((rows+127)/128)*64*8*marks;}
};
struct SsmCurrentStageCapture:KernelStageCapture<SsmCurrentStageProtocol> {
 bool launch(const void*w,const void*x,const float*c,const float*h,float*q,float*v,
             unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps,void*s){
  return lie_qualify_ssm_current_stages(w,x,c,h,q,v,n,m,k,channels,taps,s,buffer+guard,words);
 }
};
