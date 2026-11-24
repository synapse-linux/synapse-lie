// SPDX-License-Identifier: MIT
// Original strict SSM protocol over the shared qualification file/span owner.
#include "kernel-stage-capture.hpp"
struct SsmStageProtocol {
 static constexpr const char* schema="lie.ssm-stage-samples.v1";
 static constexpr unsigned marks=3;
 static constexpr std::size_t capacity_words=17*64*8*3;
 static constexpr bool strict_order=true;
 static std::size_t active_words(unsigned rows){return std::size_t((rows+127)/128)*64*8*3;}
};
struct SsmStageCapture:KernelStageCapture<SsmStageProtocol> {
 bool launch(const void*w,const void*x,const float*c,const float*h,float*q,float*v,
             unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps,void*s){
  return lie_qualify_ssm_stages(w,x,c,h,q,v,n,m,k,channels,taps,s,buffer+guard,words);
 }
};
