// SPDX-License-Identifier: MIT
// Shared exact full-array/guard/encoded FP64 checks from the retained Q2 fixture.
#ifndef LIE_QUALIFY_Q2_FULL_ARRAY_PROOF_HPP
#define LIE_QUALIFY_Q2_FULL_ARRAY_PROOF_HPP
#include "q2-probe-common.hpp"
#include <array>
inline std::array<double,2> q2_full_array_proof(gzFile out,std::ofstream& witness,
    uint16_t* a,uint16_t* b,size_t count,unsigned offset,unsigned slots,
    const std::vector<int32_t>& slot_expert,const std::vector<unsigned char>& hw,
    const std::vector<uint16_t>& hx,const std::vector<float>& inv,unsigned cases) {
     auto va=get(a,count),vb=get(b,count);pair(out,cases,slots,va,vb);need(va==vb,"Q2 output differs");float peak=0;
     for(size_t i=0;i<count;++i){if(i<offset||i>=offset+size_t(slots)*M)need(va[i]==0x7f7f,"Inactive/guard write");else{need(va[i]!=0x7f7f&&std::isfinite(value(va[i])),"Required half output unwritten/nonfinite");peak=std::max(peak,std::abs(value(va[i])));}}
     double err=0,norm=0,maxerr=0;for(unsigned j=0;j<32;++j){unsigned slot=(j*9973u)%slots,row=(j*67u+13)%M;const auto*w=hw.data()+G+(size_t(slot_expert[slot])*M+row)*RowBytes;double expected=0;
      for(unsigned k=0;k<K;++k)expected+=double(decode(w,k))*double(value(hx[size_t(slot)*K+k]));
      expected*=inv[slot];
      witness<<"{\"case\":"<<cases<<",\"slot\":"<<slot<<",\"row\":"<<row<<",\"offset\":"<<offset<<",\"inverse\":"<<inv[slot]<<",\"output_bits\":"<<va[offset+size_t(slot)*M+row]<<",\"weights\":[";
      for(unsigned q=0;q<RowBytes;++q){if(q)witness<<",";witness<<unsigned(w[q]);}witness<<"],\"input_bits\":[";
      for(unsigned q=0;q<K;++q){if(q)witness<<",";witness<<hx[size_t(slot)*K+q];}witness<<"]}\n";
      double error=double(value(va[offset+size_t(slot)*M+row]))-expected;err+=error*error;norm+=expected*expected;maxerr=std::max(maxerr,std::abs(error));}
     double rms=std::sqrt(err/std::max(norm,1e-30)),rel=maxerr/std::max(double(peak),1e-30);need(rms<=.002&&rel<=.002,"Independent FP64 Q2 oracle rejected");
     return {rms,rel};
}
#endif
