// SPDX-License-Identifier: MIT
// Integer-only original F16 byte ownership; no device or CPU model arithmetic.
#include "ssm-input-buffer-offset.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(){
 uint64_t coordinates=0,live_words=0,tail_words=0,refused=0;
 for(uint32_t rows:{1024u,1025u,1055u,1056u,2047u,2048u,2049u,8192u}){
  std::vector<unsigned char>seen(size_t(rows)*320,0);
  const uint32_t bytes=rows*LIE_SSM_INPUT_ROW_BYTES;
  for(uint32_t tile=0;tile<(rows+127)/128;++tile)
  for(uint32_t tid=0;tid<256;++tid)for(uint32_t kb=0;kb<80;kb+=2)for(uint32_t c=0;c<4;++c){
   uint32_t out=0;bool live=false;
   assert(lie_ssm_input_offset(rows,tile*128,tid,kb,c,&out,&live));
   const uint64_t token=uint64_t(tile)*128+tid/2;
   const uint64_t original=(token*2560+(kb+tid%2)*32+c*8)*2;
   assert(out==original && out%16==0 && live==(token<rows));++coordinates;
   if(live){assert(out<=bytes-16&&++seen[out/16]==1);++live_words;}
   else {assert(out>=bytes);++tail_words;}
  }
  for(auto n:seen)assert(n==1);
  for(uint32_t wrong_rows:{0u,1u,1023u,8193u,UINT32_MAX}){
   uint32_t out=123;bool live=true;
   assert(!lie_ssm_input_offset(wrong_rows,0,0,0,0,&out,&live)&&out==123&&live);++refused;
  }
  for(unsigned field=0;field<4;++field){
   uint32_t args[4]={0,0,0,0};args[field]=field==0?((rows+127)/128)*128:field==1?256:field==2?80:4;
   uint32_t out=123;bool live=true;
   assert(!lie_ssm_input_offset(rows,args[0],args[1],args[2],args[3],&out,&live)&&out==123&&live);++refused;
  }
  for(uint32_t kb=1;kb<80;kb+=2){uint32_t out=123;bool live=true;assert(!lie_ssm_input_offset(rows,0,0,kb,0,&out,&live)&&out==123&&live);++refused;}
  uint32_t out=123;bool live=true;
  assert(!lie_ssm_input_offset(rows,1,0,0,0,&out,&live));++refused;
  assert(!lie_ssm_input_offset(rows,0,0,0,0,nullptr,&live));++refused;
  assert(!lie_ssm_input_offset(rows,0,0,0,0,&out,nullptr));++refused;
  assert(lie_ssm_input_span((const void*)uintptr_t(0x100000000ULL),rows));
  for(uintptr_t p:{uintptr_t(0),uintptr_t(17),UINTPTR_MAX&~uintptr_t(15)}){assert(!lie_ssm_input_span((const void*)p,rows));++refused;}
 }
 std::printf("{\"GPU_used\":false,\"coordinate_loads\":%llu,\"exact_original_live_vectors\":%llu,\"masked_tail_vectors\":%llu,\"invalid_coordinates_refused\":%llu,\"input_transport_bits\":16,\"precision_conversion\":false}\n",(unsigned long long)coordinates,(unsigned long long)live_words,(unsigned long long)tail_words,(unsigned long long)refused);
}
