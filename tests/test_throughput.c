/* SPDX-License-Identifier: MIT */
/* Arithmetic/availability fixture. NOT-INFERENCE or performance evidence. */
#include "../src/throughput.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static void unavailable(const lie_phase_throughput *p){
    double rate=123;
    assert(!lie_throughput_rate(p,false,&rate)&&rate==123);
    assert(!lie_throughput_rate(p,true,&rate)&&rate==123);
}
int main(void){
    lie_throughput_info info;lie_throughput_info_init(&info);
    assert(info.abi_version==LIE_THROUGHPUT_ABI&&info.struct_bytes==sizeof(info));
    unavailable(&info.prefill);
    lie_throughput_record(&info.prefill,100,100000000,true,false);
    lie_throughput_record(&info.prefill,100,900000000,true,false);
    double rate=0;
    assert(lie_throughput_rate(&info.prefill,false,&rate)&&rate==200);
    assert(lie_throughput_rate(&info.prefill,true,&rate)&&rate==200);
    /* Weighted mean is 200, not the arithmetic mean of 1000 and 111.11. */
    lie_phase_throughput saved=info.prefill;
    for(unsigned k=0;k<20;++k)assert(lie_throughput_rate(&info.prefill,true,&rate)&&rate==200);
    assert(!memcmp(&saved,&info.prefill,sizeof(saved)));
    lie_throughput_record(&info.prefill,50,500000000,true,false);
    assert(info.prefill.chunk_calls==1&&info.prefill.chunk_tokens==50&&info.prefill.chunk_ns==500000000);
    assert(info.prefill.calls==3&&info.prefill.tokens==250&&info.prefill.duration_ns==1500000000);
    assert(lie_throughput_rate(&info.prefill,false,&rate)&&rate==250e9/1500000000);
    assert(lie_throughput_rate(&info.prefill,true,&rate)&&rate==100);
    lie_throughput_cache(&info,500);assert(info.cached_tokens==500&&info.prefill.tokens==250);
    lie_throughput_info_init(&info);
    lie_throughput_record(&info.decode,3,0,true,false);unavailable(&info.decode);
    assert(info.decode.valid&&info.decode.calls==1&&info.decode.tokens==3);
    lie_throughput_record(&info.decode,2,1000,false,false);unavailable(&info.decode);
    assert(!info.decode.valid&&info.decode.tokens==5&&!info.decode.duration_ns);
    lie_throughput_record(&info.decode,2,1000,true,false);unavailable(&info.decode);
    /* An unknown interval cannot become a valid lifetime mean later. */
    lie_throughput_info_init(&info);
    lie_throughput_record(&info.decode,1,1000,true,true);unavailable(&info.decode);
    assert(info.decode.failed_calls==1&&info.decode.tokens==1&&info.decode.duration_ns==1000);
    for(unsigned field=0;field<4;++field){
        lie_throughput_info_init(&info);
        uint64_t *value=field==0?&info.prefill.calls:field==1?&info.prefill.tokens:
            field==2?&info.prefill.duration_ns:&info.prefill.failed_calls;
        *value=UINT64_MAX;
        lie_throughput_record(&info.prefill,1,1,true,field==3);
        assert(*value==UINT64_MAX&&!info.prefill.valid);unavailable(&info.prefill);
    }
    lie_throughput_info_init(&info);info.cached_tokens=UINT64_MAX;
    lie_throughput_cache(&info,1);assert(info.cached_tokens==UINT64_MAX&&!info.cache_count_valid);
    assert(info.prefill.valid&&info.decode.valid);
    rate=123;assert(!lie_throughput_rate(NULL,false,&rate)&&rate==123);
    assert(!lie_throughput_rate(&info.prefill,false,NULL));
    puts("Shared throughput: weighted mean, chunk lifetime, cache exclusion, overflow and unavailable rates PASS (NOT-INFERENCE)");
}
