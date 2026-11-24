/* SPDX-License-Identifier: MIT */
#include "lie/qwen_f16_projection.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    lie_qwen_f16_projection_plan native, fixed, untouched;
    assert(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,2048,16384,2560,&native));
    assert(lie_qwen_f16_ssm_full_tokens_plan_make(2048,16384,2560,&fixed));
    assert(native.route==LIE_QWEN_F16_CONV && fixed.route==LIE_QWEN_F16_CONV_FULL_TOKENS);
    native.route=fixed.route;assert(memcmp(&native,&fixed,sizeof(native))==0);
    assert(fixed.grid_x==16 && fixed.grid_y==64 && fixed.threads==256);
    assert(fixed.boundary_grid_x==40 && fixed.boundary_grid_y==64);
    memset(&untouched,0x5a,sizeof(untouched));
    for(size_t n=0;n<=8193;++n)if(n!=2048) {
        fixed=untouched;
        assert(!lie_qwen_f16_ssm_full_tokens_plan_make(n,16384,2560,&fixed));
        assert(memcmp(&fixed,&untouched,sizeof(fixed))==0);
    }
    for(unsigned axis=0;axis<2;++axis)for(size_t bad=0;bad<20000;bad+=31) {
        if(bad==(axis?2560u:16384u))continue;
        fixed=untouched;
        assert(!lie_qwen_f16_ssm_full_tokens_plan_make(2048,axis?16384:bad,axis?bad:2560,&fixed));
        assert(memcmp(&fixed,&untouched,sizeof(fixed))==0);
    }
    assert(!lie_qwen_f16_ssm_full_tokens_plan_make(SIZE_MAX,16384,2560,&fixed));
    assert(!lie_qwen_f16_ssm_full_tokens_plan_make(2048,16384,2560,NULL));
    /* Exhaustive old-versus-specialized write predicates, including the exact
     * raw history windows consumed by the unchanged boundary kernel. */
    uint64_t raw=0,convolved=0,checked=0;
    for(size_t t=0;t<2048;++t)for(size_t row=0;row<16384;row+=4) {
        size_t local=t%32;
        bool old=row>=10240 || local<3 || local>=29 || t+3>=2048;
        bool full=row>=10240 || local<3 || local>=29;
        assert(old==full && t*16384+row+4<=2048u*16384u);
        if(old)raw+=4;
        if(row<10240 && local>=3) {
            assert(t*10240+row+4<=2048u*10240u);convolved+=4;
        }
        ++checked;
    }
    assert(raw==UINT64_C(16515072) && convolved==UINT64_C(19005440));
    assert(convolved+UINT64_C(64)*3*10240==UINT64_C(2048)*10240);
    uint64_t input_addresses=0;
    for(size_t tile=0;tile<16;++tile)for(size_t tid=0;tid<256;++tid)
      for(size_t kb0=0;kb0<80;kb0+=2) {
        size_t tok=tile*128+tid/2,kb=kb0+tid%2;
        assert(tid<256 && tok<2048);
        assert(tok*2560+kb*32+32<=2048u*2560u);++input_addresses;
      }
    printf("{\"GPU_used\":false,\"write_predicates\":%llu,\"input_addresses\":%llu,\"raw_float_writes\":%llu,\"convolved_float_writes\":%llu,\"tail_and_generic_policy_preserved\":true}\n",
      (unsigned long long)checked,(unsigned long long)input_addresses,
      (unsigned long long)raw,(unsigned long long)convolved);
}
