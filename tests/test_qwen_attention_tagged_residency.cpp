// SPDX-License-Identifier: MIT
// Intercept the actual host-only bridge, not a numerical runtime substitute.
#include <cassert>
#include <cstdio>
#include <initializer_list>
struct hipFuncAttributes {unsigned unused;};
constexpr int hipSuccess=0;
static unsigned calls;
static int status;
#if defined(LIE_TEST_ATTN_TAGGED_NULL_EARLY)
extern "C" const void *const lie_attn_qk_tagged_early_handle=nullptr;
#else
extern "C" const void *const lie_attn_qk_tagged_early_handle=reinterpret_cast<void*>(0x4120);
#endif
#if defined(LIE_TEST_ATTN_TAGGED_NULL_LATE)
extern "C" const void *const lie_attn_qk_tagged_late_handle=nullptr;
#else
extern "C" const void *const lie_attn_qk_tagged_late_handle=reinterpret_cast<void*>(0x8420);
#endif
static const void *const *expected;
static int hipFuncGetAttributes(hipFuncAttributes *a,const void *f){
    assert(a&&f==static_cast<const void*>(expected)&&f!=*expected);++calls;return status;
}
#define LIE_ATTN_TAGGED_CPU_INTERCEPT 1
#include "../kernels/hip/qwen_flash/attention_tagged_residency.hip"
int main(){
    for(bool late:{false,true}){
        expected=late?&lie_attn_qk_tagged_late_handle:&lie_attn_qk_tagged_early_handle;
        unsigned before=calls;status=0;
        assert(lie_hip_qwen_attention_tagged_resident(late)==(*expected!=nullptr));
        assert(calls==before+(*expected!=nullptr));
        if(!*expected)continue;
        for(int code:{1,-1}){status=code;before=calls;assert(!lie_hip_qwen_attention_tagged_resident(late)&&calls==before+1);}
    }
    std::puts("Actual tagged HIP residency bridge: early/late handle addresses and errors preserved; CPU only");
}
