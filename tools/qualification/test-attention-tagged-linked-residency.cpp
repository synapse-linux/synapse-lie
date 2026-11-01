// SPDX-License-Identifier: MIT
// Test the actual compiled bridge and retained handle relocations, GPU masked.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_attention_tagged_model.h"
#include <cassert>
#include <cstdio>
#include <initializer_list>
static unsigned calls;
static hipError_t status;
static const void *const *wanted;
extern "C" hipError_t __wrap_hipFuncGetAttributes(hipFuncAttributes *attrs,const void *function){
    assert(attrs&&function==static_cast<const void*>(wanted)&&function!=*wanted);
    ++calls;return status;
}
int main(){
    for(bool late:{false,true}){
        wanted=late?&lie_attn_qk_tagged_late_handle:&lie_attn_qk_tagged_early_handle;
        assert(*wanted);unsigned before=calls;status=hipSuccess;
        assert(lie_hip_qwen_attention_tagged_resident(late)&&calls==before+1);
        for(auto code:{hipErrorInvalidDeviceFunction,hipErrorInvalidValue}){
            status=code;before=calls;
            assert(!lie_hip_qwen_attention_tagged_resident(late)&&calls==before+1);
        }
    }
    std::puts("Actual linked early/late HIP bridge: saved handle addresses and both errors verified; CPU interception only");
}
