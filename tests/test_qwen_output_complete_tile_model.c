/* SPDX-License-Identifier: MIT */
/* Actual C17 owner; opaque device pointers only, no model forward. */
#include "lie/hip_qwen_output_complete_tile_model.h"
#include "lie/kernel_plan.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static unsigned native_calls, candidate_calls, resident_calls;
static bool resident_ok = true, submit_ok = true;
static uintptr_t seen[7];
static bool record(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *stream) {
    const uintptr_t value[7]={(uintptr_t)w,(uintptr_t)x,(uintptr_t)y,n,m,k,(uintptr_t)stream};
    for(unsigned i=0;i<7;++i)seen[i]=value[i];
    return submit_ok;
}
bool lie_hip_qwen_dense_f16_retained(const void *w,const void *x,float *y,
    size_t n,size_t m,size_t k,void *stream) {
    ++native_calls;return record(w,x,y,n,m,k,stream);
}
bool lie_qualify_output_fixed(const void *w,const void *x,float *y,
    uint32_t n,uint32_t m,uint32_t k,unsigned variant,void *stream) {
    assert(variant==2);++candidate_calls;return record(w,x,y,n,m,k,stream);
}
bool lie_hip_qwen_output_complete_tile_resident(void) { ++resident_calls;return resident_ok; }
static void clear(void) { native_calls=candidate_calls=resident_calls=0; }
static void call(const uintptr_t value[7],bool eligible,bool enabled) {
    clear();
    const bool result=lie_hip_qwen_dense_f16((const void *)value[0],(const void *)value[1],
        (float *)value[2],value[3],value[4],value[5],(void *)value[6]);
    assert(resident_calls==(unsigned)eligible);
    if(eligible&&!resident_ok) { assert(!result&&!native_calls&&!candidate_calls);return; }
    assert(result==submit_ok);
    assert(candidate_calls==(unsigned)(eligible&&enabled));
    assert(native_calls==(unsigned)!(eligible&&enabled));
    for(unsigned i=0;i<7;++i)assert(seen[i]==value[i]);
}
int main(void) {
    const bool enabled=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_OUTPUT_COMPLETE_TILE"));
    const uintptr_t base[7]={0x100000000ULL,0x200000000ULL,0x300000000ULL,2048,2560,6144,0};
    const size_t rows[]={1,2,8,32,1024,1025,2047,2048,2049,8192,(size_t)UINT32_MAX+2049};
    unsigned checks=0;
    for(unsigned stream=0;stream<2;++stream)for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)
        for(unsigned phase=0;phase<16;++phase) {
            uintptr_t v[7];for(unsigned j=0;j<7;++j)v[j]=base[j];
            v[0]+=phase;v[3]=rows[i];v[6]=stream?0x700000000ULL:0;
            call(v,rows[i]==2048&&phase%2==0,enabled);++checks;
        }
    for(unsigned field=0;field<6;++field)for(unsigned mode=0;mode<3;++mode) {
        uintptr_t v[7];for(unsigned j=0;j<7;++j)v[j]=base[j];
        v[field]=mode==0?0:mode==1?3:UINTPTR_MAX;
        call(v,false,enabled);++checks;
    }
    for(unsigned a=0;a<3;++a)for(unsigned b=0;b<3;++b)if(a!=b) {
        uintptr_t v[7];for(unsigned j=0;j<7;++j)v[j]=base[j];v[a]=v[b];
        call(v,false,enabled);++checks;
    }
    submit_ok=false;call(base,true,enabled);++checks;
    resident_ok=false;call(base,true,enabled);++checks;
    submit_ok=resident_ok=true;call(base,true,enabled);++checks;
    printf("{\"passed\":true,\"GPU_used\":false,\"actual_C17_submit_checks\":%u,\"candidate_enabled\":%s,\"no_retry\":true,\"equal_eligible_residency\":true}\n",checks,enabled?"true":"false");
}
