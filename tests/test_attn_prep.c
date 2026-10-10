/* SPDX-License-Identifier: MIT */
/* CPU shape/alias checks only; no model forward. */
#include "lie/cuda_attn_prep.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    lie_error e={0};lie_cuda_attn_prep_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.capacity=1048576,.context=262144,.bits=8,.rope_mode=2,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=(void*)1};lie_cuda_attn_prep_sizes s;
    assert(lie_cuda_attn_prep_layout(&a,&s,&e)==LIE_OK && s.projected==920832 && s.k==536870912 && s.k_scales==33554432 && s.rope==12582912);
    lie_cuda_span *p[]={&a.position,&a.projected,&a.q_scale,&a.k_scale,&a.i_scale,&a.inv_freq,&a.rope,&a.delta,&a.q,&a.k,&a.v,&a.k_scales,&a.v_scales,&a.iq,&a.index_keys,&a.status};
    uint64_t n[]={s.position,s.projected,s.q_scale,s.k_scale,s.i_scale,s.inv_freq,s.rope,s.delta,s.q,s.k,s.v,s.k_scales,s.v_scales,s.iq,s.index_keys,s.status};
    uintptr_t at=0x1000;for (unsigned i=0;i<16;++i) if (n[i]) { *p[i]=(lie_cuda_span){(void*)at,n[i]};at+=n[i]+16; }
    assert(lie_cuda_attn_prep_validate(&a,&s,&e)==LIE_OK);
    lie_cuda_span guard={(void*)at,4};assert(lie_cuda_attn_prep_guard_validate(&a,guard,&e)==LIE_OK);
    for(unsigned i=0;i<16;++i)if(n[i]) {
        assert(lie_cuda_attn_prep_guard_validate(&a,*p[i],&e)==LIE_INVALID);
        lie_cuda_span end={(char*)p[i]->data+n[i]-4,4};assert(lie_cuda_attn_prep_guard_validate(&a,end,&e)==LIE_INVALID);
    }
    assert(lie_cuda_attn_prep_guard_validate(&a,(lie_cuda_span){0},&e)==LIE_INVALID);
    guard.bytes=3;assert(lie_cuda_attn_prep_guard_validate(&a,guard,&e)==LIE_INVALID);guard.bytes=4;guard.data=(void*)(UINTPTR_MAX-3);
    assert(lie_cuda_attn_prep_guard_validate(&a,guard,&e)==LIE_INVALID);
    lie_cuda_attn_prep_args b=a;b.k.bytes--;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.v.data=b.k.data;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.projected.data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.position.data=(void*)0x1002;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=32;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=b.capacity+1;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.epsilon=NAN;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.bits=4;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_OK && s.k==268435456 && s.v==s.k && s.k_scales==33554432);
    b.k.bytes=s.k;b.v.bytes=s.v;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_OK);
    --b.k.bytes;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.bits=2;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.rope_mode=0;assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b.rope=(lie_cuda_span){0};assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_OK);
    b.bits=0;assert(lie_cuda_attn_prep_layout(&b,&s,&e)==LIE_OK && s.k==1073741824 && !s.k_scales);
    assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_INVALID);
    b.k_scales=b.v_scales=(lie_cuda_span){0};b.k=(lie_cuda_span){(void*)0x100000000ull,s.k};b.v=(lie_cuda_span){(void*)0x200000000ull,s.v};assert(lie_cuda_attn_prep_validate(&b,&s,&e)==LIE_OK);
    assert(lie_cuda_attn_prep_layout(NULL,&s,&e)==LIE_INVALID);
    puts("Attention preparation shape, dtype, rotary history and alias contracts: PASS (CPU ONLY)");return 0;
}
