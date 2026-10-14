/* SPDX-License-Identifier: MIT */
/* CPU span contract only, never model inference. */
#include "lie/cuda_attention.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    lie_error e={0};lie_cuda_attention_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.capacity=1048576,.context=262144,.bits=8,.stream=(void*)1};lie_cuda_attention_sizes s;
    assert(lie_cuda_attention_layout(&a,&s,&e)==LIE_OK && s.k==536870912 && s.k_scales==33554432 && s.partial_o==4055040);
    lie_cuda_span *p[]={&a.position,&a.q,&a.k,&a.v,&a.k_scales,&a.v_scales,&a.ids,&a.counts,&a.sparse,&a.prep_status,&a.selection_status,&a.partial_o,&a.partial_m,&a.partial_l,&a.out,&a.plan_status,&a.chunk_status,&a.status};
    uint64_t n[]={s.position,s.q,s.k,s.v,s.k_scales,s.v_scales,s.ids,s.counts,s.sparse,s.prep_status,s.selection_status,s.partial_o,s.partial_m,s.partial_l,s.out,s.plan_status,s.chunk_status,s.status};
    uintptr_t at=0x1000;for (unsigned i=0;i<18;++i) { *p[i]=(lie_cuda_span){(void*)at,n[i]};at+=n[i]+16; }
    assert(lie_cuda_attention_validate(&a,&s,&e)==LIE_OK);
    for (unsigned i=0;i<18;++i) {
        lie_cuda_span saved=*p[i];p[i]->bytes--;assert(lie_cuda_attention_validate(&a,&s,&e)==LIE_INVALID);*p[i]=saved;
        p[i]->data=(void*)((uintptr_t)saved.data+2);assert(lie_cuda_attention_validate(&a,&s,&e)==LIE_INVALID);*p[i]=saved;
        p[i]->data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_attention_validate(&a,&s,&e)==LIE_INVALID);*p[i]=saved;
        for (unsigned j=0;j<i;++j) { p[i]->data=p[j]->data;assert(lie_cuda_attention_validate(&a,&s,&e)==LIE_INVALID);*p[i]=saved; }
    }
    lie_cuda_attention_args b=a;b.context=32;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=b.capacity+1;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.rows=65536;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.bits=4;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_OK && s.k==268435456 && s.v==s.k && s.k_scales==33554432);
    b.k.bytes=s.k;b.v.bytes=s.v;assert(lie_cuda_attention_validate(&b,&s,&e)==LIE_OK);
    --b.v.bytes;assert(lie_cuda_attention_validate(&b,&s,&e)==LIE_INVALID);
    assert(strstr(e.message,"Invalid attention span 'v'"));
    b=a;b.bits=4;b.context=513;
    assert(lie_cuda_attention_storage_layout(&b,513,&s,&e)==LIE_OK && s.k==131328 && s.k_scales==16416);
    b=a;b.bits=2;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.stream=NULL;assert(lie_cuda_attention_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.bits=0;assert(lie_cuda_attention_layout(&b,&s,&e)==LIE_OK && s.k==1073741824 && !s.k_scales);
    assert(lie_cuda_attention_validate(&b,&s,&e)==LIE_INVALID);
    b.k_scales=b.v_scales=(lie_cuda_span){0};b.k=(lie_cuda_span){(void*)0x100000000ull,s.k};b.v=(lie_cuda_span){(void*)0x200000000ull,s.v};assert(lie_cuda_attention_validate(&b,&s,&e)==LIE_OK);
    assert(lie_cuda_attention_layout(NULL,&s,&e)==LIE_INVALID);
    lie_cuda_attn_gate_args g={.abi_version=1,.struct_bytes=sizeof(g),.rows=33,.stream=(void*)1};lie_cuda_attn_gate_sizes z;
    assert(lie_cuda_attn_gate_layout(&g,&z,&e)==LIE_OK && z.input==405504 && z.projected==920832 && z.sums==25344);
    lie_cuda_span *gp[]={&g.input,&g.projected,&g.upstream_status,&g.out,&g.sums,&g.status};uint64_t gn[]={z.input,z.projected,z.upstream_status,z.out,z.sums,z.status};
    at=0x1000;for (unsigned i=0;i<6;++i) { *gp[i]=(lie_cuda_span){(void*)at,gn[i]};at+=gn[i]+16; }
    assert(lie_cuda_attn_gate_validate(&g,&z,&e)==LIE_OK);
    for (unsigned i=0;i<6;++i) {
        lie_cuda_span saved=*gp[i];gp[i]->bytes--;assert(lie_cuda_attn_gate_validate(&g,&z,&e)==LIE_INVALID);*gp[i]=saved;
        for (unsigned j=0;j<i;++j) { gp[i]->data=gp[j]->data;assert(lie_cuda_attn_gate_validate(&g,&z,&e)==LIE_INVALID);*gp[i]=saved; }
    }
    puts("Attention and gate shape, cache dtype and span contracts: PASS (CPU ONLY)");return 0;
}
