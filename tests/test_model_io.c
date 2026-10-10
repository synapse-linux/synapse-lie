/* SPDX-License-Identifier: MIT */
/* Descriptor and submission contracts only; no GPU or CPU forward. */
#include "model_io_fixture.h"
#include <stdio.h>
#include <string.h>
static unsigned calls,fail_at,readout_only;
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { assert(!a->has_inject && lie_cuda_hc_guard_validate(a,g,e)==LIE_OK);return step(1); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(!readout_only && !a->output_f32 && lie_cuda_qmm_guard_validate(a,g,e)==LIE_OK);return step(2); }
lie_status lie_cuda_head_check(const lie_cuda_head_args *a,lie_error *e) {
    if(!readout_only) { assert(lie_cuda_head_validate(a,e)==LIE_OK);return step(3); }
    assert(!a->projection.abi_version && !a->projection.struct_bytes && !a->projection.m && !a->projection.n && !a->projection.stream && !a->projection.output.data && !a->projection.output.bytes);
    assert(lie_cuda_hc_guard_validate(&a->mixer,a->upstream_status,e)==LIE_OK);
    return step(2);
}
lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prompt_validate(a,p,g,e)==LIE_OK);
    return lie_cuda_hc_guard_enqueue(a,g,e);
}
static uintptr_t address;
static lie_cuda_span span(size_t n) { address+=0x10000000000ull;return n?(lie_cuda_span){(void*)address,n}:(lie_cuda_span){0}; }
static void connections(lie_cuda_head_args *a) { a->projection.x=a->mixer.buffers[LIE_HC_MIXED];a->projection.sums=a->mixer.buffers[LIE_HC_MIX_SUMS]; }
int main(void) {
    lie_error e={0};lie_cuda_embedding_sizes s;
    for(unsigned copies=1;copies<=8;copies*=2) {
        lie_cuda_embedding_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.vocab=151937,.dims=2560,.copies=copies,.stream=(void*)1};
        assert(lie_cuda_embedding_layout(&a,&s,&e)==LIE_OK && s.output==33ull*copies*2560*2);
        a.ids=span(s.ids);a.words=span(s.words);a.scales=span(s.parameters);a.biases=span(s.parameters);a.output=span(s.output);a.status=span(4);a.upstream_status=span(4);
        assert(lie_cuda_embedding_validate(&a,&s,&e)==LIE_OK);
        for(unsigned i=0;i<7;++i) {
            lie_cuda_embedding_args b=a;lie_cuda_span *p[]={&b.ids,&b.words,&b.scales,&b.biases,&b.output,&b.status,&b.upstream_status};
            lie_cuda_span saved=*p[i];p[i]->bytes--;assert(lie_cuda_embedding_validate(&b,&s,&e)==LIE_INVALID);*p[i]=saved;
            p[i]->data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_embedding_validate(&b,&s,&e)==LIE_INVALID);*p[i]=saved;
            for(unsigned j=0;j<i;++j) { p[i]->data=p[j]->data;assert(lie_cuda_embedding_validate(&b,&s,&e)==LIE_INVALID);*p[i]=saved; }
        }
        a.upstream_status=(lie_cuda_span){0};assert(lie_cuda_embedding_validate(&a,&s,&e)==LIE_OK);
        a.upstream_status.bytes=4;assert(lie_cuda_embedding_validate(&a,&s,&e)==LIE_INVALID);a.upstream_status=(lie_cuda_span){0};
        a.copies=3;assert(lie_cuda_embedding_layout(&a,&s,&e)==LIE_INVALID);a.copies=copies;
        a.rows=65536;assert(lie_cuda_embedding_layout(&a,&s,&e)==LIE_INVALID);a.rows=65535;
        a.vocab=1048576;a.dims=65536;assert(lie_cuda_embedding_layout(&a,&s,&e)==LIE_OK && s.words==34359738368ull);
        a.dims--;assert(lie_cuda_embedding_layout(&a,&s,&e)==LIE_INVALID);
    }
    assert(lie_cuda_embedding_layout(NULL,&s,&e)==LIE_INVALID);
    for(unsigned mode=0;mode<2;++mode) {
        lie_cuda_head_args a=lie_test_head_make(33,2560,4,320,151937,mode,(void*)1,span);
        calls=fail_at=0;assert(lie_cuda_head_enqueue(&a,&e)==LIE_OK && calls==3);
        lie_cuda_head_args saved;memcpy(&saved,&a,sizeof(a));readout_only=1;calls=fail_at=0;
        assert(lie_cuda_head_readout_enqueue(&a,NULL,&e)==LIE_OK && calls==2 && !memcmp(&a,&saved,sizeof(a)));
        for(unsigned stop=1;stop<=2;++stop) { calls=0;fail_at=stop;assert(lie_cuda_head_readout_enqueue(&a,NULL,&e)==LIE_BACKEND_FAILED && calls==stop && !memcmp(&a,&saved,sizeof(a))); }
        fail_at=0;
        for(unsigned i=0;i<24;++i) {
            lie_cuda_head_args invalid=a;lie_cuda_span *loans[24];lie_test_head_spans(&invalid,loans);
            if(!loans[i]->bytes)continue;
            --loans[i]->bytes;calls=0;assert(lie_cuda_head_readout_enqueue(&invalid,NULL,&e)==LIE_INVALID && !calls);
        }
        readout_only=0;
        for(unsigned i=1;i<=3;++i) { calls=0;fail_at=i;assert(lie_cuda_head_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i); }
        fail_at=0;
        for(unsigned i=0;i<24;++i) {
            lie_cuda_head_args b=a;lie_cuda_span *p[24];lie_test_head_spans(&b,p);if(!p[i]->bytes)continue;lie_cuda_span saved=*p[i];
            p[i]->bytes--;connections(&b);calls=0;assert(lie_cuda_head_enqueue(&b,&e)==LIE_INVALID && !calls);*p[i]=saved;connections(&b);
            for(unsigned j=0;j<i;++j) { if(!p[j]->bytes)continue;p[i]->data=p[j]->data;connections(&b);assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);*p[i]=saved;connections(&b); }
        }
        lie_cuda_head_args b=a;b.projection.output_f32=1;assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);
        b=a;b.projection.x.data=span(b.projection.x.bytes).data;assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);
        b=a;b.projection.sums.data=span(b.projection.sums.bytes).data;assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);
        b=a;b.projection.stream=(void*)2;assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);
        b=a;b.mixer.has_inject=1;assert(lie_cuda_head_validate(&b,&e)==LIE_INVALID);
        b=a;b.abi_version=2;calls=0;assert(lie_cuda_head_enqueue(&b,&e)==LIE_INVALID && !calls);
    }
    lie_cuda_head_args a=lie_test_head_make(512,2560,4,320,151937,1,(void*)1,span);
    lie_cuda_hc_prompt_profile p={1,sizeof(p),1,span(1638400),span(204800),span(204800)};
    calls=fail_at=0;assert(lie_cuda_head_prompt_enqueue(&a,&p,&e)==LIE_OK && calls==3);
    for(unsigned stop=1;stop<=3;++stop) { calls=0;fail_at=stop;assert(lie_cuda_head_prompt_enqueue(&a,&p,&e)==LIE_BACKEND_FAILED && calls==stop); }
    fail_at=0;lie_cuda_span *canon[24];lie_test_head_spans(&a,canon);
    for(unsigned i=0;i<24;++i)if(canon[i]->bytes) {
        lie_cuda_hc_prompt_profile bad=p;bad.words.data=canon[i]->data;calls=0;
        assert(lie_cuda_head_prompt_enqueue(&a,&bad,&e)==LIE_INVALID && !calls);
    }
    lie_cuda_head_args saved;lie_cuda_hc_prompt_profile saved_profile;memcpy(&saved,&a,sizeof(a));memcpy(&saved_profile,&p,sizeof(p));readout_only=1;calls=fail_at=0;
    assert(lie_cuda_head_readout_enqueue(&a,&p,&e)==LIE_OK && calls==2);
    assert(!memcmp(&a,&saved,sizeof(a)) && !memcmp(&p,&saved_profile,sizeof(p)));
    for(unsigned stop=1;stop<=2;++stop) { calls=0;fail_at=stop;assert(lie_cuda_head_readout_enqueue(&a,&p,&e)==LIE_BACKEND_FAILED && calls==stop); }
    fail_at=0;
    for(unsigned i=0;i<24;++i)if(canon[i]->bytes) {
        lie_cuda_hc_prompt_profile bad=p;bad.words.data=canon[i]->data;calls=0;
        assert(lie_cuda_head_readout_enqueue(&a,&bad,&e)==LIE_INVALID && !calls);
    }
    readout_only=0;
    puts("Embedding/head spans, guards, connections and submission failures: PASS (CPU ONLY)");return 0;
}
