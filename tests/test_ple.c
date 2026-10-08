/* SPDX-License-Identifier: MIT */
#include "ple_fixture.h"
#include <math.h>
#include <stdio.h>
static unsigned calls,fail_at;
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_ple_embed(const lie_cuda_ple_args *a,lie_error *e) { assert((a->buffers[LIE_PLE_H].data==a->buffers[LIE_PLE_OUT].data?lie_cuda_ple_inplace_validate(a,e):lie_cuda_ple_validate(a,e))==LIE_OK);return step(1); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(lie_cuda_qmm_guard_validate(a,g,e)==LIE_OK);return step(calls==1?2:3); }
lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *a,lie_error *e) { assert((a->buffers[LIE_PLE_H].data==a->buffers[LIE_PLE_OUT].data?lie_cuda_ple_inplace_validate(a,e):lie_cuda_ple_validate(a,e))==LIE_OK);return step(4); }
lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *a,lie_error *e) { assert((a->buffers[LIE_PLE_H].data==a->buffers[LIE_PLE_OUT].data?lie_cuda_ple_inplace_validate(a,e):lie_cuda_ple_validate(a,e))==LIE_OK);return step(5); }
lie_status lie_cuda_ple_prefix(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) { assert((a->buffers[LIE_PLE_H].data==a->buffers[LIE_PLE_OUT].data?lie_cuda_ple_inplace_prefix_validate(a,keep,out,e):lie_cuda_ple_prefix_validate(a,keep,out,e))==LIE_OK);return step(1); }
static uintptr_t address;
static lie_cuda_span alloc(size_t n) { address+=UINT64_C(0x1000000000);return n?(lie_cuda_span){(void*)address,n}:(lie_cuda_span){0}; }
int main(void) {
    lie_error e={0};
    for(unsigned mode=0;mode<2;++mode)for(unsigned streams=1;streams<=8;streams*=2) {
        lie_cuda_ple_args a=lie_test_ple_make(33,2560,streams,16,160,4,3,mode,(void*)1,alloc);
        calls=fail_at=0;assert(lie_cuda_ple_enqueue(&a,&e)==LIE_OK && calls==5);
        for(unsigned i=1;i<=5;++i) { calls=0;fail_at=i;assert(lie_cuda_ple_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i); }fail_at=0;
        lie_cuda_span out=alloc(a.buffers[LIE_PLE_TAIL].bytes);
        for(unsigned keep=0;keep<=33;++keep) { calls=0;assert(lie_cuda_ple_prefix_enqueue(&a,keep,out,&e)==LIE_OK && calls==1); }
        assert(lie_cuda_ple_prefix_validate(&a,34,out,&e)==LIE_INVALID);
        for(unsigned i=0;i<27;++i) {
            lie_cuda_ple_args b=a;lie_cuda_span *p[27];lie_test_ple_spans(&b,p);lie_cuda_span saved=*p[i];
            p[i]->bytes--;lie_test_ple_connect(&b);calls=0;assert(lie_cuda_ple_enqueue(&b,&e)==LIE_INVALID && !calls);*p[i]=saved;
            p[i]->data=(void*)(UINTPTR_MAX-3);lie_test_ple_connect(&b);assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);*p[i]=saved;
            for(unsigned j=0;j<i;++j) { p[i]->data=p[j]->data;lie_test_ple_connect(&b);assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);*p[i]=saved; }
            lie_cuda_span alias={saved.data,out.bytes};assert(lie_cuda_ple_prefix_validate(&a,0,alias,&e)==LIE_INVALID);
        }
        lie_cuda_ple_args d=a;d.buffers[LIE_PLE_OUT]=d.buffers[LIE_PLE_H];
        calls=fail_at=0;assert(lie_cuda_ple_enqueue(&d,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_ple_inplace_enqueue(&d,&e)==LIE_OK && calls==5);
        for(unsigned stop=1;stop<=5;++stop) { calls=0;fail_at=stop;assert(lie_cuda_ple_inplace_enqueue(&d,&e)==LIE_BACKEND_FAILED && calls==stop); }
        calls=fail_at=0;assert(lie_cuda_ple_inplace_prefix_enqueue(&d,33,out,&e)==LIE_OK && calls==1);
        assert(lie_cuda_ple_inplace_prefix_validate(&d,0,d.buffers[LIE_PLE_H],&e)==LIE_INVALID);
        d.buffers[LIE_PLE_OUT].data=(char*)d.buffers[LIE_PLE_H].data+16;calls=0;
        assert(lie_cuda_ple_inplace_enqueue(&d,&e)==LIE_INVALID && !calls);
        lie_cuda_ple_args b=a;b.key.x=alloc(b.key.x.bytes);assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.value.output_f32=1;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.epsilon=NAN;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.abi_version=1;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.abi_version=2;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.table_bits=8;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.embedding_scale=NAN;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.embedding_scale=INFINITY;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.embedding_scale=0;assert(lie_cuda_ple_validate(&b,&e)==LIE_OK);
        b=a;b.embedding_scale=-.625f;calls=0;assert(lie_cuda_ple_enqueue(&b,&e)==LIE_OK && calls==5);
        b=a;b.rows=65536;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.streams=3;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.value.stream=(void*)2;assert(lie_cuda_ple_validate(&b,&e)==LIE_INVALID);
        b=a;b.taps=1;b.buffers[LIE_PLE_TAIL]=(lie_cuda_span){0};assert(lie_cuda_ple_validate(&b,&e)==LIE_OK && lie_cuda_ple_prefix_validate(&b,0,(lie_cuda_span){0},&e)==LIE_OK);
        /* BF16 rows use a single raw input; no parameter planes, no affine
         * decoding. Retain the same projection/gate/conv submission chain. */
        b=a;b.table_bits=16;lie_cuda_ple_sizes bf16;
        assert(lie_cuda_ple_layout(&b,&bf16,&e)==LIE_OK && bf16.bytes[LIE_PLE_WORDS]==(uint64_t)b.rows*b.heads*b.head_dim*2);
        assert(!bf16.bytes[LIE_PLE_SCALES] && !bf16.bytes[LIE_PLE_BIASES]);
        b.buffers[LIE_PLE_WORDS]=alloc(bf16.bytes[LIE_PLE_WORDS]);
        b.buffers[LIE_PLE_SCALES]=b.buffers[LIE_PLE_BIASES]=(lie_cuda_span){0};
        calls=0;assert(lie_cuda_ple_enqueue(&b,&e)==LIE_OK && calls==5);
        lie_cuda_ple_args invalid=b;invalid.buffers[LIE_PLE_SCALES]=a.buffers[LIE_PLE_SCALES];
        calls=0;assert(lie_cuda_ple_enqueue(&invalid,&e)==LIE_INVALID && !calls);
        invalid=b;invalid.buffers[LIE_PLE_WORDS].bytes--;assert(lie_cuda_ple_validate(&invalid,&e)==LIE_INVALID);
        invalid=b;invalid.buffers[LIE_PLE_WORDS]=b.buffers[LIE_PLE_X];assert(lie_cuda_ple_validate(&invalid,&e)==LIE_INVALID);
    }
    puts("PLE canonical spans, connections, prefix candidates and submission failures: PASS (CPU ONLY)");return 0;
}
