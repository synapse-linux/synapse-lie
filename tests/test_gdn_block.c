/* SPDX-License-Identifier: MIT */
/* Contract/order fixture only; no CPU inference or device dereference. */
#include "lie/cuda_gdn_block.h"
#include <assert.h>
#include <stdio.h>
static unsigned calls,fail_at;
static lie_status step(unsigned id) { assert(++calls==id);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_gdn_device(const lie_cuda_gdn_args *a,lie_error *e) { (void)a;(void)e;return step(1); }
lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *a,lie_error *e) { (void)e;assert(a->n==16480 && a->k==2560);return step(2); }
lie_status lie_cuda_gdn_enqueue(const lie_cuda_gdn_args *a,lie_error *e) { (void)e;assert(a->rows==33);return step(3); }
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) {
    (void)e;if (calls==1) { assert(a->n==16480 && a->k==2560);return step(2); }
    assert(a->n==2560 && a->k==6144);return step(4);
}
lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_enqueue(a,e); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_enqueue_summed(a,e); }
lie_status lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_gdn_enqueue(a,e); }
static uintptr_t address;
static lie_cuda_span span(size_t n) { address+=0x10000000000ull;return n?(lie_cuda_span){(void*)address,n}:(lie_cuda_span){0}; }
int main(void) {
    lie_cuda_gdn_block_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .gdn={.abi_version=1,.struct_bytes=sizeof(lie_cuda_gdn_args),.rows=33,.nk=16,.nv=48,.epsilon=1e-6f,
              .launch={1,sizeof(lie_cuda_gdn_launch),48,0},.stream=(void*)1}};
    lie_error e={0};
    for (unsigned mode=0;mode<2;++mode) {
        a.gdn.mode=mode;lie_cuda_gdn_sizes gs;assert(lie_cuda_gdn_layout(&a.gdn,&gs,&e)==LIE_OK);
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) a.gdn.buffers[i]=span(gs.bytes[i]);
        a.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(a.input),.m=33,.n=16480,.k=2560,.input_stride=2560,.mode=mode,.stream=(void*)1};
        a.output=a.input;a.output.n=2560;a.output.k=a.output.input_stride=6144;
        lie_cuda_qmm_args *matrices[]={&a.input,&a.output};
        for (unsigned j=0;j<2;++j) {
            lie_cuda_qmm_args *v=matrices[j];lie_cuda_qmm_sizes s;assert(lie_cuda_qmm_plan(v,&s,&e)==LIE_OK);
            v->x=span(s.input_bytes);v->words=span(s.words_bytes);v->scales=span(s.parameter_bytes);v->biases=span(s.parameter_bytes);
            v->sums=span(s.sums_bytes);v->output=span(s.output_bytes);
        }
        a.input.output=a.gdn.buffers[LIE_GDN_PROJECTION];a.output.x=a.gdn.buffers[LIE_GDN_OUTPUT];a.output.sums=a.gdn.buffers[LIE_GDN_SUMS];
        calls=fail_at=0;assert(lie_cuda_gdn_block_enqueue(&a,&e)==LIE_OK && calls==4);
        calls=fail_at=0;assert(lie_cuda_gdn_block_enqueue_summed(&a,&e)==LIE_OK && calls==4);
        for (unsigned n=1;n<=4;++n) { calls=0;fail_at=n;assert(lie_cuda_gdn_block_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==n); }
        lie_cuda_span guard=span(4);calls=fail_at=0;assert(lie_cuda_gdn_block_guard_enqueue(&a,guard,&e)==LIE_OK && calls==4);
        calls=0;assert(lie_cuda_gdn_block_guard_enqueue_summed(&a,guard,&e)==LIE_OK && calls==4);
        for(unsigned n=1;n<=4;++n) { calls=0;fail_at=n;assert(lie_cuda_gdn_block_guard_enqueue_summed(&a,guard,&e)==LIE_BACKEND_FAILED && calls==n); }
        calls=0;assert(lie_cuda_gdn_block_guard_enqueue(&a,a.output.output,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_gdn_block_guard_enqueue(&a,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
        lie_cuda_gdn_block_args b=a;b.output.output.data=b.gdn.buffers[LIE_GDN_STATE_IN].data;
        calls=0;assert(lie_cuda_gdn_block_enqueue(&b,&e)==LIE_INVALID && !calls);
        b=a;b.input.output=span(a.input.output.bytes);assert(lie_cuda_gdn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.output.stream=(void*)2;assert(lie_cuda_gdn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.output.output_f32=1;assert(lie_cuda_gdn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.input.words.data=a.gdn.buffers[LIE_GDN_CONV_IN].data;assert(lie_cuda_gdn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.output.sums.data=a.input.sums.data;assert(lie_cuda_gdn_block_validate(&b,&e)==LIE_INVALID);
    }
    puts("DeltaNet block shapes, connected spans and submission ordering: PASS (CPU ONLY)");return 0;
}
