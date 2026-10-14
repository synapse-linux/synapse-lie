/* SPDX-License-Identifier: MIT */
/* Address/order contracts only. No GPU and no CPU model arithmetic. */
#include "../src/cuda_hc_internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static unsigned calls,fail_at,mode,fused;
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_hc_norm(const lie_cuda_hc_args *a,lie_error *e) { (void)e;assert(a->prefill==mode);return step(1); }
lie_status lie_cuda_qmm_partials_enqueue(const lie_cuda_qmm_args *a,uint32_t p,lie_error *e) {
    lie_cuda_qmm_sizes s;assert(!mode && p==32 && a->n==324 && a->k==10240 && a->output_f32);
    assert(lie_cuda_qmm_partials_validate(a,p,&s,e)==LIE_OK);return step(2);
}
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) {
    lie_cuda_qmm_sizes s;assert(a->mode==mode && lie_cuda_qmm_validate(a,&s,e)==LIE_OK);
    if (calls==1) { assert(mode && a->n==324 && a->k==10240 && !a->output_f32);return step(2); }
    assert(a->n==10240 && a->k==320 && !a->output_f32);return step(4);
}
lie_status lie_cuda_hc_act(const lie_cuda_hc_args *a,uint32_t p,lie_error *e) { (void)a;(void)e;assert(p==(mode?1:32));return step(fused?2:3); }
lie_status lie_cuda_hc_mix(const lie_cuda_hc_args *a,lie_error *e) { (void)a;(void)e;return step(5); }
lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_norm(a,e); }
lie_status lie_cuda_hc_act_guard(const lie_cuda_hc_args *a,uint32_t parts,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_act(a,parts,e); }
lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_mix(a,e); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_enqueue_summed(a,e); }
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_partials_enqueue(a,parts,e); }
lie_status lie_cuda_hc_norm_down(const lie_cuda_hc_args *a,uint32_t parts,lie_error *e) {
    lie_cuda_hc_sizes s;assert(fused && lie_cuda_hc_validate(a,&s,e)==LIE_OK);
    assert(parts==s.down_parts && lie_cuda_hc_fused_eligible(a,&s));return step(1);
}
lie_status lie_cuda_hc_up_mix(const lie_cuda_hc_args *a,lie_error *e) { (void)a;(void)e;assert(fused);return step(3); }
lie_status lie_cuda_hc_norm_down_guard(const lie_cuda_hc_args *a,uint32_t p,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_norm_down(a,p,e); }
lie_status lie_cuda_hc_up_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_up_mix(a,e); }
static uintptr_t address;
static lie_cuda_span span(uint64_t n) { address+=0x10000000000ull;return n?(lie_cuda_span){(void*)address,n}:(lie_cuda_span){0}; }
int main(void) {
    lie_error e={0};lie_cuda_hc_sizes s;
    lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.dims=2560,.streams=4,.low=320,.has_inject=1,.epsilon=1e-6f,.stream=(void*)1};
    const unsigned rows[]={1,7,16,17,33};
    for (mode=0;mode<2;++mode) for (unsigned r=0;r<5;++r) {
        a.rows=rows[r];fused=!mode && a.rows<=16;unsigned steps=fused?3:5;
        a.prefill=mode;assert(lie_cuda_hc_layout(&a,&s,&e)==LIE_OK && s.down_parts==(mode?1:32));
        assert(s.bytes[LIE_HC_DOWN]==a.rows*324*(mode?2:32*4));
        for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) a.buffers[i]=span(s.bytes[i]);
        calls=fail_at=0;assert(lie_cuda_hc_enqueue(&a,&e)==LIE_OK && calls==steps);
        for (unsigned n=1;n<=steps;++n) { calls=0;fail_at=n;assert(lie_cuda_hc_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==n); }
        lie_cuda_span guard=span(4);calls=fail_at=0;assert(lie_cuda_hc_guard_enqueue(&a,guard,&e)==LIE_OK && calls==steps);
        for(unsigned n=1;n<=steps;++n) { calls=0;fail_at=n;assert(lie_cuda_hc_guard_enqueue(&a,guard,&e)==LIE_BACKEND_FAILED && calls==n); }
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) assert(lie_cuda_hc_guard_validate(&a,a.buffers[i],&e)==LIE_INVALID);
        guard.bytes=3;calls=0;assert(lie_cuda_hc_guard_enqueue(&a,guard,&e)==LIE_INVALID && !calls);
        for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) {
            lie_cuda_hc_args b=a;b.buffers[i].bytes--;calls=0;
            assert(lie_cuda_hc_enqueue(&b,&e)==LIE_INVALID && calls==0);
            for (unsigned j=0;j<i;++j) { b=a;b.buffers[i].data=a.buffers[j].data;assert(lie_cuda_hc_validate(&b,&s,&e)==LIE_INVALID); }
        }
        lie_cuda_hc_args b=a;b.epsilon=NAN;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_INVALID);
        b=a;b.low=319;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_INVALID);
        b=a;b.streams=3;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_INVALID);
        b=a;b.rows=65536;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_INVALID);
        b=a;b.dims=256;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_INVALID);
        b=a;b.buffers[LIE_HC_H].data=(void*)(UINTPTR_MAX-15);assert(lie_cuda_hc_validate(&b,&s,&e)==LIE_INVALID);
        b=a;b.has_inject=0;assert(lie_cuda_hc_layout(&b,&s,&e)==LIE_OK && !s.bytes[LIE_HC_INJECT]);
        assert(lie_cuda_hc_validate(&b,&s,&e)==LIE_INVALID);b.buffers[LIE_HC_INJECT]=(lie_cuda_span){0};
        assert(lie_cuda_hc_validate(&b,&s,&e)==LIE_OK);
    }
    /* Generic shapes retain the old path when slices cross stream boundaries
     * or when up/mix would remove an existing split-K rounding boundary. */
    a.rows=16;a.prefill=0;a.dims=512;a.streams=1;a.low=4096;a.has_inject=0;
    assert(lie_cuda_hc_layout(&a,&s,&e)==LIE_OK && !lie_cuda_hc_fused_eligible(&a,&s));
    a.streams=8;a.has_inject=1;
    assert(lie_cuda_hc_layout(&a,&s,&e)==LIE_OK && !lie_cuda_hc_fused_eligible(&a,&s));
    a.streams=1;a.has_inject=0;a.low=32;
    assert(lie_cuda_hc_layout(&a,&s,&e)==LIE_OK && lie_cuda_hc_fused_eligible(&a,&s));
    for (unsigned m=0;m<4;++m) {
        lie_cuda_hc_writeback_args w={.abi_version=1,.struct_bytes=sizeof(w),.rows=7,.dims=2560,.streams=4,.mode=m,
            .slots=m==2?11:0,.parts=m==3?32:0,.y_f32=m==2,.stream=(void*)1};
        lie_cuda_hc_writeback_sizes z;assert(lie_cuda_hc_writeback_layout(&w,&z,&e)==LIE_OK);
        w.h=span(z.h);w.hout=span(z.h);w.pss=span(z.pss);w.branch=span(z.branch);w.inject=span(z.inject);w.y=span(z.y);w.weights=span(z.weights);
        assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_OK);w.hout=w.h;assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_OK);
        lie_cuda_span fault=span(4);assert(lie_cuda_hc_writeback_guard_validate(&w,fault,&e)==LIE_OK);
        fault.bytes=3;assert(lie_cuda_hc_writeback_guard_validate(&w,fault,&e)==LIE_INVALID);
        fault=w.h;assert(lie_cuda_hc_writeback_guard_validate(&w,fault,&e)==LIE_INVALID);
        assert(lie_cuda_hc_writeback_guard_validate(&w,(lie_cuda_span){0},&e)==LIE_INVALID);
        w.hout.data=(char*)w.h.data+16;assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_INVALID);w.hout=w.h;
        w.pss.data=w.h.data;assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_INVALID);w.pss=span(z.pss);
        w.hout.bytes--;assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_INVALID);w.hout=w.h;
        if (m==0) { w.inject=span(16);assert(lie_cuda_hc_writeback_validate(&w,&z,&e)==LIE_INVALID); }
        w.parts=33;assert(lie_cuda_hc_writeback_layout(&w,&z,&e)==LIE_INVALID);
    }
    puts("HC layouts, alias rejection, partial slices and ordered submission: PASS (CPU ONLY)");return 0;
}
