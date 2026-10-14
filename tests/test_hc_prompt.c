/* SPDX-License-Identifier: MIT */
/* Submission/loan contracts only. No CPU model arithmetic or GPU access. */
#include "lie/cuda_hc_prompt.h"
#include "lie/cuda_hc_prefill.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned calls,fail_at,writeback_prefix;
static const lie_cuda_hc_args *bound;
static lie_cuda_span guard;
static uintptr_t address=UINT64_C(0x100000000);
static lie_cuda_span loan(uint64_t n) {
    address=(address+255)&~(uintptr_t)255;
    lie_cuda_span s={n?(void*)address:NULL,n};address+=n+256;return s;
}
static lie_status stage(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) {
    assert(a==bound && g.data==guard.data && lie_cuda_hc_guard_validate(a,g,e)==LIE_OK);
    return stage(1+writeback_prefix);
}
lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) {
    (void)e;assert(a==bound && g.data==guard.data);return stage(1+writeback_prefix);
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) {
    lie_cuda_qmm_sizes z;assert(lie_cuda_qmm_validate(a,&z,e)==LIE_OK);
    assert(g.data==guard.data && a->mode==1);
    if(a->output.data==bound->buffers[LIE_HC_DOWN].data)return stage(2+writeback_prefix);
    assert(a->output.data==bound->buffers[LIE_HC_UP].data);return stage(4+writeback_prefix);
}
lie_status lie_cuda_hc_act_guard(const lie_cuda_hc_args *a,uint32_t parts,lie_cuda_span g,lie_error *e) {
    (void)e;assert(a==bound && parts==1 && g.data==guard.data);return stage(3+writeback_prefix);
}
lie_status lie_cuda_hc_prefill_upmix_guard_enqueue(const lie_cuda_hc_prefill_upmix_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prefill_upmix_validate(a,g,e)==LIE_OK && !a->store_up);
    assert(!a->buffers[LIE_HC_PREFILL_UP].data && !a->buffers[LIE_HC_PREFILL_UP].bytes);
    assert(a->buffers[LIE_HC_PREFILL_ACT].data==bound->buffers[LIE_HC_ACT].data);
    assert(a->buffers[LIE_HC_PREFILL_NORMED].data==bound->buffers[LIE_HC_NORMED].data);
    assert(a->buffers[LIE_HC_PREFILL_MIXED].data==bound->buffers[LIE_HC_MIXED].data);
    assert(a->buffers[LIE_HC_PREFILL_SUMS].data==bound->buffers[LIE_HC_MIX_SUMS].data);
    return stage(4+writeback_prefix);
}
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span g,lie_error *e) { assert(lie_cuda_hc_writeback_guard_validate(a,g,e)==LIE_OK && writeback_prefix);return stage(1); }
lie_status lie_cuda_hc_write_norm_guard_enqueue(const lie_cuda_hc_write_norm_args *a,lie_cuda_span g,lie_error *e) { assert(lie_cuda_hc_write_norm_validate(a,g,e)==LIE_OK && !writeback_prefix);return stage(1); }
lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { (void)e;assert(a==bound && g.data==guard.data);return stage(5+writeback_prefix); }
int main(void) {
    lie_error e={0};const unsigned rows[]={511,512,2048};
    assert(!lie_cuda_hc_prompt_eligible(NULL));
    for(unsigned mode=0;mode<2;++mode)for(unsigned ri=0;ri<3;++ri)for(unsigned inject=0;inject<2;++inject) {
        lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows[ri],.dims=2560,.streams=4,.low=320,
            .prefill=mode,.has_inject=inject,.epsilon=1e-6f,.stream=(void*)1};
        lie_cuda_hc_sizes z;assert(lie_cuda_hc_layout(&a,&z,&e)==LIE_OK);
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)a.buffers[i]=loan(z.bytes[i]);
        bound=&a;guard=loan(4);lie_cuda_hc_args saved=a;
        lie_cuda_hc_prompt_profile p={.abi_version=1,.struct_bytes=sizeof(p)};
        calls=fail_at=0;assert(lie_cuda_hc_prompt_guard_enqueue(&a,NULL,guard,&e)==LIE_OK && calls==1);
        calls=0;assert(lie_cuda_hc_prompt_guard_enqueue(&a,&p,guard,&e)==LIE_OK && calls==1);
        lie_cuda_hc_writeback_args w={.abi_version=1,.struct_bytes=sizeof(w),.rows=a.rows,.dims=a.dims,.streams=a.streams,.stream=a.stream,
            .h=loan(z.bytes[LIE_HC_H]),.hout=a.buffers[LIE_HC_H],.pss=a.buffers[LIE_HC_PSS]};
        writeback_prefix=1;calls=fail_at=0;assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,NULL,0,guard,&e)==LIE_OK && calls==2);
        writeback_prefix=0;calls=0;
        if(mode) {
            assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,NULL,1,guard,&e)==LIE_OK && calls==5);
            for(unsigned stop=1;stop<=5;++stop) { calls=0;fail_at=stop;assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,NULL,1,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
            fail_at=0;lie_cuda_hc_writeback_args bad=w;bad.h=a.buffers[LIE_HC_UP];calls=0;
            assert(lie_cuda_hc_prompt_block_guard_enqueue(&bad,&a,NULL,1,guard,&e)==LIE_INVALID && !calls);
            bad=w;bad.h=w.hout;assert(lie_cuda_hc_prompt_block_validate(&bad,&a,NULL,1,guard,&e)==LIE_OK);
        } else assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,NULL,1,guard,&e)==LIE_INVALID && !calls);
        calls=fail_at=0;
        p.upmix=1;p.words=loan(1638400);p.scales=loan(204800);p.biases=loan(204800);
        unsigned eligible=mode && rows[ri]>=512;
        assert(lie_cuda_hc_prompt_eligible(&a)==(int)eligible);
        calls=0;
        if(!eligible) { assert(lie_cuda_hc_prompt_guard_enqueue(&a,&p,guard,&e)==LIE_INVALID && !calls);continue; }
        assert(lie_cuda_hc_prompt_guard_enqueue(&a,&p,guard,&e)==LIE_OK && calls==4);
        calls=0;assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,&p,1,guard,&e)==LIE_OK && calls==4);
        writeback_prefix=1;calls=0;assert(lie_cuda_hc_prompt_block_guard_enqueue(&w,&a,&p,0,guard,&e)==LIE_OK && calls==5);writeback_prefix=0;

        assert(!memcmp(&a,&saved,sizeof(a))); /* Borrowed descriptors remain immutable. */
        for(unsigned stop=1;stop<=4;++stop) {
            calls=0;fail_at=stop;assert(lie_cuda_hc_prompt_guard_enqueue(&a,&p,guard,&e)==LIE_BACKEND_FAILED && calls==stop);
        }
        fail_at=0;
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(z.bytes[i]) {
            lie_cuda_hc_prompt_profile bad=p;bad.words.data=a.buffers[i].data;calls=0;
            assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        }
        lie_cuda_hc_prompt_profile bad=p;bad.words.data=guard.data;calls=0;
        assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        for(unsigned which=0;which<3;++which) {
            bad=p;lie_cuda_span *spans[]={&bad.words,&bad.scales,&bad.biases};--spans[which]->bytes;
            assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
            bad=p;spans[which]->data=(void*)(UINTPTR_MAX-15);
            assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        }
        bad=p;bad.biases.data=bad.scales.data;assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        bad=p;bad.upmix=0;assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        bad=p;bad.abi_version=2;assert(lie_cuda_hc_prompt_guard_enqueue(&a,&bad,guard,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_hc_prompt_guard_enqueue(&a,&p,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
    }
    puts("Prompt HC eligibility, tiled loans, production UP omission and fail-stop order: PASS (CPU ONLY)");return 0;
}
