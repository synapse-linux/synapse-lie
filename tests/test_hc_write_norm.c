/* SPDX-License-Identifier: MIT */
/* Checked spans and submission order only; no CPU/GPU model arithmetic. */
#include "lie/cuda_hc_write_norm.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static uintptr_t address=UINT64_C(0x100000000);
static unsigned calls,fail_at;
static lie_cuda_span loan(uint64_t n) { if(!n)return (lie_cuda_span){0};address=(address+255)&~(uintptr_t)255;lie_cuda_span a={(void*)address,n};address+=n+256;return a; }
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span guard,lie_error *e) {
    assert(a->mode<=3 && lie_cuda_hc_writeback_guard_validate(a,guard,e)==LIE_OK);assert(++calls==1);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    (void)e;assert(a->rows && a->dims && a->streams && guard.bytes>=4);assert(++calls==2);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
int main(void) {
    lie_error e={0};unsigned cases=0;
    for(unsigned mode=0;mode<5;++mode)for(unsigned inplace=0;inplace<2;++inplace)for(unsigned dims=512;dims<=2560;dims+=1024)for(unsigned streams=1;streams<=8;streams*=2) {
        lie_cuda_hc_write_norm_args a={.abi_version=1,.struct_bytes=sizeof(a),.epsilon=1e-6f};
        a.writeback=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(a.writeback),.rows=7,.dims=dims,.streams=streams,.mode=mode,.slots=mode==2?9:0,.parts=mode>=3?3:0,.stream=(void*)1};
        lie_cuda_hc_write_norm_sizes z;assert(lie_cuda_hc_write_norm_layout(&a,&z,&e)==LIE_OK);
        a.writeback.h=loan(z.writeback.h);a.writeback.hout=inplace?a.writeback.h:loan(z.writeback.h);a.writeback.pss=loan(z.writeback.pss);
        a.writeback.branch=loan(z.writeback.branch);a.writeback.inject=loan(z.writeback.inject);a.writeback.y=loan(z.writeback.y);a.writeback.weights=loan(z.writeback.weights);
        a.scale=loan(z.scale);a.normed=loan(z.normed);a.sums=loan(z.sums);lie_cuda_span guard=loan(4);
        assert(lie_cuda_hc_write_norm_validate(&a,guard,&e)==LIE_OK);
        calls=fail_at=0;assert(lie_cuda_hc_write_norm_released_guard_enqueue(&a,guard,&e)==LIE_OK && calls==2);
        for(unsigned stop=1;stop<=2;++stop) { calls=0;fail_at=stop;assert(lie_cuda_hc_write_norm_released_guard_enqueue(&a,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
        lie_cuda_span *spans[]={&a.writeback.h,&a.writeback.hout,&a.writeback.pss,&a.writeback.branch,&a.writeback.inject,&a.writeback.y,&a.writeback.weights,&a.scale,&a.normed,&a.sums};
        const unsigned alignment[]={16,16,4,mode==1?2u:4u,2,2,4,4,16,4};
        for(unsigned i=0;i<10;++i)if(spans[i]->bytes) {
            lie_cuda_span saved=*spans[i];--spans[i]->bytes;assert(lie_cuda_hc_write_norm_validate(&a,guard,&e)==LIE_INVALID);*spans[i]=saved;
            assert(lie_cuda_hc_write_norm_validate(&a,*spans[i],&e)==LIE_INVALID);
            for(unsigned j=0;j<i;++j)if(spans[j]->bytes) { spans[i]->data=spans[j]->data;lie_status expected=i==1 && j==0?LIE_OK:LIE_INVALID;assert(lie_cuda_hc_write_norm_validate(&a,guard,&e)==expected);*spans[i]=saved; }
            spans[i]->data=(void*)(UINTPTR_MAX-alignment[i]+1);assert(lie_cuda_hc_write_norm_validate(&a,guard,&e)==LIE_INVALID);*spans[i]=saved;
        }
        a.epsilon=NAN;assert(lie_cuda_hc_write_norm_validate(&a,guard,&e)==LIE_INVALID);++cases;
    }
    printf("Write/norm contract: %u mode/shape/in-place cases, all used loans/aliases/guards/overflow and released stopping order: PASS (CPU ONLY)\n",cases);return 0;
}
