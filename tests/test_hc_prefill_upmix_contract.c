/* SPDX-License-Identifier: MIT */
/* Metadata-only host fixture: no numerical forward or CUDA device access. */
#include "lie/cuda_hc_prefill.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static lie_cuda_hc_prefill_upmix_args valid(unsigned store) {
    lie_cuda_hc_prefill_upmix_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=2048,.dims=2560,.streams=4,.low=320,.store_up=store,.stream=(void*)1};
    lie_cuda_hc_prefill_upmix_sizes sizes;
    assert(lie_cuda_hc_prefill_upmix_layout(&a,&sizes,NULL)==LIE_OK);
    uintptr_t next=UINT64_C(0x100000000);
    for(unsigned i=0;i<LIE_HC_PREFILL_BUFFER_COUNT;++i)if(sizes.bytes[i]) {
        a.buffers[i]=(lie_cuda_span){(void*)next,sizes.bytes[i]};
        next+=sizes.bytes[i]+4096;
    }
    return a;
}
static void rejected(lie_cuda_hc_prefill_upmix_args a,lie_cuda_span g) {
    lie_cuda_hc_prefill_upmix_args before=a;lie_error e={{0}};
    assert(lie_cuda_hc_prefill_upmix_validate(&a,g,&e)==LIE_INVALID);
    assert(e.message[0] && !memcmp(&a,&before,sizeof(a)));
}
int main(void) {
    const lie_cuda_span guard={(void*)UINT64_C(0x1000),4};
    for(unsigned store=0;store<2;++store) {
        lie_cuda_hc_prefill_upmix_args a=valid(store),bad;lie_cuda_hc_prefill_upmix_sizes sizes;
        assert(lie_cuda_hc_prefill_upmix_validate(&a,guard,NULL)==LIE_OK);
        assert(lie_cuda_hc_prefill_upmix_layout(&a,&sizes,NULL)==LIE_OK);
        assert(sizes.bytes[LIE_HC_PREFILL_UP]==(store?UINT64_C(41943040):0));
        assert(sizes.bytes[LIE_HC_PREFILL_WORDS]==UINT64_C(1638400));
        for(unsigned i=0;i<LIE_HC_PREFILL_BUFFER_COUNT;++i)if(sizes.bytes[i]) {
            bad=a;bad.buffers[i].bytes--;rejected(bad,guard);
            bad=a;bad.buffers[i].data=NULL;rejected(bad,guard);
            bad=a;bad.buffers[i].data=(char*)bad.buffers[i].data+1;rejected(bad,guard);
            bad=a;bad.buffers[i].data=guard.data;rejected(bad,guard);
            bad=a;bad.buffers[i].data=(void*)(UINTPTR_MAX-15);rejected(bad,guard);
            for(unsigned j=0;j<i;++j)if(sizes.bytes[j]) {
                bad=a;bad.buffers[i].data=a.buffers[j].data;rejected(bad,guard);
            }
        }
        bad=a;bad.abi_version=2;rejected(bad,guard);
        bad=a;bad.struct_bytes--;rejected(bad,guard);
        bad=a;bad.stream=NULL;rejected(bad,guard);
        bad=a;bad.rows=0;rejected(bad,guard);
        bad=a;bad.rows=65536;rejected(bad,guard);
        bad=a;bad.dims=129;rejected(bad,guard);
        bad=a;bad.streams=3;rejected(bad,guard);
        bad=a;bad.low=321;rejected(bad,guard);
        bad=a;bad.store_up=2;rejected(bad,guard);
        rejected(a,(lie_cuda_span){NULL,4});
        rejected(a,(lie_cuda_span){guard.data,3});
        rejected(a,(lie_cuda_span){(void*)4097,4});
        if(!store) {
            bad=a;bad.buffers[LIE_HC_PREFILL_UP]=(lie_cuda_span){(void*)8192,1};rejected(bad,guard);
        }
    }
    lie_cuda_hc_prefill_upmix_sizes s,before;memset(&s,0xa5,sizeof(s));before=s;
    assert(lie_cuda_hc_prefill_upmix_layout(NULL,&s,NULL)==LIE_INVALID);
    assert(!memcmp(&s,&before,sizeof(s)));
    lie_cuda_hc_prefill_upmix_args a=valid(1);
    assert(lie_cuda_hc_prefill_upmix_layout(&a,NULL,NULL)==LIE_INVALID);
    assert(lie_cuda_hc_prefill_upmix_validate(NULL,guard,NULL)==LIE_INVALID);
    return 0;
}
