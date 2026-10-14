/* SPDX-License-Identifier: MIT */
/* Metadata-only private RNG fixture; no numerical forward or CUDA access. */
#include "lie/cuda_hc_check_rng.h"
#include <assert.h>
#include <limits.h>
#include <string.h>
static lie_cuda_hc_check_rng_args valid(void) {
    lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=LIE_HC_CHECK_NORMAL_BF16,
        .multiprocessors=1,.max_threads_per_multiprocessor=256,.count=1025,.seed=2639,.offset=12,
        .stream=(void*)1,.output={(void*)4096,2050}};
    return a;
}
static void rejected(lie_cuda_hc_check_rng_args a) {
    lie_cuda_hc_check_rng_args before=a;lie_cuda_hc_check_rng_plan p,old;memset(&p,0xa5,sizeof(p));old=p;
    lie_error e={{0}};assert(lie_cuda_hc_check_rng_validate(&a,&p,&e)==LIE_INVALID);
    assert(e.message[0] && !memcmp(&a,&before,sizeof(a)) && !memcmp(&p,&old,sizeof(p)));
}
int main(void) {
    lie_cuda_hc_check_rng_args a=valid(),b;lie_cuda_hc_check_rng_plan p;
    assert(lie_cuda_hc_check_rng_validate(&a,&p,NULL)==LIE_OK);
    assert(p.blocks==1 && p.unroll==4 && p.output_bytes==2050 && p.counter_increment==8 && p.next_offset==20);
    a.multiprocessors=100;a.count=1024;a.output.bytes=4096;
    assert(lie_cuda_hc_check_rng_validate(&a,&p,NULL)==LIE_OK);
    assert(p.blocks==4 && p.counter_increment==4); /* grid ceiling uses256, not unroll1024 */
    a.kind=LIE_HC_CHECK_WORDS;a.count=1025;a.multiprocessors=1;a.output.bytes=4100;
    assert(lie_cuda_hc_check_rng_validate(&a,&p,NULL)==LIE_OK);
    assert(p.blocks==1 && p.unroll==2 && p.counter_increment==12 && p.next_offset==24);
    for(unsigned kind=0;kind<=LIE_HC_CHECK_BIAS_BF16;++kind) {
        a=valid();a.kind=kind;a.output.bytes=4100;
        assert(lie_cuda_hc_check_rng_validate(&a,&p,NULL)==LIE_OK);
        assert(p.output_bytes==(kind<=LIE_HC_CHECK_NORMAL_F32?4100:2050));
    }
    a=valid();
    b=a;b.abi_version=2;rejected(b);b=a;b.struct_bytes--;rejected(b);
    b=a;b.count=0;rejected(b);b=a;b.count=(uint64_t)INT32_MAX+1;rejected(b);
    b=a;b.kind=5;rejected(b);b=a;b.multiprocessors=0;rejected(b);
    b=a;b.multiprocessors=65536;rejected(b);b=a;b.max_threads_per_multiprocessor=255;rejected(b);
    b=a;b.max_threads_per_multiprocessor=65537;rejected(b);
    b=a;b.offset=3;rejected(b);b=a;b.offset=UINT64_MAX-3;rejected(b);
    b=a;b.output.data=NULL;rejected(b);b=a;b.output.data=(void*)4097;rejected(b);
    b=a;b.output.bytes--;rejected(b);b=a;b.output.data=(void*)(UINTPTR_MAX-1);rejected(b);
    b=a;b.stream=NULL;rejected(b);
    assert(lie_cuda_hc_check_rng_layout(NULL,&p,NULL)==LIE_INVALID);
    assert(lie_cuda_hc_check_rng_validate(&a,NULL,NULL)==LIE_INVALID);
    lie_cuda_hc_check_pack_args pack={.abi_version=1,.struct_bytes=sizeof(pack),.stream=(void*)1},bad;
    uintptr_t q=UINT64_C(0x100000000);
    for(unsigned i=0;i<LIE_HC_CHECK_PACK_COUNT;++i) {
        pack.buffers[i]=(lie_cuda_span){(void*)q,i%3?204800:1638400};q+=pack.buffers[i].bytes+4096;
    }
    assert(lie_cuda_hc_check_pack_validate(&pack,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_HC_CHECK_PACK_COUNT;++i) {
        bad=pack;bad.buffers[i].bytes--;assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
        bad=pack;bad.buffers[i].data=NULL;assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
        bad=pack;bad.buffers[i].data=(void*)(UINTPTR_MAX-15);assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
        bad=pack;bad.buffers[i].data=(char*)bad.buffers[i].data+1;assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
        for(unsigned j=0;j<i;++j) {
            bad=pack;bad.buffers[i].data=pack.buffers[j].data;
            assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
        }
    }
    bad=pack;bad.stream=NULL;assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
    bad=pack;bad.abi_version=2;assert(lie_cuda_hc_check_pack_validate(&bad,NULL)==LIE_INVALID);
    assert(lie_cuda_hc_check_pack_validate(NULL,NULL)==LIE_INVALID);
    return 0;
}
