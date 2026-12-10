/* SPDX-License-Identifier: MIT */
/* CPU byte-inspection fixtures only; no GPU or model forward. */
#include "cuda_hc_f16_subset_internal.h"
#include "lie/weight_decode.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct {
    unsigned checks,reads,fail_check,fail_read,inexact,nonfinite;
    uint64_t bytes;
} source;
static lie_status check(void *p,lie_error *e) {
    (void)e;source *s=p;
    return ++s->checks==s->fail_check?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status read_bytes(void *p,uint32_t index,uint64_t offset,void *out,
    size_t bytes,lie_error *e) {
    (void)e;source *s=p;
    assert(index<LIE_HC_F16_SUBSET_LIMIT&&offset%LIE_HC_F16_SUBSET_CHUNK==0u);
    assert(out&&bytes==LIE_HC_F16_SUBSET_CHUNK);
    if(++s->reads==s->fail_read)return LIE_BACKEND_FAILED;
    s->bytes+=bytes;
    unsigned char *b=out;
    for(size_t i=0;i<bytes;i+=2u) {
        uint16_t h=(uint16_t)(((i/2u+index)&127u)*8u+0x3000u);
        if((i/2u)&1u)h|=0x8000u;
        if(s->inexact&&index==0u&&offset+i==LIE_HC_F16_SUBSET_BYTES-2u)h=0x3c01u;
        if(s->nonfinite&&index==1u&&offset+i==0u)h=0x7c00u;
        b[i]=(unsigned char)h;b[i+1u]=(unsigned char)(h>>8);
    }
    return LIE_OK;
}
int main(void) {
    _Static_assert(LIE_HC_F16_SUBSET_LIMIT==97u,"48 trunk pairs plus output");
    uint64_t exact=0u,inexact=0u,nonfinite=0u;
    for(uint32_t h=0;h<65536u;++h) {
        const unsigned char b[2]={(unsigned char)h,(unsigned char)(h>>8)};
        float expanded=0.0f;
        assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_F16,b,2u,1u,
            &expanded,1u)==LIE_WEIGHT_OK);
        uint32_t bits=0;
        memcpy(&bits,&expanded,sizeof(bits));
        const unsigned finite=(bits&0x7f800000u)!=0x7f800000u;
        const unsigned representable=finite&&(bits&0xffffu)==0;
        assert(lie_hc_f16_subset_value((uint16_t)h)==representable);
        if(representable)++exact;
        else if(!finite)++nonfinite;
        else ++inexact;
    }
    assert(exact==8704u&&inexact==54784u&&nonfinite==2048u);
    unsigned char *scratch=malloc(LIE_HC_F16_SUBSET_CHUNK);assert(scratch);
    lie_hc_f16_subset_entry entries[LIE_HC_F16_SUBSET_LIMIT];
    for(uint32_t i=0;i<LIE_HC_F16_SUBSET_LIMIT;++i)
        entries[i]=(lie_hc_f16_subset_entry){.index=i,.bytes=LIE_HC_F16_SUBSET_BYTES};
    const lie_hc_f16_subset_ops ops={check,read_bytes};
    lie_hc_f16_subset table={0};source s={0};
    assert(!lie_hc_f16_subset_has(&table,0u));
    assert(lie_hc_f16_subset_prepare(&table,entries,LIE_HC_F16_SUBSET_LIMIT,
        scratch,LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_OK);
    assert(s.checks==2u&&s.bytes==LIE_HC_F16_SUBSET_LIMIT*LIE_HC_F16_SUBSET_BYTES);
    assert(table.ready&&table.count==LIE_HC_F16_SUBSET_LIMIT&&table.source_bytes==s.bytes);
    for(uint32_t i=0;i<LIE_HC_F16_SUBSET_LIMIT;++i)assert(lie_hc_f16_subset_has(&table,i));
    assert(!lie_hc_f16_subset_has(&table,LIE_HC_F16_SUBSET_LIMIT));
    s=(source){.inexact=1u,.nonfinite=1u};
    assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_OK);
    assert(s.bytes==3u*LIE_HC_F16_SUBSET_BYTES&&!lie_hc_f16_subset_has(&table,0u)&&
        !lie_hc_f16_subset_has(&table,1u)&&lie_hc_f16_subset_has(&table,2u));
    const lie_hc_f16_subset saved=table;
    for(unsigned i=0;i<3u;++i) {
        s=(source){.fail_check=i<2u?i+1u:0u,.fail_read=i==2u?101u:0u};
        assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
            LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_BACKEND_FAILED);
        assert(!memcmp(&table,&saved,sizeof(table)));
    }
    s=(source){0};
    assert(lie_hc_f16_subset_prepare(&table,entries,0u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_INVALID);
    assert(lie_hc_f16_subset_prepare(&table,entries,LIE_HC_F16_SUBSET_LIMIT+1u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_INVALID);
    assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
        LIE_HC_F16_SUBSET_CHUNK-1u,&ops,&s,NULL)==LIE_INVALID);
    entries[1].index=0u;
    assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_INVALID);
    entries[1].index=1u;entries[2].bytes--;
    assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_INVALID);
    assert(!s.checks&&!s.reads&&!memcmp(&table,&saved,sizeof(table)));
    entries[2].bytes++;
    /* Successful retry publishes a complete new table, clearing old refusal. */
    assert(lie_hc_f16_subset_prepare(&table,entries,3u,scratch,
        LIE_HC_F16_SUBSET_CHUNK,&ops,&s,NULL)==LIE_OK);
    assert(lie_hc_f16_subset_has(&table,0u)&&lie_hc_f16_subset_has(&table,1u));
    free(scratch);
    puts("HC F16 subset CPU inspection: 65536 encodings, 97-tensor bound, late inexact/nonfinite, atomic failure/retry PASS; no inference");
    return 0;
}
