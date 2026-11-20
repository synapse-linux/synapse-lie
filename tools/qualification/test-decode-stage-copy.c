/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "decode_stage_copy.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned drains, published;
static unsigned drain_status;
unsigned __real_hipMemcpyAsync(void *dst,const void *src,size_t n,int kind,void *stream) {
    (void)kind; (void)stream; memcpy(dst,src,n); return 0;
}
unsigned hipStreamSynchronize(void *stream) { (void)stream; ++drains; return drain_status; }
extern unsigned __wrap_hipMemcpyAsync(void *,const void *,size_t,int,void *);
extern int __wrap_fprintf(FILE *,const char *,...);

static bool write_row(void *unused,uint32_t layer,enum lie_qual_activation_component role,
                      const float *data,size_t n) {
    (void)unused; assert(layer<48 && data[0]==1.25f);
    assert(n==(role==LIE_QUAL_ATTN?2560:10240)); ++published;
    return true;
}
static void emit(unsigned layer, bool residual, bool corrupt) {
    static float from[10240]={1.25f}, to[10240];
    size_t n=(residual?10240:2560)*sizeof(float);
    assert(__wrap_hipMemcpyAsync(to,from,n,2,NULL)==0);
    uint64_t hash=UINT64_C(14695981039346656037);
    for(size_t i=0;i<n;++i)hash=(hash^((unsigned char*)to)[i])*UINT64_C(1099511628211);
    assert(__wrap_fprintf(stderr,"LIE_MTP_STAGE pos=%u layer=%u phase=%s rows=%u hash=%016llx\n",
                         5367u,layer,residual?"ffn":"attention",1u,
                         (unsigned long long)(hash+corrupt))>0);
}
int main(void) {
    lie_qual_activation_trace t;
    lie_qual_activation_geometry g={48,2560,4,5367,8*1024*1024};
    assert(!getenv("LIE_QWEN_MTP_TRACE_POS"));
    emit(0,false,false); assert(drains==0 && published==0);
    for(unsigned trial=0;trial<4;++trial) {
        assert(lie_qual_activation_init(&t,&g,write_row,NULL));
        assert(lie_qual_decode_stages_begin(&t) && !lie_qual_decode_stages_begin(&t));
        assert(!strcmp(getenv("LIE_QWEN_MTP_TRACE_POS"),"5367"));
        drain_status=(trial==2);
        if(!trial) {
            for(unsigned i=0;i<48;++i) { emit(i,false,false);emit(i,true,false); }
            assert(published==96 && lie_qual_decode_stages_end());
        } else {
            emit(0,false,trial==1);
            if(trial==3)emit(0,false,false); /* repeated endpoint */
            assert(t.failed && !lie_qual_decode_stages_end());
        }
        assert(!getenv("LIE_QWEN_MTP_TRACE_POS") && !lie_qual_decode_stages_end());
    }
    return 0;
}
