/* SPDX-License-Identifier: MIT */
#include "ssm_projection_trace.h"
#include <stdlib.h>
#include <string.h>

static const size_t sizes[LIE_QUAL_SSM_ROLES]={
    16384u*(2560u/32u)*34u,4u*2560u*2u,10240u*4u*4u,
    3u*16384u*4u,10240u*4u,4u*2560u*4u};
const char *lie_qual_ssm_filename(enum lie_qual_ssm_role role) {
    static const char *const names[]={"ssm-weights.q8_0","ssm-input-last4.f16",
        "ssm-conv-weights.f32","ssm-raw-last3.f32","ssm-convolved-last.f32",
        "ssm-input-last4.f32"};
    return (unsigned)role<LIE_QUAL_SSM_ROLES?names[role]:NULL;
}
size_t lie_qual_ssm_bytes(enum lie_qual_ssm_role role) {
    return (unsigned)role<LIE_QUAL_SSM_ROLES?sizes[role]:0;
}
bool lie_qual_ssm_init(lie_qual_ssm_projection *p,lie_qual_ssm_copy copy,
    lie_qual_ssm_drain drain,lie_qual_ssm_write write,void *context) {
    if(!p||p->scratch||p->busy||p->pending||!copy||!drain||!write)return false;
    unsigned char *scratch=malloc(sizes[LIE_QUAL_SSM_WEIGHTS]);
    if(!scratch)return false;
    *p=(lie_qual_ssm_projection){.copy=copy,.drain=drain,.write=write,
        .context=context,.scratch=scratch,.scratch_bytes=sizes[LIE_QUAL_SSM_WEIGHTS]};
    return true;
}
bool lie_qual_ssm_retire(lie_qual_ssm_projection *p) {
    if(!p||p->busy)return false;
    if(!p->pending)return true;
    p->busy=true;
    uint32_t status=p->drain?p->drain(p->context,p->pending_stream):1;
    p->busy=false;
    if(status) {
        p->failed=true;return false;
    }
    p->pending=false;p->pending_stream=NULL;return true;
}
bool lie_qual_ssm_mixed(lie_qual_ssm_projection *p,const float *mixed,
    const void *half,uint32_t rows,uint32_t hidden,void *stream) {
    if(!p||!p->scratch)return false;
    if(p->failed)return false;
    if(p->sealed)return true;
    if(p->busy||p->pending||p->mixed||!mixed||!half||rows!=2048||hidden!=2560) {
        p->failed=true;return false;
    }
    p->mixed=mixed;p->mixed_half=half;p->source_stream=stream;return true;
}
static bool span(const void *base,size_t offset,size_t bytes,const void **out) {
    uintptr_t address=(uintptr_t)base;
    if(!base||offset>UINTPTR_MAX-address||bytes>UINTPTR_MAX-address-offset)return false;
    *out=(const void *)(address+offset);return true;
}
bool lie_qual_ssm_capture(lie_qual_ssm_projection *p,bool tile128,
    const void *weights,const void *input,const float *conv,const float *raw,
    const float *convolved,uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,
    uint32_t taps,void *stream) {
    if(!p||!p->scratch)return false;
    if(p->busy){p->failed=true;return false;}
    if(p->failed)return false;
    if(p->sealed)return true; /* Only the first reached projection is observed. */
    const void *source[LIE_QUAL_SSM_ROLES];
    if(p->pending||tile128||rows!=2048||m!=16384||k!=2560||channels!=10240||taps!=4||
       !p->mixed||p->mixed_half!=input||p->source_stream!=stream||
       !span(weights,0,sizes[0],source)||
       !span(input,(2048u-4u)*2560u*2u,sizes[1],source+1)||
       !span(conv,0,sizes[2],source+2)||
       !span(raw,(2048u-3u)*16384u*4u,sizes[3],source+3)||
       !span(convolved,(2048u-1u)*10240u*4u,sizes[4],source+4)||
       !span(p->mixed,(2048u-4u)*2560u*4u,sizes[5],source+5)) {
        p->failed=true;return false;
    }
    for(unsigned i=0;i<LIE_QUAL_SSM_ROLES;++i) {
        p->pending=true;p->pending_stream=stream;p->busy=true;
        uint32_t copied=p->copy(p->context,p->scratch,source[i],sizes[i],stream);
        p->busy=false;
        /* Drain even after a failed copy enqueue. Never free scratch while
         * completion of a possibly submitted copy remains uncertain. */
        bool drained=lie_qual_ssm_retire(p);
        if(copied||!drained||p->failed){p->failed=true;return false;}
        p->busy=true;
        bool written=p->write(p->context,(enum lie_qual_ssm_role)i,p->scratch,sizes[i]);
        p->busy=false;
        if(!written||p->failed){p->failed=true;return false;}
        p->bytes_written+=sizes[i];++p->records;
    }
    p->mixed=NULL;p->mixed_half=NULL;p->source_stream=NULL;p->sealed=true;return true;
}
bool lie_qual_ssm_destroy(lie_qual_ssm_projection *p) {
    if(!p||p->busy||p->pending)return false;
    free(p->scratch);memset(p,0,sizeof(*p));return true;
}
