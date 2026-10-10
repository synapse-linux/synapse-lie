/* SPDX-License-Identifier: MIT */
#include "lie/cuda_hc_prompt.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
int lie_cuda_hc_prompt_eligible(const lie_cuda_hc_args *a) {
    return a && a->prefill==1 && a->rows>=512 && a->dims==2560 && a->streams==4 && a->low==320;
}
lie_status lie_cuda_hc_prompt_spans(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span out[3],uint64_t n[3],lie_error *e) {
    if(!a || !out || !n)return bad(e,"Missing prompt HC contract output");
    lie_cuda_span b[3]={{0}};uint64_t bytes[3]={0};
    if(p) {
        if(p->abi_version!=1 || p->struct_bytes!=sizeof(*p) || p->upmix>1)return bad(e,"Invalid prompt HC profile ABI");
        b[0]=p->words;b[1]=p->scales;b[2]=p->biases;
        if(p->upmix) {
            if(!lie_cuda_hc_prompt_eligible(a))return bad(e,"Prompt HC profile requires original eligible geometry");
            bytes[0]=1638400;bytes[1]=bytes[2]=204800;
        }
        for(unsigned i=0;i<3;++i) {
            uintptr_t q=(uintptr_t)b[i].data;
            if(!bytes[i]) { if(q || b[i].bytes)return bad(e,"Inactive prompt HC loans must be empty");continue; }
            if(!q || q%16 || b[i].bytes<bytes[i] || bytes[i]>UINTPTR_MAX-q)return bad(e,"Invalid prompt HC tiled loan");
            for(unsigned j=0;j<i;++j) { uintptr_t v=(uintptr_t)b[j].data;
                if(q<v+bytes[j] && v<q+bytes[i])return bad(e,"Prompt HC tiled loans overlap");
            }
        }
    }
    for(unsigned i=0;i<3;++i) { out[i]=b[i];n[i]=bytes[i]; }return LIE_OK;
}
lie_status lie_cuda_hc_prompt_validate(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span guard,lie_error *e) {
    lie_status s=lie_cuda_hc_guard_validate(a,guard,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_sizes sizes;lie_cuda_hc_layout(a,&sizes,e);lie_cuda_span b[3];uint64_t n[3];
    s=lie_cuda_hc_prompt_spans(a,p,b,n,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<3;++i)if(n[i]) {
        uintptr_t q=(uintptr_t)b[i].data,g=(uintptr_t)guard.data;
        if(q<g+4 && g<q+n[i])return bad(e,"Prompt HC tiled loan overlaps upstream guard");
        for(unsigned j=0;j<LIE_HC_BUFFER_COUNT;++j) { uintptr_t v=(uintptr_t)a->buffers[j].data;
            if(sizes.bytes[j] && q<v+sizes.bytes[j] && v<q+n[i])return bad(e,"Prompt HC tiled loan overlaps canonical buffer");
        }
    }
    return LIE_OK;
}
int lie_cuda_hc_write_norm_prompt_eligible(const lie_cuda_hc_args *a) { return a && a->prefill==1 && a->rows>16; }
lie_status lie_cuda_hc_prompt_block_validate(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    if(!w || qualified>1)return bad(e,"Invalid HC prompt write/norm policy");
    lie_status r=lie_cuda_hc_prompt_validate(a,p,guard,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_args released=*w;if(released.mode==4)released.mode=3;
    lie_cuda_hc_writeback_sizes z;r=lie_cuda_hc_writeback_validate(&released,&z,e);if(r!=LIE_OK)return r;
    if(w->rows!=a->rows || w->dims!=a->dims || w->streams!=a->streams || w->stream!=a->stream ||
       w->hout.data!=a->buffers[LIE_HC_H].data || w->pss.data!=a->buffers[LIE_HC_PSS].data ||
       (qualified && !lie_cuda_hc_write_norm_prompt_eligible(a)))return bad(e,"Disconnected/ineligible HC prompt write/norm");
    lie_cuda_hc_write_norm_args f={.abi_version=1,.struct_bytes=sizeof(f),.writeback=*w,.epsilon=a->epsilon,
        .scale=a->buffers[LIE_HC_SCALE],.normed=a->buffers[LIE_HC_NORMED],.sums=a->buffers[LIE_HC_NORM_SUMS]};
    /* Tiled decode omits global normalization sums and does not submit the
     * prefill write/norm primitive. Still validate the complete writeback
     * against the guard before either launch, including pending branch loans. */
    r=a->weight_layout==LIE_HC_WEIGHT_TILED?lie_cuda_hc_writeback_guard_validate(&released,guard,e):
        lie_cuda_hc_write_norm_validate(&f,guard,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_sizes hs;lie_cuda_hc_layout(a,&hs,e);
    const lie_cuda_span extra[]={w->h,w->branch,w->inject,w->y,w->weights};
    const uint64_t n[]={z.h,z.branch,z.inject,z.y,z.weights};
    lie_cuda_span tiled[3];uint64_t bytes[3];r=lie_cuda_hc_prompt_spans(a,p,tiled,bytes,e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<5;++i)if(n[i]) {
        uintptr_t q=(uintptr_t)extra[i].data;
        for(unsigned j=0;j<LIE_HC_BUFFER_COUNT;++j) {
            if(i==0 && j==LIE_HC_H && extra[i].data==a->buffers[j].data)continue;
            uintptr_t v=(uintptr_t)a->buffers[j].data;
            if(hs.bytes[j] && q<v+hs.bytes[j] && v<q+n[i])return bad(e,"HC prompt writeback overlaps readout loan");
        }
        for(unsigned j=0;j<3;++j) { uintptr_t v=(uintptr_t)tiled[j].data;
            if(bytes[j] && q<v+bytes[j] && v<q+n[i])return bad(e,"HC prompt writeback overlaps tiled loan");
        }
    }
    return LIE_OK;
}
/* Maximum private original self-check loans, each aligned to sixteen bytes.
 * Kept in the pure C17 planner so preparation peak is admitted by graph_plan. */
uint64_t lie_cuda_hc_upmix_scratch_bytes(void) {
    const uint64_t lengths[]={1638400,204800,204800,1638400,204800,204800,1638400,204800,204800,
        20480,655360,655360,163840,10240,655360,163840,10240,4,4};
    uint64_t n=0;
    for(unsigned i=0;i<sizeof(lengths)/sizeof(*lengths);++i)n=((n+15)&~UINT64_C(15))+lengths[i];
    return n;
}
