/* SPDX-License-Identifier: MIT */
#include "gdn_output_trace.h"
#include <stdlib.h>
#include <string.h>
static const size_t sizes[] = {2560u*(6144u/32u)*34u, 4u*6144u*2u, 4u*2560u*4u};
size_t lie_qual_go_bytes(enum lie_qual_go_role r) {
    return (unsigned)r<LIE_QUAL_GO_COUNT ? sizes[r] : 0;
}
const char *lie_qual_go_filename(enum lie_qual_go_role r) {
    static const char *const names[] = {"gdn-output-weights.q8_0",
        "gdn-output-input-last4.f16", "gdn-output-last4.f32"};
    return (unsigned)r<LIE_QUAL_GO_COUNT ? names[r] : NULL;
}
bool lie_qual_go_init(lie_qual_go_trace *p, lie_qual_go_copy copy,
    lie_qual_go_drain drain, lie_qual_go_write write, void *context) {
    if(!p||p->scratch||p->busy||p->pending||!copy||!drain||!write) return false;
    unsigned char *scratch=malloc(sizes[0]);
    if(!scratch) return false;
    *p=(lie_qual_go_trace){.copy=copy,.drain=drain,.write=write,
        .context=context,.scratch=scratch};
    return true;
}
bool lie_qual_go_retire(lie_qual_go_trace *p) {
    if(!p||p->busy) return false;
    if(!p->pending) return true;
    p->busy=true;
    uint32_t status=p->drain(p->context,p->pending_stream);
    p->busy=false;
    if(status) {p->failed=true;return false;}
    p->pending=false;p->pending_stream=NULL;
    return true;
}
bool lie_qual_go_arm(lie_qual_go_trace *p,const lie_qwen_gdn_bindings *b,
    uint32_t rows,uint32_t kh,uint32_t vh,uint32_t dim,uint32_t taps,
    bool split,bool convolved,void *stream,bool native) {
    if(!p||!p->scratch) return false;
    if(p->busy) {p->failed=true;return false;}
    if(p->failed) return false;
    if(p->sealed) return true;
    if(p->armed||p->pending||!native||!b||!b->out_half||b->out_q8||
        rows!=2048||kh!=16||vh!=48||dim!=128||taps!=4||!split||!convolved||
        b->qkv_stride!=16384||b->z_stride!=16384||b->eps!=1e-6f) {
        p->failed=true;return false;
    }
    for(unsigned i=0;i<7;++i) if(b->state_snapshots.rows[i]||b->conv_snapshots.rows[i]) {
        p->failed=true;return false;
    }
    p->input=b->out_half;p->stream=stream;p->armed=true;
    return true;
}
static bool span(const void *base,size_t offset,size_t bytes,const void **out) {
    uintptr_t start=(uintptr_t)base;
    if(!base||offset>UINTPTR_MAX-start||bytes>UINTPTR_MAX-start-offset) return false;
    *out=(const void *)(start+offset);return true;
}
bool lie_qual_go_capture(lie_qual_go_trace *p,bool tile,const void *w,const void *x,
    float *y,size_t rows,size_t m,size_t k,void *stream,bool native) {
    if(!p||!p->scratch) return false;
    if(p->busy) {p->failed=true;return false;}
    if(p->failed) return false;
    if(p->sealed||!p->armed) return true;
    const void *sources[LIE_QUAL_GO_COUNT];
    if(p->pending||!native||tile||x!=p->input||stream!=p->stream||
        rows!=2048||m!=2560||k!=6144||
        !span(w,0,sizes[0],sources)||
        !span(x,2044u*6144u*2u,sizes[1],sources+1)||
        !span(y,2044u*2560u*4u,sizes[2],sources+2)) {
        p->failed=true;return false;
    }
    for(unsigned i=0;i<LIE_QUAL_GO_COUNT;++i) {
        p->pending=true;p->pending_stream=stream;p->busy=true;
        uint32_t copied=p->copy(p->context,p->scratch,sources[i],sizes[i],stream);
        p->busy=false;
        bool drained=lie_qual_go_retire(p);
        if(copied||!drained||p->failed) {p->failed=true;return false;}
        p->busy=true;
        bool written=p->write(p->context,(enum lie_qual_go_role)i,p->scratch,sizes[i]);
        p->busy=false;
        if(!written||p->failed) {p->failed=true;return false;}
        p->bytes_written+=sizes[i];++p->records;
    }
    p->sealed=true;p->input=NULL;p->stream=NULL;return true;
}
bool lie_qual_go_destroy(lie_qual_go_trace *p) {
    if(!p||p->busy||p->pending) return false;
    free(p->scratch);memset(p,0,sizeof(*p));return true;
}
