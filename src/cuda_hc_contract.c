/* SPDX-License-Identifier: MIT */
/* Split-K policy follows TensorFold family qmm.py, recorded in provenance.
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE. */
#include "cuda_hc_internal.h"
#include "lie/weights.h"
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
static int geometry(uint32_t r,uint32_t d,uint32_t s) { return r && r<=65535 && d && d<=65536 && d%512==0 && s && s<=8 && !(s&(s-1)); }
static lie_status spans(const lie_cuda_span *s,const uint64_t *n,unsigned count,int inplace,const unsigned *alignment,lie_error *e) {
    for (unsigned i=0;i<count;++i) {
        uintptr_t p=(uintptr_t)s[i].data;
        if (!n[i]) { if (p || s[i].bytes) return bad(e,"Unused HC span must be zero");continue; }
        if (!p || p%alignment[i] || n[i]>s[i].bytes || n[i]>SIZE_MAX || n[i]>UINTPTR_MAX-p) return bad(e,"Invalid HC span capacity or alignment");
        for (unsigned j=0;j<i;++j) {
            uintptr_t q=(uintptr_t)s[j].data;
            if (inplace && i==1 && j==0 && p==q) continue;
            if (n[j] && p<q+n[j] && q<p+n[i]) return bad(e,"HC spans overlap");
        }
    }
    return LIE_OK;
}
void lie_cuda_hc_projections(const lie_cuda_hc_args *a,lie_cuda_qmm_args *down,lie_cuda_qmm_args *up) {
    const lie_cuda_span *b=a->buffers;
    *down=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(*down),.m=a->rows,.n=a->low+a->has_inject*a->streams,
        .k=a->dims*a->streams,.input_stride=a->dims*a->streams,.mode=a->prefill,.output_f32=!a->prefill,.stream=a->stream,
        .x=b[LIE_HC_NORMED],.sums=b[LIE_HC_NORM_SUMS],.output=b[LIE_HC_DOWN],.words=b[LIE_HC_DOWN_WORDS],.scales=b[LIE_HC_DOWN_SCALES],.biases=b[LIE_HC_DOWN_BIASES],.kernel_setup=a->kernel_setup};
    *up=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(*up),.m=a->rows,.n=a->dims*a->streams,.k=a->low,
        .input_stride=a->low,.mode=a->prefill,.stream=a->stream,.x=b[LIE_HC_ACT],.sums=b[LIE_HC_ACT_SUMS],.output=b[LIE_HC_UP],
        .words=b[LIE_HC_UP_WORDS],.scales=b[LIE_HC_UP_SCALES],.biases=b[LIE_HC_UP_BIASES],.kernel_setup=a->kernel_setup};
}
int lie_cuda_hc_tiled_decode_eligible(const lie_cuda_hc_args *a) {
    return a && !a->prefill && a->rows && a->rows<=16 && a->dims==2560 && a->streams==4 && a->low==320 && a->has_inject<=1;
}
int lie_cuda_hc_fused_eligible(const lie_cuda_hc_args *a,const lie_cuda_hc_sizes *s) {
    if(a->weight_layout==LIE_HC_WEIGHT_TILED)return lie_cuda_hc_tiled_decode_eligible(a);
    if (a->prefill || a->rows>16) return 0;
    uint32_t slice=a->dims*a->streams/s->down_parts;
    if (slice>a->dims || a->dims%slice) return 0;
    /* Up/mix has one ordered accumulator. Preserve the separate path for
     * generic shapes whose existing up projection uses multiple K slices. */
    lie_cuda_qmm_args down,up;lie_cuda_qmm_sizes us;lie_cuda_hc_projections(a,&down,&up);
    return lie_cuda_qmm_plan(&up,&us,NULL)==LIE_OK && us.split_k==1;
}
lie_status lie_cuda_hc_layout(const lie_cuda_hc_args *a,lie_cuda_hc_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !geometry(a->rows,a->dims,a->streams) ||
        !a->low || a->low>4096 || a->low%32 || a->has_inject>1 || a->prefill>1 || a->weight_layout>LIE_HC_WEIGHT_TILED ||
        (a->weight_layout==LIE_HC_WEIGHT_TILED && !lie_cuda_hc_tiled_decode_eligible(a)) || !isfinite(a->epsilon) || a->epsilon<=0)
        return bad(e,"Invalid HC ABI, dimensions or epsilon");
    uint64_t r=a->rows,d=a->dims,ss=a->streams,wide=d*ss,low=a->low;uint32_t n=a->low+a->has_inject*a->streams,parts=1;
    /* Qwen shape policy from the audited family qmm.py, independent of rows. */
    uint32_t groups=(uint32_t)wide/32,tiles=(n+63)/64;
    while (parts<32 && tiles*parts<160 && groups%(parts*2)==0 && groups/(parts*2)>=8) parts*=2;
    *s=(lie_cuda_hc_sizes){.down_parts=a->prefill?1:parts};uint64_t *b=s->bytes;
    b[LIE_HC_H]=b[LIE_HC_NORMED]=b[LIE_HC_UP]=r*wide*2;b[LIE_HC_PSS]=r*(d/256)*ss*4;b[LIE_HC_SCALE]=wide*4;
    b[LIE_HC_NORM_SUMS]=r*(wide/32)*4;b[LIE_HC_DOWN]=r*n*(a->prefill?2:4*parts);
    b[LIE_HC_ACT]=r*low*2;b[LIE_HC_ACT_SUMS]=r*(low/32)*4;b[LIE_HC_INJECT]=a->has_inject?r*ss*2:0;
    b[LIE_HC_MIXED]=r*d*2;b[LIE_HC_MIX_SUMS]=r*(d/32)*4;
    if(a->weight_layout==LIE_HC_WEIGHT_TILED) {
        /* Original fused down keeps XS inside its kernel, and fused up/mix
         * never materializes UP. Their optional global loans must be empty. */
        b[LIE_HC_NORM_SUMS]=b[LIE_HC_UP]=0;
        lie_affine4_layout down,up;lie_status status=lie_affine4_tiled_plan(n,(uint32_t)wide,&down,e);if(status!=LIE_OK)return status;
        status=lie_affine4_tiled_plan((uint32_t)wide,(uint32_t)low,&up,e);if(status!=LIE_OK)return status;
        b[LIE_HC_DOWN_WORDS]=down.words_bytes;b[LIE_HC_DOWN_SCALES]=b[LIE_HC_DOWN_BIASES]=down.biases_offset-down.scales_offset;
        b[LIE_HC_UP_WORDS]=up.words_bytes;b[LIE_HC_UP_SCALES]=b[LIE_HC_UP_BIASES]=up.biases_offset-up.scales_offset;
        return LIE_OK;
    }
    lie_cuda_qmm_args down,up;lie_cuda_qmm_sizes ds,us;lie_cuda_hc_projections(a,&down,&up);
    lie_status status=lie_cuda_qmm_plan(&down,&ds,e);if (status!=LIE_OK) return status;
    status=lie_cuda_qmm_plan(&up,&us,e);if (status!=LIE_OK) return status;
    b[LIE_HC_DOWN_WORDS]=ds.words_bytes;b[LIE_HC_DOWN_SCALES]=b[LIE_HC_DOWN_BIASES]=ds.parameter_bytes;
    b[LIE_HC_UP_WORDS]=us.words_bytes;b[LIE_HC_UP_SCALES]=b[LIE_HC_UP_BIASES]=us.parameter_bytes;
    return LIE_OK;
}
lie_status lie_cuda_hc_validate(const lie_cuda_hc_args *a,lie_cuda_hc_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_hc_layout(a,s,e);if (status!=LIE_OK) return status;
    if (!a->stream) return bad(e,"Missing HC stream");
    const unsigned alignment[]={16,4,4,16,4,a->prefill?2u:4u,16,4,2,16,16,4,16,16,16,16,16,16};
    return spans(a->buffers,s->bytes,LIE_HC_BUFFER_COUNT,0,alignment,e);
}
lie_status lie_cuda_hc_writeback_layout(const lie_cuda_hc_writeback_args *a,lie_cuda_hc_writeback_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !geometry(a->rows,a->dims,a->streams) ||
        a->mode>3 || a->y_f32>1 || (a->mode==2 && (!a->slots || a->slots>33)) || (a->mode==3 && (!a->parts || a->parts>32)) ||
        (a->mode!=2 && (a->slots || a->y_f32)) || (a->mode!=3 && a->parts))
        return bad(e,"Invalid HC writeback ABI, dimensions or mode");
    uint64_t r=a->rows,d=a->dims,ss=a->streams;
    *s=(lie_cuda_hc_writeback_sizes){r*d*ss*2,r*(d/256)*ss*4,
        a->mode==1?r*d*2:a->mode==3?r*d*a->parts*4:0,a->mode?r*ss*2:0,
        a->mode==2?r*d*a->slots*(a->y_f32?4:2):0,a->mode==2?r*a->slots*4:0};return LIE_OK;
}
lie_status lie_cuda_hc_writeback_validate(const lie_cuda_hc_writeback_args *a,lie_cuda_hc_writeback_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_hc_writeback_layout(a,s,e);if (status!=LIE_OK) return status;
    if (!a->stream) return bad(e,"Missing HC writeback stream");
    const lie_cuda_span b[]={a->h,a->hout,a->pss,a->branch,a->inject,a->y,a->weights};
    const uint64_t n[]={s->h,s->h,s->pss,s->branch,s->inject,s->y,s->weights};const unsigned alignment[]={16,16,4,a->mode==1?2u:4u,2,a->y_f32?4u:2u,4};
    return spans(b,n,7,1,alignment,e);
}
lie_status lie_cuda_hc_writeback_guard_validate(const lie_cuda_hc_writeback_args *a,lie_cuda_span fault,lie_error *e) {
    lie_cuda_hc_writeback_sizes s;lie_status status=lie_cuda_hc_writeback_validate(a,&s,e);if (status!=LIE_OK) return status;
    const lie_cuda_span b[]={a->h,a->hout,a->pss,a->branch,a->inject,a->y,a->weights,fault};
    const uint64_t n[]={s.h,s.h,s.pss,s.branch,s.inject,s.y,s.weights,4};
    const unsigned alignment[]={16,16,4,a->mode==1?2u:4u,2,a->y_f32?4u:2u,4,4};
    return spans(b,n,8,1,alignment,e);
}

lie_status lie_cuda_hc_guard_validate(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_hc_sizes s;lie_status st=lie_cuda_hc_validate(a,&s,e);if (st!=LIE_OK) return st;
    uintptr_t g=(uintptr_t)guard.data;if (!g || g%4 || guard.bytes<4 || g>UINTPTR_MAX-4) return bad(e,"Invalid HC upstream guard");
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { uintptr_t p=(uintptr_t)a->buffers[i].data;if (s.bytes[i] && g<p+s.bytes[i] && p<g+4) return bad(e,"HC upstream guard overlaps a buffer"); }
    return LIE_OK;
}
