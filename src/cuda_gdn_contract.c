/* SPDX-License-Identifier: MIT */
#include "lie/cuda_gdn.h"
#include "cuda_guard.h"
#include <math.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
lie_status lie_cuda_gdn_layout(const lie_cuda_gdn_args *a,lie_cuda_gdn_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_GDN_ABI || a->struct_bytes!=sizeof(*a) ||
        a->convention > LIE_GDN_GGUF_TILED || a->mode>LIE_GDN_REPLAY || a->rows>1048576 || (!a->rows && a->mode!=LIE_GDN_REPLAY) ||
        !((a->nk==16 && a->nv==48) || (a->nk==8 && a->nv==24)) ||
        !isfinite(a->epsilon) || a->epsilon<=0)
        return bad(e,"Invalid DeltaNet ABI, mode, heads, rows or epsilon");
    *s=(lie_cuda_gdn_sizes){.channels=(2*a->nk+a->nv)*128};
    s->projection_width=s->channels+a->nv*128+2*a->nv;
    uint64_t r=a->rows,nk=a->nk,nv=a->nv,*b=s->bytes;
    b[LIE_GDN_PROJECTION]=r*s->projection_width*2;
    b[LIE_GDN_CONV_IN]=b[LIE_GDN_CONV_OUT]=(uint64_t)3*s->channels*2;
    b[LIE_GDN_STATE_IN]=b[LIE_GDN_STATE_OUT]=nv*128*128*4;
    b[LIE_GDN_K]=r*nk*128*4;b[LIE_GDN_V]=r*nv*128*2;
    b[LIE_GDN_G]=b[LIE_GDN_BETA]=r*nv*4;
    if (a->mode!=LIE_GDN_REPLAY) {
        b[LIE_GDN_CONV_WEIGHT]=(uint64_t)s->channels*4*2;
        b[LIE_GDN_A_LOG]=b[LIE_GDN_DT_BIAS]=nv*4;b[LIE_GDN_NORM]=128*2;
        b[LIE_GDN_OUTPUT]=r*nv*128*2;b[LIE_GDN_SUMS]=r*nv*4*4;
    }
    uint32_t prepared=a->mode==LIE_GDN_PREFILL;
#ifdef LIE_DS4_GDN_DECODE_CANDIDATE
    /* DS4 scan uses the existing prepared front/back buffers for decode too.
     * Admission and binding must see this extent before any kernel launch. */
    prepared|=a->mode==LIE_GDN_DECODE&&a->convention==LIE_GDN_GGUF_TILED;
#endif
    if (prepared) { b[LIE_GDN_Q]=b[LIE_GDN_K];b[LIE_GDN_Y]=b[LIE_GDN_V]; }
    return LIE_OK;
}
static lie_status buffers_validate(const lie_cuda_gdn_args *a,const lie_cuda_gdn_sizes *s,lie_error *e) {
    if (!a->stream || a->launch.abi_version!=LIE_CUDA_GDN_ABI || a->launch.struct_bytes!=sizeof(a->launch) ||
        !a->launch.sms || a->launch.sms>65535 || a->launch.device<0)
        return bad(e,"Invalid DeltaNet prepared launch or stream");
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        uintptr_t p=(uintptr_t)a->buffers[i].data;uint64_t n=s->bytes[i];
        if (!n) {
            if (p || a->buffers[i].bytes) return bad(e,"Unused DeltaNet span must be zero");
            continue;
        }
        if (!p || p%16 || n>a->buffers[i].bytes || n>SIZE_MAX || n>UINTPTR_MAX-p)
            return bad(e,"Invalid DeltaNet buffer capacity or alignment");
        for (unsigned j=0;j<i;++j) {
            uintptr_t q=(uintptr_t)a->buffers[j].data;uint64_t m=s->bytes[j];
            if (m && p<q+m && q<p+n) return bad(e,"DeltaNet buffers overlap");
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_gdn_validate(const lie_cuda_gdn_args *a,lie_cuda_gdn_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_gdn_layout(a,s,e);return status==LIE_OK?buffers_validate(a,s,e):status;
}
lie_status lie_cuda_gdn_guard_validate(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_sizes s;lie_status st=lie_cuda_gdn_validate(a,&s,e);if(st!=LIE_OK)return st;
    return lie_cuda_guard_spans(guard,a->buffers,s.bytes,LIE_GDN_BUFFER_COUNT,e);
}
lie_status lie_cuda_gdn_serial_prefill_validate(const lie_cuda_gdn_args *a,lie_cuda_gdn_sizes *s,lie_error *e) {
    if(!a || !s || a->mode!=LIE_GDN_PREFILL)
        return bad(e,"Original serial prefill requires prompt GDN mode");
    lie_cuda_gdn_sizes z;
    lie_status r=lie_cuda_gdn_layout(a,&z,e);if(r!=LIE_OK)return r;
    z.bytes[LIE_GDN_CONV_OUT]=0;
    r=buffers_validate(a,&z,e);if(r==LIE_OK)*s=z;
    return r;
}
lie_status lie_cuda_gdn_serial_layout(const lie_cuda_gdn_args *a,lie_cuda_gdn_sizes *s,lie_error *e) {
    uintptr_t at=(uintptr_t)s,source=(uintptr_t)a;
    if(!a || !s || source%_Alignof(lie_cuda_gdn_args) || at%_Alignof(lie_cuda_gdn_sizes) ||
       sizeof(*a)>UINTPTR_MAX-source || sizeof(*s)>UINTPTR_MAX-at ||
       (at<=source?source-at<sizeof(*s):at-source<sizeof(*a)) ||
       (a->mode!=LIE_GDN_DECODE && a->mode!=LIE_GDN_REPLAY))return bad(e,"Invalid original serial GDN layout destination or mode");
    lie_cuda_gdn_sizes z;lie_status r=lie_cuda_gdn_layout(a,&z,e);if(r!=LIE_OK)return r;
    z.bytes[LIE_GDN_CONV_OUT]=0;
    if(a->mode==LIE_GDN_REPLAY)z.bytes[LIE_GDN_PROJECTION]=z.bytes[LIE_GDN_CONV_IN]=0;
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        uintptr_t p=(uintptr_t)a->buffers[i].data;uint64_t n=z.bytes[i];
        if(n && p && (at<=p?p-at<sizeof(*s):at-p<n))return bad(e,"Original serial GDN size output overlaps a DEVICE loan");
    }
    *s=z;return LIE_OK;
}
lie_status lie_cuda_gdn_serial_validate(const lie_cuda_gdn_args *a,lie_cuda_gdn_sizes *s,lie_error *e) {
    lie_cuda_gdn_sizes z;lie_status r=lie_cuda_gdn_serial_layout(a,&z,e);if(r!=LIE_OK)return r;
    /* Validate the caller's external output separately; failures leave it
     * unchanged, including malformed prepared launches/operand loans. */
    uintptr_t at=(uintptr_t)s,source=(uintptr_t)a;
    if(!s || at%_Alignof(lie_cuda_gdn_sizes) || sizeof(*s)>UINTPTR_MAX-at ||
       (at<=source?source-at<sizeof(*s):at-source<sizeof(*a)))return bad(e,"Invalid original serial GDN size output");
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        uintptr_t p=(uintptr_t)a->buffers[i].data;uint64_t n=z.bytes[i];
        if(n && p && (at<=p?p-at<sizeof(*s):at-p<n))return bad(e,"Original serial GDN output overlaps a DEVICE loan");
    }
    r=buffers_validate(a,&z,e);if(r==LIE_OK)*s=z;return r;
}
lie_status lie_cuda_gdn_serial_guard_validate(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_sizes z;lie_status r=lie_cuda_gdn_serial_validate(a,&z,e);if(r!=LIE_OK)return r;
    return lie_cuda_guard_spans(guard,a->buffers,z.bytes,LIE_GDN_BUFFER_COUNT,e);
}
