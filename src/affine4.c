/* SPDX-License-Identifier: MIT */
/* Fragment packing derived from TensorFold qmm.py at 191188075bca56a7c71074a79375eb4c1cb22e1c.
 * Copyright (c) 2026 TensorFold contributors. See third_party/TensorFold-LICENSE.
 * C17 byte staging and checked shard access: Copyright (c) 2026 Synapse contributors. */
#include "lie/weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_affine4 {
    lie_weight_file *files[3];
    size_t indices[3];
    uint32_t rows, columns;
    uint64_t first_row;
};
static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
lie_status lie_affine4_plan(uint32_t n, uint32_t k, int frag,
                           lie_affine4_layout *out, lie_error *e) {
    if (!out || !n || !k || k%32 || (frag!=0 && frag!=1) || n>UINT32_MAX-127)
        return fail(e,LIE_INVALID,"Invalid affine4/group32 dimensions");
    uint32_t padded=frag?((n+127)/128)*128:n;
    /* Multiplication is bounded by two u32 dimensions; division precedes
     * addition so even maximum dimensions cannot wrap the uint64 total. */
    uint64_t words=(uint64_t)padded*(k/2), params=(uint64_t)padded*(k/16);
    if (words+2*params>SIZE_MAX) return fail(e,LIE_RESOURCE_LIMIT,"Affine4 layout exceeds addressable bytes");
    *out=(lie_affine4_layout){n,k,padded,(size_t)words,(size_t)words,
                              (size_t)(words+params),(size_t)(words+2*params)};
    return LIE_OK;
}
static lie_status bind_matrix(lie_weight_file *wf, size_t wi,
                           lie_weight_file *sf, size_t si,
                           lie_weight_file *bf, size_t bi,
                           uint32_t plane,int allow_plane,lie_affine4 **out, lie_error *e) {
    if (!out || *out) return fail(e,LIE_INVALID,"Expected an empty affine4 handle");
    const lie_weight_info *w=lie_weight_at(wf,wi), *s=lie_weight_at(sf,si), *b=lie_weight_at(bf,bi);
    unsigned axis=w && w->rank==3?1:0;
    if (!w || !s || !b || w->dtype!=LIE_WEIGHT_U32 || s->dtype!=LIE_WEIGHT_BF16 || b->dtype!=LIE_WEIGHT_BF16 ||
        (w->rank!=2 && !(allow_plane && w->rank==3)) || s->rank!=w->rank || b->rank!=w->rank ||
        (axis && (w->shape[0]>UINT32_MAX || plane>=w->shape[0] || s->shape[0]!=w->shape[0] || b->shape[0]!=w->shape[0])) ||
        (!axis && plane) || !w->shape[axis] || !w->shape[axis+1] ||
        w->shape[axis]>UINT32_MAX-127 || w->shape[axis+1]>UINT32_MAX/8 || w->shape[axis+1]%4 ||
        s->shape[axis]!=w->shape[axis] || b->shape[axis]!=w->shape[axis] ||
        s->shape[axis+1]!=w->shape[axis+1]/4 || b->shape[axis+1]!=s->shape[axis+1])
        return fail(e,LIE_INVALID,"Expected U32[N,K/8] and BF16[N,K/32] scales and biases");
    lie_affine4 *a=malloc(sizeof(*a));
    if (!a) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate affine4 binding");
    *a=(lie_affine4){{wf,sf,bf},{wi,si,bi},(uint32_t)w->shape[axis],(uint32_t)w->shape[axis+1]*8,(uint64_t)plane*w->shape[axis]};
    *out=a;
    return LIE_OK;
}
lie_status lie_affine4_bind(lie_weight_file *wf,size_t wi,lie_weight_file *sf,size_t si,
                           lie_weight_file *bf,size_t bi,lie_affine4 **out,lie_error *e) {
    return bind_matrix(wf,wi,sf,si,bf,bi,0,0,out,e);
}
lie_status lie_affine4_bind_plane(lie_weight_file *wf,size_t wi,lie_weight_file *sf,size_t si,
                                 lie_weight_file *bf,size_t bi,uint32_t plane,lie_affine4 **out,lie_error *e) {
    return bind_matrix(wf,wi,sf,si,bf,bi,plane,1,out,e);
}
void lie_affine4_close(lie_affine4 **a) { if (a) { free(*a); *a=NULL; } }
uint32_t lie_affine4_rows(const lie_affine4 *a) { return a?a->rows:0; }
uint32_t lie_affine4_columns(const lie_affine4 *a) { return a?a->columns:0; }
lie_status lie_affine4_stack_plan(const lie_affine4 *const *a,size_t count,lie_affine4_layout *out,lie_error *e) {
    if (!a || !count || count>64 || !out || !a[0]) return fail(e,LIE_INVALID,"Invalid affine4 stack");
    uint64_t rows=0;uint32_t k=a[0]->columns;
    for (size_t i=0;i<count;++i) {
        if (!a[i] || a[i]->columns!=k) return fail(e,LIE_INVALID,"Affine4 stack widths differ");
        rows+=a[i]->rows;
    }
    if (rows>UINT32_MAX-127) return fail(e,LIE_RESOURCE_LIMIT,"Affine4 stack has too many rows");
    return lie_affine4_plan((uint32_t)rows,k,0,out,e);
}
lie_status lie_affine4_stack_read(const lie_affine4 *const *a,size_t count,void *out,size_t bytes,lie_error *e) {
    lie_affine4_layout l;lie_status s=lie_affine4_stack_plan(a,count,&l,e);if (s!=LIE_OK) return s;
    if (!out || l.bytes>UINTPTR_MAX-(uintptr_t)out) return fail(e,LIE_INVALID,"Invalid affine4 stack destination");
    if (bytes<l.bytes) return fail(e,LIE_BUFFER_SMALL,"Affine4 stack destination is too small");
    const size_t offsets[]={0,l.scales_offset,l.biases_offset};size_t row0=0;
    for (size_t i=0;i<count;++i) {
        for (unsigned j=0;j<3;++j) {
            size_t rb=l.columns/(j?16:2);
            s=lie_weight_read(a[i]->files[j],a[i]->indices[j],a[i]->first_row*rb,
                (unsigned char*)out+offsets[j]+row0*rb,(size_t)a[i]->rows*rb,e);
            if (s!=LIE_OK) return s;
        }
        row0+=a[i]->rows;
    }
    /* A shard used by an earlier matrix may change during a later read. */
    for (size_t i=0;i<count;++i) for (unsigned j=0;j<3;++j) {
        s=lie_weight_read(a[i]->files[j],a[i]->indices[j],0,NULL,0,e);if (s!=LIE_OK) return s;
    }
    return LIE_OK;
}
lie_status lie_affine4_read_rows(const lie_affine4 *a, uint32_t first, uint32_t count,
                                void *out, size_t bytes, lie_error *e) {
    if (!a || !out || !count || first>a->rows || count>a->rows-first)
        return fail(e,LIE_INVALID,"Invalid affine4 row range");
    lie_affine4_layout layout;
    lie_status status=lie_affine4_plan(count,a->columns,0,&layout,e);
    if (status!=LIE_OK) return status;
    if (bytes<layout.bytes) return fail(e,LIE_BUFFER_SMALL,"Affine4 staging buffer is too small");
    const size_t offsets[]={0,layout.scales_offset,layout.biases_offset};
    for (unsigned i=0;i<3;++i) {
        size_t row=a->columns/(i?16:2);
        status=lie_weight_read(a->files[i],a->indices[i],(a->first_row+first)*row,
                               (unsigned char *)out+offsets[i],(size_t)count*row,e);
        if (status!=LIE_OK) return status;
    }
    /* Recheck every participating shard after all reads. A source changed
     * while another shard was read must not publish a mixed triplet. */
    for (unsigned i=0;i<3;++i) {
        status=lie_weight_read(a->files[i],a->indices[i],0,NULL,0,e);
        if (status!=LIE_OK) return status;
    }
    return LIE_OK;
}
lie_status lie_affine4_pack(uint32_t n, uint32_t k, const void *src, size_t src_bytes,
                           void *dst, size_t dst_bytes, lie_error *e) {
    lie_affine4_layout in,out;
    lie_status status=lie_affine4_plan(n,k,0,&in,e);
    if (status!=LIE_OK) return status;
    status=lie_affine4_plan(n,k,1,&out,e);
    if (status!=LIE_OK) return status;
    if (!src || !dst) return fail(e,LIE_INVALID,"Missing affine4 packing buffer");
    if (src_bytes<in.bytes || dst_bytes<out.bytes) return fail(e,LIE_BUFFER_SMALL,"Affine4 packing buffer is too small");
    uintptr_t a=(uintptr_t)src,b=(uintptr_t)dst;
    if (in.bytes>UINTPTR_MAX-a || out.bytes>UINTPTR_MAX-b || (a<b+out.bytes && b<a+in.bytes))
        return fail(e,LIE_INVALID,"Affine4 packing buffers overlap or overflow");
    const unsigned char *input=src; unsigned char *output=dst;
    memset(output,0,out.bytes);
    /* Each lane packs alternating adjacent K values from four 8-value blocks.
     * No floating arithmetic; preserve every source nibble and BF16 bit. */
    static const unsigned offsets[]={0,8,16,24,1,9,17,25};
    size_t groups=k/32;
    for (uint32_t row=0;row<n;++row) {
        for (size_t g=0;g<groups;++g) {
            for (unsigned lane=0;lane<4;++lane) {
                uint32_t word=0;
                for (unsigned p=0;p<8;++p) {
                    size_t col=g*32+2*lane+offsets[p];
                    unsigned nibble=(input[(size_t)row*(k/2)+col/2]>>(4*(col%2)))&15;
                    word|=(uint32_t)nibble<<(4*p);
                }
                size_t index=((((size_t)(row/64)*groups+g)*8+(row%64)/8)*32+(row%8)*4+lane)*4;
                for (unsigned p=0;p<4;++p) output[index+p]=(unsigned char)(word>>(8*p));
            }
            size_t from=((size_t)row*groups+g)*2, to=(g*out.padded_rows+row)*2;
            memcpy(output+out.scales_offset+to,input+in.scales_offset+from,2);
            memcpy(output+out.biases_offset+to,input+in.biases_offset+from,2);
        }
    }
    return LIE_OK;
}
