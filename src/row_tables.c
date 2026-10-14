/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Row/cache table order follows TensorFold attn_multi.Step at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Upstream Apache-2.0 notices:
 * third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Independent generic
 * field/loan/extent contracts are first-party MIT. Host metadata only. */
#include "lie/row_tables.h"
#include <limits.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static lie_row_tables_span object(const void *p,size_t n) { return (lie_row_tables_span){(void*)p,n}; }
static int host(lie_row_tables_span p,uint64_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)p.data;
    return n?at && !(at%alignment) && n<=p.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at:!at && !p.bytes;
}
static int overlap(lie_row_tables_span a,uint64_t n,lie_row_tables_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return n && m && x<y+m && y<x+n;
}
static lie_status inspect(const lie_row_tables_args *a,lie_row_tables_info *s,lie_error *e) {
    if(!a || (uintptr_t)a%_Alignof(lie_row_tables_args) || a->abi_version!=LIE_ROW_TABLES_ABI || a->struct_bytes!=sizeof(*a) ||
       !a->streams || a->streams>65535 || !a->layers || a->layers>65535 || !a->pointer_fields || a->pointer_fields>65535 ||
       a->auxiliary_fields>65535 || !a->pointer_alignment || a->pointer_alignment>4096 || (a->pointer_alignment&(a->pointer_alignment-1)) ||
       !host(a->segments,(uint64_t)a->streams*sizeof(lie_row_tables_segment),_Alignof(lie_row_tables_segment)))
        return bad(e,"Invalid row tables ABI, geometry or HOST segments");
    lie_row_tables_info z={.streams=a->streams,.layers=a->layers,.pointer_fields=a->pointer_fields,
        .auxiliary_fields=a->auxiliary_fields,.pointer_alignment=a->pointer_alignment};
    const lie_row_tables_segment *v=a->segments.data;
    uint64_t pointers=(uint64_t)a->layers*a->pointer_fields;
    for(uint32_t i=0;i<a->streams;++i) {
        if(!v[i].rows || v[i].first>INT32_MAX || v[i].rows>(uint32_t)INT32_MAX-v[i].first || v[i].rows>(uint32_t)INT32_MAX-z.rows ||
           !host(v[i].pointers,pointers*sizeof(lie_row_pointer_loan),_Alignof(lie_row_pointer_loan)) ||
           !host(v[i].auxiliary,(uint64_t)a->auxiliary_fields*8,_Alignof(int64_t)))
            return bad(e,"Invalid row tables segment or HOST pointer loans");
        const lie_row_pointer_loan *p=v[i].pointers.data;
        for(uint64_t j=0;j<pointers;++j) {
            if(!p[j].address && !p[j].bytes)continue;
            if(!p[j].address || !p[j].bytes || p[j].address>INT64_MAX || p[j].address>UINTPTR_MAX ||
               p[j].address%a->pointer_alignment || p[j].bytes>SIZE_MAX || p[j].bytes>UINTPTR_MAX-p[j].address)
                return bad(e,"Invalid row tables pointed address or extent");
        }
        z.rows+=v[i].rows;
        if(v[i].rows>z.max_rows)z.max_rows=v[i].rows;
        uint32_t end=v[i].first+v[i].rows;if(end>z.max_end)z.max_end=end;
    }
    z.stream_ids=z.rows;z.first=2*(uint64_t)z.rows;z.counts=z.first+a->streams;
    z.i32_bytes=(z.counts+a->streams)*4;z.i64_bytes=pointers*a->streams*8;
    z.auxiliary_bytes=(uint64_t)a->auxiliary_fields*a->streams*8;
    if(z.i32_bytes>SIZE_MAX || z.i64_bytes>SIZE_MAX || z.auxiliary_bytes>SIZE_MAX)
        return bad(e,"Row tables output size exceeds HOST address space");
    *s=z;return LIE_OK;
}
static int touches(const lie_row_tables_args *a,lie_row_tables_span p,uint64_t n) {
    if(overlap(p,n,object(a,sizeof(*a)),sizeof(*a)) ||
       overlap(p,n,a->segments,(uint64_t)a->streams*sizeof(lie_row_tables_segment)))return 1;
    const lie_row_tables_segment *v=a->segments.data;
    uint64_t pointers=(uint64_t)a->layers*a->pointer_fields;
    for(uint32_t i=0;i<a->streams;++i) {
        if(overlap(p,n,v[i].pointers,pointers*sizeof(lie_row_pointer_loan)) ||
           overlap(p,n,v[i].auxiliary,(uint64_t)a->auxiliary_fields*8))return 1;
        const lie_row_pointer_loan *q=v[i].pointers.data;
        for(uint64_t j=0;j<pointers;++j)
            if(q[j].bytes && overlap(p,n,(lie_row_tables_span){(void*)(uintptr_t)q[j].address,q[j].bytes},q[j].bytes))return 1;
    }
    return 0;
}
lie_status lie_row_tables_layout(const lie_row_tables_args *a,lie_row_tables_info *out,lie_error *e) {
    lie_row_tables_info s;lie_status st=inspect(a,&s,e);if(st!=LIE_OK)return st;
    lie_row_tables_span info=object(out,sizeof(*out));
    if(!host(info,sizeof(*out),_Alignof(lie_row_tables_info)) || touches(a,info,sizeof(*out)))
        return bad(e,"Invalid row tables info or overlapping input loans");
    *out=s;return LIE_OK;
}
lie_status lie_row_tables_pack(const lie_row_tables_args *a,lie_row_tables_span ints,lie_row_tables_span pointers,
                              lie_row_tables_span auxiliary,lie_row_tables_info *out,lie_error *e) {
    lie_row_tables_info s;lie_status st=inspect(a,&s,e);if(st!=LIE_OK)return st;
    lie_row_tables_span info=object(out,sizeof(*out));
    const lie_row_tables_span spans[]={ints,pointers,auxiliary,info};
    const uint64_t bytes[]={s.i32_bytes,s.i64_bytes,s.auxiliary_bytes,sizeof(*out)};
    const size_t alignment[]={_Alignof(int32_t),_Alignof(int64_t),_Alignof(int64_t),_Alignof(lie_row_tables_info)};
    for(unsigned i=0;i<4;++i) {
        if(!host(spans[i],bytes[i],alignment[i]) || touches(a,spans[i],bytes[i]))
            return bad(e,"Invalid row tables output or overlapping input loans");
        for(unsigned j=0;j<i;++j)if(overlap(spans[i],bytes[i],spans[j],bytes[j]))
            return bad(e,"Row tables outputs overlap");
    }
    int32_t *d=ints.data;int64_t *p=pointers.data,*x=auxiliary.data;
    const lie_row_tables_segment *v=a->segments.data;uint32_t base=0;
    for(uint32_t i=0;i<a->streams;++i) {
        for(uint32_t r=0;r<v[i].rows;++r) {
            d[s.positions+base+r]=(int32_t)(v[i].first+r);d[s.stream_ids+base+r]=(int32_t)i;
        }
        d[s.first+i]=(int32_t)v[i].first;d[s.counts+i]=(int32_t)v[i].rows;base+=v[i].rows;
        const lie_row_pointer_loan *loans=v[i].pointers.data;const int64_t *extra=v[i].auxiliary.data;
        for(uint32_t layer=0;layer<a->layers;++layer)for(uint32_t field=0;field<a->pointer_fields;++field)
            p[((uint64_t)layer*a->pointer_fields+field)*a->streams+i]=(int64_t)loans[(uint64_t)layer*a->pointer_fields+field].address;
        for(uint32_t field=0;field<a->auxiliary_fields;++field)x[(uint64_t)field*a->streams+i]=extra[field];
    }
    *out=s;return LIE_OK;
}
