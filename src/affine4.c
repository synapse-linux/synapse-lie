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
const lie_weight_file *lie_affine4_shared_file(const lie_affine4 *a) { return a && a->files[0]==a->files[1] && a->files[0]==a->files[2]?a->files[0]:NULL; }
lie_status lie_affine4_sources(const lie_affine4 *a,lie_weight_source out[3],lie_error *e) {
    if(!a || !out)return fail(e,LIE_INVALID,"Missing affine checkpoint source destination");
    lie_weight_source s[3];
    for(unsigned i=0;i<3;++i) {
        uint64_t row_bytes=a->columns/(i?16u:2u),bytes=(uint64_t)a->rows*row_bytes;
        if(bytes>SIZE_MAX || a->first_row>UINT64_MAX/row_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Affine checkpoint plane extent overflows");
        lie_status r=lie_weight_source_tensor(a->files[i],a->indices[i],a->first_row*row_bytes,(size_t)bytes,s+i,e);if(r!=LIE_OK)return r;
    }
    memcpy(out,s,sizeof(s));return LIE_OK;
}
lie_status lie_affine4_mapped_rows(const lie_affine4 *a,const lie_weight_mapping *m,uint32_t group,lie_row_source *out,lie_error *e) {
    const lie_weight_file *f=lie_affine4_shared_file(a);
    if(!f || !m || !out || lie_weight_mapping_file(m)!=f)return fail(e,LIE_INVALID,"Affine4 components do not share this mapped file");
    lie_row_source s={.group=group,.rows=a->rows};
    for(uint32_t i=0;i<3;++i) {
        size_t rb=a->columns/(i?16:2);uint64_t extent=(uint64_t)a->rows*rb;
        if(extent>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Mapped affine4 rows exceed address space");
        s.plane_bytes[i]=(size_t)extent;
        lie_status r=lie_weight_mapping_view(m,a->indices[i],a->first_row*rb,s.plane_bytes[i],&s.planes[i],e);if(r!=LIE_OK)return r;
    }
    *out=s;return LIE_OK;
}
lie_status lie_affine4_components(const lie_affine4 *a,lie_affine4_component out[3],lie_error *e) {
    if(!a || !out)return fail(e,LIE_INVALID,"Missing affine checkpoint component destination");
    lie_weight_source planes[3];lie_status s=lie_affine4_sources(a,planes,e);if(s!=LIE_OK)return s;
    lie_affine4_component result[3];
    for(unsigned i=0;i<3;++i) {
        const lie_weight_info *info=lie_weight_at(a->files[i],a->indices[i]);
        if(!info || info->bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Affine complete tensor exceeds address space");
        lie_weight_source whole;s=lie_weight_source_tensor(a->files[i],a->indices[i],0,(size_t)info->bytes,&whole,e);if(s!=LIE_OK)return s;
        if(planes[i].offset<whole.offset || planes[i].offset-whole.offset>whole.bytes ||
           planes[i].bytes>whole.bytes-(planes[i].offset-whole.offset))
            return fail(e,LIE_INVALID,"Affine selected plane exceeds complete tensor");
        result[i]=(lie_affine4_component){info->name,whole,planes[i].offset-whole.offset,planes[i].bytes};
    }
    memcpy(out,result,sizeof(result));return LIE_OK;
}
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
typedef struct { uint64_t key;uint32_t destination,padding; } gather_item;
#define GATHER_WINDOW (1024u*1024u)
lie_status lie_affine4_gather_layout(uint32_t count,uint32_t columns,lie_affine4_layout *out,size_t *scratch,lie_error *e) {
    if(!count || count>1048576 || !scratch || !columns || columns>GATHER_WINDOW*2)
        return fail(e,LIE_INVALID,"Invalid affine4 gather dimensions");
    lie_affine4_layout l;lie_status s=lie_affine4_plan(count,columns,0,&l,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing affine4 gather layout");
    *scratch=(size_t)count*sizeof(gather_item)+GATHER_WINDOW;*out=l;return LIE_OK;
}
static int gather_span(const void *p,size_t bytes,unsigned align) { uintptr_t n=(uintptr_t)p;return n && !(n%align) && bytes<=UINTPTR_MAX-n; }
static int gather_overlap(const void *a,size_t na,const void *b,size_t nb) { uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return na && nb && x<y+nb && y<x+na; }
static int gather_less(gather_item a,gather_item b) { return a.key<b.key || (a.key==b.key && a.destination<b.destination); }
static void gather_down(gather_item *a,size_t root,size_t count) {
    for(;;) { size_t child=root*2+1;if(child>=count)return;
        if(child+1<count && gather_less(a[child],a[child+1]))++child;
        if(!gather_less(a[root],a[child]))return;
        gather_item swap=a[root];a[root]=a[child];a[child]=swap;root=child;
    }
}
typedef struct {
    const lie_affine4 *view;const gather_item *plan;
    unsigned char *window,*out;size_t start,end,row_bytes;uint32_t first,run,plane;
} gather_read;
static lie_status gather_one(void *args,uint32_t i,lie_error *e) {
    const gather_read *r=(const gather_read *)args+i;
    lie_status s=lie_weight_read(r->view->files[r->plane],r->view->indices[r->plane],
        (r->view->first_row+r->first)*r->row_bytes,r->window,(size_t)r->run*r->row_bytes,e);
    if(s!=LIE_OK)return s;
    for(size_t j=r->start;j<r->end;++j)memcpy(r->out+(size_t)r->plan[j].destination*r->row_bytes,
        r->window+((uint32_t)r->plan[j].key-r->first)*r->row_bytes,r->row_bytes);
    return LIE_OK;
}
static lie_status gather_dispatch(const lie_io_batch *io,gather_read *reads,uint32_t n,lie_error *e) {
    if(!n)return LIE_OK;
    if(io)return io->run(io->context,n,gather_one,reads,e);
    for(uint32_t i=0;i<n;++i) { lie_status s=gather_one(reads,i,e);if(s!=LIE_OK)return s; }
    return LIE_OK;
}
lie_status lie_affine4_gather_with_io(const lie_affine4 *const *a,size_t matrices,const lie_affine4_row *rows,uint32_t count,
                            void *out,size_t bytes,void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    if(io && !io->run)return fail(e,LIE_INVALID,"Invalid affine4 I/O dispatcher");
    if(!a || !matrices || matrices>4096 || !gather_span(a,matrices*sizeof(*a),_Alignof(lie_affine4*)) || !a[0])
        return fail(e,LIE_INVALID,"Invalid affine4 gather bindings");
    lie_affine4_layout l;size_t need;lie_status s=lie_affine4_gather_layout(count,a[0]->columns,&l,&need,e);if(s!=LIE_OK)return s;
    if(bytes<l.bytes || scratch_bytes<need)return fail(e,LIE_BUFFER_SMALL,"Affine4 gather storage is too small");
    if(!gather_span(rows,(size_t)count*sizeof(*rows),_Alignof(lie_affine4_row)) || !gather_span(out,l.bytes,1) || !gather_span(scratch,need,8) ||
       (stats && !gather_span(stats,sizeof(*stats),_Alignof(lie_affine4_gather_stats)))) return fail(e,LIE_INVALID,"Invalid affine4 gather spans");
    const void *ptrs[]={a,rows,out,scratch,stats};const size_t sizes[]={matrices*sizeof(*a),(size_t)count*sizeof(*rows),l.bytes,need,stats?sizeof(*stats):0};
    for(unsigned i=2;i<5;++i)for(unsigned j=0;j<i;++j)if(gather_overlap(ptrs[i],sizes[i],ptrs[j],sizes[j]))return fail(e,LIE_INVALID,"Affine4 gather spans overlap");
    for(size_t i=0;i<matrices;++i) {
        if(!a[i] || a[i]->columns!=l.columns)return fail(e,LIE_INVALID,"Affine4 gather widths differ");
        for(unsigned j=2;j<5;++j)if(gather_overlap(ptrs[j],sizes[j],a[i],sizeof(*a[i])))return fail(e,LIE_INVALID,"Affine4 gather output overlaps binding");
    }
    for(uint32_t i=0;i<count;++i)if(rows[i].matrix>=matrices || rows[i].row>=a[rows[i].matrix]->rows)return fail(e,LIE_INVALID,"Affine4 gather row is out of range");
    gather_item *plan=scratch;unsigned char *window=(unsigned char*)scratch+(size_t)count*sizeof(*plan);
    for(uint32_t i=0;i<count;++i)plan[i]=(gather_item){((uint64_t)rows[i].matrix<<32)|rows[i].row,i,0};
    for(size_t i=count/2;i;--i)gather_down(plan,i-1,count);
    for(size_t end=count;end>1;--end) { gather_item swap=plan[0];plan[0]=plan[end-1];plan[end-1]=swap;gather_down(plan,0,end-1); }
    lie_affine4_gather_stats result={.rows=count,.staged_bytes=l.bytes};const size_t offsets[]={0,l.scales_offset,l.biases_offset};
    uint32_t maximum=GATHER_WINDOW/(l.columns/2),pending=0;size_t used=0;gather_read reads[64];
    for(size_t start=0;start<count;) {
        uint32_t matrix=(uint32_t)(plan[start].key>>32),first=(uint32_t)plan[start].key,last=first;size_t end=start+1;
        while(end<count && (plan[end].key>>32)==matrix) {
            uint32_t next=(uint32_t)plan[end].key;
            if((uint64_t)next>(uint64_t)last+1 || (uint64_t)next-first+1>maximum)break;
            last=next;++end;
        }
        uint32_t run=last-first+1;result.unique_rows+=run;const lie_affine4 *view=a[matrix];
        for(unsigned plane=0;plane<3;++plane) {
            size_t row_bytes=l.columns/(plane?16:2),n=(size_t)run*row_bytes;
            if(pending==64 || n>GATHER_WINDOW-used) {
                s=gather_dispatch(io,reads,pending,e);if(s!=LIE_OK)return s;pending=0;used=0;
            }
            reads[pending++]=(gather_read){view,plan,window+used,(unsigned char*)out+offsets[plane],start,end,row_bytes,first,run,plane};
            used+=n;++result.read_calls;result.source_bytes+=n;
        }
        start=end;
    }
    s=gather_dispatch(io,reads,pending,e);if(s!=LIE_OK)return s;
    for(size_t j=0;j<count;) {
        uint32_t matrix=(uint32_t)(plan[j].key>>32);const lie_affine4 *view=a[matrix];
        for(unsigned k=0;k<3;++k) { s=lie_weight_read(view->files[k],view->indices[k],0,NULL,0,e);if(s!=LIE_OK)return s; }
        do { ++j; } while(j<count && (plan[j].key>>32)==matrix);
    }
    if(stats)*stats=result;
    return LIE_OK;
}
lie_status lie_affine4_gather(const lie_affine4 *const *a,size_t matrices,const lie_affine4_row *rows,uint32_t count,
                            void *out,size_t bytes,void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,lie_error *e) {
    return lie_affine4_gather_with_io(a,matrices,rows,count,out,bytes,scratch,scratch_bytes,stats,NULL,e);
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
