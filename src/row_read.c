/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* SSDTable._gather_native/_runs and ssd_read.cpp, TensorFold
 * 191188075bca56a7c71074a79375eb4c1cb22e1c; license in
 * third_party/tensorfold-path/LICENSE. Python fallback provenance and notices
 * remain in third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Byte transport
 * only; the shared C17 owner supplies bounded storage and checked reads. */
#include "lie/row_read.h"
#include <stdio.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
typedef struct {lie_row_ref ref;uint32_t destination,unique;} item;
typedef struct {uint64_t offset;uint32_t group,plane,first,count;} run;
typedef struct {
    lie_row_read_sizes sizes;size_t unique_offset,runs_offset,data_offset;
} layout;
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t alignment) {uintptr_t a=(uintptr_t)p;return a && !(a%alignment) && n<=UINTPTR_MAX-a;}
static int overlaps(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static lie_status plan(uint32_t sources,uint32_t groups,const size_t widths[3],uint32_t count,layout *out,lie_error *e) {
    if(!sources || sources>4096 || !groups || groups>sources || !span(widths,3*sizeof(*widths),_Alignof(size_t)) || !count || count>1048576)
        return fail(e,LIE_INVALID,"Invalid SSD row-read shape");
    layout p={0};uint64_t bytes=0;uint32_t active=0;
    for(unsigned k=0;k<3;++k) {
        if(widths[k]>LIE_ROW_READ_MAX_BYTES)return fail(e,LIE_INVALID,"Invalid SSD row width");
        if(!widths[k])continue;
        ++active;
        p.sizes.plane_offsets[k]=(size_t)bytes;bytes+=(uint64_t)widths[k]*count;
        if(bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"SSD output size overflows");
    }
    if(!active)return fail(e,LIE_INVALID,"SSD row read has no active planes");
    p.sizes.output_bytes=(size_t)bytes;
    uint64_t n=(uint64_t)count*sizeof(item);p.unique_offset=(size_t)n;
    n+=(uint64_t)count*sizeof(lie_row_ref);p.runs_offset=(size_t)n;
    n+=(uint64_t)count*3*sizeof(run);p.data_offset=(size_t)n;
    n+=bytes;
    if(n>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"SSD scratch size overflows");
    p.sizes.scratch_bytes=(size_t)n;p.sizes.jobs_capacity=count<6?3*count:LIE_ROW_READ_WORKERS;
    *out=p;return LIE_OK;
}
lie_status lie_row_read_plan(uint32_t sources,uint32_t groups,const size_t widths[3],uint32_t count,lie_row_read_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing SSD row-read plan");
    layout p;lie_status r=plan(sources,groups,widths,count,&p,e);if(r==LIE_OK)*out=p.sizes;return r;
}
static int compare(const void *left,const void *right) {
    const item *a=left,*b=right;
    if(a->ref.matrix!=b->ref.matrix)return a->ref.matrix<b->ref.matrix?-1:1;
    if(a->ref.row!=b->ref.row)return a->ref.row<b->ref.row?-1:1;
    return (a->destination>b->destination)-(a->destination<b->destination);
}
typedef struct {
    const run *runs;uint32_t count;
    const size_t *widths,*offsets;unsigned char *data;
    atomic_uint next,failed;
    lie_row_read_fn read;void *context;
} reads;
static lie_status fill(void *context,uint32_t batch,lie_error *e) {
    reads *r=context;(void)batch;
    for(;;) {
        if(atomic_load_explicit(&r->failed,memory_order_relaxed))return LIE_OK;
        uint32_t i=atomic_fetch_add_explicit(&r->next,1,memory_order_relaxed);
        if(i>=r->count)return LIE_OK;
        const run *a=r->runs+i;size_t width=r->widths[a->plane];
        lie_status s=r->read(r->context,a->group,a->offset,r->data+r->offsets[a->plane]+(size_t)a->first*width,(size_t)a->count*width,e);
        if(s!=LIE_OK) {
            /* Match the native reader: fail the batch and abandon every
             * run not already claimed; active reads still retire below. */
            atomic_store_explicit(&r->next,r->count,memory_order_relaxed);
            atomic_store_explicit(&r->failed,1,memory_order_relaxed);
            return s;
        }
    }
}
lie_status lie_row_read(const lie_row_read_source *sources,uint32_t source_count,uint32_t groups,const size_t widths[3],
    const lie_row_ref *selected,uint32_t count,void *out,size_t bytes,void *scratch,size_t scratch_bytes,
    lie_row_read_fn read,void *context,lie_row_read_stats *stats,const lie_io_batch *io,lie_error *e) {
    layout p;lie_status r=plan(source_count,groups,widths,count,&p,e);if(r!=LIE_OK)return r;
    if(bytes<p.sizes.output_bytes || scratch_bytes<p.sizes.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"SSD row storage is too small");
    if(!read || (io && (!span(io,sizeof(*io),_Alignof(lie_io_batch)) || !io->run)) || !span(sources,(size_t)source_count*sizeof(*sources),_Alignof(lie_row_read_source)) ||
       !span(selected,(size_t)count*sizeof(*selected),_Alignof(lie_row_ref)) || !span(out,p.sizes.output_bytes,1) ||
       !span(scratch,p.sizes.scratch_bytes,8) || (stats && !span(stats,sizeof(*stats),_Alignof(lie_row_read_stats))))
        return fail(e,LIE_INVALID,"Invalid SSD row-read spans or reader");
    const void *ptrs[]={sources,selected,widths,io,out,scratch,stats};
    size_t extents[]={(size_t)source_count*sizeof(*sources),(size_t)count*sizeof(*selected),3*sizeof(*widths),io?sizeof(*io):0,p.sizes.output_bytes,p.sizes.scratch_bytes,stats?sizeof(*stats):0};
    for(unsigned i=4;i<7;++i)for(unsigned j=0;j<i;++j)if(overlaps(ptrs[i],extents[i],ptrs[j],extents[j]))return fail(e,LIE_INVALID,"SSD row-read spans overlap");
    for(uint32_t i=0;i<source_count;++i) {
        if(!sources[i].rows || sources[i].group>=groups)return fail(e,LIE_INVALID,"Invalid SSD row source");
        for(unsigned k=0;k<3;++k)if((uint64_t)sources[i].rows*widths[k]>UINT64_MAX-sources[i].offsets[k])return fail(e,LIE_INVALID,"SSD row source extent overflows");
    }
    for(uint32_t i=0;i<count;++i)if(selected[i].matrix>=source_count || selected[i].row>=sources[selected[i].matrix].rows)return fail(e,LIE_INVALID,"SSD row selection is outside table");
    item *items=scratch;lie_row_ref *unique=(lie_row_ref *)((char *)scratch+p.unique_offset);
    run *runs=(run *)((char *)scratch+p.runs_offset);unsigned char *data=(unsigned char *)scratch+p.data_offset;
    for(uint32_t i=0;i<count;++i)items[i]=(item){selected[i],i,0};
    qsort(items,count,sizeof(*items),compare);
    uint32_t n=0,nruns=0;
    for(uint32_t i=0;i<count;++i) {
        if(!n || items[i].ref.matrix!=unique[n-1].matrix || items[i].ref.row!=unique[n-1].row)unique[n++]=items[i].ref;
        items[i].unique=n-1;
    }
    /* Each component gets its own MAX_READ row bound, and adjacent runs may
     * cross shard boundaries when their file and actual byte offsets agree. */
    for(unsigned k=0;k<3;++k)if(widths[k])for(uint32_t first=0;first<n;) {
        lie_row_ref ref=unique[first];const lie_row_read_source *source=sources+ref.matrix;
        uint64_t offset=source->offsets[k]+(uint64_t)ref.row*widths[k];uint32_t end=first+1;
        uint32_t maximum=(uint32_t)(LIE_ROW_READ_MAX_BYTES/widths[k]);
        while(end<n && end-first<maximum) {
            lie_row_ref next=unique[end];const lie_row_read_source *other=sources+next.matrix;
            uint64_t delta=(uint64_t)(end-first)*widths[k];
            if(other->group!=source->group || delta>UINT64_MAX-offset || other->offsets[k]+(uint64_t)next.row*widths[k]!=offset+delta)break;
            ++end;
        }
        runs[nruns++]=(run){offset,source->group,k,first,end-first};first=end;
    }
    uint32_t batches=nruns<LIE_ROW_READ_WORKERS?nruns:LIE_ROW_READ_WORKERS;
    reads rd={.runs=runs,.count=nruns,.widths=widths,.offsets=p.sizes.plane_offsets,
        .data=data,.read=read,.context=context};
    atomic_init(&rd.next,0);atomic_init(&rd.failed,0);
    if(batches>1 && io)r=io->run(io->context,batches,fill,&rd,e);
    else for(uint32_t i=0;i<batches;++i) {r=fill(&rd,i,e);if(r!=LIE_OK)break;}
    if(r!=LIE_OK)return r;
    /* All reads finish before inverse gather, including duplicate destinations. */
    for(unsigned k=0;k<3;++k)if(widths[k])for(uint32_t i=0;i<count;++i)
        memcpy((char *)out+p.sizes.plane_offsets[k]+(size_t)items[i].destination*widths[k],data+p.sizes.plane_offsets[k]+(size_t)items[i].unique*widths[k],widths[k]);
    uint64_t source_bytes=(uint64_t)n*(widths[0]+widths[1]+widths[2]);
    if(stats)*stats=(lie_row_read_stats){count,n,nruns,source_bytes,p.sizes.output_bytes};
    return LIE_OK;
}
