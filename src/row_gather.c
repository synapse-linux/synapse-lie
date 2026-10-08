/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Per-file duplicate-preserving balanced gather follows HostTable.gather at
 * TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788 (post recipe).
 * BF16Table/_copy_rows uses the same partitions with one component per shard.
 * Copyright (c) 2026 TensorFold contributors; retained LICENSE/NOTICE in
 * third_party/tensorfold-v061-path and third_party/TensorFold-LICENSE.
 * Independent C17 byte/lifetime contracts: Synapse contributors. */
#include "lie/row_gather.h"
#include <stdio.h>
#include <string.h>
typedef lie_row_gather_piece job;
typedef struct { lie_row_gather_sizes sizes;size_t counts,cursors,starts,positions,jobs,used,temp; } layout;
static lie_status fail(lie_error *e,lie_status r,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r; }
static int span(const void *p,size_t n,size_t alignment) { return p && !((uintptr_t)p%alignment) && n<=UINTPTR_MAX-(uintptr_t)p; }
static int reserve(size_t *total,size_t n,size_t *offset) {
    if(*total>SIZE_MAX-7)return 0;
    size_t at=(*total+7)&~(size_t)7;if(n>SIZE_MAX-at)return 0;*offset=at;*total=at+n;return 1;
}
static lie_status plan(uint32_t sources,uint32_t groups,const size_t rb[3],uint32_t count,uint32_t workers,layout *out,lie_error *e) {
    if(!sources || sources>4096 || !groups || groups>sources || !span(rb,3*sizeof(*rb),_Alignof(size_t)) || !count || count>1048576 || !workers || workers>64 || !rb[0] || (!rb[1])!=(!rb[2]))return fail(e,LIE_INVALID,"Invalid row gather plan");
    layout p={0};size_t bytes=0;
    for(uint32_t i=0;i<3;++i) { if(rb[i]>SIZE_MAX/count || rb[i]*count>SIZE_MAX-bytes)return fail(e,LIE_RESOURCE_LIMIT,"Row gather output overflows");p.sizes.plane_offsets[i]=bytes;bytes+=rb[i]*count; }
    p.sizes.output_bytes=bytes;uint32_t jobs=groups*(count>=1024 && workers>1?workers:1);if(jobs>count)jobs=count;p.sizes.jobs_capacity=jobs;
    bytes=0;
    if(!reserve(&bytes,(size_t)groups*4,&p.counts) || !reserve(&bytes,(size_t)groups*4,&p.cursors) ||
       !reserve(&bytes,(size_t)(groups+1)*4,&p.starts) || !reserve(&bytes,(size_t)count*4,&p.positions) ||
       !reserve(&bytes,(size_t)jobs*sizeof(job),&p.jobs) || !reserve(&bytes,4,&p.used) || !reserve(&bytes,p.sizes.output_bytes,&p.temp))return fail(e,LIE_RESOURCE_LIMIT,"Row gather scratch overflows");
    p.sizes.scratch_bytes=bytes;*out=p;return LIE_OK;
}
lie_status lie_row_gather_plan(uint32_t sources,uint32_t groups,const size_t rb[3],uint32_t count,uint32_t workers,lie_row_gather_sizes *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing row gather size output");
    layout p;lie_status r=plan(sources,groups,rb,count,workers,&p,e);if(r==LIE_OK)*out=p.sizes;return r;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) { return n && m && (uintptr_t)a<(uintptr_t)b+m && (uintptr_t)b<(uintptr_t)a+n; }
typedef struct {
    const lie_row_source *sources;const lie_row_ref *rows;const uint32_t *positions;const job *jobs;
    const size_t *row_bytes;unsigned char *out,*temp;lie_row_gather_sizes sizes;
} context;
static lie_status copy_rows(void *arg,uint32_t ordinal,lie_error *e) {
    (void)e;context *c=arg;job j=c->jobs[ordinal];
    for(uint32_t plane=0;plane<3;++plane) {
        size_t width=c->row_bytes[plane],base=c->sizes.plane_offsets[plane];
        if(!width)continue;
        for(uint32_t i=j.first;i<j.first+j.count;++i) {
            lie_row_ref row=c->rows[c->positions[i]];const lie_row_source *s=&c->sources[row.matrix];
            memcpy(c->temp+base+(size_t)i*width,(const unsigned char*)s->planes[plane]+(size_t)row.row*width,width);
        }
        for(uint32_t i=j.first;i<j.first+j.count;++i)memcpy(c->out+base+(size_t)c->positions[i]*width,c->temp+base+(size_t)i*width,width);
    }
    return LIE_OK;
}
lie_status lie_row_gather(const lie_row_source *sources,uint32_t n,uint32_t groups,const size_t rb[3],const lie_row_ref *rows,uint32_t count,uint32_t workers,
                         void *out,size_t out_bytes,void *scratch,size_t scratch_bytes,lie_row_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    layout p;lie_status r=plan(n,groups,rb,count,workers,&p,e);if(r!=LIE_OK)return r;
    if(out_bytes<p.sizes.output_bytes || scratch_bytes<p.sizes.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"Row gather storage is too small");
    if(!span(sources,(size_t)n*sizeof(*sources),_Alignof(lie_row_source)) || !span(rows,(size_t)count*sizeof(*rows),_Alignof(lie_row_ref)) ||
       !span(out,p.sizes.output_bytes,1) || !span(scratch,p.sizes.scratch_bytes,8) || (stats && !span(stats,sizeof(*stats),_Alignof(lie_row_gather_stats))) ||
       (io && (!span(io,sizeof(*io),_Alignof(lie_io_batch)) || !io->run)))return fail(e,LIE_INVALID,"Invalid row gather spans or dispatcher");
    const void *ptrs[]={sources,rows,out,scratch,stats,rb,io};const size_t bytes[]={(size_t)n*sizeof(*sources),(size_t)count*sizeof(*rows),p.sizes.output_bytes,p.sizes.scratch_bytes,stats?sizeof(*stats):0,3*sizeof(*rb),io?sizeof(*io):0};
    for(uint32_t i=2;i<5;++i)for(uint32_t k=0;k<7;++k)if(i!=k && overlap(ptrs[i],bytes[i],ptrs[k],bytes[k]))return fail(e,LIE_INVALID,"Row gather spans overlap");
    for(uint32_t i=0;i<n;++i) {
        if(sources[i].group>=groups || !sources[i].rows)return fail(e,LIE_INVALID,"Invalid row source metadata");
        for(uint32_t k=0;k<3;++k) {
            if(!rb[k]) {
                if(sources[i].planes[k] || sources[i].plane_bytes[k])return fail(e,LIE_INVALID,"Unused mapped row plane must be empty");
                continue;
            }
            if(rb[k]>SIZE_MAX/sources[i].rows || sources[i].plane_bytes[k]<(size_t)sources[i].rows*rb[k] || !span(sources[i].planes[k],sources[i].plane_bytes[k],1))return fail(e,LIE_INVALID,"Invalid mapped row source span");
            for(uint32_t q=2;q<5;++q)if(overlap(sources[i].planes[k],sources[i].plane_bytes[k],ptrs[q],bytes[q]))return fail(e,LIE_INVALID,"Row gather destination overlaps a source");
        }
    }
    for(uint32_t i=0;i<count;++i)if(rows[i].matrix>=n || rows[i].row>=sources[rows[i].matrix].rows)return fail(e,LIE_INVALID,"Row selection is out of range");
    unsigned char *s=scratch;uint32_t *counts=(void*)(s+p.counts),*cursors=(void*)(s+p.cursors),*starts=(void*)(s+p.starts),*positions=(void*)(s+p.positions);job *jobs=(void*)(s+p.jobs);
    memset(counts,0,(size_t)groups*4);for(uint32_t i=0;i<count;++i)++counts[sources[rows[i].matrix].group];starts[0]=0;
    for(uint32_t g=0;g<groups;++g) { starts[g+1]=starts[g]+counts[g];cursors[g]=starts[g]; }
    for(uint32_t i=0;i<count;++i)positions[cursors[sources[rows[i].matrix].group]++]=i;
    uint32_t used=0;
    for(uint32_t g=0;g<groups;++g)if(counts[g]) {
        uint32_t parts=1;
        if(count>=1024 && workers>1) { parts=counts[g]/512;if(parts<1)parts=1;if(parts>workers)parts=workers; }
        uint32_t size=counts[g]/parts,extra=counts[g]%parts,at=starts[g];
        for(uint32_t k=0;k<parts;++k) { uint32_t piece=size+(k<extra);jobs[used++]=(job){g,at,piece};at+=piece; }
    }
    context c={sources,rows,positions,jobs,rb,out,s+p.temp,p.sizes};
    if(count>=1024 && workers>1 && io)r=io->run(io->context,used,copy_rows,&c,e);
    else for(uint32_t i=0;i<used && r==LIE_OK;++i)r=copy_rows(&c,i,e);
    if(r==LIE_OK) {
        *(uint32_t*)(s+p.used)=used;
        if(stats)*stats=(lie_row_gather_stats){count,used,p.sizes.output_bytes,p.sizes.output_bytes};
    }
    return r;
}
lie_status lie_row_gather_inspect(uint32_t n,uint32_t groups,const size_t rb[3],uint32_t count,uint32_t workers,const void *scratch,size_t bytes,lie_row_gather_trace *out,lie_error *e) {
    layout p;lie_status r=plan(n,groups,rb,count,workers,&p,e);if(r!=LIE_OK)return r;
    if(bytes<p.sizes.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"Row gather witness scratch is too small");
    if(!span(scratch,p.sizes.scratch_bytes,8) || !span(out,sizeof(*out),_Alignof(lie_row_gather_trace)) || overlap(scratch,p.sizes.scratch_bytes,out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid row gather witness spans");
    const unsigned char *s=scratch;uint32_t used=*(const uint32_t*)(s+p.used);
    if(!used || used>p.sizes.jobs_capacity)return fail(e,LIE_INVALID,"Invalid completed row gather witness");
    *out=(lie_row_gather_trace){(const void*)(s+p.positions),(const void*)(s+p.jobs),count,used};return LIE_OK;
}
