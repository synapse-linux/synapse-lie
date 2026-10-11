/* SPDX-License-Identifier: MIT */
/* Synthetic bytes and a deterministic dispatcher; no model or device work. */
#include "lie/row_read.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {uint32_t batch,group;uint64_t offset;size_t bytes;} read_call;
typedef struct {read_call calls[512];uint32_t count,batch,batches,finished,fail;} fixture;
static unsigned char byte_at(uint32_t group,uint64_t offset) {return (unsigned char)(group*71+offset*13+offset/17);}
static lie_status read_bytes(void *context,uint32_t group,uint64_t offset,void *out,size_t bytes,lie_error *e) {
    (void)e;fixture *f=context;assert(f->count<512 && bytes && bytes<=LIE_ROW_READ_MAX_BYTES);
    f->calls[f->count++]=(read_call){f->batch,group,offset,bytes};
    if(f->fail && f->count==f->fail)return LIE_BACKEND_FAILED;
    for(size_t i=0;i<bytes;++i)((unsigned char *)out)[i]=byte_at(group,offset+i);
    return LIE_OK;
}
static lie_status dispatch(void *context,uint32_t count,lie_io_item item,void *arg,lie_error *e) {
    fixture *f=context;f->batches=count;lie_status first=LIE_OK;
    for(uint32_t i=0;i<count;++i) {
        f->batch=i;lie_status r=item(arg,i,e);++f->finished;if(first==LIE_OK)first=r;
    }
    return first;
}
static void run(const lie_row_read_source *sources,uint32_t n,uint32_t groups,const size_t widths[3],const lie_row_ref *ids,uint32_t count,
                uint32_t unique,uint32_t calls,fixture *f) {
    lie_row_read_sizes z;assert(lie_row_read_plan(n,groups,widths,count,&z,NULL)==LIE_OK);
    unsigned char *out=malloc(z.output_bytes);void *scratch=malloc(z.scratch_bytes);assert(out && scratch);
    lie_io_batch io={f,dispatch};lie_row_read_stats stats={0};
    assert(lie_row_read(sources,n,groups,widths,ids,count,out,z.output_bytes,scratch,z.scratch_bytes,read_bytes,f,&stats,&io,NULL)==LIE_OK);
    assert(stats.rows==count && stats.unique_rows==unique && stats.read_calls==calls && f->count==calls);
    assert(stats.source_bytes==(uint64_t)unique*(widths[0]+widths[1]+widths[2]) && stats.staged_bytes==z.output_bytes);
    assert(f->batches==(calls<LIE_ROW_READ_WORKERS?calls:LIE_ROW_READ_WORKERS) && f->finished==f->batches);
    for(unsigned k=0;k<3;++k)for(uint32_t i=0;i<count;++i)for(size_t j=0;j<widths[k];++j) {
        const lie_row_read_source *s=sources+ids[i].matrix;
        assert(out[z.plane_offsets[k]+(size_t)i*widths[k]+j]==byte_at(s->group,s->offsets[k]+(uint64_t)ids[i].row*widths[k]+j));
    }
    /* A failed batch drains every dispatched job, but publishes no output/stats. */
    lie_row_read_stats saved=stats;memset(out,0xa5,z.output_bytes);*f=(fixture){.fail=1};
    assert(lie_row_read(sources,n,groups,widths,ids,count,out,z.output_bytes,scratch,z.scratch_bytes,read_bytes,f,&stats,&io,NULL)==LIE_BACKEND_FAILED);
    assert(f->finished==f->batches && !memcmp(&stats,&saved,sizeof(stats)));
    for(size_t i=0;i<z.output_bytes;++i)assert(out[i]==0xa5);
    assert(lie_row_read(sources,n,groups,widths,ids,count,out,z.output_bytes,scratch,z.scratch_bytes-1,read_bytes,f,&stats,&io,NULL)==LIE_BUFFER_SMALL);
    assert(lie_row_read(sources,n,groups,widths,ids,count,scratch,z.output_bytes,scratch,z.scratch_bytes,read_bytes,f,&stats,&io,NULL)==LIE_INVALID);
    free(out);free(scratch);
}
static void cross_shard(void) {
    const lie_row_read_source sources[]={{0,2,{100,200,300}},{0,2,{108,204,304}},{1,1,{500,600,700}}};
    const size_t widths[]={4,2,2};const lie_row_ref ids[]={{1,1},{0,0},{1,0},{0,1},{1,1},{2,0}};
    lie_row_read_sizes z;assert(lie_row_read_plan(3,2,widths,6,&z,NULL)==LIE_OK);
    void *out=malloc(z.output_bytes),*scratch=malloc(z.scratch_bytes);assert(out && scratch);
    fixture f={0};lie_io_batch io={&f,dispatch};lie_row_read_stats stats;
    assert(lie_row_read(sources,3,2,widths,ids,6,out,z.output_bytes,scratch,z.scratch_bytes,read_bytes,&f,&stats,&io,NULL)==LIE_OK);
    const read_call expected[]={{0,0,100,16},{0,1,500,4},{0,0,200,8},{0,1,600,2},{0,0,300,8},{0,1,700,2}};
    assert(f.count==6 && stats.unique_rows==5);
    unsigned char matched[6]={0};
    for(unsigned i=0;i<6;++i) {
        unsigned found=0;
        for(unsigned j=0;j<6;++j)if(!matched[j] && f.calls[j].group==expected[i].group && f.calls[j].offset==expected[i].offset && f.calls[j].bytes==expected[i].bytes) {matched[j]=1;found=1;break;}
        assert(found);
    }
    free(out);free(scratch);f=(fixture){0};run(sources,3,2,widths,ids,6,5,6,&f);
}
static void limits(void) {
    lie_row_read_source s={0,257,{0,UINT64_C(1)<<32,UINT64_C(2)<<32}};size_t widths[]={4096,2,2};lie_row_ref ids[257];
    for(uint32_t i=0;i<257;++i)ids[i]=(lie_row_ref){0,256-i};
    fixture f={0};run(&s,1,1,widths,ids,257,257,4,&f);
    /* Forty disjoint rows per component produce 120 jobs, claimed by 64 participants. */
    s.rows=80;widths[0]=16;widths[1]=widths[2]=2;
    for(uint32_t i=0;i<40;++i)ids[i]=(lie_row_ref){0,2*(39-i)};
    lie_row_read_sizes z;assert(lie_row_read_plan(1,1,widths,40,&z,NULL)==LIE_OK);
    void *out=malloc(z.output_bytes),*scratch=malloc(z.scratch_bytes);assert(out && scratch);
    f=(fixture){0};lie_io_batch io={&f,dispatch};
    assert(lie_row_read(&s,1,1,widths,ids,40,out,z.output_bytes,scratch,z.scratch_bytes,read_bytes,&f,NULL,&io,NULL)==LIE_OK);
    assert(f.count==120 && f.batches==LIE_ROW_READ_WORKERS);
    unsigned char found[120]={0};
    for(uint32_t job=0;job<120;++job) {
        unsigned plane=job/40;uint64_t offset=s.offsets[plane]+(job%40)*2*widths[plane];unsigned match=0;
        for(uint32_t i=0;i<120;++i)if(!found[i] && f.calls[i].offset==offset && f.calls[i].bytes==widths[plane]) {found[i]=1;match=1;break;}
        assert(match);
    }
    free(out);free(scratch);f=(fixture){0};run(&s,1,1,widths,ids,40,40,120,&f);
}
static void single_plane(void) {
    const lie_row_read_source source={0,4,{100,0,0}};
    const size_t widths[]={2,0,0};
    const lie_row_ref ids[]={{0,3},{0,1},{0,3},{0,0}};
    lie_row_read_sizes z;assert(lie_row_read_plan(1,1,widths,4,&z,NULL)==LIE_OK);
    unsigned char *out=malloc(z.output_bytes);void *scratch=malloc(z.scratch_bytes);assert(out && scratch);
    fixture f={0};lie_io_batch io={&f,dispatch};lie_row_read_stats stats={0};
    assert(lie_row_read(&source,1,1,widths,ids,4,out,z.output_bytes,scratch,z.scratch_bytes,
                        read_bytes,&f,&stats,&io,NULL)==LIE_OK);
    assert(z.output_bytes==8 && stats.rows==4 && stats.unique_rows==3 && stats.read_calls==2);
    assert(stats.source_bytes==6 && stats.staged_bytes==8 && f.count==2);
    for(uint32_t i=0;i<4;++i)for(size_t j=0;j<2;++j)
        assert(out[(size_t)i*2+j]==byte_at(0,100+(uint64_t)ids[i].row*2+j));
    assert(lie_row_read_plan(1,1,(const size_t[]){0,0,0},4,&z,NULL)==LIE_INVALID);
    free(out);free(scratch);
}
int main(void) {
    cross_shard();limits();single_plane();puts("SSD row reads: unique/order restoration, cross-shard and single-plane runs, 1 MiB bound, 16 batches and failed-read drain PASS (HOST ONLY)");return 0;
}
