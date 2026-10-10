/* SPDX-License-Identifier: MIT */
/* Synthetic byte sources and real HOST workers; never model forward. */
#include "lie/row_gather.h"
#include "lie/io_pool.h"
#include "lie/io.h"
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_error error;static unsigned witness;
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"Gather: %s (%u)\n",error.message,(unsigned)r);assert(r==LIE_OK); }
static void readable(lie_wake *w) { struct pollfd p={lie_wake_fd(w,LIE_WAKE_NOTICE),POLLIN,0};int r;do { r=poll(&p,1,5000); }while(r<0 && errno==EINTR);assert(r==1 && (p.revents&POLLIN)); }
static void drain(lie_wake *w) { lie_wake_events events;ok(lie_wake_drain(w,&events,&error)); }
typedef struct {
    lie_row_source *sources;lie_row_ref *rows;uint32_t n,groups,count,workers;
    size_t widths[3];lie_row_gather_sizes plan;void *out,*scratch;lie_row_gather_stats stats;
    const lie_io_batch *provider;uint32_t calls,jobs,late_failure;
} fixture;
static lie_status dispatch(void *arg,uint32_t count,lie_io_item item,void *context,lie_error *e) {
    fixture *f=arg;++f->calls;f->jobs=count;
    lie_status r=f->provider->run(f->provider->context,count,item,context,e);
    if(r==LIE_OK && f->late_failure) { strcpy(e->message,"Synthetic completed gather failure");return LIE_BACKEND_FAILED; }return r;
}
static lie_status gather(const lie_io_task *task,void *arg,size_t bytes,lie_error *e) {
    (void)task;assert(bytes==sizeof(fixture*));fixture *f=*(fixture**)arg;lie_io_batch io={f,dispatch};
    return lie_row_gather(f->sources,f->n,f->groups,f->widths,f->rows,f->count,f->workers,f->out,f->plan.output_bytes,f->scratch,f->plan.scratch_bytes,&f->stats,&io,e);
}
static lie_status execute(lie_io *q,fixture *f,lie_wake *w) {
    lie_io_ticket ticket;assert(lie_io_submit(q,gather,&f,sizeof(f),&ticket)==LIE_IO_OK);lie_io_result out;
    for(;;) { drain(w);lie_io_status r=lie_io_take_ticket(q,ticket,&out);if(r==LIE_IO_OK)break;assert(r==LIE_IO_WOULD_BLOCK);readable(w); }
    assert(out.invoked && !out.cancelled);assert(lie_io_release(q,ticket)==LIE_IO_OK);return out.status;
}
static void hex(const void *data,size_t n) { const unsigned char *p=data;putchar('"');for(size_t i=0;i<n;++i)printf("%02x",p[i]);putchar('"'); }
static void emit(const fixture *f) {
    lie_row_gather_trace t;ok(lie_row_gather_inspect(f->n,f->groups,f->widths,f->count,f->workers,f->scratch,f->plan.scratch_bytes,&t,&error));
    printf("{\"scope\":\"original-row-gather-host\",\"workers\":%u,\"count\":%u,\"groups\":%u,\"sources\":[",f->workers,f->count,f->groups);
    for(uint32_t i=0;i<f->n;++i) {
        printf("%s{\"group\":%u,\"rows\":%u,\"planes\":[",i?",":"",f->sources[i].group,f->sources[i].rows);
        for(uint32_t p=0;p<3;++p) { if(p)putchar(',');hex(f->sources[i].planes[p],f->sources[i].plane_bytes[p]); }fputs("]}",stdout);
    }
    fputs("],\"ids\":[",stdout);
    for(uint32_t i=0;i<f->count;++i) {
        uint64_t id=f->rows[i].row;for(uint32_t k=0;k<f->rows[i].matrix;++k)id+=f->sources[k].rows;
        printf("%s%llu",i?",":"",(unsigned long long)id);
    }
    fputs("],\"jobs\":[",stdout);
    for(uint32_t i=0;i<t.jobs;++i) {
        const lie_row_gather_piece *p=&t.pieces[i];printf("%s{\"group\":%u,\"at\":[",i?",":"",p->group);
        for(uint32_t j=0;j<p->count;++j)printf("%s%u",j?",":"",t.positions[p->first+j]);
        fputs("]}",stdout);
    }
    printf("],\"dispatch_calls\":%u,\"dispatched_jobs\":%u,\"source_bytes\":%llu,\"raw\":",f->calls,f->jobs,(unsigned long long)f->stats.source_bytes);hex(f->out,f->plan.output_bytes);puts("}");
}
static void control_format(uint32_t count,uint32_t workers,uint32_t n,uint32_t groups,uint32_t planes) {
    fixture f={.n=n,.groups=groups,.count=count,.workers=workers,.widths={16,2,2}};
    if(planes==1) {f.widths[0]=64;f.widths[1]=f.widths[2]=0;}
    f.sources=calloc(n,sizeof(*f.sources));f.rows=calloc(count,sizeof(*f.rows));assert(f.sources && f.rows);
    for(uint32_t i=0;i<n;++i) {
        f.sources[i]=(lie_row_source){.group=i%groups,.rows=7+i%3};
        for(uint32_t p=0;p<planes;++p) {
            size_t bytes=f.widths[p]*f.sources[i].rows;unsigned char *data=malloc(bytes);assert(data);
            for(size_t b=0;b<bytes;++b)data[b]=(unsigned char)(i*31+p*73+b*11+b/7);
            f.sources[i].planes[p]=data;f.sources[i].plane_bytes[p]=bytes;
        }
    }
    for(uint32_t i=0;i<count;++i) { uint32_t s=(i*7+i/13)%n;f.rows[i]=(lie_row_ref){s,(i*11+i/5)%f.sources[s].rows}; }
    ok(lie_row_gather_plan(n,groups,f.widths,count,workers,&f.plan,&error));f.out=malloc(f.plan.output_bytes);f.scratch=malloc(f.plan.scratch_bytes);assert(f.out && f.scratch);
    lie_wake *w=NULL;lie_wake_options wo={10,lie_wake_storage()};ok(lie_wake_create(&wo,&w,&error));
    lie_io_options qo={1,sizeof(fixture*),SIZE_MAX,1};lie_io *q=NULL;assert(lie_io_create_notified(&qo,w,&q)==LIE_IO_OK);
    lie_io_pool_options po={workers,SIZE_MAX};lie_io_pool *pool=NULL;ok(lie_io_pool_create_sized(&po,f.plan.jobs_capacity,w,&pool,&error));f.provider=lie_io_pool_batch(pool);
    ok(execute(q,&f,w));assert(f.stats.rows==count && f.stats.source_bytes==f.plan.output_bytes && f.stats.staged_bytes==f.plan.output_bytes);
    assert(f.calls==(count>=1024 && workers>1?1u:0u));if(f.calls)assert(f.jobs==f.stats.jobs);
    lie_io_pool_state state;ok(lie_io_pool_snapshot(pool,&state,&error));assert((state.threads_started!=0)==(f.calls!=0));
    for(uint32_t p=0;p<planes;++p)for(uint32_t i=0;i<count;++i) {
        const lie_row_source *s=&f.sources[f.rows[i].matrix];size_t width=f.widths[p];
        assert(!memcmp((char*)f.out+f.plan.plane_offsets[p]+(size_t)i*width,(const char*)s->planes[p]+(size_t)f.rows[i].row*width,width));
    }
    if(witness)emit(&f);
    lie_row_gather_stats saved=f.stats;memset(f.out,0xa5,f.plan.output_bytes);lie_row_ref old=f.rows[count-1];f.rows[count-1].matrix=n;
    assert(lie_row_gather(f.sources,n,groups,f.widths,f.rows,count,workers,f.out,f.plan.output_bytes,f.scratch,f.plan.scratch_bytes,&f.stats,NULL,&error)==LIE_INVALID && !memcmp(&saved,&f.stats,sizeof(saved)));
    for(size_t i=0;i<f.plan.output_bytes;++i)assert(((unsigned char*)f.out)[i]==0xa5);
    f.rows[count-1]=old;
    assert(lie_row_gather(f.sources,n,groups,f.widths,f.rows,count,workers,f.out,f.plan.output_bytes,f.scratch,f.plan.scratch_bytes-1,&f.stats,NULL,&error)==LIE_BUFFER_SMALL);
    assert(lie_row_gather(f.sources,n,groups,f.widths,f.rows,count,workers,f.scratch,f.plan.output_bytes,f.scratch,f.plan.scratch_bytes,&f.stats,NULL,&error)==LIE_INVALID);
    lie_io_batch *aliased=f.scratch;*aliased=(lie_io_batch){&f,dispatch};
    assert(lie_row_gather(f.sources,n,groups,f.widths,f.rows,count,workers,f.out,f.plan.output_bytes,f.scratch,f.plan.scratch_bytes,&f.stats,aliased,&error)==LIE_INVALID && !memcmp(&saved,&f.stats,sizeof(saved)));
    if(f.calls) { f.late_failure=1;assert(execute(q,&f,w)==LIE_BACKEND_FAILED && !memcmp(&saved,&f.stats,sizeof(saved))); }
    assert(lie_io_stop(q)==LIE_IO_OK);
    for(;;) { drain(w);lie_io_state qs;assert(lie_io_snapshot(q,&qs)==LIE_IO_OK);if(qs.worker_done)break;readable(w); }assert(lie_io_close(&q)==LIE_IO_OK);
    for(;;) { drain(w);lie_status r=lie_io_pool_close(&pool,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID);readable(w); }
    ok(lie_wake_close(&w,&error));
    for(uint32_t i=0;i<n;++i)for(uint32_t p=0;p<3;++p)free((void*)f.sources[i].planes[p]);
    free(f.sources);free(f.rows);free(f.out);free(f.scratch);
}
static void control(uint32_t count,uint32_t workers,uint32_t n,uint32_t groups) {control_format(count,workers,n,groups,3);}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--witness")));witness=argc==2;
    control(1,16,5,4);control(1023,16,5,4);control(1024,16,5,4);control(1537,16,3,1);
    control(2049,4,4,2);control(32768,16,7,3);control(40961,16,12,9);control(40961,1,12,9);
    /* Historical witness consumer expects affine triplets. The additional
     * BF16 cases exercise one plane and one group per tensor shard. */
    if(!witness) {control_format(8,16,2,2,1);control_format(1023,16,2,2,1);control_format(2049,16,2,2,1);}
    puts("Original row gather: complete duplicate bytes, per-file balanced partitions and full shared-pool submissions PASS (HOST ONLY)");return 0;
}
