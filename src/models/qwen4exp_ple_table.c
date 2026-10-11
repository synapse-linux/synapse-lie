/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/qwen4exp_ple_table.h"
#include "qwen4exp_ple_table_internal.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#define PLE_TABLE_CLOSING UINT32_C(0x80000000)
#define PLE_TABLE_ACTIVE_MASK (PLE_TABLE_CLOSING-UINT32_C(1))
struct lie_qwen4exp_ple_table {
    pthread_t creator;
    atomic_uint lifecycle;
    lie_weight_source source;
    int fd;
    uint32_t tensor_index,rows,hidden,max_rows;
    size_t row_bytes;
    uint64_t metadata_bytes;
};

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int span(const void *p,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at && !(at%alignment) && bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return an && bn && (x<=y?y-x<an:x-y<bn);
}
static lie_status enter(lie_qwen4exp_ple_table *t,lie_error *e) {
    unsigned state=atomic_load_explicit(&t->lifecycle,memory_order_acquire);
    for(;;) {
        if(state&PLE_TABLE_CLOSING)return fail(e,LIE_INVALID,"Qwen4Exp PLE table is closing");
        if((state&PLE_TABLE_ACTIVE_MASK)==PLE_TABLE_ACTIVE_MASK)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE read count overflows");
        if(atomic_compare_exchange_weak_explicit(&t->lifecycle,&state,state+1,
            memory_order_acquire,memory_order_relaxed))return LIE_OK;
    }
}
static void leave(lie_qwen4exp_ple_table *t) {
    atomic_fetch_sub_explicit(&t->lifecycle,1,memory_order_release);
}
lie_status lie_qwen4exp_ple_table_async_retain(lie_qwen4exp_ple_table *t,lie_error *e) {
    if(!t)return fail(e,LIE_INVALID,"Missing Qwen4Exp PLE table async owner");
    return enter(t,e);
}
void lie_qwen4exp_ple_table_async_release(lie_qwen4exp_ple_table *t) {
    if(t)leave(t);
}
static lie_status row_read(void *context,uint32_t group,uint64_t offset,
                           void *out,size_t bytes,lie_error *e) {
    lie_qwen4exp_ple_table *t=context;
    if(group || (!out && bytes) || offset>t->source.bytes || bytes>t->source.bytes-offset ||
       t->source.offset>UINT64_MAX-offset)
        return fail(e,LIE_INVALID,"Qwen4Exp SSD PLE read exceeds the table source");
    uint64_t at=t->source.offset+offset;
    unsigned char *dst=out;
    while(bytes) {
        size_t amount=bytes>(size_t)SSIZE_MAX?(size_t)SSIZE_MAX:bytes;
        if(at>(uint64_t)INT64_MAX || amount>(uint64_t)INT64_MAX-at)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp SSD PLE file offset overflows");
        ssize_t n=pread(t->fd,dst,amount,(off_t)at);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return fail(e,LIE_BACKEND_FAILED,n==0?
            "Qwen4Exp SSD PLE read was short":"Qwen4Exp SSD PLE read failed");
        dst+=(size_t)n;bytes-=(size_t)n;at+=(uint64_t)n;
    }
    return LIE_OK;
}
static void widths(const lie_qwen4exp_ple_table *t,size_t out[3]) {
    out[0]=t->row_bytes;out[1]=0;out[2]=0;
}
static lie_status layout(const lie_qwen4exp_ple_table *t,uint32_t count,
                         size_t *output,size_t *scratch,lie_error *e) {
    if(!t || !output || !scratch || !count || count>t->max_rows)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE row-gather layout request");
    size_t row_widths[3];widths(t,row_widths);
    lie_row_read_sizes rows;
    lie_status s=lie_row_read_plan(1,1,row_widths,count,&rows,e);if(s!=LIE_OK)return s;
    size_t refs=(size_t)count*sizeof(lie_row_ref);
    if(rows.scratch_bytes>SIZE_MAX-refs)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE gather scratch overflows");
    *output=rows.output_bytes;*scratch=refs+rows.scratch_bytes;return LIE_OK;
}

lie_status lie_qwen4exp_ple_table_plan(const lie_qwen4exp_gguf *model,
    const lie_qwen4exp_ple_table_options *o,lie_qwen4exp_ple_table_sizes *out,
    lie_error *e) {
    if(!model || !o || !out || o->abi_version!=LIE_QWEN4EXP_PLE_TABLE_ABI ||
       o->struct_bytes!=sizeof(*o) || !o->max_rows || o->max_rows>1048576u ||
       !o->metadata_budget_bytes)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE table plan request");
    const lie_qwen4exp_config *c=lie_qwen4exp_gguf_config(model);
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    if(!c || !g || !file || !g->ple_table.info || g->ple_table.info->type!=LIE_GGUF_BF16 ||
       g->ple_table.info->rank!=2 || g->ple_table.info->dimensions[0]!=c->ple_dimension ||
       g->ple_table.info->dimensions[1]!=c->ple_table_rows ||
       !c->ple_table_rows || c->ple_table_rows>UINT32_MAX ||
       c->ple_dimension!=160u)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE table descriptor is inconsistent");
    uint64_t metadata=sizeof(lie_qwen4exp_ple_table);
    if(metadata>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE table metadata exceeds its budget");
    lie_qwen4exp_ple_table temporary={.row_bytes=(size_t)c->ple_dimension*2u,
        .max_rows=o->max_rows};
    size_t output_bytes,scratch_bytes;
    lie_status s=layout(&temporary,o->max_rows,&output_bytes,&scratch_bytes,e);
    if(s!=LIE_OK)return s;
    *out=(lie_qwen4exp_ple_table_sizes){.max_rows=o->max_rows,.hidden=c->ple_dimension,
        .output_bytes=output_bytes,.scratch_bytes=scratch_bytes,.metadata_bytes=metadata,
        .table_file_bytes=g->ple_table.info->data_bytes};
    return LIE_OK;
}

lie_status lie_qwen4exp_ple_table_create(const lie_qwen4exp_gguf *model,
    const lie_qwen4exp_ple_table_options *o,lie_qwen4exp_ple_table **out,
    lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE table destination");
    lie_qwen4exp_ple_table_sizes z;
    lie_status s=lie_qwen4exp_ple_table_plan(model,o,&z,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(model);
    const lie_gguf_file *file=lie_qwen4exp_gguf_file(model);
    lie_qwen4exp_ple_table *t=calloc(1,sizeof(*t));
    if(!t)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp PLE table owner");
    t->creator=pthread_self();t->fd=-1;t->tensor_index=(uint32_t)g->ple_table.index;
    t->rows=(uint32_t)g->ple_table.info->dimensions[1];t->hidden=z.hidden;
    t->max_rows=z.max_rows;t->row_bytes=(size_t)z.hidden*2u;t->metadata_bytes=z.metadata_bytes;
    atomic_init(&t->lifecycle,0);*out=t;
    s=lie_gguf_tensor_weight_source(file,g->ple_table.index,0,g->ple_table.info->data_bytes,
                                    &t->source,e);
    if(s!=LIE_OK)return s;
    s=lie_weight_source_open_random(&t->source,&t->fd,e);
    if(s!=LIE_OK)return s;
    if(t->fd<0)return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp PLE random SSD descriptor was not opened");
    return LIE_OK;
}

lie_status lie_qwen4exp_ple_table_gather_layout(const lie_qwen4exp_ple_table *t,
    uint32_t count,size_t *output_bytes,size_t *scratch_bytes,lie_error *e) {
    return layout(t,count,output_bytes,scratch_bytes,e);
}

lie_status lie_qwen4exp_ple_table_gather(lie_qwen4exp_ple_table *t,
    const uint32_t *row_ids,uint32_t count,void *output,size_t output_bytes,
    void *scratch,size_t scratch_bytes,const lie_io_batch *io,
    lie_row_read_stats *stats,lie_error *e) {
    if(!t)return fail(e,LIE_INVALID,"Missing Qwen4Exp PLE table owner");
    lie_status s=enter(t,e);if(s!=LIE_OK)return s;
    size_t expected_output,expected_scratch;
    s=layout(t,count,&expected_output,&expected_scratch,e);if(s!=LIE_OK)goto done;
    size_t id_bytes=(size_t)count*sizeof(*row_ids);
    if(output_bytes<expected_output || scratch_bytes<expected_scratch) {
        s=fail(e,LIE_BUFFER_SMALL,"Qwen4Exp PLE row buffers are too small");goto done;
    }
    if(!span(row_ids,id_bytes,_Alignof(uint32_t)) || !span(output,expected_output,2) ||
       !span(scratch,expected_scratch,8) ||
       (stats && !span(stats,sizeof(*stats),_Alignof(lie_row_read_stats))) ||
       overlap(row_ids,id_bytes,output,expected_output) ||
       overlap(row_ids,id_bytes,scratch,expected_scratch) ||
       overlap(output,expected_output,scratch,expected_scratch) ||
       overlap(t,sizeof(*t),row_ids,id_bytes) || overlap(t,sizeof(*t),output,expected_output) ||
       overlap(t,sizeof(*t),scratch,expected_scratch) ||
       (stats && (overlap(t,sizeof(*t),stats,sizeof(*stats)) ||
                  overlap(stats,sizeof(*stats),row_ids,id_bytes) ||
                  overlap(stats,sizeof(*stats),output,expected_output) ||
                  overlap(stats,sizeof(*stats),scratch,expected_scratch)))) {
        s=fail(e,LIE_INVALID,"Invalid or aliased Qwen4Exp PLE row buffers");goto done;
    }
    for(uint32_t i=0;i<count;++i)if(row_ids[i]>=t->rows) {
        s=fail(e,LIE_INVALID,"Qwen4Exp PLE row ID is outside the table");goto done;
    }
    s=lie_weight_source_check(&t->source,e);if(s!=LIE_OK)goto done;
    lie_row_ref *refs=scratch;
    for(uint32_t i=0;i<count;++i)refs[i]=(lie_row_ref){0,row_ids[i]};
    size_t row_widths[3];widths(t,row_widths);
    const lie_row_read_source source={.group=0,.rows=t->rows,.offsets={0,0,0}};
    lie_row_read_stats result={0};
    s=lie_row_read(&source,1,1,row_widths,refs,count,output,output_bytes,
        (unsigned char *)scratch+(size_t)count*sizeof(*refs),
        scratch_bytes-(size_t)count*sizeof(*refs),row_read,t,&result,io,e);
    if(s==LIE_OK)s=lie_weight_source_check(&t->source,e);
    if(s==LIE_OK && stats)*stats=result;
done:
    leave(t);return s;
}

lie_status lie_qwen4exp_ple_table_close(lie_qwen4exp_ple_table **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp PLE table close handle");
    lie_qwen4exp_ple_table *t=*out;if(!t)return LIE_OK;
    if(!pthread_equal(t->creator,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Qwen4Exp PLE table belongs to another creator");
    unsigned expected=0;
    if(!atomic_compare_exchange_strong_explicit(&t->lifecycle,&expected,PLE_TABLE_CLOSING,
        memory_order_acq_rel,memory_order_acquire) && expected!=PLE_TABLE_CLOSING)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE table still has active row readers");
    if(t->fd>=0) {
        int fd=t->fd;t->fd=-1;
        if(close(fd))return fail(e,LIE_BACKEND_FAILED,"Cannot close Qwen4Exp PLE random descriptor");
    }
    free(t);*out=NULL;return LIE_OK;
}
