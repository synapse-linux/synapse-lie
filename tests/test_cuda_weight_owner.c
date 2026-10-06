/* SPDX-License-Identifier: MIT */
/* Deferred-copy runtime fixture, no GPU or CPU numerical inference. */
#include "lie/cuda_qwen_weights.h"
#include "lie/cuda_affine4.h"
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_draft_weights.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
enum { ALLOC,COPY,DRAIN,FREE,DESTROY,EXPAND,CREATE,NCALLS };
static unsigned calls[NCALLS],failure[NCALLS],allocations,streams;static int device;
static size_t reads,fail_read;
struct test_cuda_stream { struct { void *dst;const void *src;size_t bytes; } jobs[2];unsigned count; };
static unsigned max_pending,next_copy_after_expand;
static cudaStream_t active;
static int rejected(unsigned kind) { return ++calls[kind]==failure[kind]; }
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) { if(++reads==fail_read) { errno=EIO;return -1; }return __real_pread(fd,p,n,at); }
cudaError_t cudaGetDevice(int *p) { *p=device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected failure"; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *p,unsigned flags) {
    assert(flags==cudaStreamNonBlocking && !active);if(rejected(CREATE))return cudaErrorUnknown;
    *p=calloc(1,sizeof(**p));assert(*p);active=*p;++streams;return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    assert(s==active);if(rejected(DRAIN))return cudaErrorUnknown;
    for(unsigned i=0;i<s->count;++i) { if(s->jobs[i].src)memcpy(s->jobs[i].dst,s->jobs[i].src,s->jobs[i].bytes);else memset(s->jobs[i].dst,0,s->jobs[i].bytes); }
    s->count=0;return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t s) { assert(s==active && !s->count);if(rejected(DESTROY))return cudaErrorUnknown;free(s);active=NULL;--streams;return cudaSuccess; }
cudaError_t cudaMalloc(void **p,size_t n) { if(rejected(ALLOC))return cudaErrorUnknown;*p=malloc(n);assert(*p);++allocations;return cudaSuccess; }
cudaError_t cudaFree(void *p) { assert(p && active && !active->count);if(rejected(FREE))return cudaErrorUnknown;free(p);--allocations;return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,cudaStream_t stream) {
    assert(stream==active && stream->count<2 && kind==cudaMemcpyHostToDevice);if(rejected(COPY))return cudaErrorUnknown;
    unsigned at=stream->count++;stream->jobs[at].dst=d;stream->jobs[at].src=s;stream->jobs[at].bytes=n;
    if(stream->count>max_pending)max_pending=stream->count;
    return cudaSuccess;
}
lie_status lie_cuda_affine4_expand_enqueue(const lie_cuda_affine4_expand_args *a,lie_error *e) {
    (void)e;assert(a->stream==active && active->count<2);if(rejected(EXPAND))return LIE_BACKEND_FAILED;
    unsigned at=active->count++;active->jobs[at].dst=a->output.data;active->jobs[at].bytes=a->output.bytes;active->jobs[at].src=NULL;
    next_copy_after_expand=calls[COPY]+1;if(active->count>max_pending)max_pending=active->count;return LIE_OK;
}
static void reset(void) { assert(!allocations && !streams && !active);memset(calls,0,sizeof(calls));memset(failure,0,sizeof(failure));fail_read=0;device=0;max_pending=0;next_copy_after_expand=0; }
static lie_error error;
static const lie_cuda_qwen_weight_options budgets={128u*1024u*1024u,32u*1024u*1024u};
static lie_cuda_qwen_weights *create(lie_qwen_model_weights *host) {
    lie_cuda_qwen_weights *w=NULL;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_OK);return w;
}
static void *wrong_thread(void *arg) {
    lie_cuda_qwen_weights *w=arg;lie_cuda_qwen_weight_state state;
    assert(lie_cuda_qwen_weights_snapshot(w,&state,NULL)==LIE_WRONG_OWNER);
    assert(lie_cuda_qwen_weights_pin(w,NULL)==LIE_WRONG_OWNER && lie_cuda_qwen_weights_close(&w,NULL)==LIE_WRONG_OWNER);return NULL;
}
static lie_cuda_memory *shared_memory(void) {
    lie_cuda_memory_options o={.abi_version=LIE_CUDA_MEMORY_ABI,.struct_bytes=sizeof(o),
        .pool={LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),512,512,256u*1024u*1024u},.metadata_budget_bytes=UINT64_MAX};
    uint64_t bytes;assert(lie_cuda_memory_plan(&o,&bytes,&error)==LIE_OK);o.metadata_budget_bytes=bytes;
    lie_cuda_memory *m=NULL;assert(lie_cuda_memory_create(&o,&m,&error)==LIE_OK);return m;
}
static void shared_weights(lie_qwen_model_weights *host) {
    reset();lie_cuda_memory *m=shared_memory();lie_cuda_qwen_weights *w=NULL,*peer=NULL;
    assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&peer,&error)==LIE_OK && calls[CREATE]==1);
    lie_cuda_memory_status memory;assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pins==2);
    assert(lie_cuda_memory_close(&m,&error)==LIE_INVALID && m);
    for(unsigned group=0;group<4;++group)assert(lie_cuda_qwen_weights_load(w,group,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(peer,1,&error)==LIE_OK);
    lie_cuda_qwen_weight_state a,b;
    assert(lie_cuda_qwen_weights_snapshot(w,&a,&error)==LIE_OK && a.ready);
    assert(lie_cuda_qwen_weights_snapshot(peer,&b,&error)==LIE_OK && !b.ready);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pool.requested_bytes==a.device_bytes+b.device_bytes);
    assert(!calls[FREE] && !calls[DESTROY]); /* Temporary loans stay in the global pool. */
    unsigned raw=calls[ALLOC];assert(lie_cuda_qwen_weights_unload(peer,1,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(peer,1,&error)==LIE_OK && calls[ALLOC]==raw);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w && calls[DESTROY]==0);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && memory.pins==1 && memory.pool.requested_bytes==b.device_bytes);
    assert(lie_cuda_qwen_weights_layer(peer,0)==NULL); /* Access still requires its own weight pin. */
    assert(lie_cuda_qwen_weights_pin(peer,&error)==LIE_OK && lie_cuda_qwen_weights_layer(peer,0));
    assert(lie_cuda_qwen_weights_unpin(peer,&error)==LIE_OK && lie_cuda_qwen_weights_close(&peer,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && !memory.pins && !memory.pool.allocated_bytes && memory.pool.reserved_bytes);
    assert(lie_cuda_memory_close(&m,&error)==LIE_OK && calls[DESTROY]==1);reset();
    m=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);
    unsigned before[NCALLS],count[NCALLS];memcpy(before,calls,sizeof(before));
    assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);for(unsigned k=0;k<NCALLS;++k)count[k]=calls[k]-before[k];
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && lie_cuda_memory_close(&m,&error)==LIE_OK);reset();unsigned faults=0;
    const unsigned kinds[]={ALLOC,COPY,DRAIN,EXPAND};
    for(unsigned k=0;k<4;++k)for(unsigned at=1;at<=count[kinds[k]];++at) {
        m=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,m,&w,&error)==LIE_OK);failure[kinds[k]]=calls[kinds[k]]+at;
        assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w && !calls[DESTROY]);
        assert(lie_cuda_memory_snapshot(m,&memory,&error)==LIE_OK && !memory.pins && !memory.pool.allocated_bytes);
        assert(lie_cuda_memory_close(&m,&error)==LIE_OK);reset();++faults;
    }
    printf("Shared weight owner: one queue, cross-owner accounting, retained/reused blocks and %u deferred load faults PASS (HOST STUB ONLY)\n",faults);
}
static void mtp_weights(void) {
    qwen_model_fixture f;qwen_model_fixture_create_mtp(&f);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;
    assert(lie_weight_index_open(f.directory,&idx,&error)==LIE_OK && lie_qwen_model_weights_bind(idx,&f.config,&host,&error)==LIE_OK);
    assert(lie_qwen_model_weights_verify(host,&error)==LIE_OK && lie_qwen_model_weights_groups(host)==5);
    lie_qwen_mtp_weight_view view;assert(lie_qwen_mtp_weights_view(lie_qwen_model_weights_mtp(host),&view,&error)==LIE_OK);
    reset();lie_cuda_qwen_weights *w=create(host);lie_cuda_qwen_weight_state state;
    for(unsigned group=0;group<5;++group)assert(lie_cuda_qwen_weights_load(w,group,&error)==LIE_OK);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(host,&info,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.ready && state.total_groups==5 && state.device_bytes==info.packed_bytes && state.source_bytes==info.payload_bytes);
    assert(!lie_cuda_qwen_weights_mtp(w) && !lie_cuda_qwen_weights_draft(w));assert(lie_cuda_qwen_weights_pin(w,&error)==LIE_OK);
    const lie_cuda_qwen_mtp_weights *m=lie_cuda_qwen_weights_mtp(w);assert(m && m->layer.router.data && m->mixer.up_tiled.words.data);
    const lie_cuda_qwen_draft_weights *draft=lie_cuda_qwen_weights_draft(w);
    const lie_cuda_qwen_global_weights *global=lie_cuda_qwen_weights_global(w);
    assert(draft && global && draft->head.layout.rows==f.config.vocab && draft->ids.bytes==(size_t)f.config.vocab*8);
    assert(draft->head.words.data!=global->head.words.data && draft->head.words.bytes==global->head.words.bytes);
    assert(!memcmp(draft->head.words.data,global->head.words.data,draft->head.words.bytes));
    assert(!memcmp(draft->head.scales.data,global->head.scales.data,draft->head.scales.bytes));
    assert(!memcmp(draft->head.biases.data,global->head.biases.data,draft->head.biases.bytes));
    const unsigned char *idmap=draft->ids.data;
    for(uint32_t i=0;i<f.config.vocab;++i)for(unsigned b=0;b<8;++b)assert(idmap[(size_t)i*8+b]==(b<4?(unsigned char)(i>>(8*b)):0));
    for(unsigned i=0;i<2;++i) {
        assert(m->fc[i].layout.rows==512 && m->fc[i].layout.columns==512 && m->norms[i].bytes==view.norm_bytes[i]);
        const unsigned char *norm=m->norms[i].data;
        for(size_t at=0;at<m->norms[i].bytes;at+=4)assert(norm[at]==0 && norm[at+1]==0 && norm[at+2]==0x80 && norm[at+3]==0x3f);
        assert(m->layer.hc[i].down_tiled.layout.rows==33);
    }
    assert(m->fc[0].words.data!=m->fc[1].words.data && m->norms[0].data!=m->norms[1].data);
    assert(lie_cuda_qwen_weights_unload(w,4,&error)==LIE_INVALID && lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID && w);
    assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK && lie_cuda_qwen_weights_unload(w,4,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && !state.ready && state.loaded_groups==4);
    assert(!lie_cuda_qwen_weights_draft(w));
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK && lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();

    /* Original ordered CUDA queues can hold expansion then the next mixer
     * upload before a drain. Preserve that legal overlap, including failure
     * while expansion is still pending, rather than adding a production wait. */
    w=create(host);assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK && max_pending==2);
    unsigned after_expand=next_copy_after_expand;assert(after_expand>1);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    w=create(host);failure[COPY]=after_expand;
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED && active->count==1);
    memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();

    const unsigned kinds[]={ALLOC,COPY,DRAIN,EXPAND};
    for(unsigned i=0;i<4;++i) {
        w=create(host);failure[kinds[i]]=i==0?2:i==1 || i==2?3:1;
        assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.failed && !state.loaded_groups && !state.source_bytes);
        assert(!lie_cuda_qwen_weights_mtp(w) && !lie_cuda_qwen_weights_draft(w));memset(failure,0,sizeof(failure));
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();
    }
    w=create(host);fail_read=reads+3;assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);fail_read=0;
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    /* Both new upload/drain frontiers retain unpublished partial groups. */
    for(unsigned kind=COPY;kind<=DRAIN;++kind)for(unsigned at=1;at<=2;++at) {
        w=create(host);failure[kind]=at;assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&state,&error)==LIE_OK && state.failed && !state.loaded_groups && !state.source_bytes);
        assert(!lie_cuda_qwen_weights_draft(w));memset(failure,0,sizeof(failure));
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    w=create(host);assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK);failure[FREE]=calls[FREE]+1;
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w);memset(failure,0,sizeof(failure));
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();

    lie_cuda_memory *memory=shared_memory();assert(lie_cuda_qwen_weights_create_shared(host,&budgets,memory,&w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_load(w,4,&error)==LIE_OK);lie_cuda_memory_status status;
    lie_qwen_model_weight_group group;assert(lie_qwen_model_weights_group(host,4,&group,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(memory,&status,&error)==LIE_OK && status.pool.requested_bytes==group.packed_bytes);
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);
    assert(lie_cuda_memory_snapshot(memory,&status,&error)==LIE_OK && !status.pins && !status.pool.allocated_bytes);
    assert(lie_cuda_memory_close(&memory,&error)==LIE_OK);reset();
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    puts("Complete MTP/default-draft loader: private/shared queue, exact bytes/ID map, norms, pins, reload and eleven failure/retirement controls PASS (HOST STUB ONLY)");
}
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;
    assert(lie_weight_index_open(f.directory,&idx,&error)==LIE_OK && lie_qwen_model_weights_bind(idx,&f.config,&host,&error)==LIE_OK);
    lie_cuda_qwen_weights *w=NULL;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_INVALID && !w && !streams);
    assert(lie_qwen_model_weights_verify(host,&error)==LIE_OK);reset();w=create(host);
    lie_qwen_model_weight_info info;assert(lie_qwen_model_weights_info(host,&info,&error)==LIE_OK);lie_cuda_qwen_weight_state st;
    for(unsigned group=0;group<4;++group) { lie_status s=lie_cuda_qwen_weights_load(w,group,&error);if(s!=LIE_OK)fprintf(stderr,"%s\n",error.message);assert(s==LIE_OK); }
    assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && st.ready && st.loaded_groups==4 && st.device_bytes==info.packed_bytes && st.source_bytes==info.payload_bytes && st.peak_staging_bytes==info.staging_bytes);
    assert(!lie_cuda_qwen_weights_global(w));assert(lie_cuda_qwen_weights_pin(w,&error)==LIE_OK && lie_cuda_qwen_weights_pin(w,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_global(w) && lie_cuda_qwen_weights_layer(w,0) && lie_cuda_qwen_weights_layer(w,1) && lie_cuda_qwen_weights_ple(w,0));
    const lie_cuda_qwen_hc_weights *mix=&lie_cuda_qwen_weights_global(w)->mixer;
    assert(mix->down_tiled.words.data && mix->up_tiled.words.data);
    assert(mix->down_tiled.words.data!=mix->down.words.data && mix->up_tiled.words.data!=mix->up.words.data);
    assert(mix->up_tiled.layout.columns==mix->up.layout.columns && mix->up_tiled.layout.rows==mix->up.layout.rows);
    assert(mix->down_tiled.layout.padded_rows==64 && mix->down.layout.padded_rows==128);
    for(unsigned layer=0;layer<2;++layer)for(unsigned h=0;h<2;++h) {
        const lie_cuda_qwen_hc_weights *pair=&lie_cuda_qwen_weights_layer(w,layer)->hc[h];
        assert(pair->down_tiled.words.data && pair->up_tiled.words.data);
        assert(pair->down_tiled.words.data!=pair->down.words.data && pair->up_tiled.words.data!=pair->up.words.data);
        assert(pair->down_tiled.scales.bytes==pair->down_tiled.biases.bytes);
    }
    assert(!lie_cuda_qwen_weights_layer(w,2) && !lie_cuda_qwen_weights_ple(w,1));
    assert(lie_cuda_qwen_weights_load(w,0,&error)==LIE_INVALID && lie_cuda_qwen_weights_unload(w,0,&error)==LIE_INVALID && lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID);
    assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK);assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID);assert(lie_cuda_qwen_weights_unpin(w,&error)==LIE_OK);
    pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_thread,w));assert(!pthread_join(thread,NULL));device=1;
    assert(!lie_cuda_qwen_weights_global(w) && lie_cuda_qwen_weights_close(&w,&error)==LIE_WRONG_OWNER);device=0;
    for(unsigned group=0;group<4;++group)assert(lie_cuda_qwen_weights_unload(w,group,&error)==LIE_OK);
    assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && !st.device_bytes && !st.ready && !st.loaded_groups);
    assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK && lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();
    /* Both budgets refuse before source access or device allocation. */
    for(unsigned k=0;k<2;++k) {
        lie_cuda_qwen_weight_options small=budgets;if(k)small.staging_budget_bytes=1;else small.device_budget_bytes=1;
        assert(lie_cuda_qwen_weights_create(host,&small,&w,&error)==LIE_OK);size_t before=reads;
        assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_RESOURCE_LIMIT && reads==before && !allocations);
        assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && !st.failed && !st.peak_staging_bytes && !st.device_bytes);
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    }
    /* Determine actual call counts, then interrupt every boundary of a decoder
     * load, including the delayed shared-gate kernel and temporary free. */
    w=create(host);assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);unsigned counts[NCALLS];memcpy(counts,calls,sizeof(counts));
    assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();unsigned cases=0;
    for(unsigned kind=ALLOC;kind<=EXPAND;++kind)for(unsigned at=1;at<=counts[kind];++at) {
        w=create(host);failure[kind]=at;assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_weights_snapshot(w,&st,&error)==LIE_OK && st.failed && !st.ready && !st.loaded_groups && !st.source_bytes);
        assert(!lie_cuda_qwen_weights_layer(w,0) && lie_cuda_qwen_weights_load(w,1,&error)==LIE_BACKEND_FAILED);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();++cases;
    }
    for(unsigned kind=DRAIN;kind<=DESTROY;++kind) { /* close retains retryable retirement handle */
        if(kind==COPY)continue;
        w=create(host);assert(lie_cuda_qwen_weights_load(w,1,&error)==LIE_OK);failure[kind]=calls[kind]+1;
        assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_BACKEND_FAILED && w);
        memset(failure,0,sizeof(failure));assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK && !w);reset();++cases;
    }
    w=create(host);fail_read=reads+2;assert(lie_cuda_qwen_weights_load(w,0,&error)==LIE_BACKEND_FAILED);fail_read=0;assert(lie_cuda_qwen_weights_close(&w,&error)==LIE_OK);reset();
    failure[CREATE]=1;assert(lie_cuda_qwen_weights_create(host,&budgets,&w,&error)==LIE_BACKEND_FAILED && !w);reset();
    shared_weights(host);
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    mtp_weights();
    printf("Weight owner deferred transfers, pins, budgets and %u runtime failure boundaries: PASS (CPU STUB ONLY)\n",cases);return 0;
}
