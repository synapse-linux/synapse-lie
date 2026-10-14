/* SPDX-License-Identifier: MIT */
/* Ownership stubs only: no CPU implementation of model numerics. */
#include "lie/cuda_qwen_session.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>
enum { GET=1,HEAP,PIN,GCREATE,SCREATE,BORROW,CCREATE,ALLOC,BEGIN,GBEGIN,HOLD,GSTEP,CARM,COBS,GLOGITS,COPY,RELEASE,GRETIRE,RESOLVE,DRAIN,CCLOSE,GCLOSE,SCLOSE,FREE,UNPIN };
unsigned session_test_fault,session_test_skip,session_test_resources,session_test_heads,session_test_copies,session_test_arms;int session_test_device;
unsigned session_test_weight_creates,session_test_weight_loads,session_test_state_creates;
unsigned session_test_queue_creates,session_test_queue_destroys,session_test_shared_graphs;
unsigned session_test_live_queries,session_test_live_query_states[512];
unsigned session_test_cache_checks,session_test_cache_grows,session_test_cache_needed[8192];
static int reject(unsigned k) { if(session_test_fault!=k)return 0;if(session_test_skip) { --session_test_skip;return 0; }session_test_fault=0;return 1; }
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { return reject(HEAP)?NULL:__real_calloc(n,m); }
struct lie_cuda_qwen_weights { const lie_qwen_model_weights *host;unsigned pins;lie_cuda_memory *memory; };
struct lie_cuda_qwen_state {
    lie_qwen_mlx_config c;lie_cuda_qwen_state_status status;int32_t tokens[33],history[7];
    void *dst;const void *src;size_t bytes;unsigned done;
    const unsigned char *ple;size_t ple_bytes;unsigned char ple_first,ple_last;
    unsigned original,mode,cache_capacity,logical_capacity,cache_limit,dynamic;uint64_t cache_version;
    lie_cuda_memory *memory;void *stream;
};
struct lie_cuda_qwen_graph { lie_cuda_qwen_weights *weights;lie_cuda_qwen_state *state;unsigned step,head,original,cache_capacity,dynamic;uint16_t logits[129];lie_cuda_memory *memory;void *stream; };
typedef struct { void *dst;const void *src;size_t bytes;lie_cuda_qwen_state *marker; } shared_command;
typedef struct shared_queue { shared_command commands[256];uint64_t issued,completed;struct shared_queue *next; } shared_queue;
typedef struct { shared_queue *queue;uint64_t target; } shared_event;
static shared_queue *queues;
struct lie_cuda_completion { lie_cuda_qwen_state *state;lie_cuda_completion_state status;lie_wake *wake;unsigned polls;shared_queue *queue;uint64_t target; };
static shared_queue *queue(void *stream) { for(shared_queue *q=queues;q;q=q->next)if(q==stream)return q;return NULL; }
static void complete_queue(shared_queue *,uint64_t);
static void submit(shared_queue *q,shared_command c) { assert(q && q->issued-q->completed<256);q->commands[q->issued++%256]=c; }
static void *allocate(size_t n) { void *p=__real_calloc(1,n);assert(p);++session_test_resources;return p; }
static void destroy(void *p) { assert(p && session_test_resources);free(p);--session_test_resources; }
cudaError_t cudaGetDevice(int *out) { if(reject(GET))return cudaErrorUnknown;*out=session_test_device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected session runtime failure"; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t *free_bytes,size_t *total) { assert(session_test_live_queries<512);session_test_live_query_states[session_test_live_queries++]=session_test_state_creates;*free_bytes=*total=(size_t)128u*1073741824u;return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int *out,int attr,int index) { assert(attr==cudaDevAttrIntegrated && index==0);*out=0;return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *out,unsigned flags) {
    assert(flags==cudaStreamNonBlocking);shared_queue *q=allocate(sizeof(*q));q->next=queues;queues=q;*out=q;++session_test_queue_creates;return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    shared_queue **at=&queues;while(*at && *at!=stream)at=&(*at)->next;assert(*at && (*at)->issued==(*at)->completed);
    shared_queue *q=*at;*at=q->next;destroy(q);++session_test_queue_destroys;return cudaSuccess;
}
cudaError_t cudaMallocHost(void **p,size_t n) { if(reject(ALLOC))return cudaErrorUnknown;*p=allocate(n);return cudaSuccess; }
cudaError_t cudaFreeHost(void *p) { if(reject(FREE))return cudaErrorUnknown;destroy(p);return cudaSuccess; }
cudaError_t cudaMalloc(void **p,size_t n) { if(reject(ALLOC))return cudaErrorUnknown;*p=aligned_alloc(256,(n+255u)&~(size_t)255u);assert(*p);memset(*p,0,n);++session_test_resources;return cudaSuccess; }
cudaError_t cudaFree(void *p) { if(reject(FREE))return cudaErrorUnknown;for(shared_queue *q=queues;q;q=q->next)complete_queue(q,q->issued);destroy(p);return cudaSuccess; }
/* CPU ownership fixture only. Uses the existing host sampler on fake logits;
 * never forwards a model or qualifies CUDA numerics/performance. */
lie_status lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *a,lie_error *e) {
    if(reject(26))return LIE_BACKEND_FAILED;
    lie_cuda_sampling_sizes z;lie_status r=lie_cuda_sampling_validate(a,&z,e);if(r!=LIE_OK)return r;
    if(reject(27)) { *(lie_cuda_sampling_result*)a->output.data=(lie_cuda_sampling_result){-1,1};return LIE_OK; }
    lie_sampler *s=NULL;size_t n;assert(lie_sampler_plan(a->vocab,&a->sampling,&n,e)==LIE_OK);
    r=lie_sampler_create(a->vocab,&a->sampling,n,&s,e);if(r!=LIE_OK)return r;
    lie_cuda_sampling_result *out=a->output.data;int32_t token=-1;
    r=lie_sampler_bf16(s,a->logits.data,a->vocab,a->position,&token,e);lie_sampler_destroy(&s);
    *out=(lie_cuda_sampling_result){r==LIE_OK?token:-1,r==LIE_OK?0u:1u};return LIE_OK;
}
static void complete(lie_cuda_qwen_state *s) { if(s->ple_bytes) { assert(s->ple[0]==s->ple_first && s->ple[s->ple_bytes-1]==s->ple_last);s->ple_bytes=0; }if(s->bytes)memcpy(s->dst,s->src,s->bytes);s->bytes=0;s->done=1; }
static void complete_queue(shared_queue *q,uint64_t target) {
    assert(target<=q->issued);
    while(q->completed<target) { shared_command *c=&q->commands[q->completed++%256];if(c->marker)complete(c->marker);else if(c->bytes)memcpy(c->dst,c->src,c->bytes); }
}
cudaError_t cudaMemcpyAsync(void *d,const void *p,size_t n,int kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyDeviceToHost);if(reject(COPY))return cudaErrorUnknown;shared_queue *q=queue(stream);
    if(q)submit(q,(shared_command){d,p,n,NULL});
    else { lie_cuda_qwen_state *s=stream;assert(!s->bytes);s->dst=d;s->src=p;s->bytes=n;s->done=0; }
    if(n==129*2)++session_test_copies;
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t p) { if(reject(DRAIN))return cudaErrorUnknown;shared_queue *q=queue(p);if(q)complete_queue(q,q->issued);else complete(p);return cudaSuccess; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    assert(mode && *mode==cudaStreamCaptureModeRelaxed);return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {
    assert(out && flags==cudaEventDisableTiming);*out=allocate(sizeof(shared_event));return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {
    shared_event *e=event;shared_queue *q=queue(stream);assert(e && q);e->queue=q;e->target=q->issued;return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t event) {
    shared_event *e=event;assert(e && e->queue);return e->queue->completed>=e->target?cudaSuccess:cudaErrorNotReady;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    shared_event *e=event;assert(e && e->queue);complete_queue(e->queue,e->target);return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) { assert(event);destroy(event);return cudaSuccess; }
lie_status lie_cuda_qwen_weights_create(const lie_qwen_model_weights *h,const lie_cuda_qwen_weight_options *o,lie_cuda_qwen_weights **out,lie_error *e) { (void)o;(void)e;++session_test_weight_creates;*out=allocate(sizeof(**out));(*out)->host=h;return LIE_OK; }
lie_status lie_cuda_qwen_weights_create_shared(const lie_qwen_model_weights *h,const lie_cuda_qwen_weight_options *o,lie_cuda_memory *m,lie_cuda_qwen_weights **out,lie_error *e) {
    void *stream=NULL;lie_status r=lie_cuda_memory_pin(m,&stream,e);if(r!=LIE_OK)return r;
    assert(queue(stream));r=lie_cuda_qwen_weights_create(h,o,out,e);assert(r==LIE_OK);(*out)->memory=m;return r;
}
lie_status lie_cuda_qwen_weights_load(lie_cuda_qwen_weights *w,uint32_t i,lie_error *e) { (void)w;(void)i;(void)e;++session_test_weight_loads;return LIE_OK; }
/* Link/control fixture only. Actual original-order loading is exercised by
 * test-cuda-weight-owner with the real C loading body and deferred copies. */
lie_status lie_cuda_qwen_weights_load_text(lie_cuda_qwen_weights *w,const lie_cuda_qwen_weight_load_control *c,lie_error *e) {
    const lie_qwen_mlx_config *config=lie_qwen_model_weights_config(w->host);lie_status r;
#define STUB_BEFORE(phase,ordinal) do {if(c && c->before) {r=c->before(c->context,phase,ordinal,e);if(r!=LIE_OK)return r;}} while(0)
    STUB_BEFORE(LIE_QW_LOAD_EMBEDDING,0);r=lie_cuda_qwen_weights_load(w,0,e);if(r!=LIE_OK)return r;
    uint32_t ple=0;
    for(uint32_t i=0;i<config->layers;++i) {
        STUB_BEFORE(LIE_QW_LOAD_DECODER,i);r=lie_cuda_qwen_weights_load(w,i+1,e);if(r!=LIE_OK)return r;
        if(ple<config->ple_count && config->ple_layers[ple]==i) {
            STUB_BEFORE(LIE_QW_LOAD_PLE,ple);r=lie_cuda_qwen_weights_load(w,1+config->layers+ple,e);if(r!=LIE_OK)return r;++ple;
        }
    }
    STUB_BEFORE(LIE_QW_LOAD_MIXER,0);STUB_BEFORE(LIE_QW_LOAD_HEAD,0);
    if(config->mtp_layers) {STUB_BEFORE(LIE_QW_LOAD_MTP,0);r=lie_cuda_qwen_weights_load(w,lie_qwen_model_weights_groups(w->host)-1,e);if(r!=LIE_OK)return r;}
#undef STUB_BEFORE
    return LIE_OK;
}
lie_status lie_cuda_qwen_weights_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_state *out,lie_error *e) { (void)e;*out=(lie_cuda_qwen_weight_state){.ready=1,.pins=w->pins};return LIE_OK; }
/* Phase/link control only; does not emulate original reader allocations/I/O. */
lie_status lie_cuda_qwen_weights_load_text_direct(lie_cuda_qwen_weights *w,const lie_cuda_qwen_weight_load_control *c,uint64_t budget,lie_error *e) {
    lie_cuda_qwen_weight_reader_sizes p;lie_status r=lie_cuda_qwen_weights_reader_plan(w->host,&p,e);if(r!=LIE_OK)return r;
    return budget<p.total_bytes?LIE_RESOURCE_LIMIT:lie_cuda_qwen_weights_load_text(w,c,e);
}
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) { return w->host; }
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *w,lie_error *e) { (void)e;if(reject(PIN))return LIE_BACKEND_FAILED;++w->pins;return LIE_OK; }
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *w,lie_error *e) { (void)e;if(reject(UNPIN))return LIE_BACKEND_FAILED;assert(w->pins);--w->pins;return LIE_OK; }
lie_status lie_cuda_qwen_weights_close(lie_cuda_qwen_weights **w,lie_error *e) { assert(!(*w)->pins);if((*w)->memory) { lie_status r=lie_cuda_memory_unpin((*w)->memory,e);if(r!=LIE_OK)return r; }destroy(*w);*w=NULL;return LIE_OK; }
lie_status lie_cuda_qwen_state_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_cuda_qwen_state **out,lie_error *e) { (void)o;(void)e;if(reject(SCREATE))return LIE_BACKEND_FAILED;++session_test_state_creates;*out=allocate(sizeof(**out));(*out)->c=*c;(*out)->logical_capacity=(*out)->cache_capacity=o->capacity;for(unsigned i=0;i<c->ngram_size-1;++i)(*out)->history[i]=(int32_t)c->ple_eos;return LIE_OK; }
lie_status lie_cuda_qwen_cycle_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_cuda_qwen_state **out,lie_error *e) {lie_status r=lie_cuda_qwen_state_create(c,o,out,e);if(r==LIE_OK)(*out)->original=1;return r;}
lie_status lie_cuda_qwen_cycle_create_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) {
    lie_cuda_qwen_state_sizes z;assert(lie_cuda_qwen_cycle_plan_reserved(c,o,reserve,&z,e)==LIE_OK);
    assert(o->device_budget_bytes==z.device_bytes && o->pinned_budget_bytes==z.pinned_bytes);
    lie_status r=lie_cuda_qwen_cycle_create(c,o,out,e);if(r==LIE_OK)(*out)->cache_capacity=o->capacity+reserve;return r;
}
lie_status lie_cuda_qwen_cycle_create_dynamic_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) {
    lie_cuda_qwen_state_sizes z;assert(lie_cuda_qwen_cycle_plan_dynamic_reserved(c,o,reserve,&z,e)==LIE_OK);
    assert(o->device_budget_bytes==z.device_bytes && o->pinned_budget_bytes==z.pinned_bytes);
    lie_status r=lie_cuda_qwen_cycle_create(c,o,out,e);
    if(r==LIE_OK) { (*out)->dynamic=1;(*out)->cache_limit=o->capacity+reserve;(*out)->cache_capacity=(*out)->cache_limit<256?(*out)->cache_limit:256; }
    return r;
}
lie_status lie_cuda_qwen_cycle_create_dynamic_shared_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_memory *m,lie_cuda_qwen_state **out,lie_error *e) {
    lie_status r=lie_cuda_qwen_cycle_create_dynamic_reserved(c,o,reserve,out,e);if(r!=LIE_OK)return r;
    r=lie_cuda_memory_pin(m,&(*out)->stream,e);if(r==LIE_OK) { (*out)->memory=m;assert(queue((*out)->stream)); }return r;
}
lie_status lie_cuda_qwen_state_cache_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_cache_status *out,lie_error *e) {
    (void)e;if(!s || !out)return LIE_INVALID;
    *out=(lie_cuda_qwen_cache_status){.capacity=s->cache_capacity,.limit=s->dynamic?s->cache_limit:s->cache_capacity,.version=s->cache_version};return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *s,uint32_t needed,lie_error *e) {
    (void)e;assert(s->dynamic && s->status.phase==LIE_QWEN_STATE_IDLE && !s->status.holds && needed<=s->cache_limit);
    assert(session_test_cache_checks<8192);session_test_cache_needed[session_test_cache_checks++]=needed;
    if(reject(28)) { s->status.phase=LIE_QWEN_STATE_FAILED;return LIE_BACKEND_FAILED; }
    if(needed>s->cache_capacity) { uint32_t capacity=(needed+8191)/8192*8192;s->cache_capacity=capacity<s->cache_limit?capacity:s->cache_limit;++s->cache_version;++session_test_cache_grows; }
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_state_status *out,lie_error *e) { (void)e;*out=s->status;return LIE_OK; }
lie_status lie_cuda_qwen_state_recycle(lie_cuda_qwen_state *s,lie_error *e) {
    (void)e;if(!s->dynamic || s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds)return LIE_INVALID;
    if(reject(29)) { s->status.phase=LIE_QWEN_STATE_FAILED;return LIE_BACKEND_FAILED; }
    uint64_t generation=s->status.generation;
    s->status=(lie_cuda_qwen_state_status){.generation=generation,.phase=LIE_QWEN_STATE_IDLE};
    for(uint32_t i=0;i<s->c.ngram_size-1;++i)s->history[i]=(int32_t)s->c.ple_eos;
    if(s->cache_capacity>256) { s->cache_capacity=s->cache_limit<256?s->cache_limit:256;++s->cache_version; }
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,lie_cuda_qwen_state_view *out,lie_error *e) { (void)e;if(reject(BORROW))return LIE_BACKEND_FAILED;*out=(lie_cuda_qwen_state_view){.stream=s->memory?s->stream:s,.tokens=s->tokens,.history=s->history,.rows=s->status.rows,.current=s->status.current};return LIE_OK; }
lie_status lie_cuda_qwen_state_hold(lie_cuda_qwen_state *s,lie_error *e) { (void)e;if(reject(HOLD))return LIE_BACKEND_FAILED;++s->status.holds;return LIE_OK; }
lie_status lie_cuda_qwen_state_release(lie_cuda_qwen_state *s,lie_error *e) { (void)e;if(reject(RELEASE))return LIE_BACKEND_FAILED;assert(s->status.holds);--s->status.holds;return LIE_OK; }
lie_status lie_cuda_qwen_state_begin(lie_cuda_qwen_state *s,const int32_t *ids,uint32_t rows,lie_cuda_qwen_state_ticket *t,lie_error *e) { (void)e;if(reject(BEGIN))return LIE_BACKEND_FAILED;assert(s->status.phase==LIE_QWEN_STATE_IDLE && !s->status.holds && s->status.position<=s->logical_capacity && rows<=s->logical_capacity-s->status.position);if(s->dynamic)assert(s->status.position<=s->cache_capacity && rows<=s->cache_capacity-s->status.position);memcpy(s->tokens,ids,rows*4);s->status.phase=LIE_QWEN_STATE_ACTIVE;s->status.rows=rows;s->status.cancelled=0;++s->status.generation;*t=(lie_cuda_qwen_state_ticket){s,s->status.generation};return LIE_OK; }
lie_status lie_cuda_qwen_state_cancel(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_error *e) { (void)t;(void)e;s->status.cancelled=1;return LIE_OK; }
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_span status,lie_error *e) { (void)t;(void)e;s->status.phase=LIE_QWEN_STATE_SEALED;s->done=0;if(!status.data)s->status.cancelled=1;if(s->memory)submit(queue(s->stream),(shared_command){.marker=s});return LIE_OK; }
/* Raw accepted history only, matching the real state owner; no model math. */
static void accept_history(lie_cuda_qwen_state *s) {
    if(!s->c.ple_count)return;
    uint32_t n=s->c.ngram_size-1;int32_t next[7];
    for(uint32_t i=0;i<n;++i) { uint32_t at=s->status.rows+i;next[i]=at<n?s->history[at]:s->tokens[at-n]; }
    memcpy(s->history,next,n*4);
}
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t *done,lie_error *e) {
    (void)t;(void)e;*done=s->done;if(!*done)return LIE_OK;
    if(s->status.phase==LIE_QWEN_STATE_COMMITTING){accept_history(s);s->status.position+=s->status.rows;s->status.current^=1;s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;}
    else s->status.phase=LIE_QWEN_STATE_READY;
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t a,lie_error *e) {
    (void)t;(void)e;if(reject(RESOLVE))return LIE_BACKEND_FAILED;assert(s->status.phase==LIE_QWEN_STATE_READY && !s->status.holds);
    if(a){assert(!s->status.cancelled);if(s->original && !s->mode){s->status.phase=LIE_QWEN_STATE_COMMITTING;s->done=0;if(s->memory)submit(queue(s->stream),(shared_command){.marker=s});return LIE_OK;}accept_history(s);s->status.position+=s->status.rows;s->status.current^=1;}
    s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_state_close(lie_cuda_qwen_state **s,lie_error *e) { if(!*s)return LIE_OK;if(reject(SCLOSE))return LIE_BACKEND_FAILED;assert(!(*s)->status.holds && ((*s)->status.phase==LIE_QWEN_STATE_IDLE || ((*s)->dynamic && (*s)->status.phase==LIE_QWEN_STATE_FAILED)));if((*s)->memory) { lie_status r=lie_cuda_memory_unpin((*s)->memory,e);if(r!=LIE_OK)return r; }destroy(*s);*s=NULL;return LIE_OK; }
size_t lie_cuda_qwen_graph_storage(void) { return sizeof(lie_cuda_qwen_graph); }
lie_status lie_cuda_qwen_graph_create(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph **out,lie_error *e) { assert(o->logits_rows==1);(void)e;if(reject(GCREATE))return LIE_BACKEND_FAILED;*out=allocate(sizeof(**out));(*out)->weights=w;(*out)->cache_capacity=o->capacity;++w->pins;for(unsigned i=0;i<129;++i)(*out)->logits[i]=0x3f80;return LIE_OK; }
lie_status lie_cuda_qwen_graph_multi_create(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint64_t pin,lie_cuda_qwen_graph **out,lie_error *e) {
    lie_cuda_qwen_graph_multi_sizes z;assert(lie_cuda_qwen_graph_multi_plan(w->host,o,&z,e)==LIE_OK && pin==z.pinned_bytes && o->device_budget_bytes==z.graph.device_bytes);
    lie_status r=lie_cuda_qwen_graph_create(w,o,out,e);if(r==LIE_OK)(*out)->original=1;return r;
}
lie_status lie_cuda_qwen_graph_multi_create_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pin,lie_cuda_qwen_graph **out,lie_error *e) {
    lie_cuda_qwen_graph_multi_sizes z;assert(lie_cuda_qwen_graph_multi_plan_reserved(w->host,o,reserve,&z,e)==LIE_OK && pin==z.pinned_bytes && o->device_budget_bytes==z.graph.device_bytes);
    lie_status r=lie_cuda_qwen_graph_create(w,o,out,e);if(r==LIE_OK){(*out)->original=1;(*out)->cache_capacity=o->capacity+reserve;}return r;
}
lie_status lie_cuda_qwen_graph_multi_storage_create_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pin,lie_cuda_qwen_graph **out,lie_error *e) {
    lie_cuda_qwen_graph_multi_sizes z;assert(lie_cuda_qwen_graph_multi_storage_plan_reserved(w->host,o,reserve,&z,e)==LIE_OK && pin==z.pinned_bytes && o->device_budget_bytes==z.graph.device_bytes);
    lie_status r=lie_cuda_qwen_graph_create(w,o,out,e);if(r==LIE_OK) { (*out)->original=1;(*out)->dynamic=1;(*out)->cache_capacity=o->capacity+reserve; }return r;
}
lie_status lie_cuda_qwen_graph_multi_storage_create_shared_reserved(lie_cuda_qwen_weights *w,const lie_cuda_qwen_graph_options *o,uint32_t reserve,uint64_t pin,lie_cuda_memory *m,lie_cuda_qwen_graph **out,lie_error *e) {
    lie_status r=lie_cuda_qwen_graph_multi_storage_create_reserved(w,o,reserve,pin,out,e);if(r!=LIE_OK)return r;
    r=lie_cuda_memory_pin(m,&(*out)->stream,e);if(r==LIE_OK){(*out)->memory=m;++session_test_shared_graphs;}return r;
}
lie_status lie_cuda_qwen_graph_begin(lie_cuda_qwen_graph *g,lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t m,uint32_t last,lie_error *e) { (void)t;(void)e;assert(g->original==s->original && g->dynamic==s->dynamic && (last==LIE_QWEN_HEAD_LAST || (last==LIE_QWEN_HEAD_NONE && m==1)));assert(g->dynamic?(g->cache_capacity==s->cache_limit && s->cache_capacity<=g->cache_capacity && s->status.position+s->status.rows<=s->cache_capacity):g->cache_capacity==s->cache_capacity);if(reject(GBEGIN))return LIE_BACKEND_FAILED;s->mode=m;g->state=s;g->step=0;g->head=last;++s->status.holds;return LIE_OK; }
lie_status lie_cuda_qwen_graph_step(lie_cuda_qwen_graph *g,const void *p,size_t n,lie_cuda_qwen_graph_next *out,lie_error *e) {
    if(reject(GSTEP))return LIE_BACKEND_FAILED;
    *out=(lie_cuda_qwen_graph_next){.progress=LIE_QWEN_GRAPH_MORE};
    if(g->step==1 && !p) {
        lie_affine4_layout l;size_t scratch;const lie_qwen_ple_weights *w=lie_qwen_model_weights_ple(g->weights->host,0);lie_qwen_ngram_info ni;
        assert(lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(w),&ni,e)==LIE_OK);assert(lie_qwen_ple_weights_gather_layout(w,g->state->status.rows*ni.heads,&l,&scratch,e)==LIE_OK);
        out->progress=LIE_QWEN_GRAPH_PLE;out->ple_bytes=l.bytes;return LIE_OK;
    }
    if(g->step==1) { assert(p && n);g->state->ple=p;g->state->ple_bytes=n;g->state->ple_first=((const unsigned char*)p)[0];g->state->ple_last=((const unsigned char*)p)[n-1]; }
    if(++g->step==5) { if(g->head!=LIE_QWEN_HEAD_NONE)++session_test_heads;lie_cuda_qwen_state_seal(g->state,(lie_cuda_qwen_state_ticket){0},(lie_cuda_span){g->logits,4},e);out->progress=LIE_QWEN_GRAPH_SEALED; }
    return LIE_OK;
}
lie_status lie_cuda_qwen_graph_abort(lie_cuda_qwen_graph *g,lie_error *e) { return lie_cuda_qwen_state_seal(g->state,(lie_cuda_qwen_state_ticket){0},(lie_cuda_span){0},e); }
lie_status lie_cuda_qwen_graph_logits(lie_cuda_qwen_graph *g,lie_cuda_span *out,uint32_t *rows,lie_error *e) { (void)e;if(reject(GLOGITS))return LIE_BACKEND_FAILED;assert(g->state->status.phase==LIE_QWEN_STATE_READY && g->head!=LIE_QWEN_HEAD_NONE);*out=(lie_cuda_span){g->logits,sizeof(g->logits)};*rows=1;return LIE_OK; }
lie_status lie_cuda_qwen_graph_retire(lie_cuda_qwen_graph *g,lie_error *e) { (void)e;if(reject(GRETIRE))return LIE_BACKEND_FAILED;assert(g->state->status.phase==LIE_QWEN_STATE_READY && g->state->status.holds);--g->state->status.holds;g->state=NULL;return LIE_OK; }
lie_status lie_cuda_qwen_graph_close(lie_cuda_qwen_graph **g,lie_error *e) { if(!*g)return LIE_OK;if(reject(GCLOSE))return LIE_BACKEND_FAILED;assert(!(*g)->state && (*g)->weights->pins);if((*g)->memory) { lie_status r=lie_cuda_memory_unpin((*g)->memory,e);if(r!=LIE_OK)return r; }--(*g)->weights->pins;destroy(*g);*g=NULL;return LIE_OK; }
size_t lie_cuda_completion_storage(void) { return sizeof(lie_cuda_completion)+lie_wake_storage(); }
lie_status lie_cuda_completion_create(void *stream,const lie_wake_options *o,lie_cuda_completion **out,lie_error *e) { if(reject(CCREATE))return LIE_BACKEND_FAILED;*out=allocate(sizeof(**out));(*out)->queue=queue(stream);if(!(*out)->queue)(*out)->state=stream;return lie_wake_create(o,&(*out)->wake,e); }
lie_status lie_cuda_completion_arm(lie_cuda_completion *c,lie_cuda_completion_ticket *t,lie_error *e) { (void)e;if(reject(CARM))return LIE_BACKEND_FAILED;assert(c->status.phase==LIE_CUDA_COMPLETION_IDLE);c->status.phase=LIE_CUDA_COMPLETION_ARMED;++c->status.generation;c->polls=0;if(c->queue)c->target=c->queue->issued;++session_test_arms;*t=(lie_cuda_completion_ticket){c,c->status.generation};lie_wake_signal(c->wake);return LIE_OK; }
int lie_cuda_completion_fd(const lie_cuda_completion *c,unsigned kind) { return c?lie_wake_fd(c->wake,kind):-1; }
lie_status lie_cuda_completion_observe(lie_cuda_completion *c,lie_cuda_completion_ticket t,uint32_t *done,lie_error *e) { (void)t;if(reject(COBS)) { c->status.phase=LIE_CUDA_COMPLETION_FAILED;return LIE_BACKEND_FAILED; }lie_wake_events ev;assert(lie_wake_drain(c->wake,&ev,e)==LIE_OK);*done=++c->polls>1 || (c->queue?c->queue->completed>=c->target:c->state->done);if(*done) { if(c->queue)complete_queue(c->queue,c->target);else complete(c->state);c->status.phase=LIE_CUDA_COMPLETION_READY; }else lie_wake_signal(c->wake);return LIE_OK; }
lie_status lie_cuda_completion_retire(lie_cuda_completion *c,lie_cuda_completion_ticket t,lie_error *e) { (void)t;(void)e;assert(c->status.phase==LIE_CUDA_COMPLETION_READY);c->status.phase=LIE_CUDA_COMPLETION_IDLE;return LIE_OK; }
lie_status lie_cuda_completion_snapshot(lie_cuda_completion *c,lie_cuda_completion_state *out,lie_error *e) { (void)e;*out=c->status;return LIE_OK; }
lie_status lie_cuda_completion_close(lie_cuda_completion **c,lie_error *e) { if(!*c)return LIE_OK;if(reject(CCLOSE))return LIE_BACKEND_FAILED;assert((*c)->status.phase==LIE_CUDA_COMPLETION_IDLE || (*c)->status.phase==LIE_CUDA_COMPLETION_FAILED);lie_status r=lie_wake_close(&(*c)->wake,e);if(r!=LIE_OK)return r;destroy(*c);*c=NULL;return LIE_OK; }
