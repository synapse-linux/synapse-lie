/* SPDX-License-Identifier: MIT */
/* Borrowed upload ownership only; synthetic HOST bytes, no CUDA/model forward. */
#include "../src/cuda_weight_source.c"
#include <assert.h>
#include <string.h>
static unsigned reads,touches,retire_calls;
static lie_status read_status=LIE_OK,check_status=LIE_OK;
static const unsigned char payload[8]={1,3,5,7,9,11,13,15};
size_t lie_weight_index_find(const lie_weight_index *p,const char *name) {
    assert(p);return !strcmp(name,"raw")?0:SIZE_MAX;
}
lie_status lie_weight_index_component(const lie_weight_index *p,size_t key,
    lie_weight_component *out,lie_error *e) {
    (void)e;assert(p);if(key)return LIE_INVALID;
    memset(out,0,sizeof(*out));out->tensor=(lie_weight_source){
        (const lie_weight_file *)(uintptr_t)0x2000,16,sizeof(payload)};return LIE_OK;
}
const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *m) {(void)m;assert(0);return NULL;}
size_t lie_gguf_file_tensor_find(const lie_gguf_file *f,const char *n) {(void)f;(void)n;assert(0);return SIZE_MAX;}
const lie_gguf_tensor_info *lie_gguf_file_tensor_at(const lie_gguf_file *f,size_t n) {(void)f;(void)n;assert(0);return NULL;}
lie_status lie_gguf_tensor_weight_source(const lie_gguf_file *f,size_t n,
    uint64_t offset,uint64_t bytes,lie_weight_source *s,lie_error *e) {
    (void)f;(void)n;(void)offset;(void)bytes;(void)s;(void)e;assert(0);return LIE_INVALID;
}
lie_status lie_cuda_memory_snapshot(lie_cuda_memory *m,lie_cuda_memory_status *s,lie_error *e) {
    (void)m;(void)e;memset(s,0,sizeof(*s));return LIE_OK;
}
lie_status lie_direct_reader_device(lie_direct_reader *reader,const lie_weight_source *s,
    void *destination,size_t bytes,lie_error *e) {
    (void)e;assert(reader&&s->bytes==sizeof(payload)&&bytes==sizeof(payload));
    ++reads;memcpy(destination,payload,bytes);return read_status;
}
lie_status lie_weight_source_check(const lie_weight_source *s,lie_error *e) {
    (void)e;assert(s->bytes==sizeof(payload));return check_status;
}
lie_status lie_weight_tensor_retire_ordered(lie_weight_tensor **t,lie_error *e) {
    (void)t;(void)e;assert(0);return LIE_INVALID;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e) {
    (void)m;(void)b;(void)e;++retire_calls;assert(0);return LIE_INVALID;
}
lie_status lie_direct_reader_unpin(lie_direct_reader *r,lie_error *e) {(void)r;(void)e;return LIE_OK;}
lie_status lie_cuda_memory_unpin(lie_cuda_memory *m,lie_error *e) {(void)m;(void)e;return LIE_OK;}
static lie_status touched(void *c,const lie_weight_file *f,lie_error *e) {
    (void)e;assert(c==(void *)(uintptr_t)0x3000&&f);++touches;return LIE_OK;
}
static lie_cuda_weight_source *make_source(void) {
    lie_cuda_weight_source *p=calloc(1,sizeof(*p)+2*sizeof(*p->slots));assert(p);
    p->owner=pthread_self();p->index=(const lie_weight_index *)(uintptr_t)0x1000;
    p->reader=(lie_direct_reader *)(uintptr_t)0x4000;p->max_loans=2;
    p->touch=touched;p->touch_context=(void *)(uintptr_t)0x3000;
    return p;
}
typedef struct {lie_cuda_weight_source *source;lie_cuda_span slice;} peer_args;
static void *peer(void *arg) {
    peer_args *a=arg;
    assert(lie_cuda_weight_source_upload(a->source,"raw",a->slice,NULL)==LIE_WRONG_OWNER);
    return NULL;
}
int main(void) {
    unsigned char *parent=malloc(32);assert(parent);memset(parent,0xa5,32);
    lie_cuda_span slice={parent+8,sizeof(payload)};
    lie_cuda_weight_source *p=make_source();lie_error e={0};
    assert(lie_cuda_weight_source_upload(p,"absent",slice,&e)==LIE_INVALID);
    assert(lie_cuda_weight_source_upload(p,"raw",(lie_cuda_span){parent+8,7},&e)==LIE_INVALID);
    assert(lie_cuda_weight_source_upload(p,"raw",(lie_cuda_span){(void *)(UINTPTR_MAX-3),8},&e)==LIE_INVALID);
    p->ahead=(lie_weight_ahead *)(uintptr_t)0x5000;
    assert(lie_cuda_weight_source_upload(p,"raw",slice,&e)==LIE_UNSUPPORTED);p->ahead=NULL;
    p->slots[0].state=SLOT_LOAN;p->slots[0].span=slice;
    assert(lie_cuda_weight_source_upload(p,"raw",slice,&e)==LIE_INVALID);
    p->slots[0].state=SLOT_FREE;p->slots[0].span=(lie_cuda_span){0};
    assert(!reads&&!touches&&!p->state.failed);
    peer_args args={p,slice};pthread_t thread;
    assert(!pthread_create(&thread,NULL,peer,&args));assert(!pthread_join(thread,NULL));
    assert(!reads);
    assert(lie_cuda_weight_source_upload(p,"raw",slice,&e)==LIE_OK);
    assert(reads==1&&touches==1&&p->state.direct_tensors==1&&p->state.source_bytes==8);
    assert(!p->state.loans&&!p->state.retained&&!memcmp(parent+8,payload,8));
    for(unsigned i=0;i<32;++i)if(i<8||i>=16)assert(parent[i]==0xa5);
    assert(lie_cuda_weight_source_close(&p,&e)==LIE_OK&&!p&&!retire_calls);
    assert(!memcmp(parent+8,payload,8));
    for(unsigned fault=0;fault<2;++fault) {
        p=make_source();read_status=fault?LIE_OK:LIE_BACKEND_FAILED;
        check_status=fault?LIE_BACKEND_FAILED:LIE_OK;
        assert(lie_cuda_weight_source_upload(p,"raw",slice,&e)==LIE_BACKEND_FAILED);
        unsigned before=reads;assert(p->state.failed&&!p->state.source_bytes&&!p->state.loans);
        assert(lie_cuda_weight_source_upload(p,"raw",slice,&e)==LIE_BACKEND_FAILED&&reads==before);
        assert(lie_cuda_weight_source_close(&p,&e)==LIE_OK&&!p&&!retire_calls);
        assert(!memcmp(parent+8,payload,8));
    }
    free(parent);puts("Borrowed original-byte upload: exact slice, refusal, peer owner, poisoned read and caller retirement PASS (HOST ONLY)");
    return 0;
}
