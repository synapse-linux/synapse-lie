/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original get/fallback/record_stream flow: TensorFold v0.6.1 reader.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Original notices are retained
 * in third_party/tensorfold-v061-path/{LICENSE,NOTICE,LICENSES}.
 * Bounded C17 metadata, admission and explicit ownership are LIE-owned. */
#include "lie/cuda_weight_source.h"
#include "lie/gguf_source.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
enum {SLOT_FREE,SLOT_RETAINED,SLOT_LOAN};
struct lie_cuda_weight_tensor {
    lie_cuda_weight_source *owner;
    lie_weight_tensor *ahead;
    lie_cuda_span span;
    uint32_t state,next;
};
struct lie_cuda_weight_source {
    pthread_t owner;
    const lie_weight_index *index;
    const lie_qwen4exp_gguf *qwen4exp;
    lie_direct_reader *reader;
    lie_weight_ahead *ahead;
    lie_cuda_memory *memory;
    void *stream;
    lie_cuda_weight_source_state state;
    uint32_t max_loans,free_head,reader_pin,memory_pin;
    void *touch_context;lie_status (*touch)(void *,const lie_weight_file *,lie_error *);
    lie_cuda_weight_tensor slots[];
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status check(lie_cuda_weight_source *p,uint32_t allow_failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing CUDA weight source owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA weight source belongs to another thread");
    if(p->memory_pin) {
        lie_cuda_memory_status state;lie_status s=lie_cuda_memory_snapshot(p->memory,&state,e);if(s!=LIE_OK)return s;
    }
    if(!allow_failed && p->state.failed)return fail(e,LIE_BACKEND_FAILED,"CUDA weight source is poisoned");
    return LIE_OK;
}
lie_status lie_cuda_weight_source_plan(const lie_cuda_weight_source_options *o,uint64_t *out,lie_error *e) {
    if(!o || !out || !o->max_loans || o->max_loans>4096)
        return fail(e,LIE_INVALID,"Invalid CUDA weight source metadata plan");
    uint64_t bytes=sizeof(lie_cuda_weight_source)+(uint64_t)o->max_loans*sizeof(lie_cuda_weight_tensor);
    if(bytes>SIZE_MAX || bytes>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight source metadata exceeds budget");
    *out=bytes;return LIE_OK;
}
lie_status lie_cuda_weight_source_create(const lie_weight_index *index,lie_direct_reader *reader,lie_weight_ahead *ahead,
    lie_cuda_memory *memory,const lie_cuda_weight_source_options *o,lie_cuda_weight_source **out,lie_error *e) {
    if(!index || !reader || !memory || !out || *out)return fail(e,LIE_INVALID,"Invalid CUDA weight source parents or destination");
    uint64_t bytes;lie_status s=lie_cuda_weight_source_plan(o,&bytes,e);if(s!=LIE_OK)return s;
    lie_cuda_memory_status state;s=lie_cuda_memory_snapshot(memory,&state,e);if(s!=LIE_OK)return s;
    if(state.failed)return fail(e,LIE_BACKEND_FAILED,"CUDA weight source memory parent is poisoned");
    if(ahead) {
        lie_weight_ahead_state future;s=lie_weight_ahead_snapshot(ahead,&future,e);if(s!=LIE_OK)return s;
        if(future.failed || future.stopping)return fail(e,LIE_BACKEND_FAILED,"CUDA weight source ReadAhead parent is retiring or poisoned");
        if(!lie_weight_ahead_ordered_consumers(ahead))return fail(e,LIE_UNSUPPORTED,"CUDA weight source requires native ordered ReadAhead consumers");
    }
    lie_cuda_weight_source *p=calloc(1,(size_t)bytes);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA weight source metadata");
    p->owner=pthread_self();p->index=index;p->reader=reader;p->ahead=ahead;p->memory=memory;
    p->max_loans=o->max_loans;p->free_head=0;p->state.metadata_bytes=bytes;p->state.failed=1;*out=p;
    for(uint32_t i=0;i<p->max_loans;++i) {p->slots[i].owner=p;p->slots[i].next=i+1;}
    s=lie_cuda_memory_pin(memory,&p->stream,e);if(s!=LIE_OK)return s;p->memory_pin=1;
    s=lie_direct_reader_pin(reader,e);if(s!=LIE_OK)return s;p->reader_pin=1;
    p->state.failed=0;return LIE_OK;
}
lie_status lie_cuda_weight_source_create_gguf(const lie_qwen4exp_gguf *model,lie_direct_reader *reader,
    lie_cuda_memory *memory,const lie_cuda_weight_source_options *o,lie_cuda_weight_source **out,lie_error *e) {
    if(!model || !lie_qwen4exp_gguf_file(model) || !reader || !memory || !out || *out)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp CUDA source parents or destination");
    uint64_t bytes;lie_status s=lie_cuda_weight_source_plan(o,&bytes,e);if(s!=LIE_OK)return s;
    lie_cuda_memory_status state;s=lie_cuda_memory_snapshot(memory,&state,e);if(s!=LIE_OK)return s;
    if(state.failed)return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp CUDA source memory parent is poisoned");
    s=lie_gguf_file_check(lie_qwen4exp_gguf_file(model),e);if(s!=LIE_OK)return s;
    lie_cuda_weight_source *p=calloc(1,(size_t)bytes);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp CUDA source metadata");
    p->owner=pthread_self();p->qwen4exp=model;p->reader=reader;p->memory=memory;
    p->max_loans=o->max_loans;p->free_head=0;p->state.metadata_bytes=bytes;p->state.failed=1;*out=p;
    for(uint32_t i=0;i<p->max_loans;++i) {p->slots[i].owner=p;p->slots[i].next=i+1;}
    s=lie_cuda_memory_pin(memory,&p->stream,e);if(s!=LIE_OK)return s;p->memory_pin=1;
    s=lie_direct_reader_pin(reader,e);if(s!=LIE_OK)return s;p->reader_pin=1;
    p->state.failed=0;return LIE_OK;
}
lie_status lie_cuda_weight_source_observe(lie_cuda_weight_source *p,void *context,
    lie_status (*touch)(void *,const lie_weight_file *,lie_error *),lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->state.loans || p->state.retained || p->state.source_bytes || p->state.direct_tensors || p->state.ahead_tensors)
        return fail(e,LIE_INVALID,"CUDA weight source observer requires an unused source");
    p->touch_context=context;p->touch=touch;return LIE_OK;
}
static void free_slot(lie_cuda_weight_tensor *t) {
    lie_cuda_weight_source *p=t->owner;
    t->state=SLOT_FREE;t->ahead=NULL;t->span=(lie_cuda_span){0};t->next=p->free_head;
    p->free_head=(uint32_t)(t-p->slots);
}
static lie_status retire(lie_cuda_weight_tensor *t,lie_error *e) {
    lie_cuda_weight_source *p=t->owner;
    if(t->ahead) {
        lie_status s=lie_weight_tensor_retire_ordered(&t->ahead,e);if(s!=LIE_OK)return s;
        t->span=(lie_cuda_span){0};
    } else if(t->span.data) {
        lie_status s=lie_cuda_memory_retire(p->memory,(lie_cache_buffer){t->span.data,t->span.bytes},e);
        if(s!=LIE_OK)return s;
        t->span=(lie_cuda_span){0};
    }
    if(t->state==SLOT_LOAN)--p->state.loans;else --p->state.retained;
    free_slot(t);return LIE_OK;
}
static lie_status resolve_source(lie_cuda_weight_source *p,const char *name,
    lie_weight_source *out,size_t *out_key,lie_error *e) {
    if(!name)return fail(e,LIE_INVALID,"Missing CUDA weight tensor name");
    lie_status s=LIE_OK;
    lie_weight_component component={0};lie_weight_source range={0};size_t key=SIZE_MAX;
    if(p->index) {
        key=lie_weight_index_find(p->index,name);
        s=lie_weight_index_component(p->index,key,&component,e);if(s!=LIE_OK)return s;
        range=component.tensor;
    } else if(p->qwen4exp) {
        const lie_gguf_file *file=lie_qwen4exp_gguf_file(p->qwen4exp);
        key=lie_gguf_file_tensor_find(file,name);
        const lie_gguf_tensor_info *info=lie_gguf_file_tensor_at(file,key);
        if(!info)return fail(e,LIE_INVALID,"Named tensor is absent from the Qwen4Exp GGUF catalogue");
        s=lie_gguf_tensor_weight_source(file,key,0,info->data_bytes,&range,e);if(s!=LIE_OK)return s;
    } else return fail(e,LIE_INVALID,"CUDA weight source has no model catalogue");
    if(!range.bytes || range.bytes>SIZE_MAX)
        return fail(e,LIE_INVALID,"CUDA weight source requires a nonempty addressable tensor");
    *out=range;*out_key=key;return LIE_OK;
}
lie_status lie_cuda_weight_source_upload(lie_cuda_weight_source *p,const char *name,
    lie_cuda_span destination,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->ahead)return fail(e,LIE_UNSUPPORTED,"Borrowed CUDA weight upload does not consume ReadAhead loans");
    lie_weight_source range={0};size_t key=SIZE_MAX;
    s=resolve_source(p,name,&range,&key,e);if(s!=LIE_OK)return s;
    uintptr_t at=(uintptr_t)destination.data;
    if(!at || destination.bytes!=range.bytes || destination.bytes>UINTPTR_MAX-at)
        return fail(e,LIE_INVALID,"Invalid borrowed CUDA weight upload extent");
    for(uint32_t i=0;i<p->max_loans;++i) {
        lie_cuda_span other=p->slots[i].span;uintptr_t b=(uintptr_t)other.data;
        if(p->slots[i].state!=SLOT_FREE && b &&
           (at<=b?b-at<destination.bytes:at-b<other.bytes))
            return fail(e,LIE_INVALID,"Borrowed CUDA weight upload overlaps a source-owned tensor");
    }
    if(range.bytes>UINT64_MAX-p->state.source_bytes || p->state.direct_tensors==UINT64_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Borrowed CUDA weight upload accounting overflows");
    s=lie_direct_reader_device(p->reader,&range,destination.data,(size_t)destination.bytes,e);
    if(s==LIE_OK)s=lie_weight_source_check(&range,e);
    if(s==LIE_OK && p->touch && range.file)s=p->touch(p->touch_context,range.file,e);
    if(s!=LIE_OK) {p->state.failed=1;return s;}
    ++p->state.direct_tensors;p->state.source_bytes+=range.bytes;return LIE_OK;
}
lie_status lie_cuda_weight_source_take(lie_cuda_weight_source *p,const char *name,lie_cuda_weight_tensor **out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!name || !out || *out)return fail(e,LIE_INVALID,"Invalid CUDA weight tensor destination");
    lie_weight_source range={0};size_t key=SIZE_MAX;
    s=resolve_source(p,name,&range,&key,e);if(s!=LIE_OK)return s;
    if(p->free_head>=p->max_loans)return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight tensor loan slots exhausted");
    if(range.bytes>UINT64_MAX-p->state.source_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA weight source accounting overflows");
    lie_cuda_weight_tensor *t=p->slots+p->free_head;p->free_head=t->next;
    t->state=SLOT_RETAINED;++p->state.retained;uint32_t present=0;
    if(p->ahead && p->index)s=lie_weight_ahead_take(p->ahead,key,&t->ahead,&present,e);
    if(s!=LIE_OK)goto failed;
    if(present) {
        if(!t->ahead) {s=fail(e,LIE_BACKEND_FAILED,"Named ReadAhead take returned no tensor loan");goto failed;}
        t->span=(lie_cuda_span){(void*)lie_weight_tensor_data(t->ahead),lie_weight_tensor_bytes(t->ahead)};
        if(!t->span.data || t->span.bytes!=range.bytes) {
            s=fail(e,LIE_BACKEND_FAILED,"Named ReadAhead tensor differs from checkpoint metadata");goto failed;
        }
        ++p->state.ahead_tensors;
    } else {
        t->span.bytes=range.bytes;
        s=lie_cuda_memory_allocate(p->memory,t->span.bytes,&t->span.data,e);if(s!=LIE_OK)goto failed;
        s=lie_direct_reader_device(p->reader,&range,t->span.data,(size_t)t->span.bytes,e);if(s!=LIE_OK)goto failed;
        ++p->state.direct_tensors;
    }
    s=lie_weight_source_check(&range,e);if(s!=LIE_OK)goto failed;
    if(p->touch && range.file) {s=p->touch(p->touch_context,range.file,e);if(s!=LIE_OK)goto failed;}
    --p->state.retained;++p->state.loans;t->state=SLOT_LOAN;
    p->state.source_bytes+=range.bytes;*out=t;return LIE_OK;
failed:
    p->state.failed=1;return s;
}
lie_cuda_span lie_cuda_weight_tensor_span(const lie_cuda_weight_tensor *t) {
    return t && t->state==SLOT_LOAN && pthread_equal(t->owner->owner,pthread_self())?t->span:(lie_cuda_span){0};
}
lie_status lie_cuda_weight_tensor_detach(lie_cuda_weight_tensor **out,lie_cuda_span *destination,lie_error *e) {
    if(!out || !*out || !destination || destination->data || destination->bytes)
        return fail(e,LIE_INVALID,"Invalid persistent CUDA tensor destination or loan");
    lie_cuda_weight_tensor *t=*out;lie_cuda_weight_source *p=t->owner;lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(t->state!=SLOT_LOAN || !t->span.data || !t->span.bytes)
        return fail(e,LIE_INVALID,"CUDA weight tensor is not a transferable source loan");
    lie_cuda_span value=t->span;
    if(t->ahead) {
        lie_weight_detached_tensor detached={0};s=lie_weight_tensor_detach(&t->ahead,&detached,e);if(s!=LIE_OK)return s;
        /* The exact view was checked before publication by source_take. */
        value=(lie_cuda_span){detached.data,detached.bytes};
    }
    --p->state.loans;free_slot(t);*out=NULL;*destination=value;return LIE_OK;
}
lie_status lie_cuda_weight_source_component(lie_cuda_weight_source *p,const lie_weight_component *c,
    lie_cuda_weight_tensor **out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!p->index || !c || !c->info)return fail(e,LIE_INVALID,"Missing borrowed Safetensors CUDA weight checkpoint component");
    lie_weight_component actual;s=lie_weight_index_component(p->index,lie_weight_index_find(p->index,c->info->name),&actual,e);
    if(s!=LIE_OK)return s;
    if(c->info!=actual.info || c->tensor.file!=actual.tensor.file || c->tensor.offset!=actual.tensor.offset || c->tensor.bytes!=actual.tensor.bytes)
        return fail(e,LIE_INVALID,"CUDA weight component belongs to another checkpoint index");
    return lie_cuda_weight_source_take(p,c->info->name,out,e);
}
lie_status lie_cuda_weight_tensor_retire(lie_cuda_weight_tensor **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight tensor loan handle");
    lie_cuda_weight_tensor *t=*out;if(!t)return LIE_OK;
    lie_status s=check(t->owner,1,e);if(s!=LIE_OK)return s;
    if(t->state!=SLOT_LOAN)return fail(e,LIE_INVALID,"CUDA weight tensor is not a public loan");
    s=retire(t,e);if(s==LIE_OK)*out=NULL;else t->owner->state.failed=1;return s;
}
lie_status lie_cuda_weight_source_affine(lie_cuda_weight_source *p,const lie_affine4 *a,
    lie_cuda_weight_tensor *loans[3],lie_cuda_weight_stack_part *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!p->index || !a || !loans || !out || loans[0] || loans[1] || loans[2])
        return fail(e,LIE_INVALID,"Invalid CUDA affine source destinations");
    lie_affine4_component component[3];s=lie_affine4_components(a,component,e);if(s!=LIE_OK)return s;
    lie_cuda_span plane[3];
    for(unsigned i=0;i<3;++i) {
        size_t key=lie_weight_index_find(p->index,component[i].name);lie_weight_component indexed;
        s=lie_weight_index_component(p->index,key,&indexed,e);if(s!=LIE_OK)return s;
        if(indexed.tensor.file!=component[i].tensor.file || indexed.tensor.offset!=component[i].tensor.offset ||
           indexed.tensor.bytes!=component[i].tensor.bytes)
            return fail(e,LIE_INVALID,"Affine binding belongs to another checkpoint index");
    }
    for(unsigned i=0;i<3;++i) {
        s=lie_cuda_weight_source_take(p,component[i].name,loans+i,e);if(s!=LIE_OK)return s;
        lie_cuda_span full=lie_cuda_weight_tensor_span(loans[i]);
        if(component[i].offset>full.bytes || component[i].bytes>full.bytes-component[i].offset ||
           component[i].offset>UINTPTR_MAX-(uintptr_t)full.data) {
            p->state.failed=1;return fail(e,LIE_BACKEND_FAILED,"GPU affine plane exceeds named checkpoint tensor");
        }
        plane[i]=(lie_cuda_span){(unsigned char*)full.data+(size_t)component[i].offset,component[i].bytes};
    }
    *out=(lie_cuda_weight_stack_part){lie_affine4_rows(a),plane[0],plane[1],plane[2]};return LIE_OK;
}
lie_status lie_cuda_weight_source_snapshot(lie_cuda_weight_source *p,lie_cuda_weight_source_state *out,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight source snapshot");
    *out=p->state;return LIE_OK;
}
lie_status lie_cuda_weight_source_retire_retained(lie_cuda_weight_source *p,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(p->state.loans)return fail(e,LIE_INVALID,"CUDA weight source still has public tensor loans");
    for(uint32_t i=0;i<p->max_loans;++i)if(p->slots[i].state==SLOT_RETAINED) {
        s=retire(p->slots+i,e);if(s!=LIE_OK) {p->state.failed=1;return s;}
    }
    return LIE_OK;
}
lie_status lie_cuda_weight_source_close(lie_cuda_weight_source **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing CUDA weight source close handle");
    lie_cuda_weight_source *p=*out;if(!p)return LIE_OK;
    lie_status s=lie_cuda_weight_source_retire_retained(p,e);if(s!=LIE_OK)return s;
    if(p->reader_pin) {s=lie_direct_reader_unpin(p->reader,e);if(s!=LIE_OK)return s;p->reader_pin=0;}
    if(p->memory_pin) {s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)return s;p->memory_pin=0;}
    free(p);*out=NULL;return LIE_OK;
}
void *lie_cuda_weight_source_stream(const lie_cuda_weight_source *p) {
    return p && p->memory_pin && pthread_equal(p->owner,pthread_self())?p->stream:NULL;
}
