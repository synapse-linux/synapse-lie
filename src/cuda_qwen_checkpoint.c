/* SPDX-License-Identifier: MIT */
/* Lossless, component-wise CUDA text-prefill checkpoint transfer. */
#include "lie/cuda_qwen_checkpoint.h"
#include "cuda_checkpoint_prefault_policy.h"
#include "cuda_qwen_state_internal.h"
#include "cuda_qwen_cycle_internal.h"
#include "host_write_prefault.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    QWEN_CHECKPOINT_K_SCALE=LIE_STATE_MODEL_COMPONENT+1u,
    QWEN_CHECKPOINT_V_SCALE=LIE_STATE_MODEL_COMPONENT+2u,
    QWEN_CHECKPOINT_POOLED=LIE_STATE_MODEL_COMPONENT+3u
};
typedef struct { uint32_t version,position,current,reserved; } checkpoint_scalar;

static lie_status failure(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static int add(lie_state_layout *l,uint32_t role,uint32_t layer,
               lie_state_dtype dtype,uint64_t count) {
    return lie_state_add(l,role,layer,dtype,1,&count);
}
lie_status lie_cuda_qwen_checkpoint_extend(lie_state_layout *l,
    const lie_qwen_mlx_config *c,uint32_t bits,lie_error *e) {
    if(!l||!c||!l->token_count||l->format!=LIE_STATE_ALIGNED||
       (bits!=8u&&bits!=4u&&bits!=0u)||c->layers>LIE_QWEN_MLX_LAYERS||
       c->ple_count>LIE_QWEN_MLX_PLE_LAYERS)
        return failure(e,LIE_INVALID,"Invalid CUDA Qwen checkpoint geometry");
    const uint64_t n=l->token_count;
    if(!add(l,LIE_STATE_SCALAR,0,LIE_STATE_U8,sizeof(checkpoint_scalar))||
       !add(l,LIE_STATE_NGRAM,0,LIE_STATE_I32,LIE_QWEN_NGRAM_MAX-1u))
        return failure(e,LIE_RESOURCE_LIMIT,"CUDA Qwen checkpoint section limit");
    for(uint32_t i=0;i<c->layers;++i) {
        if(c->layer_types[i]==LIE_QWEN_LINEAR) {
            uint64_t recurrent=(uint64_t)c->value_heads*128u*128u*4u;
            uint64_t convolution=(uint64_t)3u*(2u*c->key_heads+c->value_heads)*128u*2u;
            if(!add(l,LIE_STATE_RECURRENT,i,LIE_STATE_U8,recurrent)||
               !add(l,LIE_STATE_CONV,i,LIE_STATE_U8,convolution))
                return failure(e,LIE_RESOURCE_LIMIT,"CUDA Qwen checkpoint section limit");
        } else if(c->layer_types[i]==LIE_QWEN_ATTENTION) {
            const uint64_t kv=n*(bits?64u*bits:1024u);
            if(!add(l,LIE_STATE_K,i,LIE_STATE_U8,kv)||
               !add(l,LIE_STATE_V,i,LIE_STATE_U8,kv)||
               (bits&&(!add(l,QWEN_CHECKPOINT_K_SCALE,i,LIE_STATE_U8,n*32u)||
                       !add(l,QWEN_CHECKPOINT_V_SCALE,i,LIE_STATE_U8,n*32u)))||
               !add(l,LIE_STATE_INDEX,i,LIE_STATE_U8,n*256u)||
               !add(l,QWEN_CHECKPOINT_POOLED,i,LIE_STATE_U8,((n+3u)/4u)*256u))
                return failure(e,LIE_RESOURCE_LIMIT,"CUDA Qwen checkpoint section limit");
        } else return failure(e,LIE_INVALID,"Unsupported CUDA Qwen checkpoint layer");
    }
    const uint64_t tail=(uint64_t)(c->ple_kernel-1u)*c->ngram_size*
        c->hc_streams*c->hidden*2u;
    for(uint32_t i=0;i<c->ple_count;++i)
        if(!add(l,LIE_STATE_PLE,i,LIE_STATE_U8,tail))
            return failure(e,LIE_RESOURCE_LIMIT,"CUDA Qwen checkpoint section limit");
    return LIE_OK;
}

static lie_status check_state(lie_cuda_qwen_state *s,const lie_state_layout *l,
    const void *payload,size_t bytes,int write,lie_error *e) {
    uint64_t required=0;
    if(!s||!l||!payload||!lie_state_validate(l,&required)||required!=bytes||
       l->representation_version!=LIE_CUDA_QWEN_CHECKPOINT_VERSION||
       l->token_count>s->options.capacity||
       !pthread_equal(s->owner,pthread_self()))
        return failure(e,LIE_INVALID,"Invalid CUDA Qwen checkpoint transfer");
    int device=-1;
    if(cudaGetDevice(&device)!=cudaSuccess||device!=s->device)
        return failure(e,LIE_WRONG_OWNER,"Wrong CUDA Qwen checkpoint device");
    if(s->status.phase!=LIE_QWEN_STATE_IDLE||s->status.holds||
       (s->cycle&&(s->cycle->attached||s->cycle->decode_seen))||
       (write?s->status.position!=0u:s->status.position!=l->token_count))
        return failure(e,LIE_UNSUPPORTED,"CUDA Qwen checkpoint requires a completed prefill frontier");
    return LIE_OK;
}
static lie_cuda_span component(lie_cuda_qwen_state *s,
    const lie_state_section *part,uint32_t current) {
    uint32_t i=part->layer;
    if(part->role==LIE_STATE_RECURRENT||part->role==LIE_STATE_CONV) {
        if(i>=s->config.layers||s->config.layer_types[i]!=LIE_QWEN_LINEAR)return (lie_cuda_span){0};
        return part->role==LIE_STATE_RECURRENT?s->layer[i].recurrent[current]:s->layer[i].convolution[current];
    }
    if(part->role==LIE_STATE_PLE) {
        return i<s->config.ple_count?s->ple[i].tail[current]:(lie_cuda_span){0};
    }
    if(i>=s->config.layers||s->config.layer_types[i]!=LIE_QWEN_ATTENTION)return (lie_cuda_span){0};
    const lie_cuda_qwen_layer_state *a=&s->layer[i];
    switch(part->role) {
        case LIE_STATE_K:return a->k;
        case LIE_STATE_V:return a->v;
        case QWEN_CHECKPOINT_K_SCALE:return a->k_scales;
        case QWEN_CHECKPOINT_V_SCALE:return a->v_scales;
        case LIE_STATE_INDEX:return a->index_keys;
        case QWEN_CHECKPOINT_POOLED:return a->pooled;
        default:return (lie_cuda_span){0};
    }
}

static lie_status submitted_error(lie_cuda_qwen_state *s,cudaError_t first,lie_error *e) {
    /* Earlier copies may already own the caller's payload. Retire that work
       before returning the first error from this synchronous interface. */
    s->status.phase=LIE_QWEN_STATE_FAILED;
    failure(e,LIE_BACKEND_FAILED,cudaGetErrorString(first));
    cudaError_t drained=cudaStreamSynchronize(s->stream);
    if(drained!=cudaSuccess&&e) {
        size_t used=strlen(e->message);
        snprintf(e->message+used,sizeof(e->message)-used,
                 "; checkpoint drain: %s",cudaGetErrorString(drained));
    }
    return LIE_BACKEND_FAILED;
}

enum { CHECKPOINT_PREFAULT=1u,CHECKPOINT_BATCH=2u };

static unsigned checkpoint_capture_policy(const lie_cuda_qwen_state *s,
    const lie_state_layout *l,size_t bytes,bool q2_c1) {
    const char *value=getenv("LIE_DIAG_SPARK_CHECKPOINT_CAPTURE");
    if(!value) {
        return q2_c1&&lie_checkpoint_prefault_default_shape(s->options.max_rows,l->token_count,bytes)
            ?CHECKPOINT_PREFAULT:0u;
    }
    if(!strcmp(value,"prefault"))return CHECKPOINT_PREFAULT;
    if(!strcmp(value,"batch"))return CHECKPOINT_BATCH;
    if(!strcmp(value,"combined"))return CHECKPOINT_PREFAULT|CHECKPOINT_BATCH;
    return 0u;
}

static lie_status transfer(lie_cuda_qwen_state *s,const lie_state_layout *l,
    void *payload,size_t bytes,bool write,bool q2_c1,lie_error *e) {
    lie_status rc=check_state(s,l,payload,bytes,write,e);if(rc!=LIE_OK)return rc;
    checkpoint_scalar scalar={LIE_CUDA_QWEN_CHECKPOINT_VERSION,l->token_count,s->status.current,0u};
    const lie_state_section *meta=NULL,*history=NULL;
    for(uint32_t i=0;i<l->section_count;++i) {
        const lie_state_section *p=&l->sections[i];
        if(p->role==LIE_STATE_SCALAR&&p->layer==0u)meta=p;
        if(p->role==LIE_STATE_NGRAM&&p->layer==0u)history=p;
    }
    if(!meta||meta->bytes!=sizeof(scalar)||!history||
       history->bytes!=sizeof(s->history))
        return failure(e,LIE_INVALID,"Invalid CUDA Qwen checkpoint metadata");
    if(write) {
        memcpy(&scalar,(const char*)payload+meta->offset,sizeof(scalar));
        if(scalar.version!=LIE_CUDA_QWEN_CHECKPOINT_VERSION||
           scalar.position!=l->token_count||scalar.current>1u||scalar.reserved)
            return failure(e,LIE_INVALID,"Invalid CUDA Qwen checkpoint frontier");
    }
    /* For the synchronous read and write paths, validate the entire disjoint
       payload plan before publishing metadata or enqueuing any component. */
    void *destinations[LIE_STATE_MAX_SECTIONS];
    const void *sources[LIE_STATE_MAX_SECTIONS];
    size_t sizes[LIE_STATE_MAX_SECTIONS],copies=0,largest=0;
    for(uint32_t i=0;i<l->section_count;++i) {
        const lie_state_section *p=&l->sections[i];
        if(p->role==LIE_STATE_TOKENS||p->role==LIE_STATE_LOGITS||
           p->role==LIE_STATE_CACHE_SCOPE||p==meta||p==history)continue;
        lie_cuda_span v=component(s,p,scalar.current);
        if(!v.data||p->bytes>v.bytes||p->bytes>SIZE_MAX) {
            return failure(e,LIE_INVALID,"CUDA Qwen checkpoint component extent mismatch");
        }
        destinations[copies]=write?v.data:(char*)payload+p->offset;
        sources[copies]=write?(const char*)payload+p->offset:v.data;
        sizes[copies]=(size_t)p->bytes;
        if(sizes[copies]>sizes[largest])largest=copies;
        ++copies;
    }
    unsigned policy=0u;
    if(!write&&copies&&lie_checkpoint_prefault_shape(s->options.kv_bits,
            s->options.rope_axes,s->options.capacity,s->options.max_rows,l->token_count,bytes)) {
        policy=checkpoint_capture_policy(s,l,bytes,q2_c1);
        if(policy) {
            struct cudaDeviceProp device={0};
            cudaError_t ce=cudaGetDeviceProperties(&device,s->device);
            if(ce!=cudaSuccess) {
                s->status.phase=LIE_QWEN_STATE_FAILED;
                return failure(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
            }
            if(device.major!=12||device.minor!=1)policy=0u;
        }
    }
    if(policy&CHECKPOINT_PREFAULT) {
        rc=lie_host_write_prefault_if_cold(payload,bytes,destinations[largest],sizes[largest],NULL,e);
        if(rc!=LIE_OK)return rc;
    }
    if(!write) {
        memcpy((char*)payload+meta->offset,&scalar,sizeof(scalar));
        memcpy((char*)payload+history->offset,s->history,sizeof(s->history));
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13030
    if(policy&CHECKPOINT_BATCH) {
        struct cudaMemcpyAttributes attributes={0};
        attributes.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
        size_t first_attribute=0;
        cudaError_t ce=cudaMemcpyBatchAsync(destinations,sources,sizes,copies,
            &attributes,&first_attribute,1,s->stream);
        if(ce!=cudaSuccess)return submitted_error(s,ce,e);
    } else
#endif
    for(size_t i=0;i<copies;++i) {
        cudaError_t ce=cudaMemcpyAsync(destinations[i],sources[i],sizes[i],
            write?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost,s->stream);
        if(ce!=cudaSuccess)return submitted_error(s,ce,e);
    }
    if(write) {
        s->host[0]=scalar.position;
        cudaError_t ce=cudaMemcpyAsync(s->arena,&s->host[0],sizeof(uint32_t),
                                      cudaMemcpyHostToDevice,s->stream);
        if(ce!=cudaSuccess)return submitted_error(s,ce,e);
    }
    cudaError_t ce=cudaStreamSynchronize(s->stream);
    if(ce!=cudaSuccess){s->status.phase=LIE_QWEN_STATE_FAILED;
        return failure(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));}
    if(write) {
        memcpy(s->history,(const char*)payload+history->offset,sizeof(s->history));
        memcpy(s->candidate_history,s->history,sizeof(s->history));
        s->status.position=scalar.position;s->status.current=scalar.current;
        s->status.numerical_status=0u;
        if(s->cycle) {
            s->cycle->selected=0u;s->cycle->decode_seen=0u;s->cycle->mode=1u;
        }
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_checkpoint_read(lie_cuda_qwen_state *s,
    const lie_state_layout *l,void *payload,size_t bytes,lie_error *e) {
    return transfer(s,l,payload,bytes,false,false,e);
}
lie_status lie_cuda_qwen_checkpoint_read_q2_c1(lie_cuda_qwen_state *s,
    const lie_state_layout *l,void *payload,size_t bytes,lie_error *e) {
    return transfer(s,l,payload,bytes,false,true,e);
}
lie_status lie_cuda_qwen_checkpoint_write(lie_cuda_qwen_state *s,
    const lie_state_layout *l,const void *payload,size_t bytes,lie_error *e) {
    return transfer(s,l,(void*)payload,bytes,true,false,e);
}
