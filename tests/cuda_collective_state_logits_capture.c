/* SPDX-License-Identifier: MIT */
/* Recipe C1 MultiDecoder diagnostic linked separately; never production. */
#include "cuda_qwen_collective_internal.h"
#include "lie/cuda_gdn.h"
#include "cuda_sampling_streams_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef LIE_CAPTURE_PROMPT
#define LIE_CAPTURE_PROMPT 8192
#endif
#ifndef LIE_CAPTURE_OUTPUTS
#define LIE_CAPTURE_OUTPUTS 256
#endif
enum { PROMPT=LIE_CAPTURE_PROMPT, OUTPUTS=LIE_CAPTURE_OUTPUTS,
       LAST=PROMPT+OUTPUTS-1, LINEAR=36 };
_Static_assert(PROMPT>0 && OUTPUTS>1,
               "Collective State/logits capture requires prompt and decode");
static unsigned sampling_calls,prefill_captures,decode_captures,pending_captures;
static unsigned captured_slot=UINT32_MAX;
#define check(ok) do { \
    if(!(ok)) { \
        fprintf(stderr,"State/logits capture contract failed at line %d: %s " \
                "(sampling=%u prefill=%u decode=%u pending=%u)\n", \
                __LINE__,#ok,sampling_calls,prefill_captures, \
                decode_captures,pending_captures); \
        exit(90); \
    } \
} while(0)
static void snapshot(const char *name,const void *p,size_t bytes,void *stream) {
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");check(root && p && bytes);
    void *host=malloc(bytes);check(host!=NULL);
    check(cudaMemcpyAsync(host,p,bytes,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);
    char path[1024];int n=snprintf(path,sizeof(path),"%s/%s.bin",root,name);
    check(n>0 && (size_t)n<sizeof(path));FILE *f=fopen(path,"wbx");check(f!=NULL);
    check(fwrite(host,1,bytes,f)==bytes);check(fclose(f)==0);free(host);
}
static void region(const char *kind,unsigned layer,const char *field,lie_cuda_span span,
                   size_t first,size_t bytes,void *stream) {
    check(first<=span.bytes && bytes<=span.bytes-first);
    char name[128];int n=snprintf(name,sizeof(name),"%s-layer-%02u-%s",kind,layer,field);
    check(n>0 && (size_t)n<sizeof(name));snapshot(name,(const char*)span.data+first,bytes,stream);
}
static void capture_state(lie_cuda_qwen_collective *p,unsigned slot,const char *kind,unsigned position) {
    const lie_qwen_mlx_config *c=p->c;
    const lie_cuda_qwen_slot_layout *layout=&p->view.layout->state;
    const lie_cuda_qwen_slot_view *v=p->view.states+slot;
    /* One physical reserve row is part of the selected collective cache. */
    check(c && v && slot<p->options.slots && c->layers==48 && c->ple_count==1 && p->options.capacity==262145 &&
          p->options.kv_bits==8 && c->index_ratio==4 && layout->linear_layers==LINEAR);
    unsigned first=!strcmp(kind,"prefill")?0:PROMPT;
    for(unsigned i=0;i<c->layers;++i) {
        check(c->layer_types[i]==(i%4==3?LIE_QWEN_ATTENTION:LIE_QWEN_LINEAR));
        if(c->layer_types[i]==LIE_QWEN_LINEAR) {
            unsigned li=layout->linear_index[i];
            size_t rec=(size_t)c->value_heads*128*128*4;
            size_t conv=(size_t)3*(2*c->key_heads+c->value_heads)*128*2;
            check(li<LINEAR && v->cur[li]<2);
            region(kind,i,"recurrent",v->rec,((size_t)v->cur[li]*LINEAR+li)*rec,rec,p->stream);
            region(kind,i,"conv",v->conv,(size_t)li*conv,conv,p->stream);
        } else {
            unsigned ai=layout->attention_index[i];check(ai<12);
            size_t kv=(size_t)c->kv_heads*c->head_dim,scale=kv/32*2,index=(size_t)c->index_dim*2;
            size_t rows=position-first,blocks=position/c->index_ratio-first/c->index_ratio;
            region(kind,i,"k",v->cache[ai][0],(size_t)first*kv,rows*kv,p->stream);
            region(kind,i,"v",v->cache[ai][1],(size_t)first*kv,rows*kv,p->stream);
            region(kind,i,"ks",v->cache[ai][2],(size_t)first*scale,rows*scale,p->stream);
            region(kind,i,"vs",v->cache[ai][3],(size_t)first*scale,rows*scale,p->stream);
            region(kind,i,"ikc",v->cache[ai][4],(size_t)first*index,rows*index,p->stream);
            /* Only complete, consumed pools: no unused partial block/slack. */
            region(kind,i,"pooled",v->cache[ai][5],(size_t)(first/c->index_ratio)*index,blocks*index,p->stream);
        }
    }
    char name[128];int n=snprintf(name,sizeof(name),"%s-ple-tail",kind);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,v->ple_tail.data,(size_t)v->ple_tail.bytes,p->stream);
    n=snprintf(name,sizeof(name),"%s-history",kind);check(n>0 && (size_t)n<sizeof(name));
    /* History is an immutable host loan; never submit it as a device pointer. */
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");
    unsigned history_tokens=layout->history_rows;
    check(root && history_tokens==c->ngram_size-1 && history_tokens>0 && history_tokens<=3);
    int64_t history[3];for(unsigned i=0;i<history_tokens;++i)history[i]=v->history[i];
    char path[1024];n=snprintf(path,sizeof(path),"%s/%s.bin",root,name);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wbx");check(f!=NULL);
    check(fwrite(history,8,history_tokens,f)==history_tokens);check(fclose(f)==0);
}

static void capture_pending(lie_cuda_qwen_collective *p,unsigned slot) {
    lie_pending_rows_replay replay;
    check(lie_pending_rows_replay_info(p->view.gdn.core,slot+1,&replay,NULL)==LIE_OK);
    check(!replay.detached && replay.count==1 && replay.bank<=1);
    const unsigned fields[]={LIE_GDN_CYCLE_K,LIE_GDN_CYCLE_V,LIE_GDN_CYCLE_G,LIE_GDN_CYCLE_BETA};
    const char *names[]={"k","v","g","beta"};
    const uint64_t rowbytes[]={
        (uint64_t)p->c->key_heads*128*4,(uint64_t)p->c->value_heads*128*2,
        (uint64_t)p->c->value_heads*4,(uint64_t)p->c->value_heads*4};
    uint32_t max_rows=p->view.layout->gdn.core.max_rows;
    check(replay.base<max_rows && p->options.slots==5);
    for(unsigned layer=0,li=0;layer<p->c->layers;++layer) {
        if(p->c->layer_types[layer]!=LIE_QWEN_LINEAR)continue;
        check(li<LINEAR);
        for(unsigned f=0;f<4;++f) {
            lie_cuda_span source=p->view.gdn.fields.buffers[fields[f]];
            size_t offset=((size_t)replay.bank*LINEAR+li)*max_rows*rowbytes[f]+
                          (size_t)replay.base*rowbytes[f];
            region("decode-pending",layer,names[f],source,offset,(size_t)rowbytes[f],p->stream);
        }
        ++li;++pending_captures;
    }
}
lie_status __real_lie_cuda_qwen_collective_step(lie_cuda_qwen_collective *,lie_error *);
lie_status __wrap_lie_cuda_qwen_collective_step(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_status r=__real_lie_cuda_qwen_collective_step(p,e);
    if(r!=LIE_OK || p->phase!=LIE_QCOL_IDLE || p->options.slots!=5)return r;
    unsigned slot=UINT32_MAX;
    for(unsigned i=0;i<p->options.slots;++i)if(p->prompt_rows[i]==PROMPT) {
        check(slot==UINT32_MAX);slot=i;
    }
    if(slot==UINT32_MAX)return r;
    check(captured_slot==UINT32_MAX || captured_slot==slot);
    uint32_t position=p->positions[slot];
    if(position==PROMPT && !prefill_captures) {
        captured_slot=slot;capture_state(p,slot,"prefill",position);++prefill_captures;
    }
    if(position==LAST && !decode_captures) {
        capture_state(p,slot,"decode",position);capture_pending(p,slot);++decode_captures;
    }
    return r;
}

lie_status __real_lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *,const lie_cuda_sampling_streams_args *,lie_cuda_sampling_streams_ticket *,lie_error *);
lie_status __wrap_lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *p,
    const lie_cuda_sampling_streams_args *a,lie_cuda_sampling_streams_ticket *ticket,lie_error *e) {
    if(!prefill_captures)return __real_lie_cuda_sampling_streams_begin(p,a,ticket,e);
    unsigned ordinal=sampling_calls++;
    check(ordinal<OUTPUTS && p && a && p->options.vocabulary==248320 &&
          a->streams==1 && a->source_rows==1 && a->single==(ordinal==0) &&
          a->starts && a->starts[0]==0 && a->starts[1]==1 &&
          a->slots && a->slots[0]==captured_slot &&
          a->positions && a->positions[0]==PROMPT+ordinal);
    char name[128];int n=snprintf(name,sizeof(name),"logits-%03u",ordinal);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,a->logits.data,(size_t)p->options.vocabulary*2,p->stream);
    return __real_lie_cuda_sampling_streams_begin(p,a,ticket,e);
}
__attribute__((destructor)) static void finish(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(sampling_calls==OUTPUTS && prefill_captures==1 &&
          decode_captures==1 && pending_captures==LINEAR);
    fprintf(stderr,"Collective State/logits capture complete: logits=%u frontiers=2 pending_layers=%u\n",
            sampling_calls,pending_captures);
}
