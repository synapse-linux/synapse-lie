/* SPDX-License-Identifier: MIT */
/* Current serial-path diagnostic linked separately; never part of production. */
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
/* The current prompt calls serial_prefill directly; only decode enters the
 * guarded serial chain observed below. */
enum { OBSERVED_PREFILL_PASSES=0 };
_Static_assert(PROMPT>0 && OUTPUTS>1,
               "State/logits capture requires a nonempty prompt and decode");
static unsigned sampling_calls,gdn_calls,prefill_captures,decode_captures,input_captures;
#define check(ok) do { \
    if(!(ok)) { \
        fprintf(stderr,"State/logits capture contract failed at line %d: %s " \
                "(sampling=%u gdn=%u prefill=%u decode=%u inputs=%u)\n", \
                __LINE__,#ok,sampling_calls,gdn_calls,prefill_captures, \
                decode_captures,input_captures); \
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
static void capture_state(lie_cuda_qwen_collective *p,const char *kind,unsigned position) {
    const lie_qwen_mlx_config *c=p->c;
    const lie_cuda_qwen_slot_layout *layout=&p->view.layout->state;
    const lie_cuda_qwen_slot_view *v=p->view.states;
    /* One physical reserve row is part of the selected serial cache layout. */
    check(c && v && c->layers==48 && c->ple_count==1 && p->options.capacity==262145 &&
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

lie_status __real_lie_qcol_serial_commit(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status __wrap_lie_qcol_serial_commit(lie_cuda_qwen_collective *p,uint32_t keep,lie_error *e) {
    lie_status r=__real_lie_qcol_serial_commit(p,keep,e);if(r!=LIE_OK)return r;
    unsigned position=p->positions[0];
    if(position==PROMPT) {check(!prefill_captures++);capture_state(p,"prefill",position);}
    if(position==LAST) {check(!decode_captures++);capture_state(p,"decode",position);}
    return r;
}

static void observe_gdn(const lie_cuda_gdn_args *a) {
    unsigned ordinal=gdn_calls++,pass=ordinal/LINEAR;
    check(pass<OBSERVED_PREFILL_PASSES+OUTPUTS-1 && a->nk==16 && a->nv==48);
    if(pass==OBSERVED_PREFILL_PASSES+OUTPUTS-2) {
        check(a->rows==1 && a->mode==LIE_GDN_DECODE);
        unsigned li=ordinal%LINEAR;
        unsigned layer=li+li/3; /* Three linear layers, then one attention layer. */
        region("decode-input",layer,"recurrent",a->buffers[LIE_GDN_STATE_IN],0,
               (size_t)a->buffers[LIE_GDN_STATE_IN].bytes,a->stream);
        region("decode-input",layer,"conv",a->buffers[LIE_GDN_CONV_IN],0,
               (size_t)a->buffers[LIE_GDN_CONV_IN].bytes,a->stream);
        ++input_captures;
    }
}
/* The current C17 serial owner calls this entry directly. */
lie_status __real_lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    if(prefill_captures)observe_gdn(a);
    return __real_lie_cuda_gdn_serial_guard_enqueue(a,guard,e);
}

lie_status __real_lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *,const lie_cuda_sampling_streams_args *,lie_cuda_sampling_streams_ticket *,lie_error *);
lie_status __wrap_lie_cuda_sampling_streams_begin(lie_cuda_sampling_streams *p,
    const lie_cuda_sampling_streams_args *a,lie_cuda_sampling_streams_ticket *ticket,lie_error *e) {
    if(!prefill_captures)return __real_lie_cuda_sampling_streams_begin(p,a,ticket,e);
    unsigned ordinal=sampling_calls++;
    check(ordinal<OUTPUTS && p && a && p->options.vocabulary==248320 &&
          a->streams==1 && a->source_rows==1 && a->single==1 &&
          a->starts && a->starts[0]==0 && a->starts[1]==1 &&
          a->positions && a->positions[0]==PROMPT+ordinal);
    char name[128];int n=snprintf(name,sizeof(name),"logits-%03u",ordinal);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,a->logits.data,(size_t)p->options.vocabulary*2,p->stream);
    return __real_lie_cuda_sampling_streams_begin(p,a,ticket,e);
}
__attribute__((destructor)) static void finish(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(sampling_calls==OUTPUTS && gdn_calls==(OBSERVED_PREFILL_PASSES+OUTPUTS-1)*LINEAR &&
          prefill_captures==1 && decode_captures==1 && input_captures==LINEAR);
    fprintf(stderr,"State/logits capture complete: logits=%u committed_frontiers=2 linear_inputs=%u\n",sampling_calls,input_captures);
}
