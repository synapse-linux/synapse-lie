/* SPDX-License-Identifier: MIT */
/* Read-only diagnostic linked separately; never part of a production target. */
#include "lie/cuda_qwen_state.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_sampling.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROMPT=131072, OUTPUTS=256, LAST=131327, LINEAR=36 };
static unsigned sampling_calls,gdn_calls,prefill_captures,decode_captures,input_captures;
static void check(int ok) {
    if(!ok) { fputs("State/logits capture contract failed\n",stderr);exit(90); }
}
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
static void capture_state(lie_cuda_qwen_state *s,const char *kind,unsigned position) {
    lie_error e={0};lie_cuda_qwen_state_view v;const lie_qwen_mlx_config *c;
    const lie_cuda_qwen_state_options *o;
    check(lie_cuda_qwen_state_borrow(s,&v,&e)==LIE_OK);
    check(lie_cuda_qwen_state_configuration(s,&c,&o,&e)==LIE_OK);
    check(c->layers==48 && c->ple_count==1 && o->capacity==262144 && o->kv_bits==8 && c->index_ratio==4);
    unsigned first=!strcmp(kind,"prefill")?0:PROMPT;
    for(unsigned i=0;i<c->layers;++i) {
        const lie_cuda_qwen_layer_state *l=&v.layers[i];
        check(c->layer_types[i]==(i%4==3?LIE_QWEN_ATTENTION:LIE_QWEN_LINEAR));
        if(c->layer_types[i]==LIE_QWEN_LINEAR) {
            if(first)continue;
            region(kind,i,"recurrent",l->recurrent[v.current],0,(size_t)l->recurrent[v.current].bytes,v.stream);
            region(kind,i,"conv",l->convolution[v.current],0,(size_t)l->convolution[v.current].bytes,v.stream);
        } else {
            check(c->layer_types[i]==LIE_QWEN_ATTENTION);
            size_t kv=(size_t)c->kv_heads*c->head_dim,scale=kv/32*2,index=(size_t)c->index_dim*2;
            size_t rows=position-first,blocks=position/c->index_ratio-first/c->index_ratio;
            region(kind,i,"k",l->k,(size_t)first*kv,rows*kv,v.stream);
            region(kind,i,"v",l->v,(size_t)first*kv,rows*kv,v.stream);
            region(kind,i,"ks",l->k_scales,(size_t)first*scale,rows*scale,v.stream);
            region(kind,i,"vs",l->v_scales,(size_t)first*scale,rows*scale,v.stream);
            region(kind,i,"ikc",l->index_keys,(size_t)first*index,rows*index,v.stream);
            /* Only complete, consumed pools: no unused partial block/slack. */
            region(kind,i,"pooled",l->pooled,(size_t)(first/c->index_ratio)*index,blocks*index,v.stream);
        }
    }
    char name[128];int n=snprintf(name,sizeof(name),"%s-ple-tail",kind);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,v.ple[0].tail[v.current].data,(size_t)v.ple[0].tail[v.current].bytes,v.stream);
    n=snprintf(name,sizeof(name),"%s-history",kind);check(n>0 && (size_t)n<sizeof(name));
    /* History is an immutable host loan; never submit it as a device pointer. */
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");
    check(root && v.history_tokens==c->ngram_size-1 && v.history_tokens>0 && v.history_tokens<=3);
    int64_t history[3];for(unsigned i=0;i<v.history_tokens;++i)history[i]=v.history[i];
    char path[1024];n=snprintf(path,sizeof(path),"%s/%s.bin",root,name);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wbx");check(f!=NULL);
    check(fwrite(history,8,v.history_tokens,f)==v.history_tokens);check(fclose(f)==0);
}

lie_status __real_lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t accept,lie_error *e) {
    lie_status r=__real_lie_cuda_qwen_state_resolve(s,t,accept,e);if(r!=LIE_OK || !accept)return r;
    lie_cuda_qwen_state_status status;check(lie_cuda_qwen_state_snapshot(s,&status,e)==LIE_OK);
    check(status.phase==LIE_QWEN_STATE_IDLE && !status.numerical_status && !status.holds);
    if(status.position==PROMPT) { check(!prefill_captures++);capture_state(s,"prefill",status.position); }
    if(status.position==LAST) { check(!decode_captures++);capture_state(s,"decode",status.position); }
    return r;
}

lie_status __real_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned ordinal=gdn_calls++,pass=ordinal/LINEAR;
    check(pass<64+OUTPUTS-1 && a->nk==16 && a->nv==48);
    if(pass==64+OUTPUTS-2) {
        check(a->rows==1 && a->mode==LIE_GDN_DECODE);
        unsigned li=ordinal%LINEAR;
        unsigned layer=li+li/3; /* Three linear layers, then one attention layer. */
        region("decode-input",layer,"recurrent",a->buffers[LIE_GDN_STATE_IN],0,
               (size_t)a->buffers[LIE_GDN_STATE_IN].bytes,a->stream);
        region("decode-input",layer,"conv",a->buffers[LIE_GDN_CONV_IN],0,
               (size_t)a->buffers[LIE_GDN_CONV_IN].bytes,a->stream);
        ++input_captures;
    }
    return __real_lie_cuda_gdn_guard_enqueue(a,guard,e);
}

lie_status __real_lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *,lie_error *);
lie_status __wrap_lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *a,lie_error *e) {
    unsigned ordinal=sampling_calls++;check(ordinal<OUTPUTS && a->position==PROMPT+ordinal && a->vocab==248320);
    char name[128];int n=snprintf(name,sizeof(name),"logits-%03u",ordinal);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,a->logits.data,(size_t)a->vocab*2,a->stream);
    lie_status r=__real_lie_cuda_sampling_enqueue(a,e);if(r!=LIE_OK)return r;
    n=snprintf(name,sizeof(name),"sample-%03u",ordinal);check(n>0 && (size_t)n<sizeof(name));
    snapshot(name,a->output.data,sizeof(lie_cuda_sampling_result),a->stream);return r;
}
__attribute__((destructor)) static void finish(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(sampling_calls==OUTPUTS && gdn_calls==(64+OUTPUTS-1)*LINEAR &&
          prefill_captures==1 && decode_captures==1 && input_captures==LINEAR);
    fprintf(stderr,"State/logits capture complete: logits=%u committed_frontiers=2 linear_inputs=%u\n",sampling_calls,input_captures);
}
