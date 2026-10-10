/* SPDX-License-Identifier: MIT */
/* Read-only diagnostic linked separately; never part of a production target. */
/* Path witness clone of cuda_qwen_cycle_model_capture.c; source SHA256 4baea736c7e936b76c3ea82e4c4d1874bbe920a48a0709971e16df24284b510a. */
#include "lie/cuda_qwen_state.h"
#include "lie/cuda_linear_cycle.h"
#include "cuda_qwen_cycle_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_sampling.h"
#include "lie/cuda_qwen_graph.h"
#include "lie/cuda_linear_layer.h"
#include "lie/cuda_attn_layer.h"
#include "lie/cuda_head.h"
#include <inttypes.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PROMPT=131072, OUTPUTS=256, LAST=131327, LINEAR=36 };
static unsigned sampling_calls,cycle_calls,prefill_captures,decode_captures,input_captures;
static void check_at(int ok,const char *file,int line,const char *expression) {
    if(!ok) { fprintf(stderr,"State/logits capture contract failed at %s:%d: %s\n",file,line,expression);exit(90); }
}
#define check(ok) check_at((ok),__FILE__,__LINE__,#ok)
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


static void pending_state(lie_cuda_qwen_state *s) {
    lie_qwen_state_cycle *x=s->cycle;check(x && x->decode_seen && x->layers==LINEAR);
    lie_cuda_gdn_cycle *p=x->owner;lie_cuda_gdn_cycle_layout *z=&p->layout;lie_pending_rows_status st;
    check(lie_pending_rows_snapshot(x->core,&st,NULL)==LIE_OK && st.phase==LIE_PENDING_IDLE &&
          st.accepted_rounds==OUTPUTS-1 && st.pending_streams==1 && st.current_parity==1);
    uint32_t bank=1-st.current_parity;
    uint64_t count_at=((z->i32_bytes+7u)&~UINT64_C(7))+z->i64_bytes;
    const int32_t *kept=(const int32_t *)((const char *)p->host+count_at);
    const int32_t *starts=(const int32_t *)p->host+p->tables.info.starts;
    check(p->options.max_streams==1 && kept[0]==1 && starts[0]==0 && starts[1]==1);

    for(unsigned li=0;li<LINEAR;++li) {
        unsigned layer=li+li/3;const lie_cuda_qwen_layer_state *l=&s->layer[layer];
        region("pending",layer,"recurrent",l->recurrent[x->selected],0,l->recurrent[x->selected].bytes,s->stream);
        region("pending",layer,"other-recurrent",l->recurrent[1-x->selected],0,l->recurrent[1-x->selected].bytes,s->stream);
        region("pending",layer,"conv",l->convolution[x->selected],0,l->convolution[x->selected].bytes,s->stream);
        region("pending",layer,"projection",p->arena,z->projection+(uint64_t)li*z->projection_bytes,16480u*2u,s->stream);
        const uint64_t base[]={z->k,z->v,z->g,z->beta},stride[]={z->key_bytes,z->value_bytes,z->gate_bytes,z->gate_bytes};
        const size_t live[]={16u*128u*4u,48u*128u*2u,48u*4u,48u*4u};const char *names[]={"k","v","g","beta"};
        for(unsigned previous=0;previous<2;++previous)for(unsigned i=0;i<4;++i) {
            char field[64];int n=snprintf(field,sizeof(field),"%s%s",previous?"previous-":"",names[i]);check(n>0 && (size_t)n<sizeof(field));
            uint64_t index=(uint64_t)(bank^previous)*LINEAR+li;
            region("pending",layer,field,p->arena,base[i]+index*stride[i],live[i],s->stream);
        }
    }
    snapshot("pending-final-q",(char *)p->arena.data+z->q,16u*128u*4u,s->stream);
    snapshot("pending-final-y",(char *)p->arena.data+z->y,48u*128u*2u,s->stream);
    snapshot("pending-final-out",(char *)p->arena.data+z->out,48u*128u*2u,s->stream);
    snapshot("pending-final-xs",(char *)p->arena.data+z->xs,48u*16u,s->stream);
    const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];
    int n=snprintf(path,sizeof(path),"%s/pending-state.json",root);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wx");check(f!=NULL);
    check(fprintf(f,"{\"position\":%u,\"accepted_rounds\":%" PRIu64 ",\"pending_streams\":%u,\"scratch_parity\":%u,\"selected_bank\":%u,\"held_rows\":[%d]}\n",
        s->status.position,st.accepted_rounds,st.pending_streams,st.current_parity,x->selected,starts[0])>0);check(!fclose(f));
}
lie_status __real_lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t accept,lie_error *e) {
    lie_status r=__real_lie_cuda_qwen_state_resolve(s,t,accept,e);if(r!=LIE_OK || !accept)return r;
    lie_cuda_qwen_state_status st;check(lie_cuda_qwen_state_snapshot(s,&st,e)==LIE_OK && !st.numerical_status && !st.holds);
    if(st.phase==LIE_QWEN_STATE_COMMITTING)return r;
    check(st.phase==LIE_QWEN_STATE_IDLE);
    if(st.position==PROMPT) { check(!prefill_captures++);capture_state(s,"prefill",st.position); }
    return r;
}
lie_status __real_lie_cuda_qwen_state_poll(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t *,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_poll(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t *done,lie_error *e) {
    int committing=s->status.phase==LIE_QWEN_STATE_COMMITTING;
    lie_status r=__real_lie_cuda_qwen_state_poll(s,t,done,e);if(r!=LIE_OK || !committing || !*done)return r;
    check(s->status.phase==LIE_QWEN_STATE_IDLE && !s->status.numerical_status && !s->status.holds);
    if(s->status.position==LAST) {check(!decode_captures++);capture_state(s,"decode",LAST);pending_state(s);}
    return r;
}
lie_status __real_lie_cuda_linear_cycle_enqueue(const lie_cuda_linear_cycle_args *,lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t,
    const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
lie_status __wrap_lie_cuda_linear_cycle_enqueue(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t li,
    const lie_cuda_hc_writeback_args *in,const lie_cuda_hc_prompt_profile profiles[2],uint32_t qualified,lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    unsigned ordinal=cycle_calls++;check(li==ordinal%LINEAR && ordinal<(OUTPUTS-1)*LINEAR && a->round.front.rows==1);
    lie_status r=__real_lie_cuda_linear_cycle_enqueue(a,p,t,li,in,profiles,qualified,guard,out,e);if(r!=LIE_OK)return r;
    if(ordinal/LINEAR==OUTPUTS-2) {
        unsigned layer=li+li/3;lie_cuda_span *rs=a->round.tree.state_loans.data,*cs=a->round.front.conv_loans.data;
        region("decode-input",layer,"recurrent",rs[0],0,rs[0].bytes,a->round.front.stream);
        region("decode-input",layer,"conv",cs[0],0,cs[0].bytes,a->round.front.stream);++input_captures;
    }
    return r;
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
    check(sampling_calls==OUTPUTS && cycle_calls==(OUTPUTS-1)*LINEAR && prefill_captures==1 && decode_captures==1 && input_captures==LINEAR);
    fprintf(stderr,"Original cycle model capture: logits=%u complete_commit_frontiers=2 selected_decode_layers=%u\n",sampling_calls,cycle_calls);
}
