/* SPDX-License-Identifier: MIT */
/* Read-only 4K diagnostic, never linked into a production target. */
#include "lie/cuda_attn_prep.h"
#include "lie/cuda_attention.h"
#include "lie/cuda_hc.h"
#include "lie/cuda_gdn_block.h"
#include "lie/cuda_sampling.h"
#include "lie/cuda_moe.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned prep_calls, score_calls, attention_calls, hc_calls;
static unsigned gdn_calls, block_calls, sampling_calls;
static unsigned moe_calls, moe_writeback_captured;
static void check(int ok) {
    if (!ok) { fputs("QSA prefix capture contract failed\n",stderr);exit(90); }
}
static unsigned position(const void *p,void *stream) {
    unsigned n;
    check(cudaMemcpyAsync(&n,p,4,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);return n;
}
static void snapshot(const char *kind,unsigned ordinal,const char *field,
                     const void *p,size_t bytes,void *stream) {
    if(getenv("LIE_MOE_PREFIX_CAPTURE")) {
        int keep=!strcmp(kind,"sampling") || (!strcmp(kind,"hc") && ordinal>=167 && ordinal<=168) ||
                 ((!strcmp(kind,"moe") || !strcmp(kind,"moe-wb")) && ordinal==83);
        if(!keep)return;
    } else if(getenv("LIE_ATTN_HC_PREFIX_CAPTURE")) {
        int keep=!strcmp(kind,"sampling") || (!strcmp(kind,"hc") && ordinal>=166 && ordinal<=168) ||
                 (!strcmp(kind,"attn") && ordinal>=160 && ordinal<=167) || (!strcmp(kind,"prep") && ordinal==20);
        if(!keep)return;
    } else if(getenv("LIE_GDN_PREFIX_CAPTURE") && strcmp(kind,"gdn") && strcmp(kind,"sampling") &&
       (strcmp(kind,"hc") || ordinal!=168))return;
    const char *root=getenv("LIE_QSA_PREFIX_CAPTURE_DIR");check(root && bytes && p);
    void *host=malloc(bytes);check(host!=NULL);
    check(cudaMemcpyAsync(host,p,bytes,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);
    char name[1024];int n=snprintf(name,sizeof(name),"%s/%s-%03u-%s.bin",root,kind,ordinal,field);
    check(n>0 && (size_t)n<sizeof(name));FILE *f=fopen(name,"wb");check(f!=NULL);
    check(fwrite(host,1,bytes,f)==bytes);check(fclose(f)==0);free(host);
}
/* Dense rows do not consume IDs; never read their uninitialized scratch or
 * sparse-row padding. Zero padding exists only in this host witness. */
static void snapshot_ids(const lie_cuda_attention_args *a,unsigned call) {
    if(call<160 || call>167)return;
    unsigned counts[256],sparse[256];size_t bytes=256u*2052u*4u;
    unsigned *host=calloc(1,bytes);check(host!=NULL);
    check(cudaMemcpyAsync(counts,a->counts.data,sizeof(counts),cudaMemcpyDeviceToHost,(cudaStream_t)a->stream)==cudaSuccess);
    check(cudaMemcpyAsync(sparse,a->sparse.data,sizeof(sparse),cudaMemcpyDeviceToHost,(cudaStream_t)a->stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)a->stream)==cudaSuccess);
    for(unsigned row=0;row<256;++row) {
        check(counts[row]>0 && counts[row]<=2051 && sparse[row]<=1);
        if(sparse[row])check(cudaMemcpyAsync(host+(size_t)row*2052,(const char*)a->ids.data+(size_t)row*2052*4,
                                            (size_t)counts[row]*4,cudaMemcpyDeviceToHost,(cudaStream_t)a->stream)==cudaSuccess);
    }
    check(cudaStreamSynchronize((cudaStream_t)a->stream)==cudaSuccess);
    const char *root=getenv("LIE_QSA_PREFIX_CAPTURE_DIR");check(root!=NULL);
    char name[1024];int n=snprintf(name,sizeof(name),"%s/attn-%03u-ids-used.bin",root,call);
    check(n>0 && (size_t)n<sizeof(name));FILE *f=fopen(name,"wb");check(f!=NULL);
    check(fwrite(host,1,bytes,f)==bytes);check(fclose(f)==0);free(host);
}
lie_status __real_lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned call=prep_calls++,chunk=call/12,p=position(a->position.data,a->stream);
    check(call<24 && a->rows==2048 && p==chunk*2048 && a->capacity==262144 && a->bits==8 && a->rope_mode==0);
    snapshot("prep",call,"projected-last",(const char*)a->projected.data+2047u*13952u*2u,13952u*2u,a->stream);
    if (call%12==0 || (getenv("LIE_ATTN_HC_PREFIX_CAPTURE") && call==20)) {
        snapshot("prep",call,"projected",a->projected.data,2048u*13952u*2u,a->stream);
        snapshot("prep",call,"q-scale",a->q_scale.data,256u*4u,a->stream);
        snapshot("prep",call,"k-scale",a->k_scale.data,256u*4u,a->stream);
        snapshot("prep",call,"i-scale",a->i_scale.data,128u*4u,a->stream);
        snapshot("prep",call,"inv-freq",a->inv_freq.data,32u*4u,a->stream);
    }
    lie_status st=__real_lie_cuda_attn_prep_guard_enqueue(a,guard,e);if(st!=LIE_OK)return st;
    snapshot("prep",call,"iq",a->iq.data,2048u*1024u,a->stream);
    snapshot("prep",call,"ikc",a->index_keys.data,(size_t)(p+2048)*128u*2u,a->stream);
    snapshot("prep",call,"status",a->status.data,4,a->stream);
    if (call%12==0 || (getenv("LIE_ATTN_HC_PREFIX_CAPTURE") && call==20)) {
        snapshot("prep",call,"q",a->q.data,2048u*6144u*2u,a->stream);
        unsigned full=getenv("LIE_ATTN_HC_PREFIX_CAPTURE") && call==20;
        snapshot("prep",call,"kc",(const char*)a->k.data+(full?0:(size_t)p*512),(full?4096u:2048u)*512u,a->stream);
        snapshot("prep",call,"vc",(const char*)a->v.data+(full?0:(size_t)p*512),(full?4096u:2048u)*512u,a->stream);
        snapshot("prep",call,"ks",(const char*)a->k_scales.data+(full?0:(size_t)p*32),(full?4096u:2048u)*32u,a->stream);
        snapshot("prep",call,"vs",(const char*)a->v_scales.data+(full?0:(size_t)p*32),(full?4096u:2048u)*32u,a->stream);
    }
    return st;
}
lie_status __real_lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned call=score_calls++,chunk=call/96,p=position(a->position.data,a->stream);
    check(call<192 && a->rows==256 && p==chunk*2048+(call%8)*256);
    lie_status st=__real_lie_cuda_qsa_score_guarded_enqueue(a,guard,e);if(st!=LIE_OK)return st;
    if (call%8==7) {
        unsigned ordinal=call/8;
        snapshot("pool",ordinal,"pooled",a->pooled.data,(size_t)(p+256)/4*128*2,a->stream);
        snapshot("pool",ordinal,"scale",a->scale.data,128*4,a->stream);
        snapshot("pool",ordinal,"status",a->pool_status.data,4,a->stream);
        if(chunk) snapshot("pool",ordinal,"scores-last",(const char*)a->scores.data+(size_t)255*65536*4,1024*4,a->stream);
    }
    return st;
}
lie_status __real_lie_cuda_attention_enqueue(const lie_cuda_attention_args *,lie_error *);
lie_status __wrap_lie_cuda_attention_enqueue(const lie_cuda_attention_args *a,lie_error *e) {
    unsigned call=attention_calls++;check(call<192 && a->rows==256);
    lie_status st=__real_lie_cuda_attention_enqueue(a,e);if(st!=LIE_OK)return st;
    if(getenv("LIE_ATTN_HC_PREFIX_CAPTURE")) {
        snapshot("attn",call,"out",a->out.data,256u*6144u*2u,a->stream);
        if(!getenv("LIE_MOE_PREFIX_CAPTURE"))snapshot_ids(a,call);
        snapshot("attn",call,"counts",a->counts.data,256u*4u,a->stream);
        snapshot("attn",call,"sparse",a->sparse.data,256u*4u,a->stream);
    }
    snapshot("attn",call,"out-last",(const char*)a->out.data+255u*6144u*2u,6144u*2u,a->stream);
    snapshot("attn",call,"status",a->status.data,4,a->stream);return st;
}
lie_status __real_lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status st=__real_lie_cuda_hc_guard_enqueue(a,guard,e);if(st!=LIE_OK || a->rows!=2048)return st;
    unsigned call=hc_calls++;check(call<192 && a->dims==2560 && a->streams==4);
    unsigned all=call%96==0 || (getenv("LIE_GDN_PREFIX_CAPTURE") && call==168) ||
                 (getenv("LIE_ATTN_HC_PREFIX_CAPTURE") && call>=166 && call<=168);
    const char *norm=a->buffers[LIE_HC_NORMED].data,*mixed=a->buffers[LIE_HC_MIXED].data;
    snapshot("hc",call,"normed",norm+(all?0:2047u*20480u),all?2048u*20480u:20480u,a->stream);
    snapshot("hc",call,"mixed",mixed+(all?0:2047u*5120u),all?2048u*5120u:5120u,a->stream);
    if(getenv("LIE_ATTN_HC_PREFIX_CAPTURE")) {
        snapshot("hc",call,"h",a->buffers[LIE_HC_H].data,2048u*20480u,a->stream);
        snapshot("hc",call,"pss",a->buffers[LIE_HC_PSS].data,2048u*160u,a->stream);
    }
    if(getenv("LIE_MOE_PREFIX_CAPTURE") && a->has_inject)
        snapshot("hc",call,"inject",a->buffers[LIE_HC_INJECT].data,2048u*4u*2u,a->stream);
    snapshot("hc",call,"mix-sums",(const char*)a->buffers[LIE_HC_MIX_SUMS].data+2047u*320u,320u,a->stream);
    return st;
}
lie_status __real_lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned call=moe_calls++;
    if(!getenv("LIE_MOE_PREFIX_CAPTURE") || call!=83)
        return __real_lie_cuda_moe_pairs_guard_enqueue(a,guard,e);
    check(a->plan.rows==2048 && a->plan.prefill==1 && a->dims==2560 &&
          a->input_stride==2560 && a->plan.slots==11 && a->plan.experts==513);
    snapshot("moe",call,"x",a->x.data,2048u*2560u*2u,a->plan.stream);
    lie_status st=__real_lie_cuda_moe_pairs_guard_enqueue(a,guard,e);if(st!=LIE_OK)return st;
    const lie_cuda_span fields[]={a->logits,a->plan.picks,a->weights,a->act,a->pair_output};
    const char *names[]={"logits","picks","weights","act","y"};
    const size_t bytes[]={2048u*513u*4u,2048u*11u*4u,2048u*11u*4u,
                          (size_t)2048*11*a->width*2,2048u*11u*2560u*2u};
    for(unsigned i=0;i<5;++i)snapshot("moe",call,names[i],fields[i].data,bytes[i],a->plan.stream);
    snapshot("moe",call,"status",(const char*)a->plan.counts.data+8,4,a->plan.stream);
    return st;
}
lie_status __real_lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span guard,lie_error *e) {
    if(!getenv("LIE_MOE_PREFIX_CAPTURE") || moe_calls!=84 || a->mode!=2 || moe_writeback_captured)
        return __real_lie_cuda_hc_writeback_guard_enqueue(a,guard,e);
    check(a->rows==2048 && a->dims==2560 && a->streams==4 && a->slots==11 && !a->y_f32);
    moe_writeback_captured=1;
    snapshot("moe-wb",83,"h",a->h.data,2048u*20480u,a->stream);
    snapshot("moe-wb",83,"inject",a->inject.data,2048u*4u*2u,a->stream);
    lie_status st=__real_lie_cuda_hc_writeback_guard_enqueue(a,guard,e);if(st!=LIE_OK)return st;
    snapshot("moe-wb",83,"hout",a->hout.data,2048u*20480u,a->stream);
    snapshot("moe-wb",83,"pss",a->pss.data,2048u*160u,a->stream);return st;
}
lie_status __real_lie_cuda_gdn_block_guard_enqueue_summed(const lie_cuda_gdn_block_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_gdn_block_guard_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned call=block_calls++,chunk=call/36;
    if(!getenv("LIE_GDN_PREFIX_CAPTURE") || call%36!=27)return __real_lie_cuda_gdn_block_guard_enqueue_summed(a,guard,e);
    check(call<72 && a->input.m==2048 && a->input.k==2560 && a->output.n==2560);
    snapshot("gdn",chunk,"input",a->input.x.data,2048u*2560u*2u,a->input.stream);
    snapshot("gdn",chunk,"mix-sums",a->input.sums.data,2048u*80u*4u,a->input.stream);
    lie_status st=__real_lie_cuda_gdn_block_guard_enqueue_summed(a,guard,e);if(st!=LIE_OK)return st;
    snapshot("gdn",chunk,"branch",a->output.output.data,2048u*2560u*2u,a->output.stream);return st;
}
lie_status __real_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned call=gdn_calls++,chunk=call/36;
    if(!getenv("LIE_GDN_PREFIX_CAPTURE") || call%36!=27)return __real_lie_cuda_gdn_guard_enqueue(a,guard,e);
    check(call<72 && a->rows==2048 && a->mode==LIE_GDN_PREFILL && a->nk==16 && a->nv==48);
    const unsigned before[]={LIE_GDN_PROJECTION,LIE_GDN_CONV_IN,LIE_GDN_STATE_IN,LIE_GDN_CONV_WEIGHT,LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM};
    const char *bn[]={"projection","conv-in","state-in","conv-weight","a-log","dt-bias","norm"};
    const size_t bz[]={2048u*16480u*2u,3u*10240u*2u,48u*128u*128u*4u,10240u*4u*2u,48u*4u,48u*4u,128u*2u};
    for(unsigned i=0;i<7;++i)snapshot("gdn",chunk,bn[i],a->buffers[before[i]].data,bz[i],a->stream);
    lie_status st=__real_lie_cuda_gdn_guard_enqueue(a,guard,e);if(st!=LIE_OK)return st;
    const unsigned after[]={LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y,LIE_GDN_OUTPUT,LIE_GDN_SUMS,LIE_GDN_STATE_OUT,LIE_GDN_CONV_OUT};
    const char *an[]={"q","k","v","g","beta","y","output","sums","state-out","conv-out"};
    const size_t az[]={2048u*16u*128u*4u,2048u*16u*128u*4u,2048u*48u*128u*2u,2048u*48u*4u,2048u*48u*4u,2048u*48u*128u*2u,2048u*48u*128u*2u,2048u*48u*4u*4u,48u*128u*128u*4u,3u*10240u*2u};
    for(unsigned i=0;i<10;++i)snapshot("gdn",chunk,an[i],a->buffers[after[i]].data,az[i],a->stream);
    return st;
}
lie_status __real_lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *,lie_error *);
lie_status __wrap_lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *a,lie_error *e) {
    unsigned call=sampling_calls++;check(call==0 && a->vocab==248320 && a->position==4096);
    snapshot("sampling",call,"logits",a->logits.data,248320u*2u,a->stream);
    lie_status st=__real_lie_cuda_sampling_enqueue(a,e);if(st!=LIE_OK)return st;
    snapshot("sampling",call,"result",a->output.data,sizeof(lie_cuda_sampling_result),a->stream);return st;
}
static void finish(void) {
    check(prep_calls==24 && score_calls==192 && attention_calls==192 && hc_calls==192);
    check(gdn_calls==72 && block_calls==72 && sampling_calls==1);
    if(getenv("LIE_MOE_PREFIX_CAPTURE"))check(moe_calls==96 && moe_writeback_captured==1);
    printf("{\"event\":\"qsa-prefix-capture-complete\",\"prep\":%u,\"scores\":%u,\"attention\":%u,\"hc\":%u}\n",prep_calls,score_calls,attention_calls,hc_calls);
}
__attribute__((constructor)) static void start(void) {check(atexit(finish)==0);}
