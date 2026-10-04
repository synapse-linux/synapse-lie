/* SPDX-License-Identifier: MIT */
/* Diagnostic observers only: synchronize/copy borrowed GPU rows without
 * modifying operands, production objects, choices or model state. */
#include "lie/cuda_hc.h"
#include "lie/cuda_embedding.h"
#include "lie/cuda_ple.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_moe.h"
#include "lie/sampling.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned hc_calls, ple_calls, gdn_calls, embedding_calls;
static unsigned moe_calls, moe_writeback_captured;
/* Updated from the validated position by the initial prefill sample, before
 * any decode call. Prompt-only observations keep the original default. */
static unsigned capture_round=1;
static int snapshot_in(const char *root,const char *kind,unsigned ordinal,const char *field,
                    const void *device,size_t row_bytes,unsigned rows,
                    unsigned all,void *stream,const char *dtype) {
    if(!root)return 0;
    size_t count=all?rows:1,n=row_bytes*count;
    const char *src=device;if(!all)src+=(rows-1)*row_bytes;
    void *host=malloc(n);if(!host)return 0;
    cudaError_t r=cudaMemcpyAsync(host,src,n,cudaMemcpyDeviceToHost,(cudaStream_t)stream);
    if(r==cudaSuccess)r=cudaStreamSynchronize((cudaStream_t)stream);
    char path[1024];int z=snprintf(path,sizeof(path),"%s/%s-%03u-%s.%s",root,kind,ordinal,field,dtype);
    if(r!=cudaSuccess || z<0 || (size_t)z>=sizeof(path)) { free(host);return 0; }
    FILE *f=fopen(path,"wb");if(!f) { free(host);return 0; }
    size_t written=fwrite(host,1,n,f);int code=fclose(f);free(host);
    if(written!=n || code)return 0;
    fprintf(stdout,"{\"event\":\"activation\",\"kind\":\"%s\",\"ordinal\":%u,\"field\":\"%s\",\"rows\":%u,\"captured_rows\":%zu,\"row_bytes\":%zu,\"dtype\":\"%s\"}\n",kind,ordinal,field,rows,count,row_bytes,dtype);
    fflush(stdout);return 1;
}
static int snapshot(const char *kind,unsigned ordinal,const char *field,
                    const void *device,size_t row_bytes,unsigned rows,
                    unsigned all,void *stream,const char *dtype) {
    return snapshot_in(getenv("LIE_ACTIVATIONS_DIR"),kind,ordinal,field,device,row_bytes,rows,all,stream,dtype);
}
/* Read-only frontier trace of linear layer1 at every selected AR step.
 * Numerical/runtime sources and the completed diagnostic target stay separate. */
static int gdn_frontier(const lie_cuda_gdn_args *a,unsigned call,unsigned after) {
    const char *root=getenv("LIE_FRONTIER_TRACE_DIR");
    if(!root || call<36 || call%36!=1 || call/36>capture_round)return 1;
    if(a->rows!=1 || a->nk!=16 || a->nv!=48)return 0;
    char kind[64];int n=snprintf(kind,sizeof(kind),"prefix-%03u-gdn",64+call/36);
    if(n<0 || (size_t)n>=sizeof(kind))return 0;
    const unsigned fields[]={LIE_GDN_STATE_IN,LIE_GDN_CONV_IN,LIE_GDN_PROJECTION,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_OUTPUT,LIE_GDN_SUMS};
    const char *names[]={"state-in","conv-in","projection","k","v","g","beta","output","sums"};
    const char *types[]={"f32","bf16","bf16","f32","bf16","f32","f32","bf16","f32"};
    const unsigned bytes[]={48*128*128*4,3*10240*2,((2*16+2*48)*128+2*48)*2,16*128*4,48*128*2,48*4,48*4,48*128*2,48*4*4};
    for(unsigned i=after?3:0;i<(after?9:3);++i)
        if(!a->buffers[fields[i]].data || !snapshot_in(root,kind,1,names[i],a->buffers[fields[i]].data,bytes[i],1,1,a->stream,types[i]))return 0;
    return 1;
}
lie_status __real_lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) {
    unsigned ordinal=hc_calls++;
    unsigned decode=getenv("LIE_CAPTURE_FIRST_DECODE")!=NULL;
    unsigned first=capture_round*97;
    if(getenv("LIE_LOGITS_CAPTURE_POSITION") && (!decode || ordinal<first || ordinal>=first+97))return __real_lie_cuda_hc_guard_enqueue(a,g,e);
    if(decode)ordinal-=first;
    unsigned all=ordinal<(getenv("LIE_CAPTURE_EARLY_FULL")?8u:2u);
    const lie_cuda_span *b=a->buffers;
    if(!snapshot("hc",ordinal,"h",b[LIE_HC_H].data,a->dims*a->streams*2,a->rows,all,a->stream,"bf16") ||
       !snapshot("hc",ordinal,"pss",b[LIE_HC_PSS].data,a->dims/256*a->streams*4,a->rows,all,a->stream,"f32"))return LIE_BACKEND_FAILED;
    lie_status r=__real_lie_cuda_hc_guard_enqueue(a,g,e);if(r!=LIE_OK)return r;
    const unsigned fields[]={LIE_HC_NORMED,LIE_HC_NORM_SUMS,LIE_HC_DOWN,LIE_HC_ACT,LIE_HC_ACT_SUMS,LIE_HC_UP,LIE_HC_MIXED,LIE_HC_MIX_SUMS};
    const char *names[]={"normed","norm_sums","down","act","act_sums","up","mixed","mix_sums"};
    const unsigned sizes[]={a->dims*a->streams*2,a->dims*a->streams/32*4,(a->low+a->has_inject*a->streams)*2,a->low*2,a->low/32*4,a->dims*a->streams*2,a->dims*2,a->dims/32*4};
    for(unsigned i=0;i<8;++i) {
        /* Original fused decode does not compute these scratch fields. */
        if(decode && (i==1 || i==2 || i==5))continue;
        if(!snapshot("hc",ordinal,names[i],b[fields[i]].data,sizes[i],a->rows,all,a->stream,i==1 || i==4 || i==7?"f32":"bf16"))return LIE_BACKEND_FAILED;
    }
    if(a->has_inject && !snapshot("hc",ordinal,"inject",b[LIE_HC_INJECT].data,a->streams*2,a->rows,all,a->stream,"bf16"))return LIE_BACKEND_FAILED;
    return r;
}

lie_status __real_lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) {
    unsigned call=moe_calls++,first=capture_round*48,count=getenv("LIE_CAPTURE_ALL_MOE")?48u:1u;
    if(!getenv("LIE_CAPTURE_MOE") || call<first || call>=first+count)return __real_lie_cuda_moe_pairs_guard_enqueue(a,g,e);
    unsigned ordinal=call-first;
    if(a->plan.prefill!=1 || a->plan.rows!=1 || a->dims!=2560)return LIE_INVALID;
    if(!snapshot("moe",ordinal,"x",a->x.data,a->dims*2,1,1,a->plan.stream,"bf16"))return LIE_BACKEND_FAILED;
    lie_status r=__real_lie_cuda_moe_pairs_guard_enqueue(a,g,e);if(r!=LIE_OK)return r;
    const lie_cuda_span fields[]={a->logits,a->plan.picks,a->weights,a->act,a->pair_output};
    const char *names[]={"logits","picks","weights","act","y"},*types[]={"f32","i32","f32","bf16","bf16"};
    const unsigned bytes[]={a->plan.experts*4,a->plan.slots*4,a->plan.slots*4,a->plan.slots*a->width*2,a->plan.slots*a->dims*2};
    for(unsigned i=0;i<5;++i)if(!snapshot("moe",ordinal,names[i],fields[i].data,bytes[i],1,1,a->plan.stream,types[i]))return LIE_BACKEND_FAILED;
    fprintf(stdout,"{\"event\":\"moe_capture\",\"rows\":1,\"dims\":%u,\"width\":%u,\"slots\":%u,\"experts\":%u,\"ordinal\":%u,\"expert_prefill\":1,\"y_dtype\":\"bf16\"}\n",a->dims,a->width,a->plan.slots,a->plan.experts,call);fflush(stdout);
    return r;
}

lie_status __real_lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span g,lie_error *e) {
    unsigned first=capture_round*48,count=getenv("LIE_CAPTURE_ALL_MOE")?48u:1u;
    if(!getenv("LIE_CAPTURE_MOE") || moe_calls<=first || moe_calls>first+count || a->mode!=2 || moe_writeback_captured==moe_calls)return __real_lie_cuda_hc_writeback_guard_enqueue(a,g,e);
    moe_writeback_captured=moe_calls;unsigned ordinal=moe_calls-first-1;
    if(a->rows!=1 || a->dims!=2560 || a->streams!=4 || a->y_f32)return LIE_INVALID;
    if(!snapshot("moe-wb",ordinal,"h",a->h.data,a->dims*a->streams*2,1,1,a->stream,"bf16") ||
       !snapshot("moe-wb",ordinal,"inject",a->inject.data,a->streams*2,1,1,a->stream,"bf16"))return LIE_BACKEND_FAILED;
    lie_status r=__real_lie_cuda_hc_writeback_guard_enqueue(a,g,e);if(r!=LIE_OK)return r;
    if(!snapshot("moe-wb",ordinal,"hout",a->hout.data,a->dims*a->streams*2,1,1,a->stream,"bf16") ||
       !snapshot("moe-wb",ordinal,"pss",a->pss.data,a->dims/256*a->streams*4,1,1,a->stream,"f32"))return LIE_BACKEND_FAILED;
    fprintf(stdout,"{\"event\":\"moe_writeback_capture\",\"rows\":1,\"dims\":2560,\"streams\":4,\"slots\":%u,\"y_f32\":0}\n",a->slots);fflush(stdout);
    return r;
}
lie_status __real_lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *,lie_error *);
lie_status __wrap_lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) {
    unsigned ordinal=embedding_calls++;
    lie_status r=__real_lie_cuda_embedding_enqueue(a,e);if(r!=LIE_OK)return r;
    if(getenv("LIE_LOGITS_CAPTURE_POSITION") && (!getenv("LIE_CAPTURE_FIRST_DECODE") || ordinal!=capture_round))return r;
    return snapshot("embedding",0,"h",a->output.data,a->dims*a->copies*2,a->rows,1,a->stream,"bf16")?r:LIE_BACKEND_FAILED;
}
lie_status __real_lie_cuda_ple_enqueue(const lie_cuda_ple_args *,lie_error *);
lie_status __wrap_lie_cuda_ple_enqueue(const lie_cuda_ple_args *a,lie_error *e) {
    unsigned ordinal=ple_calls++;
    if(getenv("LIE_LOGITS_CAPTURE_POSITION") && (!getenv("LIE_CAPTURE_FIRST_DECODE") || ordinal!=capture_round))return __real_lie_cuda_ple_enqueue(a,e);
    if(getenv("LIE_CAPTURE_FIRST_DECODE"))ordinal=0;
    if(!snapshot("ple",ordinal,"before",a->buffers[LIE_PLE_H].data,a->dims*a->streams*2,a->rows,ordinal==0,a->stream,"bf16"))return LIE_BACKEND_FAILED;
    unsigned extra=getenv("LIE_CAPTURE_PLE_INTERMEDIATES")!=NULL;
    const unsigned inputs[]={LIE_PLE_WORDS,LIE_PLE_SCALES,LIE_PLE_BIASES,LIE_PLE_NK,LIE_PLE_NQ,LIE_PLE_NC,LIE_PLE_CW,LIE_PLE_TAIL};
    const char *input_names[]={"words","scales","biases","nk","nq","nc","cw","tail"};
    const char *input_types[]={"i32","bf16","bf16","f32","f32","f32","bf16","bf16"};
    const unsigned input_bytes[]={a->heads*a->head_dim/8*4,a->heads*a->head_dim/32*2,a->heads*a->head_dim/32*2,a->dims*a->streams*4,a->dims*a->streams*4,a->dims*a->streams*4,a->dims*a->streams*a->taps*2,(a->taps-1)*a->dilation*a->dims*a->streams*2};
    if(extra)for(unsigned i=0;i<8;++i) {
        unsigned rows=i<3?a->rows:1;
        if(!snapshot("ple",ordinal,input_names[i],a->buffers[inputs[i]].data,input_bytes[i],rows,1,a->stream,input_types[i]))return LIE_BACKEND_FAILED;
    }
    if(getenv("LIE_CAPTURE_PLE_WEIGHTS")) {
        const lie_cuda_qmm_args *projections[]={&a->key,&a->value};
        const char *names[]={"key","value"};
        for(unsigned i=0;i<2;++i) {
            const lie_cuda_qmm_args *q=projections[i];lie_cuda_qmm_sizes sizes;
            if(lie_cuda_qmm_plan(q,&sizes,e)!=LIE_OK)return LIE_BACKEND_FAILED;
            const lie_cuda_span planes[]={q->words,q->scales,q->biases};
            const uint64_t bytes[]={sizes.words_bytes,sizes.parameter_bytes,sizes.parameter_bytes};
            const char *fields[]={"words","scales","biases"};
            for(unsigned j=0;j<3;++j) {
                char field[32];int n=snprintf(field,sizeof(field),"%s-%s",names[i],fields[j]);
                if(n<0 || (size_t)n>=sizeof(field) || bytes[j]>UINT32_MAX ||
                   !snapshot("ple",ordinal,field,planes[j].data,(unsigned)bytes[j],1,1,a->stream,j?"bf16":"i32"))return LIE_BACKEND_FAILED;
            }
            fprintf(stdout,"{\"event\":\"ple_projection_capture\",\"projection\":\"%s\",\"n\":%u,\"k\":%u,\"mode\":%u,\"split_k\":%u}\n",names[i],q->n,q->k,q->mode,sizes.split_k);
        }
        fflush(stdout);
    }
    lie_status r=__real_lie_cuda_ple_enqueue(a,e);if(r!=LIE_OK)return r;
    if(!snapshot("ple",ordinal,"after",a->buffers[LIE_PLE_OUT].data,a->dims*a->streams*2,a->rows,ordinal==0,a->stream,"bf16"))return LIE_BACKEND_FAILED;
    const unsigned outputs[]={LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,LIE_PLE_VALUES,LIE_PLE_GATED,LIE_PLE_PSS,LIE_PLE_NROW};
    const char *output_names[]={"x","xs","keys","values","gated","pss","nrow"};
    const char *output_types[]={"bf16","f32","bf16","bf16","bf16","f32","bf16"};
    const unsigned output_bytes[]={a->heads*a->head_dim*2,a->heads*a->head_dim/32*4,a->dims*a->streams*2,a->dims*2,a->dims*a->streams*2,a->streams*4,a->dims*a->streams*2};
    if(extra)for(unsigned i=0;i<7;++i)
        if(!snapshot("ple",ordinal,output_names[i],a->buffers[outputs[i]].data,output_bytes[i],a->rows,1,a->stream,output_types[i]))return LIE_BACKEND_FAILED;
    return r;
}
lie_status __real_lie_sampler_bf16(lie_sampler *,const uint16_t *,size_t,uint64_t,int32_t *,lie_error *);
lie_status __wrap_lie_sampler_bf16(lie_sampler *s,const uint16_t *row,size_t n,uint64_t position,int32_t *token,lie_error *e) {
    const char *selected=getenv("LIE_LOGITS_CAPTURE_POSITION");uint64_t target=64;
    if(selected) {
        char *end=NULL;unsigned long long value=strtoull(selected,&end,10);
        if(!*selected || strspn(selected,"0123456789")!=strlen(selected) || !end || *end || value<64 || value>319)return LIE_INVALID;
        target=value;
        capture_round=(unsigned)(target-64);
        if(position!=target)return __real_lie_sampler_bf16(s,row,n,position,token,e);
    }
    fprintf(stdout,"{\"event\":\"capture_counts\",\"hc\":%u,\"ple\":%u,\"gdn\":%u,\"position\":%llu,\"vocab\":%zu}\n",hc_calls,ple_calls,gdn_calls,(unsigned long long)position,n);
    fflush(stdout);
    /* The fixed64-token prompt performs one full forward per output. A selected
     * decode position observes logits only; earlier calls remain unchanged. */
    if(position!=target || n!=248320 || hc_calls!=(target-63)*97 || ple_calls!=target-63 || gdn_calls!=(target-63)*36)return LIE_BACKEND_FAILED;
    const char *root=getenv("LIE_ACTIVATIONS_DIR");if(!root)return LIE_INVALID;
    char path[1024];int z=snprintf(path,sizeof(path),"%s/logits.bf16",root);
    if(z<0 || (size_t)z>=sizeof(path))return LIE_INVALID;
    FILE *f=fopen(path,"wb");if(!f)return LIE_BACKEND_FAILED;
    size_t written=fwrite(row,2,n,f);int code=fclose(f);if(written!=n || code)return LIE_BACKEND_FAILED;
    return __real_lie_sampler_bf16(s,row,n,position,token,e);
}

lie_status __real_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    unsigned ordinal=gdn_calls++;
    unsigned call=ordinal;
    if(!gdn_frontier(a,call,0))return LIE_BACKEND_FAILED;
    unsigned decode=getenv("LIE_CAPTURE_FIRST_DECODE")!=NULL;
    unsigned first=capture_round*36;
    if(getenv("LIE_LOGITS_CAPTURE_POSITION") && (!decode || ordinal<first || ordinal>=first+36)) {
        lie_status r=__real_lie_cuda_gdn_guard_enqueue(a,guard,e);
        if(r==LIE_OK && !gdn_frontier(a,call,1))return LIE_BACKEND_FAILED;
        return r;
    }
    if(decode)ordinal-=first;
    unsigned all=ordinal<(getenv("LIE_CAPTURE_EARLY_FULL")?3u:1u);
    unsigned replay=decode && getenv("LIE_CAPTURE_GDN_REPLAY");
    unsigned state_layer=getenv("LIE_CAPTURE_SECOND_GDN_STATE")?1u:0u;
    if(replay && ordinal==state_layer) {
        if(!snapshot("gdn",ordinal,"state-in",a->buffers[LIE_GDN_STATE_IN].data,a->nv*128u*128u*4u,1,1,a->stream,"f32") ||
           !snapshot("gdn",ordinal,"conv-in",a->buffers[LIE_GDN_CONV_IN].data,3u*(2*a->nk+a->nv)*128u*2u,1,1,a->stream,"bf16"))return LIE_BACKEND_FAILED;
    }
    lie_status r=__real_lie_cuda_gdn_guard_enqueue(a,guard,e);if(r!=LIE_OK)return r;
    const unsigned fields[]={LIE_GDN_PROJECTION,LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y,LIE_GDN_OUTPUT,LIE_GDN_SUMS};
    const char *names[]={"projection","q","k","v","g","beta","y","output","sums"};
    const unsigned sizes[]={((2*a->nk+2*a->nv)*128+2*a->nv)*2,a->nk*128*4,a->nk*128*4,a->nv*128*2,a->nv*4,a->nv*4,a->nv*128*2,a->nv*128*2,a->nv*4*4};
    for(unsigned i=0;i<9;++i) {
        if(decode && i!=0 && i!=7 && i!=8 && !(replay && (i==2 || i==3 || i==4 || i==5)))continue;
        if(!a->buffers[fields[i]].data)return LIE_INVALID;
        if(!snapshot("gdn",ordinal,names[i],a->buffers[fields[i]].data,sizes[i],a->rows,all,a->stream,i==1 || i==2 || i==4 || i==5 || i==8?"f32":"bf16"))return LIE_BACKEND_FAILED;
    }
    if(!gdn_frontier(a,call,1))return LIE_BACKEND_FAILED;
    return r;
}
