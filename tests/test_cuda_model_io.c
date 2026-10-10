/* SPDX-License-Identifier: MIT */
/* Embedding and final mixer/head only, not full-model generation. */
#include "model_io_fixture.h"
#include "lie/qwen_io_weights.h"
#include "lie/qwen_hc_weights.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) do { cudaError_t r=(x);if(r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while(0)
extern cudaError_t lie_test_embedding(const void*,const void*,unsigned,unsigned,unsigned,unsigned,void*,cudaStream_t);
extern cudaError_t lie_test_qmm_envelope(const void*,const void*,unsigned,unsigned,unsigned,unsigned,unsigned,void*,cudaStream_t);
extern lie_status lie_cuda_head_check(const lie_cuda_head_args *,lie_error *);
static cudaStream_t stream;static void *allocations[256];static unsigned allocated;static uint64_t allocation_bytes;static lie_error error;
static double maximum_bound_ratio;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { if(!n)return (lie_cuda_span){0};CHECK(allocated<256);void *p;CUDA(cudaMalloc(&p,n));allocations[allocated++]=p;allocation_bytes+=n;return (lie_cuda_span){p,n}; }
static lie_cuda_span slice(lie_cuda_span s,size_t at,size_t n) { CHECK(at<=s.bytes && n<=s.bytes-at);return (lie_cuda_span){(char*)s.data+at,n}; }
static void upload(lie_cuda_span s,const void *p,size_t n) { CHECK(n<=s.bytes);CUDA(cudaMemcpyAsync(s.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span s) { void *p=malloc(s.bytes);CHECK(p);CUDA(cudaMemcpyAsync(p,s.data,s.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void same(lie_cuda_span a,const void *want) { void *got=readback(a);CHECK(!memcmp(got,want,a.bytes));free(got); }
static void exact(lie_cuda_span a,lie_cuda_span b) { CHECK(a.bytes==b.bytes);void *p=readback(b);same(a,p);free(p); }
static void fill(lie_cuda_span s,int value) { if(s.bytes)CUDA(cudaMemsetAsync(s.data,value,s.bytes,stream)); }
static void sentinel(lie_cuda_span s) { unsigned char *p=readback(s);for(size_t i=0;i<s.bytes;++i)CHECK(p[i]==0xa5);free(p); }
static void flag(lie_cuda_span s,unsigned want) { unsigned *p=readback(s);if(*p!=want)fprintf(stderr,"Status %u, expected %u\n",*p,want);CHECK(*p==want);free(p); }
static uint16_t bf16(float f) { uint32_t u;memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static void pattern(unsigned char *p,const lie_affine4_layout *l,unsigned seed) {
    for(size_t i=0;i<l->words_bytes;++i)p[i]=(unsigned char)(i*73+i/11+seed*31);
    for(size_t i=0;i<(size_t)l->rows*(l->columns/32);++i) {
        ((uint16_t*)(p+l->scales_offset))[i]=bf16((float)(1+(i+seed)%5)/512);
        ((uint16_t*)(p+l->biases_offset))[i]=bf16(-((float)((i+seed)%7)+4)/512);
    }
}
static void embedding(unsigned rows,unsigned vocab,unsigned dims,unsigned copies,lie_cuda_span raw,const lie_affine4_layout *layout) {
    lie_cuda_embedding_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.vocab=vocab,.dims=dims,.copies=copies,.stream=stream};
    lie_cuda_embedding_sizes z;ok(lie_cuda_embedding_layout(&a,&z,&error));
    a.ids=device(z.ids);a.words=slice(raw,0,z.words);a.scales=slice(raw,layout->scales_offset,z.parameters);a.biases=slice(raw,layout->biases_offset,z.parameters);
    a.output=device(z.output);a.status=device(4);a.upstream_status=device(4);fill(a.upstream_status,0);
    int *ids=malloc(z.ids);CHECK(ids);for(unsigned r=0;r<rows;++r)ids[r]=(int)(r%4==0?0:r%4==1?vocab-1:r%4==2?vocab/2:(r*7919)%vocab);upload(a.ids,ids,z.ids);
    lie_cuda_span reference=device(z.output);CUDA(lie_test_embedding(a.ids.data,raw.data,rows,vocab,dims,copies,reference.data,stream));
    ok(lie_cuda_embedding_enqueue(&a,&error));CUDA(cudaStreamSynchronize(stream));flag(a.status,0);exact(a.output,reference);
    /* Unguarded and chunked lookups retain exact row identity. */
    lie_cuda_embedding_args b=a;b.upstream_status=(lie_cuda_span){0};fill(a.output,0xa5);ok(lie_cuda_embedding_enqueue(&b,&error));CUDA(cudaStreamSynchronize(stream));exact(a.output,reference);
    for(unsigned at=0;at<rows;) { unsigned count=at?7:1;if(count>rows-at)count=rows-at;b=a;b.rows=count;
        b.ids=slice(a.ids,at*4,count*4);b.output=slice(a.output,(size_t)at*copies*dims*2,(size_t)count*copies*dims*2);
        fill(b.output,0xa5);ok(lie_cuda_embedding_enqueue(&b,&error));at+=count;
    }
    CUDA(cudaStreamSynchronize(stream));exact(a.output,reference);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ok(lie_cuda_embedding_enqueue(&a,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    for(unsigned i=0;i<2;++i) { CUDA(cudaGraphLaunch(exec,stream)); }CUDA(cudaStreamSynchronize(stream));exact(a.output,reference);flag(a.status,0);
    const int invalid[]={-1,(int)vocab,INT32_MIN,INT32_MAX};
    for(unsigned i=0;i<4;++i) { upload(slice(a.ids,(rows-1)*4,4),&invalid[i],4);fill(a.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));
        flag(a.status,LIE_EMBEDDING_ID);sentinel(slice(a.output,(size_t)(rows-1)*copies*dims*2,(size_t)copies*dims*2));
    }
    upload(a.ids,ids,z.ids);
    /* Selected NaN scale and BF16 overflow: offending group is not written. */
    uint16_t *saved=readback(slice(a.scales,0,2));uint16_t value=0x7fc0;upload(slice(a.scales,0,2),&value,2);fill(a.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_EMBEDDING_NUMERIC);
    for(unsigned c=0;c<copies;++c) { sentinel(slice(a.output,c*dims*2,64)); }upload(slice(a.scales,0,2),saved,2);free(saved);
    saved=readback(slice(a.scales,0,2));void *saved_word=readback(slice(a.words,0,4));unsigned overflow_word=0xffffffffu;value=0x7f7f;
    upload(slice(a.scales,0,2),&value,2);upload(slice(a.words,0,4),&overflow_word,4);fill(a.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_EMBEDDING_NUMERIC);
    for(unsigned c=0;c<copies;++c) { sentinel(slice(a.output,c*dims*2,64)); }
    upload(slice(a.scales,0,2),saved,2);upload(slice(a.words,0,4),saved_word,4);free(saved);free(saved_word);
    unsigned stop=1;upload(a.upstream_status,&stop,4);fill(a.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_EMBEDDING_UPSTREAM);sentinel(a.output);flag(a.upstream_status,1);
    /* Guard must protect uninitialized IDs AND every table plane. */
    b=a;b.ids=device(z.ids);b.words=device(z.words);b.scales=device(z.parameters);b.biases=device(z.parameters);
    ok(lie_cuda_embedding_enqueue(&b,&error));CUDA(cudaStreamSynchronize(stream));sentinel(a.output);flag(a.status,LIE_EMBEDDING_UPSTREAM);
    stop=0;upload(a.upstream_status,&stop,4);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));exact(a.output,reference);flag(a.status,0);same(a.ids,ids);flag(a.upstream_status,0);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));free(ids);
}
static void head_chunks(lie_cuda_head_args *a,const void *baseline) {
    lie_cuda_hc_sizes s;ok(lie_cuda_hc_layout(&a->mixer,&s,&error));unsigned rows=a->mixer.rows;
    for(unsigned at=0;at<rows;) {
        unsigned count=at?7:1;if(count>rows-at)count=rows-at;unsigned saved=allocated;
        lie_cuda_head_args b=*a;b.mixer.rows=count;b.projection.m=count;lie_cuda_hc_sizes t;ok(lie_cuda_hc_layout(&b.mixer,&t,&error));
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) {
            if(i<=LIE_HC_PSS)b.mixer.buffers[i]=slice(a->mixer.buffers[i],(size_t)at*s.bytes[i]/rows,t.bytes[i]);
            else if(i>LIE_HC_SCALE && i<LIE_HC_DOWN_WORDS)b.mixer.buffers[i]=device(t.bytes[i]);
        }
        b.projection.x=b.mixer.buffers[LIE_HC_MIXED];b.projection.sums=b.mixer.buffers[LIE_HC_MIX_SUMS];
        b.projection.output=slice(a->projection.output,(size_t)at*a->projection.n*2,(size_t)count*a->projection.n*2);fill(b.projection.output,0xa5);
        ok(lie_cuda_head_enqueue(&b,&error));CUDA(cudaStreamSynchronize(stream));flag(b.status,0);same(b.projection.output,(const char*)baseline+(size_t)at*a->projection.n*2);
        while(allocated>saved) { CUDA(cudaFree(allocations[--allocated])); }at+=count;
    }
}
static void head(unsigned rows,unsigned dims,unsigned copies,unsigned low,unsigned vocab,unsigned mode,lie_cuda_span raw,const lie_affine4_layout *layout,
                 lie_qwen_hc_weights *mixer,lie_qwen_norm_mode norm,float epsilon) {
    lie_cuda_head_args a=lie_test_head_make(rows,dims,copies,low,vocab,mode,stream,device);lie_cuda_hc_args *h=&a.mixer;h->epsilon=epsilon;
    lie_cuda_hc_sizes hs;ok(lie_cuda_hc_layout(h,&hs,&error));fill(a.upstream_status,0);
    uint16_t *input=malloc(hs.bytes[LIE_HC_H]);float *scale=malloc(hs.bytes[LIE_HC_SCALE]);CHECK(input&&scale);
    for(size_t i=0;i<hs.bytes[LIE_HC_H]/2;++i)input[i]=bf16(((int)((i*73+i/13)%251)-125)/64.0f);
    if(mixer)ok(lie_qwen_hc_weights_scale(mixer,norm,scale,hs.bytes[LIE_HC_SCALE],&error));
    else for(size_t i=0;i<hs.bytes[LIE_HC_SCALE]/4;++i)scale[i]=1+(float)(i%7)/64;
    upload(h->buffers[LIE_HC_H],input,hs.bytes[LIE_HC_H]);upload(h->buffers[LIE_HC_SCALE],scale,hs.bytes[LIE_HC_SCALE]);
    lie_cuda_hc_writeback_args init={.abi_version=1,.struct_bytes=sizeof(init),.rows=rows,.dims=dims,.streams=copies,.stream=stream,.h=h->buffers[LIE_HC_H],.hout=h->buffers[LIE_HC_H],.pss=h->buffers[LIE_HC_PSS]};
    ok(lie_cuda_hc_writeback_enqueue(&init,&error));CUDA(cudaStreamSynchronize(stream));void *pss=readback(h->buffers[LIE_HC_PSS]);
    for(unsigned up=0;up<2;++up) {
        lie_affine4_layout r,f;unsigned n=up?dims*copies:low,k=up?low:dims*copies;
        ok(lie_affine4_plan(n,k,0,&r,&error));ok(lie_affine4_plan(n,k,1,&f,&error));unsigned char *host=malloc(r.bytes),*packed=malloc(f.bytes);CHECK(host&&packed);
        if(mixer)ok(lie_qwen_hc_weights_matrix(mixer,up,host,r.bytes,&error));else pattern(host,&r,up+1);
        ok(lie_affine4_pack(n,k,host,r.bytes,packed,f.bytes,&error));unsigned id=up?LIE_HC_UP_WORDS:LIE_HC_DOWN_WORDS;
        upload(h->buffers[id],packed,f.words_bytes);upload(h->buffers[id+1],packed+f.scales_offset,f.biases_offset-f.scales_offset);upload(h->buffers[id+2],packed+f.biases_offset,f.bytes-f.biases_offset);free(host);free(packed);
    }
    lie_affine4_layout frag;ok(lie_affine4_plan(vocab,dims,1,&frag,&error));unsigned char *host=readback(raw),*packed=malloc(frag.bytes);CHECK(packed);
    ok(lie_affine4_pack(vocab,dims,host,layout->bytes,packed,frag.bytes,&error));free(host);
    upload(a.projection.words,packed,frag.words_bytes);upload(a.projection.scales,packed+frag.scales_offset,frag.biases_offset-frag.scales_offset);upload(a.projection.biases,packed+frag.biases_offset,frag.bytes-frag.biases_offset);free(packed);
    lie_cuda_span *spans[24];lie_test_head_spans(&a,spans);void *immutable[24]={0};
    for(unsigned i=0;i<24;++i)if(i<=LIE_HC_SCALE || (i>=LIE_HC_DOWN_WORDS && i<=20))immutable[i]=readback(*spans[i]);
    ok(lie_cuda_head_enqueue(&a,&error));CUDA(cudaStreamSynchronize(stream));flag(a.status,0);void *baseline=readback(a.projection.output);
    /* Composition identity with the separately qualified HC and projection. */
    ok(lie_cuda_hc_enqueue(h,&error));ok(lie_cuda_qmm_enqueue_summed(&a.projection,&error));CUDA(cudaStreamSynchronize(stream));same(a.projection.output,baseline);
    /* All vocabulary entries: independent GPU FP64 projection envelope, using
     * produced mixed activations; no CPU original-weight numerical forward. */
    size_t count=(size_t)rows*vocab;lie_cuda_span values=device(count*4),oracle=device(count*16);lie_cuda_qmm_args q=a.projection;q.output_f32=1;q.output=values;
    ok(lie_cuda_qmm_enqueue_summed(&q,&error));CUDA(lie_test_qmm_envelope(raw.data,q.x.data,rows,vocab,dims,dims,mode,oracle.data,stream));CUDA(cudaStreamSynchronize(stream));
    float *v=readback(values);double *o=readback(oracle);uint16_t *bits=baseline;
    for(size_t i=0;i<count;++i) { double delta=fabs((double)v[i]-o[2*i]),bound=o[2*i+1];
        if(!(isfinite(v[i]) && isfinite(bound) && delta<=bound))fprintf(stderr,"Head envelope %zu: %.9g vs %.17g bound %.9g\n",i,v[i],o[2*i],bound);
        CHECK(isfinite(v[i]) && isfinite(bound) && delta<=bound && bits[i]==bf16(v[i]));if(delta/bound>maximum_bound_ratio)maximum_bound_ratio=delta/bound;
    }
    free(v);free(o);head_chunks(&a,baseline);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ok(lie_cuda_head_enqueue(&a,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    for(unsigned i=0;i<2;++i) { CUDA(cudaGraphLaunch(exec,stream)); }CUDA(cudaStreamSynchronize(stream));same(a.projection.output,baseline);flag(a.status,0);
    /* A late poisoned logit and mixed activation exercise both status bits. */
    uint16_t nan=0x7fc0;upload(slice(a.projection.output,a.projection.output.bytes-2,2),&nan,2);ok(lie_cuda_head_check(&a,&error));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_HEAD_LOGITS);
    upload(a.projection.output,baseline,a.projection.output.bytes);lie_cuda_span last=slice(h->buffers[LIE_HC_MIXED],hs.bytes[LIE_HC_MIXED]-2,2);void *saved=readback(last);upload(last,&nan,2);ok(lie_cuda_head_check(&a,&error));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_HEAD_MIXED);upload(last,saved,2);free(saved);
    float nanf=NAN;upload(slice(h->buffers[LIE_HC_SCALE],0,4),&nanf,4);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_HEAD_MIXED|LIE_HEAD_LOGITS);upload(h->buffers[LIE_HC_SCALE],scale,hs.bytes[LIE_HC_SCALE]);
    unsigned stop=1;upload(a.upstream_status,&stop,4);fill(a.projection.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));flag(a.status,LIE_HEAD_UPSTREAM);sentinel(a.projection.output);flag(a.upstream_status,1);
    /* Fresh, deliberately uninitialized inputs/weights/scratch must be skipped. */
    lie_cuda_head_args blocked=lie_test_head_make(rows,512,1,32,129,mode,stream,device);upload(blocked.upstream_status,&stop,4);fill(blocked.projection.output,0xa5);
    ok(lie_cuda_head_enqueue(&blocked,&error));CUDA(cudaStreamSynchronize(stream));flag(blocked.status,LIE_HEAD_UPSTREAM);sentinel(blocked.projection.output);
    stop=0;upload(a.upstream_status,&stop,4);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));same(a.projection.output,baseline);flag(a.status,0);
    for(unsigned i=0;i<24;++i)if(immutable[i]) { same(*spans[i],immutable[i]);free(immutable[i]); }
    same(h->buffers[LIE_HC_H],input);same(h->buffers[LIE_HC_PSS],pss);free(pss);free(input);free(scale);free(baseline);CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));
}
int main(int argc,char **argv) {
    CHECK(argc==5 && (!strcmp(argv[2],"decode") || !strcmp(argv[2],"prefill")));unsigned mode=!strcmp(argv[2],"prefill"),rows=0,copies=0;
    const unsigned allowed[]={1,7,33};for(unsigned i=0;i<3;++i) { char v[8];snprintf(v,sizeof(v),"%u",allowed[i]);if(!strcmp(argv[3],v))rows=allowed[i]; }CHECK(rows);
    for(unsigned i=1;i<=8;i*=2) { char v[8];snprintf(v,sizeof(v),"%u",i);if(!strcmp(argv[4],v))copies=i; }CHECK(copies);
    lie_weight_index *idx=NULL;lie_qwen_io_weights *io=NULL;lie_qwen_hc_weights *mixer=NULL;lie_qwen_io_weight_layout wl={0};lie_qwen_hc_weight_layout ml={0};lie_qwen_norm_convention norm={0};
    lie_qwen_mlx_config c={.hidden=512,.vocab=129,.hc_streams=copies,.hc_lowrank=32,.rms_epsilon=1e-6};unsigned original=strcmp(argv[1],"synthetic")!=0;
    if(original) {
        ok(lie_weight_index_open(argv[1],&idx,&error));ok(lie_qwen_mlx_config_load(idx,&c,&error));CHECK(c.hidden==2560 && c.hc_streams==4 && c.hc_lowrank==320);
        ok(lie_qwen_io_weights_open(idx,&c,&io,&error));ok(lie_qwen_io_weights_layout(io,&wl,&error));ok(lie_qwen_norm_detect(idx,&c,&norm,&error));
        ok(lie_qwen_hc_weights_open(idx,&c,"language_model.model.hyper_connection_mixer",0,&mixer,&error));ok(lie_qwen_hc_weights_layout(mixer,&ml,&error));
    }
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    lie_affine4_layout layout;ok(lie_affine4_plan(c.vocab,c.hidden,0,&layout,&error));lie_cuda_span raw[2];unsigned char *host[2];
    for(unsigned i=0;i<2;++i) { host[i]=malloc(layout.bytes);CHECK(host[i]);if(io)ok(lie_qwen_io_weights_read(io,i,0,c.vocab,host[i],layout.bytes,&error));else pattern(host[i],&layout,i);
        raw[i]=device(layout.bytes);upload(raw[i],host[i],layout.bytes);
    }
    embedding(rows,c.vocab,c.hidden,copies,raw[0],&layout);
    head(rows,c.hidden,c.hc_streams,c.hc_lowrank,c.vocab,mode,raw[1],&layout,mixer,norm.mode,(float)c.rms_epsilon);
    for(unsigned i=0;i<2;++i) { same(raw[i],host[i]);free(host[i]); }
    if(!original) {
        const unsigned dimensions[]={32,64,96,160};
        for(unsigned i=0;i<4;++i) { unsigned saved=allocated;lie_affine4_layout small;ok(lie_affine4_plan(3,dimensions[i],0,&small,&error));unsigned char *p=malloc(small.bytes);CHECK(p);pattern(p,&small,i);
            lie_cuda_span rawsmall=device(small.bytes);upload(rawsmall,p,small.bytes);embedding(rows,3,dimensions[i],copies,rawsmall,&small);same(rawsmall,p);free(p);
            while(allocated>saved) { CUDA(cudaFree(allocations[--allocated])); }
        }
    }
    printf("{\"scope\":\"%s-embedding-and-final-head-only\",\"rows\":%u,\"prefill\":%u,\"vocab\":%u,\"dims\":%u,\"copies\":%u,\"hc_streams\":%u,\"payload_bytes\":%llu,\"norm_payload_bytes\":%llu,\"embedding_gpu_fp64_exact\":true,\"head_decomposed_exact\":true,\"head_bound_ratio\":%.9g,\"head_full_vocab_checked\":true,\"chunk_exact\":true,\"graph_replays\":2,\"fault_recovery\":true,\"uninitialized_guards\":true,\"weights_inputs_immutable\":true,\"cumulative_device_allocation_bytes\":%llu}\n",
        original?"original-weight":"synthetic",rows,mode,c.vocab,c.hidden,copies,c.hc_streams,(unsigned long long)(wl.payload_bytes+ml.payload_bytes),(unsigned long long)norm.payload_bytes,maximum_bound_ratio,(unsigned long long)allocation_bytes);
    while(allocated) { CUDA(cudaFree(allocations[--allocated])); }CUDA(cudaStreamDestroy(stream));lie_qwen_hc_weights_close(&mixer);lie_qwen_io_weights_close(&io);lie_weight_index_close(&idx);
    puts("CUDA embedding/final head: PASS (NOT FULL-MODEL INFERENCE; NOT PERFORMANCE)");return 0;
}
