/* SPDX-License-Identifier: MIT */
/* Original-weight HC on retained GPU activations; no CPU model forward. */
#include "../src/cuda_hc_internal.h"
#include "lie/qwen_hc_weights.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t status=(x);if (status!=cudaSuccess) { fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(status));exit(3); } } while (0)
static void ok(lie_status status,lie_error *error) {
    if (status!=LIE_OK) fprintf(stderr,"LIE: %s\n",error->message);
    CHECK(status==LIE_OK);
}
static void *load(const char *directory,const char *name,size_t bytes) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s/%s",directory,name);CHECK(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"rb");CHECK(f);void *data=malloc(bytes);CHECK(data);
    CHECK(fread(data,1,bytes,f)==bytes);CHECK(fgetc(f)==EOF && !ferror(f));CHECK(!fclose(f));return data;
}
static void upload(lie_cuda_span target,const void *data,size_t bytes,cudaStream_t stream) {
    CHECK(bytes<=target.bytes);CUDA(cudaMemcpyAsync(target.data,data,bytes,cudaMemcpyHostToDevice,stream));
    CUDA(cudaStreamSynchronize(stream));
}
static unsigned capture(const char *inputs,const char *outputs,const char *name,lie_cuda_span value,unsigned width,cudaStream_t stream) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s/%s",outputs,name);CHECK(n>0 && (size_t)n<sizeof(path));
    void *data=malloc(value.bytes);CHECK(data);CUDA(cudaMemcpyAsync(data,value.data,value.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
    FILE *f=fopen(path,"wb");CHECK(f);CHECK(fwrite(data,1,value.bytes,f)==value.bytes);CHECK(!fclose(f));
    void *expected=load(inputs,name,value.bytes);size_t exact=0;
    for (size_t i=0;i<value.bytes/width;++i) if (!memcmp((char*)data+i*width,(char*)expected+i*width,width)) ++exact;
    printf("{\"field\":\"%s\",\"elements\":%zu,\"exact_elements\":%zu,\"all_exact\":%s}\n",name,value.bytes/width,exact,exact==value.bytes/width?"true":"false");
    free(data);free(expected);return exact==value.bytes/width;
}
int main(int argc,char **argv) {
    CHECK(argc==4);const char *inputs=argv[1],*outputs=argv[2];
    lie_error error={0};lie_weight_index *index=NULL;lie_qwen_hc_weights *weights=NULL;
    lie_qwen_mlx_config config={0};lie_qwen_norm_convention convention={0};lie_qwen_hc_weight_layout wl={0};
    ok(lie_weight_index_open(argv[3],&index,&error),&error);ok(lie_qwen_mlx_config_load(index,&config,&error),&error);
    CHECK(config.hidden==2560 && config.hc_streams==4 && config.hc_lowrank==320);
    ok(lie_qwen_norm_detect(index,&config,&convention,&error),&error);
    ok(lie_qwen_hc_weights_open(index,&config,"language_model.model.layers.0.attn_hyper_connection",1,&weights,&error),&error);
    ok(lie_qwen_hc_weights_layout(weights,&wl,&error),&error);
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=64,.dims=2560,.streams=4,.low=320,.has_inject=1,.prefill=1,.epsilon=(float)config.rms_epsilon,.stream=stream};
    lie_cuda_hc_sizes sizes;ok(lie_cuda_hc_layout(&a,&sizes,&error),&error);
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) if (sizes.bytes[i]) { a.buffers[i].bytes=sizes.bytes[i];CUDA(cudaMalloc(&a.buffers[i].data,sizes.bytes[i])); }
    void *h=load(inputs,"hc-000-h.bf16",sizes.bytes[LIE_HC_H]);upload(a.buffers[LIE_HC_H],h,sizes.bytes[LIE_HC_H],stream);free(h);
    void *scale=malloc(wl.scale_bytes);CHECK(scale && wl.scale_bytes==sizes.bytes[LIE_HC_SCALE]);
    ok(lie_qwen_hc_weights_scale(weights,convention.mode,scale,wl.scale_bytes,&error),&error);upload(a.buffers[LIE_HC_SCALE],scale,wl.scale_bytes,stream);free(scale);
    for (unsigned up=0;up<2;++up) {
        unsigned n=up?a.dims*a.streams:a.low+a.streams,k=up?a.low:a.dims*a.streams;
        lie_affine4_layout raw,frag;ok(lie_affine4_plan(n,k,0,&raw,&error),&error);ok(lie_affine4_plan(n,k,1,&frag,&error),&error);
        unsigned char *data=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(data && packed);
        ok(lie_qwen_hc_weights_matrix(weights,up,data,raw.bytes,&error),&error);ok(lie_affine4_pack(n,k,data,raw.bytes,packed,frag.bytes,&error),&error);
        unsigned slot=up?LIE_HC_UP_WORDS:LIE_HC_DOWN_WORDS;
        upload(a.buffers[slot],packed,frag.words_bytes,stream);
        upload(a.buffers[slot+1],packed+frag.scales_offset,frag.biases_offset-frag.scales_offset,stream);
        upload(a.buffers[slot+2],packed+frag.biases_offset,frag.bytes-frag.biases_offset,stream);free(data);free(packed);
    }
    lie_cuda_hc_writeback_args init={.abi_version=1,.struct_bytes=sizeof(init),.rows=a.rows,.dims=a.dims,.streams=a.streams,.stream=stream,.h=a.buffers[LIE_HC_H],.hout=a.buffers[LIE_HC_H],.pss=a.buffers[LIE_HC_PSS]};
    ok(lie_cuda_hc_writeback_enqueue(&init,&error),&error);ok(lie_cuda_hc_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));
    const unsigned slots[]={LIE_HC_H,LIE_HC_PSS,LIE_HC_NORMED,LIE_HC_NORM_SUMS,LIE_HC_DOWN,LIE_HC_ACT,LIE_HC_ACT_SUMS,LIE_HC_INJECT,LIE_HC_UP,LIE_HC_MIXED,LIE_HC_MIX_SUMS};
    const char *names[]={"h.bf16","pss.f32","normed.bf16","norm_sums.f32","down.bf16","act.bf16","act_sums.f32","inject.bf16","up.bf16","mixed.bf16","mix_sums.f32"};
    unsigned exact=0;
    for (unsigned i=0;i<sizeof(slots)/sizeof(slots[0]);++i) { char name[64];snprintf(name,sizeof(name),"hc-000-%s",names[i]);exact+=capture(inputs,outputs,name,a.buffers[slots[i]],strstr(names[i],"f32")?4:2,stream); }
    printf("{\"scope\":\"first-original-weight-HC GPU diagnostic against retained original GPU captures; no complete forward or performance qualification\",\"exact_fields\":%u,\"fields\":11,\"all_exact\":%s}\n",exact,exact==11?"true":"false");
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) if (a.buffers[i].data) CUDA(cudaFree(a.buffers[i].data));
    CUDA(cudaStreamDestroy(stream));lie_qwen_hc_weights_close(&weights);lie_weight_index_close(&index);
    /* A diagnostic completes even if a downstream stage still differs. */
    return 0;
}
