/* SPDX-License-Identifier: MIT */
/* Isolate original-weight output projection/writeback on saved GPU inputs. */
#include "lie/cuda_hc.h"
#include "lie/qwen_gdn_weights.h"
#include "lie/qwen_hc_weights.h"
#include "../src/cuda_hc_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if(r!=cudaSuccess) { fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(r));exit(3); } } while (0)
static void ok(lie_status s,lie_error *e) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",e->message);CHECK(s==LIE_OK); }
static void *read_file(const char *root,const char *name,size_t bytes) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s/%s",root,name);CHECK(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"rb");CHECK(f);void *p=malloc(bytes);CHECK(p);CHECK(fread(p,1,bytes,f)==bytes && fgetc(f)==EOF && !ferror(f));CHECK(!fclose(f));return p;
}
static lie_cuda_span device(size_t bytes) { lie_cuda_span s={.bytes=bytes};CUDA(cudaMalloc(&s.data,bytes));return s; }
static void upload_file(lie_cuda_span s,const char *root,const char *name) {
    void *p=read_file(root,name,s.bytes);CUDA(cudaMemcpy(s.data,p,s.bytes,cudaMemcpyHostToDevice));free(p);
}
static void save(lie_cuda_span s,const char *root,const char *name) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s/%s",root,name);CHECK(n>0 && (size_t)n<sizeof(path));
    void *p=malloc(s.bytes);CHECK(p);CUDA(cudaMemcpy(p,s.data,s.bytes,cudaMemcpyDeviceToHost));FILE *f=fopen(path,"wb");CHECK(f);CHECK(fwrite(p,1,s.bytes,f)==s.bytes && !fclose(f));free(p);
}
int main(int argc,char **argv) {
    CHECK(argc==5);const char *input=argv[1],*reference=argv[2],*out=argv[3];
    lie_error e={0};lie_weight_index *index=NULL;lie_qwen_gdn_weights *weights=NULL;lie_qwen_mlx_config c={0};lie_qwen_gdn_weight_layout wl={0};
    ok(lie_weight_index_open(argv[4],&index,&e),&e);ok(lie_qwen_mlx_config_load(index,&c,&e),&e);
    CHECK(c.hidden==2560 && c.hc_streams==4 && c.value_heads==48);
    ok(lie_qwen_gdn_weights_open(index,&c,0,&weights,&e),&e);ok(lie_qwen_gdn_weights_layout(weights,&wl,&e),&e);
    void *raw=malloc(wl.output_raw.bytes),*packed=malloc(wl.output_frag.bytes);CHECK(raw && packed);
    ok(lie_qwen_gdn_weights_matrix(weights,1,raw,wl.output_raw.bytes,&e),&e);
    ok(lie_affine4_pack(c.hidden,c.value_heads*128,raw,wl.output_raw.bytes,packed,wl.output_frag.bytes,&e),&e);
    lie_cuda_span matrix=device(wl.output_frag.bytes);CUDA(cudaMemcpy(matrix.data,packed,matrix.bytes,cudaMemcpyHostToDevice));
    save(matrix,out,"native-packed.bin");free(raw);free(packed);
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    lie_cuda_qmm_args a={.abi_version=1,.struct_bytes=sizeof(a),.m=64,.n=c.hidden,.k=c.value_heads*128,.input_stride=c.value_heads*128,.stream=stream};
    a.x=device((size_t)a.m*a.k*2);a.sums=device((size_t)a.m*(a.k/32)*4);a.output=device((size_t)a.m*a.n*2);
    upload_file(a.x,input,"gdn-000-output.bf16");upload_file(a.sums,input,"gdn-000-sums.f32");
    a.words=(lie_cuda_span){matrix.data,wl.output_frag.words_bytes};
    a.scales=(lie_cuda_span){(char*)matrix.data+wl.output_frag.scales_offset,wl.output_frag.biases_offset-wl.output_frag.scales_offset};
    a.biases=(lie_cuda_span){(char*)matrix.data+wl.output_frag.biases_offset,wl.output_frag.bytes-wl.output_frag.biases_offset};
    lie_cuda_hc_writeback_args b={.abi_version=1,.struct_bytes=sizeof(b),.rows=64,.dims=2560,.streams=4,.mode=1,.stream=stream};
    b.h=device((size_t)64*4*2560*2);b.hout=device(b.h.bytes);b.pss=device((size_t)64*10*4*4);b.inject=device((size_t)64*4*2);
    upload_file(b.h,input,"hc-000-h.bf16");upload_file(b.inject,input,"hc-000-inject.bf16");
    lie_cuda_span original_branch=device(a.output.bytes);upload_file(original_branch,reference,"prefill-branch.bf16");
    for(unsigned mode=0;mode<3;++mode) {
        const char *name=mode==0?"prefill":mode==1?"affine":"reference";
        if(mode<2) { a.mode=mode==0?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE;ok(lie_cuda_qmm_enqueue_summed(&a,&e),&e); }
        b.branch=mode==2?original_branch:a.output;ok(lie_cuda_hc_writeback_enqueue(&b,&e),&e);CUDA(cudaStreamSynchronize(stream));
        char file[80];snprintf(file,sizeof(file),"%s-branch.bf16",name);save(b.branch,out,file);
        snprintf(file,sizeof(file),"%s-h.bf16",name);save(b.hout,out,file);
        snprintf(file,sizeof(file),"%s-pss.f32",name);save(b.pss,out,file);
        printf("{\"event\":\"projection_capture\",\"mode\":\"%s\",\"rows\":64,\"n\":2560,\"k\":6144}\n",name);
    }
    /* Isolate the next normalization on identical retained H/PSS; do not
     * feed an affine variant or let preceding model stages affect the test. */
    lie_qwen_hc_weights *hc=NULL;lie_qwen_norm_convention convention={0};lie_qwen_hc_weight_layout hl={0};
    ok(lie_qwen_norm_detect(index,&c,&convention,&e),&e);
    ok(lie_qwen_hc_weights_open(index,&c,"language_model.model.layers.0.mlp_hyper_connection",1,&hc,&e),&e);
    ok(lie_qwen_hc_weights_layout(hc,&hl,&e),&e);
    lie_cuda_hc_args norm={.abi_version=1,.struct_bytes=sizeof(norm),.rows=64,.dims=2560,.streams=4,.epsilon=(float)c.rms_epsilon,.stream=stream};
    norm.buffers[LIE_HC_H]=b.hout;norm.buffers[LIE_HC_PSS]=b.pss;
    upload_file(b.hout,input,"hc-001-h.bf16");upload_file(b.pss,input,"hc-001-pss.f32");
    norm.buffers[LIE_HC_SCALE]=device(hl.scale_bytes);norm.buffers[LIE_HC_NORMED]=device(b.h.bytes);
    norm.buffers[LIE_HC_NORM_SUMS]=device((size_t)64*10240/32*4);
    float *scales=malloc(hl.scale_bytes);CHECK(scales);
    ok(lie_qwen_hc_weights_scale(hc,convention.mode,scales,hl.scale_bytes,&e),&e);
    CUDA(cudaMemcpy(norm.buffers[LIE_HC_SCALE].data,scales,hl.scale_bytes,cudaMemcpyHostToDevice));free(scales);
    ok(lie_cuda_hc_norm(&norm,&e),&e);CUDA(cudaStreamSynchronize(stream));
    save(norm.buffers[LIE_HC_SCALE],out,"norm-scale.f32");save(norm.buffers[LIE_HC_NORMED],out,"norm-output.bf16");
    save(norm.buffers[LIE_HC_NORM_SUMS],out,"norm-sums.f32");
    printf("{\"event\":\"norm_capture\",\"rows\":64,\"dims\":2560,\"streams\":4,\"epsilon\":%.9g,\"norm_mode\":%u}\n",(double)norm.epsilon,(unsigned)convention.mode);
    CUDA(cudaFree(norm.buffers[LIE_HC_NORM_SUMS].data));CUDA(cudaFree(norm.buffers[LIE_HC_NORMED].data));
    CUDA(cudaFree(norm.buffers[LIE_HC_SCALE].data));lie_qwen_hc_weights_close(&hc);
    CUDA(cudaFree(original_branch.data));CUDA(cudaFree(b.inject.data));CUDA(cudaFree(b.pss.data));CUDA(cudaFree(b.hout.data));CUDA(cudaFree(b.h.data));
    CUDA(cudaFree(a.output.data));CUDA(cudaFree(a.sums.data));CUDA(cudaFree(a.x.data));CUDA(cudaFree(matrix.data));CUDA(cudaStreamDestroy(stream));
    lie_qwen_gdn_weights_close(&weights);lie_weight_index_close(&index);return 0;
}
