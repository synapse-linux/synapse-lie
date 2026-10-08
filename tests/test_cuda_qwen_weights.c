/* SPDX-License-Identifier: MIT */
/* GPU loading/ownership verification. Full byte comparison, no model forward. */
#include "lie/cuda_qwen_weights.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check at %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) do { cudaError_t s=(x);if(s!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(s));exit(3); } } while(0)
extern cudaError_t lie_test_affine4_expand(const void *,unsigned,unsigned,void *,cudaStream_t);
static lie_error error;static cudaStream_t stream;static unsigned char readback[1024*1024];static uint64_t compared;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static void equal(lie_cuda_span span,const void *p,size_t n) {
    CHECK(n<=span.bytes);for(size_t at=0;at<n;) { size_t k=n-at;if(k>sizeof(readback))k=sizeof(readback);
        CUDA(cudaMemcpyAsync(readback,(char*)span.data+at,k,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));CHECK(!memcmp(readback,(const char*)p+at,k));at+=k;
    }compared+=n;
}
static void matrix(const lie_cuda_qwen_matrix *gpu,lie_affine4_layout raw,unsigned char *p,unsigned packed) {
    lie_affine4_layout l;ok(lie_affine4_plan(raw.rows,raw.columns,packed,&l,&error));
    CHECK(l.rows==gpu->layout.rows && l.columns==gpu->layout.columns && l.padded_rows==gpu->layout.padded_rows && l.bytes==gpu->layout.bytes);
    CHECK(l.words_bytes==gpu->layout.words_bytes && l.scales_offset==gpu->layout.scales_offset && l.biases_offset==gpu->layout.biases_offset);
    unsigned char *reference=p;if(packed) { reference=malloc(l.bytes);CHECK(reference);ok(lie_affine4_pack(raw.rows,raw.columns,p,raw.bytes,reference,l.bytes,&error)); }
    CHECK(gpu->words.bytes==l.words_bytes && gpu->scales.bytes==l.biases_offset-l.scales_offset && gpu->biases.bytes==l.bytes-l.biases_offset);
    equal(gpu->words,reference,l.words_bytes);equal(gpu->scales,reference+l.scales_offset,gpu->scales.bytes);equal(gpu->biases,reference+l.biases_offset,gpu->biases.bytes);
    if(packed)free(reference);
}
static void hc(const lie_qwen_hc_weights *host,const lie_cuda_qwen_hc_weights *gpu,lie_qwen_norm_mode mode) {
    lie_qwen_hc_weight_layout l;ok(lie_qwen_hc_weights_layout(host,&l,&error));
    for(unsigned i=0;i<2;++i) { lie_affine4_layout r=i?l.up_raw:l.down_raw;unsigned char *p=malloc(r.bytes);CHECK(p);ok(lie_qwen_hc_weights_matrix(host,i,p,r.bytes,&error));matrix(i?&gpu->up:&gpu->down,r,p,1);free(p); }
    void *p=malloc(l.scale_bytes);CHECK(p);ok(lie_qwen_hc_weights_scale(host,mode,p,l.scale_bytes,&error));equal(gpu->scale,p,l.scale_bytes);free(p);
}
static void moe(const lie_qwen_layer_weights *host,const lie_cuda_qwen_layer_weights *gpu) {
    const lie_qwen_moe_weight_layout *l=&host->moe_layout;
    for(unsigned down=0;down<2;++down) {
        lie_affine4_layout r=down?l->down_raw:l->gate_raw;size_t n=down?l->down_expert_bytes:l->gate_up_expert_bytes;
        unsigned char *raw=malloc(r.bytes),*ref=malloc(n);CHECK(raw&&ref);lie_cuda_span all=down?gpu->down:gpu->gate_up;CHECK(all.bytes==n*l->experts);
        for(unsigned expert=0;expert<l->experts;++expert) { memset(ref,0,n);for(unsigned mat=0;mat<(down?1u:2u);++mat) {
            ok(lie_qwen_moe_weights_expert(host->moe,expert,down?2:mat,raw,r.bytes,&error));ok(lie_expert4_pack(r.rows,r.columns,down?1:2,mat,raw,r.bytes,ref,n,&error));
        }equal((lie_cuda_span){(char*)all.data+expert*n,n},ref,n); }free(ref);free(raw);
    }
    void *p=malloc(l->router_source_bytes);CHECK(p);ok(lie_qwen_moe_weights_router(host->moe,p,l->router_source_bytes,&error));equal(gpu->router,p,l->router_source_bytes);free(p);
    p=malloc(l->shared_gate_raw.bytes);CHECK(p);ok(lie_qwen_moe_weights_shared_gate(host->moe,p,l->shared_gate_raw.bytes,&error));
    void *raw=NULL,*ref=NULL;CUDA(cudaMalloc(&raw,l->shared_gate_raw.bytes));CUDA(cudaMalloc(&ref,l->dims*2u));
    CUDA(cudaMemcpyAsync(raw,p,l->shared_gate_raw.bytes,cudaMemcpyHostToDevice,stream));CUDA(lie_test_affine4_expand(raw,1,l->dims,ref,stream));CUDA(cudaStreamSynchronize(stream));free(p);
    p=malloc(l->dims*2u);CHECK(p);CUDA(cudaMemcpyAsync(p,ref,l->dims*2u,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
    equal((lie_cuda_span){(char*)gpu->router.data+l->router_source_bytes,l->dims*2u},p,l->dims*2u);free(p);CUDA(cudaFree(ref));CUDA(cudaFree(raw));
}
static void verify(const lie_qwen_model_weights *host,lie_cuda_qwen_weights *w,unsigned group,lie_qwen_norm_mode mode) {
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!group) {
        const lie_cuda_qwen_global_weights *gpu=lie_cuda_qwen_weights_global(w);CHECK(gpu);const lie_qwen_io_weights *io=lie_qwen_model_weights_io(host);lie_qwen_io_weight_layout l;ok(lie_qwen_io_weights_layout(io,&l,&error));
        for(unsigned i=0;i<2;++i) { lie_affine4_layout r=i?l.head_raw:l.embedding_raw;unsigned char *p=malloc(r.bytes);CHECK(p);ok(lie_qwen_io_weights_read(io,i,0,r.rows,p,r.bytes,&error));matrix(i?&gpu->head:&gpu->embedding,r,p,i);free(p); }
        hc(lie_qwen_model_weights_mixer(host),&gpu->mixer,mode);
    } else if(group<=c->layers) {
        const lie_qwen_layer_weights *l=lie_qwen_model_weights_layer(host,group-1);const lie_cuda_qwen_layer_weights *gpu=lie_cuda_qwen_weights_layer(w,group-1);CHECK(l&&gpu);
        for(unsigned i=0;i<2;++i)hc(l->hc[i],&gpu->hc[i],mode);
        for(unsigned i=0;i<2;++i) {
            lie_affine4_layout r=l->gdn?(i?l->gdn_layout.output_raw:l->gdn_layout.input_raw):(i?l->attention_layout.output_raw:l->attention_layout.input_raw);
            unsigned char *p=malloc(r.bytes);CHECK(p);ok(l->gdn?lie_qwen_gdn_weights_matrix(l->gdn,i,p,r.bytes,&error):lie_qwen_attn_weights_matrix(l->attention,i,p,r.bytes,&error));matrix(i?&gpu->branch.output:&gpu->branch.input,r,p,1);free(p);
        }
        size_t n=l->gdn?l->gdn_layout.parameter_bytes:l->attention_layout.parameter_bytes;void *p=malloc(n);CHECK(p);
        ok(l->gdn?lie_qwen_gdn_weights_parameters(l->gdn,p,n,&error):lie_qwen_attn_weights_parameters(l->attention,mode,p,n,&error));equal(gpu->branch.parameters,p,n);free(p);moe(l,gpu);
    } else {
        unsigned ordinal=group-c->layers-1;const lie_qwen_ple_weights *l=lie_qwen_model_weights_ple(host,ordinal);const lie_cuda_qwen_ple_weights *gpu=lie_cuda_qwen_weights_ple(w,ordinal);CHECK(l&&gpu);
        float scale;ok(lie_qwen_ple_weights_scale(l,&scale,&error));CHECK(gpu->embedding_scale==scale);
        lie_qwen_ple_weight_layout p;ok(lie_qwen_ple_weights_layout(l,&p,&error));
        for(unsigned i=0;i<2;++i) { lie_affine4_layout r=i?p.value_raw:p.key_raw;unsigned char *raw=malloc(r.bytes);CHECK(raw);ok(lie_qwen_ple_weights_matrix(l,i,raw,r.bytes,&error));matrix(i?&gpu->value:&gpu->key,r,raw,1);free(raw); }
        void *raw=malloc(p.parameter_bytes);CHECK(raw);ok(lie_qwen_ple_weights_parameters(l,mode,raw,p.parameter_bytes,&error));equal(gpu->parameters,raw,p.parameter_bytes);free(raw);
    }
}
int main(int argc,char **argv) {
    CHECK(argc==2);int synthetic=!strcmp(argv[1],"synthetic");qwen_model_fixture f;if(synthetic)qwen_model_fixture_create(&f);
    lie_weight_index *idx=NULL;ok(lie_weight_index_open(synthetic?f.directory:argv[1],&idx,&error));lie_qwen_mlx_config c;
    if(synthetic)c=f.config;else ok(lie_qwen_mlx_config_load(idx,&c,&error));
    lie_qwen_model_weights *host=NULL;ok(lie_qwen_model_weights_bind(idx,&c,&host,&error));ok(lie_qwen_model_weights_verify(host,&error));
    lie_qwen_model_weight_info info;lie_qwen_norm_convention norm;ok(lie_qwen_model_weights_info(host,&info,&error));ok(lie_qwen_model_weights_norm(host,&norm,&error));
    lie_cuda_qwen_weight_options budget={3ull*1024*1024*1024,1024ull*1024*1024};lie_cuda_qwen_weights *w=NULL;ok(lie_cuda_qwen_weights_create(host,&budget,&w,&error));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    const unsigned original[]={0,1,2,4,48,49};unsigned count=synthetic?4:6;uint64_t source=0;
    if(!synthetic)CHECK(c.layers==48 && c.ple_count==1 && c.ple_layers[0]==1);
    for(unsigned i=0;i<count;++i) {
        unsigned group=synthetic?i:original[i];lie_qwen_model_weight_group g;ok(lie_qwen_model_weights_group(host,group,&g,&error));
        ok(lie_cuda_qwen_weights_load(w,group,&error));source+=g.payload_bytes;CHECK(lie_cuda_qwen_weights_load(w,group,&error)==LIE_INVALID);ok(lie_cuda_qwen_weights_pin(w,&error));
        verify(host,w,group,norm.mode);CHECK(lie_cuda_qwen_weights_unload(w,group,&error)==LIE_INVALID && lie_cuda_qwen_weights_close(&w,&error)==LIE_INVALID);
        CUDA(cudaStreamSynchronize(stream));ok(lie_cuda_qwen_weights_unpin(w,&error));
        if(!synthetic)ok(lie_cuda_qwen_weights_unload(w,group,&error));
    }
    lie_cuda_qwen_weight_state st;ok(lie_cuda_qwen_weights_snapshot(w,&st,&error));CHECK(!st.failed && st.source_bytes==source && st.ready==(unsigned)synthetic);
    CHECK(st.device_bytes==(synthetic?info.packed_bytes:0) && st.peak_device_bytes<=budget.device_budget_bytes && st.peak_staging_bytes<=budget.staging_budget_bytes);
    printf("{\"scope\":\"%s-weight-loading\",\"groups\":%u,\"model_payload_bytes\":%llu,\"model_packed_bytes\":%llu,\"deferred_table_bytes\":%llu,\"source_bytes_per_pass\":%llu,\"source_passes\":2,\"compared_bytes\":%llu,\"peak_device_bytes\":%llu,\"peak_staging_bytes\":%llu,\"norm_bytes\":%llu,\"constant_bytes\":%llu,\"all_bytes_exact\":true,\"gpu_fp64_shared_gate_exact\":true,\"pins_checked\":true,\"full_resident\":%s}\n",synthetic?"synthetic":"original-selected",count,(unsigned long long)info.payload_bytes,(unsigned long long)info.packed_bytes,(unsigned long long)info.deferred_table_bytes,(unsigned long long)source,(unsigned long long)compared,(unsigned long long)st.peak_device_bytes,(unsigned long long)st.peak_staging_bytes,(unsigned long long)norm.payload_bytes,(unsigned long long)info.hash_constant_bytes,synthetic?"true":"false");
    ok(lie_cuda_qwen_weights_close(&w,&error));CHECK(!w);CUDA(cudaStreamDestroy(stream));lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);if(synthetic)qwen_model_fixture_close(&f);return 0;
}
