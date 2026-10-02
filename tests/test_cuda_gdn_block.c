/* SPDX-License-Identifier: MIT */
/* Original-weight DeltaNet branch on synthetic activations; no CPU forward. */
#include "lie/cuda_gdn_block.h"
#include "lie/qwen_gdn_weights.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_gdn_reference(const lie_cuda_gdn_args *,lie_cuda_gdn_args *,cudaStream_t);
extern cudaError_t lie_test_qmm_envelope(const void *,const void *,unsigned,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
static void ok(lie_status s,lie_error *e) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",e->message);CHECK(s==LIE_OK); }
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static float f32(uint16_t u) { uint32_t bits=(uint32_t)u<<16;float f;memcpy(&f,&bits,4);return f; }
static lie_cuda_span device(size_t bytes) { void *p=NULL;if (bytes) CUDA(cudaMalloc(&p,bytes));return (lie_cuda_span){p,bytes}; }
static void drop(lie_cuda_span s) { if (s.data) CUDA(cudaFree(s.data)); }
static void *readback(lie_cuda_span s,size_t n) { void *p=malloc(n);CHECK(p);CUDA(cudaMemcpy(p,s.data,n,cudaMemcpyDeviceToHost));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) { void *x=readback(a,n),*y=readback(b,n);CHECK(!memcmp(x,y,n));free(x);free(y); }
static lie_cuda_gdn_sizes layout(const lie_cuda_gdn_args *a) { lie_cuda_gdn_sizes s;lie_error e={0};ok(lie_cuda_gdn_layout(a,&s,&e),&e);return s; }
static void allocate(lie_cuda_gdn_args *a) { lie_cuda_gdn_sizes s=layout(a);for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) a->buffers[i]=device(s.bytes[i]); }
static void release(lie_cuda_gdn_args *a) { for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) drop(a->buffers[i]); }
static void upload(lie_cuda_span s,const void *p,size_t n) { CUDA(cudaMemcpy(s.data,p,n,cudaMemcpyHostToDevice)); }
static void submit(lie_cuda_gdn_block_args *a) { lie_error e={0};ok(lie_cuda_gdn_block_enqueue(a,&e),&e); }
static lie_cuda_span matrix(lie_qwen_gdn_weights *w,unsigned output,lie_affine4_layout raw,lie_affine4_layout frag,lie_cuda_qmm_args *a) {
    lie_error e={0};void *host=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(host&&packed);
    ok(lie_qwen_gdn_weights_matrix(w,output,host,raw.bytes,&e),&e);
    ok(lie_affine4_pack(raw.rows,raw.columns,host,raw.bytes,packed,frag.bytes,&e),&e);
    lie_cuda_span original=device(raw.bytes),gpu=device(frag.bytes);upload(original,host,raw.bytes);upload(gpu,packed,frag.bytes);
    a->words=(lie_cuda_span){gpu.data,frag.words_bytes};a->scales=(lie_cuda_span){(char*)gpu.data+frag.scales_offset,frag.biases_offset-frag.scales_offset};
    a->biases=(lie_cuda_span){(char*)gpu.data+frag.biases_offset,frag.bytes-frag.biases_offset};free(packed);free(host);return original;
}
static double projection_check(lie_cuda_qmm_args a,lie_cuda_span raw,double *amplitude) {
    size_t count=(size_t)a.m*a.n;lie_cuda_span bits=a.output;lie_error e={0};a.output=device(count*4);a.output_f32=1;
    ok(lie_cuda_qmm_enqueue(&a,&e),&e);lie_cuda_span envelope=device(count*16);
    CUDA(lie_test_qmm_envelope(raw.data,a.x.data,a.m,a.n,a.k,a.input_stride,a.mode,envelope.data,a.stream));CUDA(cudaStreamSynchronize(a.stream));
    float *values=readback(a.output,count*4);double *bounds=readback(envelope,count*16);uint16_t *rounded=readback(bits,count*2);double maximum=0;*amplitude=0;
    for (size_t i=0;i<count;++i) {
        double delta=fabs((double)values[i]-bounds[2*i]),radius=bounds[2*i+1];
        if (!(isfinite(values[i])&&isfinite(radius)&&delta<=radius)) fprintf(stderr,"Projection FP64 bound failed at %zu: %.9g vs %.17g radius %.9g\n",i,values[i],bounds[2*i],radius);
        CHECK(isfinite(values[i])&&isfinite(radius)&&delta<=radius);CHECK(rounded[i]==bf16(values[i]));
        if (fabs((double)values[i])>*amplitude) *amplitude=fabs((double)values[i]);
        if (delta/radius>maximum) maximum=delta/radius;
    }
    CHECK(*amplitude>0); /* Reject a vacuous all-zero original-weight probe. */
    free(values);free(bounds);free(rounded);drop(a.output);drop(envelope);return maximum;
}
static double compare(lie_cuda_span actual,lie_cuda_span oracle,unsigned bf) {
    size_t n=actual.bytes/(bf?2:4);void *x=readback(actual,actual.bytes),*y=readback(oracle,actual.bytes);double max_ratio=0;
    for (size_t i=0;i<n;++i) {
        double v=bf?f32(((uint16_t*)x)[i]):((float*)x)[i],w=bf?f32(((uint16_t*)y)[i]):((float*)y)[i];
        double tol=bf?0.0005+0.025*fabs(w):0.000002+0.00002*fabs(w),delta=fabs(v-w);
        if (!(isfinite(v)&&isfinite(w)&&delta<=tol)) fprintf(stderr,"GDN scalar reference failed at %zu: %.9g vs %.9g limit %.9g\n",i,v,w,tol);
        CHECK(isfinite(v)&&isfinite(w)&&delta<=tol);if (delta/tol>max_ratio) max_ratio=delta/tol;
    }
    free(x);free(y);return max_ratio;
}
static lie_cuda_span row(lie_cuda_span s,size_t offset) { CHECK(offset<=s.bytes);return (lie_cuda_span){(char*)s.data+offset,s.bytes-offset}; }
static void continuation(lie_cuda_gdn_block_args *a,lie_cuda_gdn_sizes s) {
    lie_cuda_gdn_block_args b=*a;allocate(&b.gdn);b.output.output=device(a->output.output.bytes);
    unsigned at=0;while (at<a->gdn.rows) {
        unsigned n=at?7:1;if (n>a->gdn.rows-at) n=a->gdn.rows-at;
        lie_cuda_gdn_block_args v=*a;v.gdn.rows=v.input.m=v.output.m=n;
        v.input.x=row(a->input.x,(size_t)at*a->input.input_stride*2);v.output.output=row(b.output.output,(size_t)at*a->output.n*2);
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
            if (i==LIE_GDN_PROJECTION || i==LIE_GDN_OUTPUT || i==LIE_GDN_SUMS || i>=LIE_GDN_Q) {
                if (s.bytes[i]) v.gdn.buffers[i]=row(b.gdn.buffers[i],(size_t)at*s.bytes[i]/a->gdn.rows);
            } else if (i==LIE_GDN_STATE_OUT || i==LIE_GDN_CONV_OUT) v.gdn.buffers[i]=b.gdn.buffers[i];
        }
        if (at) { v.gdn.buffers[LIE_GDN_STATE_IN]=b.gdn.buffers[LIE_GDN_STATE_IN];v.gdn.buffers[LIE_GDN_CONV_IN]=b.gdn.buffers[LIE_GDN_CONV_IN]; }
        v.input.output=v.gdn.buffers[LIE_GDN_PROJECTION];v.output.x=v.gdn.buffers[LIE_GDN_OUTPUT];v.output.sums=v.gdn.buffers[LIE_GDN_SUMS];submit(&v);
        CUDA(cudaMemcpyAsync(b.gdn.buffers[LIE_GDN_STATE_IN].data,b.gdn.buffers[LIE_GDN_STATE_OUT].data,s.bytes[LIE_GDN_STATE_IN],cudaMemcpyDeviceToDevice,a->gdn.stream));
        CUDA(cudaMemcpyAsync(b.gdn.buffers[LIE_GDN_CONV_IN].data,b.gdn.buffers[LIE_GDN_CONV_OUT].data,s.bytes[LIE_GDN_CONV_IN],cudaMemcpyDeviceToDevice,a->gdn.stream));at+=n;
    }
    CUDA(cudaStreamSynchronize(a->gdn.stream));exact(a->output.output,b.output.output,a->output.output.bytes);
    for (unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i) if (s.bytes[i]) exact(a->gdn.buffers[i],b.gdn.buffers[i],s.bytes[i]);
    exact(a->gdn.buffers[LIE_GDN_PROJECTION],b.gdn.buffers[LIE_GDN_PROJECTION],s.bytes[LIE_GDN_PROJECTION]);
    release(&b.gdn);drop(b.output.output);
}
int main(int argc,char **argv) {
    CHECK(argc==4 && (!strcmp(argv[2],"decode") || !strcmp(argv[2],"prefill")));
    unsigned mode=!strcmp(argv[2],"prefill"),rows=0;if (!strcmp(argv[3],"1")) rows=1;else if (!strcmp(argv[3],"7")) rows=7;else if (!strcmp(argv[3],"33")) rows=33;CHECK(rows);
    lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_mlx_config c;ok(lie_weight_index_open(argv[1],&idx,&e),&e);ok(lie_qwen_mlx_config_load(idx,&c,&e),&e);
    CHECK(c.hidden==2560 && c.key_heads==16 && c.value_heads==48);lie_qwen_gdn_weights *weights=NULL;
    ok(lie_qwen_gdn_weights_open(idx,&c,0,&weights,&e),&e);lie_qwen_gdn_weight_layout wl;ok(lie_qwen_gdn_weights_layout(weights,&wl,&e),&e);
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));lie_cuda_gdn_block_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.gdn=(lie_cuda_gdn_args){.abi_version=1,.struct_bytes=sizeof(a.gdn),.mode=mode,.rows=rows,.nk=c.key_heads,.nv=c.value_heads,.epsilon=(float)c.rms_epsilon,.stream=stream};
    ok(lie_cuda_gdn_prepare(&a.gdn.launch,&e),&e);allocate(&a.gdn);lie_cuda_gdn_sizes s=layout(&a.gdn);
    a.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(a.input),.m=rows,.n=s.projection_width,.k=c.hidden,.input_stride=c.hidden+8,.mode=mode,.stream=stream};
    a.output=a.input;a.output.n=c.hidden;a.output.k=a.output.input_stride=c.value_heads*128;
    a.input.x=device((size_t)rows*a.input.input_stride*2);a.input.sums=device((size_t)rows*(c.hidden/32)*4);
    a.input.output=a.gdn.buffers[LIE_GDN_PROJECTION];a.output.x=a.gdn.buffers[LIE_GDN_OUTPUT];a.output.sums=a.gdn.buffers[LIE_GDN_SUMS];a.output.output=device((size_t)rows*c.hidden*2);
    lie_cuda_span raw_in=matrix(weights,0,wl.input_raw,wl.input_frag,&a.input),raw_out=matrix(weights,1,wl.output_raw,wl.output_frag,&a.output);
    unsigned char *parameters=malloc(wl.parameter_bytes);CHECK(parameters);ok(lie_qwen_gdn_weights_parameters(weights,parameters,wl.parameter_bytes,&e),&e);
    unsigned ids[]={LIE_GDN_CONV_WEIGHT,LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM};size_t offsets[]={0,wl.a_log_offset,wl.dt_bias_offset,wl.norm_offset};
    for (unsigned i=0;i<4;++i) upload(a.gdn.buffers[ids[i]],parameters+offsets[i],s.bytes[ids[i]]);
    free(parameters);
    uint16_t *x=malloc(a.input.x.bytes);CHECK(x);for (size_t i=0;i<a.input.x.bytes/2;++i) x[i]=bf16(((int)((i*73)%101)-50)/2048.0f);upload(a.input.x,x,a.input.x.bytes);free(x);
    /* Nonzero initial states exercise continuation independently of zero-init. */
    float *state=malloc(s.bytes[LIE_GDN_STATE_IN]);CHECK(state);for (size_t i=0;i<s.bytes[LIE_GDN_STATE_IN]/4;++i) state[i]=((int)((i*19)%101)-50)/8192.0f;
    upload(a.gdn.buffers[LIE_GDN_STATE_IN],state,s.bytes[LIE_GDN_STATE_IN]);
    uint16_t *conv=malloc(s.bytes[LIE_GDN_CONV_IN]);CHECK(conv);for (size_t i=0;i<s.bytes[LIE_GDN_CONV_IN]/2;++i) conv[i]=bf16(((int)((i*23)%101)-50)/4096.0f);
    upload(a.gdn.buffers[LIE_GDN_CONV_IN],conv,s.bytes[LIE_GDN_CONV_IN]);submit(&a);CUDA(cudaStreamSynchronize(stream));
    lie_cuda_gdn_args ref=a.gdn;ref.mode=LIE_GDN_PREFILL;allocate(&ref);CUDA(lie_test_gdn_reference(&a.gdn,&ref,stream));CUDA(cudaStreamSynchronize(stream));
    for (unsigned i=LIE_GDN_K;i<=LIE_GDN_BETA;++i) exact(a.gdn.buffers[i],ref.buffers[i],s.bytes[i]);
    if (mode) exact(a.gdn.buffers[LIE_GDN_Q],ref.buffers[LIE_GDN_Q],s.bytes[LIE_GDN_Q]);
    double sr=compare(a.gdn.buffers[LIE_GDN_STATE_OUT],ref.buffers[LIE_GDN_STATE_OUT],0),yr=compare(a.gdn.buffers[LIE_GDN_OUTPUT],ref.buffers[LIE_GDN_OUTPUT],1);
    void *sums=readback(a.output.sums,a.output.sums.bytes);
    double input_amplitude=0,output_amplitude=0;
    double ir=projection_check(a.input,raw_in,&input_amplitude),orr=projection_check(a.output,raw_out,&output_amplitude);void *sums_after=readback(a.output.sums,a.output.sums.bytes);
    CHECK(!memcmp(sums,sums_after,a.output.sums.bytes));free(sums_after);free(sums);
    continuation(&a,s);
    /* Captured complete branch replays without allocation/CPU completion. */
    CUDA(cudaMemcpyAsync(ref.buffers[LIE_GDN_STATE_OUT].data,a.gdn.buffers[LIE_GDN_STATE_OUT].data,s.bytes[LIE_GDN_STATE_OUT],cudaMemcpyDeviceToDevice,stream));
    lie_cuda_span final_copy=device(a.output.output.bytes);CUDA(cudaMemcpyAsync(final_copy.data,a.output.output.data,final_copy.bytes,cudaMemcpyDeviceToDevice,stream));CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(&exec,graph,0));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));
    exact(final_copy,a.output.output,final_copy.bytes);exact(ref.buffers[LIE_GDN_STATE_OUT],a.gdn.buffers[LIE_GDN_STATE_OUT],s.bytes[LIE_GDN_STATE_OUT]);
    void *original=readback(a.gdn.buffers[LIE_GDN_STATE_IN],s.bytes[LIE_GDN_STATE_IN]);CHECK(!memcmp(original,state,s.bytes[LIE_GDN_STATE_IN]));free(original);free(state);
    original=readback(a.gdn.buffers[LIE_GDN_CONV_IN],s.bytes[LIE_GDN_CONV_IN]);CHECK(!memcmp(original,conv,s.bytes[LIE_GDN_CONV_IN]));free(original);free(conv);
    printf("{\"scope\":\"original-layer0-gdn-synthetic-activations\",\"rows\":%u,\"prefill\":%u,\"payload_bytes\":%llu,\"input_max_abs\":%.9g,\"output_max_abs\":%.9g,\"input_bound_ratio\":%.9g,\"output_bound_ratio\":%.9g,\"state_tolerance_ratio\":%.9g,\"gdn_output_tolerance_ratio\":%.9g,\"chunk_exact\":true,\"graph_exact\":true,\"sums_exact\":true,\"input_immutable\":true}\n",rows,mode,(unsigned long long)wl.payload_bytes,input_amplitude,output_amplitude,ir,orr,sr,yr);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(final_copy);release(&ref);release(&a.gdn);drop(a.input.x);drop(a.input.sums);drop(a.input.words);drop(a.output.words);drop(a.output.output);drop(raw_in);drop(raw_out);
    CUDA(cudaStreamDestroy(stream));lie_qwen_gdn_weights_close(&weights);lie_weight_index_close(&idx);return 0;
}
