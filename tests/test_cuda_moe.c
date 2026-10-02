/* SPDX-License-Identifier: MIT */
/* GPU operators only; optional original-weight slices, never CPU model forward. */
#include "lie/cuda_moe.h"
#include "lie/qwen_mlx.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_expert_reference(const void *,const void *,const void *,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,float,void *,cudaStream_t);
extern cudaError_t lie_test_expert_down_envelope(const void *,const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
static uint16_t bf16(float f) { uint32_t u;memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static float f32(uint16_t u) { uint32_t bits=(uint32_t)u<<16;float f;memcpy(&f,&bits,4);return f; }
static lie_cuda_span device(size_t bytes) { void *p=NULL;if (bytes) CUDA(cudaMalloc(&p,bytes));return (lie_cuda_span){p,bytes}; }
static void release(lie_cuda_span b) { if (b.data) CUDA(cudaFree(b.data)); }
static void upload(lie_cuda_span b,const void *p,size_t bytes,cudaStream_t stream) { CUDA(cudaMemcpyAsync(b.data,p,bytes,cudaMemcpyHostToDevice,stream)); }
static void ok(lie_status status,lie_error *e) { if (status!=LIE_OK) fprintf(stderr,"LIE: %s\n",e->message);CHECK(status==LIE_OK); }
static void raw_matrix(unsigned char *raw,unsigned n,unsigned k,unsigned expert,unsigned matrix,lie_weight_index *idx,unsigned down) {
    lie_error error={0};lie_affine4_layout layout;ok(lie_affine4_plan(n,k,0,&layout,&error),&error);
    if (idx) {
        char name[256];const char *part=expert==512?"shared_expert":"switch_mlp";
        snprintf(name,sizeof(name),"language_model.model.layers.0.mlp.%s.%s_proj",part,down?"down":matrix?"up":"gate");
        lie_affine4 *view=NULL;
        ok(lie_weight_index_affine4_plane(idx,name,expert==512?0:expert,&view,&error),&error);
        CHECK(lie_affine4_rows(view)==n && lie_affine4_columns(view)==k);
        ok(lie_affine4_read_rows(view,0,n,raw,layout.bytes,&error),&error);lie_affine4_close(&view);return;
    }
    for (size_t i=0;i<layout.words_bytes;++i) raw[i]=(unsigned char)(i*73+expert*19+matrix*53+17);
    for (unsigned r=0;r<n;++r) for (unsigned g=0;g<k/32;++g) {
        size_t at=((size_t)r*(k/32)+g)*2;uint16_t scale=bf16((float)(1+(r+g+expert)%7)/256);
        uint16_t bias=bf16((float)((int)((r+g+matrix)%7)-3)/2048);
        raw[layout.scales_offset+at]=(unsigned char)scale;raw[layout.scales_offset+at+1]=(unsigned char)(scale>>8);
        raw[layout.biases_offset+at]=(unsigned char)bias;raw[layout.biases_offset+at+1]=(unsigned char)(bias>>8);
    }
}
typedef struct { unsigned char *raw;size_t raw_bytes;lie_cuda_span packed,oracle; } weights;
static weights make_weights(unsigned n,unsigned k,unsigned experts,unsigned matrices,lie_weight_index *idx,unsigned down,cudaStream_t stream) {
    lie_error error={0};lie_affine4_layout raw;size_t packed_bytes;
    ok(lie_affine4_plan(n,k,0,&raw,&error),&error);ok(lie_expert4_bytes(n,k,matrices,&packed_bytes,&error),&error);
    weights w={.raw_bytes=raw.bytes*experts*matrices,.packed=device(packed_bytes*experts),.oracle=device(raw.bytes*experts*matrices)};
    w.raw=malloc(w.raw_bytes);unsigned char *packed=malloc(packed_bytes*experts);CHECK(w.raw&&packed);
    for (unsigned e=0;e<experts;++e) for (unsigned m=0;m<matrices;++m) {
        unsigned char *from=w.raw+((size_t)e*matrices+m)*raw.bytes;raw_matrix(from,n,k,e,m,idx,down);
        ok(lie_expert4_pack(n,k,matrices,m,from,raw.bytes,packed+e*packed_bytes,packed_bytes,&error),&error);
    }
    upload(w.packed,packed,packed_bytes*experts,stream);upload(w.oracle,w.raw,w.raw_bytes,stream);
    CUDA(cudaStreamSynchronize(stream));free(packed);return w;
}
static void free_weights(weights w) { release(w.packed);release(w.oracle);free(w.raw); }
static double compare(lie_cuda_span got,lie_cuda_span ref,size_t count,unsigned bf) {
    size_t bytes=count*(bf?2:4);void *a=malloc(bytes),*b=malloc(bytes);CHECK(a&&b);
    CUDA(cudaMemcpy(a,got.data,bytes,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(b,ref.data,bytes,cudaMemcpyDeviceToHost));double maximum=0;
    for (size_t i=0;i<count;++i) {
        float x=bf?f32(((uint16_t *)a)[i]):((float *)a)[i],y=bf?f32(((uint16_t *)b)[i]):((float *)b)[i];
        double delta=fabs((double)x-y);if (delta>maximum) maximum=delta;
        int valid=isfinite(x)&&isfinite(y);
        if (bf) { unsigned u=((uint16_t *)a)[i],v=((uint16_t *)b)[i];valid=valid&&(x==y || ((u>>15)==(v>>15) && abs((int)u-(int)v)<=1)); }
        else valid=valid && delta<=0.00005+fabs((double)y)*0.00003;
        if (!valid) fprintf(stderr,"Numerical mismatch at %zu: %.9g versus %.9g\n",i,x,y);
        CHECK(valid);
    }
    free(a);free(b);return maximum;
}
static double prefill_down(lie_cuda_span got,lie_cuda_span envelope,size_t count,float *values) {
    double *bounds=malloc(count*2*sizeof(*bounds));CHECK(bounds);
    CUDA(cudaMemcpy(values,got.data,count*4,cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(bounds,envelope.data,count*2*sizeof(*bounds),cudaMemcpyDeviceToHost));double maximum=0;
    for (size_t i=0;i<count;++i) {
        double delta=fabs(values[i]-bounds[2*i]),radius=bounds[2*i+1];
        if (!(isfinite(values[i]) && isfinite(radius) && delta<=radius))
            fprintf(stderr,"FP64 roundoff bound failed at %zu: %.9g center %.17g delta %.9g radius %.9g\n",i,values[i],bounds[2*i],delta,radius);
        CHECK(isfinite(values[i]) && isfinite(radius) && delta<=radius);
        double ratio=radius?delta/radius:0;if (ratio>maximum) maximum=ratio;
    }
    free(bounds);return maximum;
}
static void down_bf16_exact(lie_cuda_span got,const float *values,size_t count) {
    uint16_t *copy=malloc(count*2);CHECK(copy);CUDA(cudaMemcpy(copy,got.data,count*2,cudaMemcpyDeviceToHost));
    for (size_t i=0;i<count;++i) CHECK(copy[i]==bf16(values[i]));
    free(copy);
}
extern cudaError_t lie_test_moe_router(const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_select(const void *,unsigned,unsigned,unsigned,void *,void *,cudaStream_t);
extern cudaError_t lie_test_moe_combine(const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_shared_gate(const void *,unsigned,void *,cudaStream_t);
static void exact(lie_cuda_span a,lie_cuda_span b,size_t bytes) {
    void *x=malloc(bytes),*y=malloc(bytes);CHECK(x&&y);CUDA(cudaMemcpy(x,a.data,bytes,cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(y,b.data,bytes,cudaMemcpyDeviceToHost));CHECK(!memcmp(x,y,bytes));free(y);free(x);
}
static void probabilities(lie_cuda_span a,lie_cuda_span b,size_t count) {
    float *x=malloc(count*4),*y=malloc(count*4);CHECK(x&&y);CUDA(cudaMemcpy(x,a.data,count*4,cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(y,b.data,count*4,cudaMemcpyDeviceToHost));
    for (size_t i=0;i<count;++i) { CHECK(isfinite(x[i])&&x[i]>=0&&x[i]<=1);CHECK(abs((int)bf16(x[i])-(int)bf16(y[i]))<=1); }
    free(y);free(x);
}
static lie_cuda_span router_weights(unsigned experts,unsigned dims,lie_weight_index *idx,cudaStream_t stream) {
    lie_cuda_span out=device((size_t)experts*dims*2);lie_error e={0};
    if (idx) {
        const char *stem="language_model.model.layers.0.mlp.gate.weight";size_t at=lie_weight_index_find(idx,stem);
        const lie_weight_info *info=lie_weight_index_at(idx,at);
        CHECK(info && info->dtype==LIE_WEIGHT_BF16 && info->rank==2 && info->shape[0]==experts-1 && info->shape[1]==dims);
        void *raw=malloc(info->bytes);CHECK(raw);ok(lie_weight_index_read(idx,at,0,raw,info->bytes,&e),&e);
        upload(out,raw,info->bytes,stream);CUDA(cudaStreamSynchronize(stream));free(raw);
        lie_affine4 *view=NULL;lie_affine4_layout layout;ok(lie_affine4_plan(1,dims,0,&layout,&e),&e);
        ok(lie_weight_index_affine4(idx,"language_model.model.layers.0.mlp.shared_expert_gate",&view,&e),&e);
        CHECK(lie_affine4_rows(view)==1 && lie_affine4_columns(view)==dims);raw=malloc(layout.bytes);CHECK(raw);
        ok(lie_affine4_read_rows(view,0,1,raw,layout.bytes,&e),&e);lie_affine4_close(&view);
        lie_cuda_span staging=device(layout.bytes);upload(staging,raw,layout.bytes,stream);
        CUDA(lie_test_moe_shared_gate(staging.data,dims,(char*)out.data+(size_t)(experts-1)*dims*2,stream));
        CUDA(cudaStreamSynchronize(stream));release(staging);free(raw);
    } else {
        uint16_t *raw=malloc(out.bytes);CHECK(raw);
        for (unsigned e=0;e<experts;++e) for (unsigned d=0;d<dims;++d)
            raw[(size_t)e*dims+d]=bf16((float)((int)((e*13+d*7)%23)-11)/64);
        upload(out,raw,out.bytes,stream);CUDA(cudaStreamSynchronize(stream));free(raw);
    }
    return out;
}
static void run_moe(unsigned rows,unsigned slots,unsigned experts,unsigned d,unsigned width,lie_weight_index *idx,cudaStream_t stream,lie_cuda_expert_launch launch) {
    lie_error error={0};unsigned pairs=rows*slots,stride=d+8;
    lie_cuda_span router=router_weights(experts,d,idx,stream);
    weights gate=make_weights(width,d,experts,2,idx,0,stream),down=make_weights(d,width,experts,1,idx,1,stream);
    uint16_t *x=calloc((size_t)rows*stride,2);CHECK(x);
    for (unsigned r=1;r<rows;++r) for (unsigned c=0;c<d;++c) x[(size_t)r*stride+c]=bf16((float)((int)((r*19+c*17)%31)-15)/64);
    lie_cuda_span dx=device((size_t)rows*stride*2),ref=device((size_t)pairs*(d>width?d:width)*4),env=device((size_t)rows*(slots*d>experts?slots*d:experts)*16);
    lie_cuda_span pick_ref=device((size_t)pairs*4),weight_ref=device((size_t)pairs*4),combined_ref=device((size_t)rows*d*2);
    upload(dx,x,(size_t)rows*stride*2,stream);
    for (unsigned mode=0;mode<2;++mode) {
        lie_cuda_moe_args a={.abi_version=1,.struct_bytes=sizeof(a),.dims=d,.width=width,.input_stride=stride,
            .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=slots,.experts=experts,.prefill=mode,.stream=stream},
            .launch=launch,.x=dx,.router=router,.gate_up=gate.packed,.down=down.packed};
        lie_cuda_moe_sizes s;ok(lie_cuda_moe_layout(&a,&s,&error),&error);
        a.logits=device(s.logits);a.weights=device(s.weights);a.act=device(s.act);a.pair_output=device(s.pair_output);a.output=device(s.output);
        a.plan.picks=device(s.plan.picks_bytes);a.plan.members=device(s.plan.members_bytes);a.plan.items=device(s.plan.items_bytes);a.plan.counts=device(s.plan.counts_bytes);a.plan.rank=device(s.plan.rank_bytes);a.plan.hist=device(s.plan.hist_bytes);
        ok(lie_cuda_moe_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));
        int counts[3];CUDA(cudaMemcpy(counts,a.plan.counts.data,12,cudaMemcpyDeviceToHost));CHECK(!counts[2]);
        CUDA(lie_test_moe_router(dx.data,router.data,rows,experts,d,stride,env.data,stream));CUDA(cudaStreamSynchronize(stream));
        float *values=malloc((size_t)rows*experts*4);CHECK(values);double router_ratio=prefill_down(a.logits,env,(size_t)rows*experts,values);free(values);
        CUDA(lie_test_moe_select(a.logits.data,rows,experts,slots,pick_ref.data,weight_ref.data,stream));CUDA(cudaStreamSynchronize(stream));
        exact(a.plan.picks,pick_ref,(size_t)pairs*4);probabilities(a.weights,weight_ref,pairs);
        int tie[33];CUDA(cudaMemcpy(tie,a.plan.picks.data,slots*4,cudaMemcpyDeviceToHost));
        for (unsigned i=0;i<slots-1;++i) CHECK(tie[i]==(int)i);
        CHECK(tie[slots-1]==(int)experts-1);
        CUDA(lie_test_expert_reference(gate.oracle.data,dx.data,a.plan.picks.data,pairs,slots,width,d,stride,mode,2,0,ref.data,stream));CUDA(cudaStreamSynchronize(stream));
        double gate_error=compare(a.act,ref,(size_t)pairs*width,1),down_error=0,down_ratio=0;
        if (!mode) {
            CUDA(lie_test_expert_reference(down.oracle.data,a.act.data,a.plan.picks.data,pairs,slots,d,width,width,mode,0,0,ref.data,stream));
            CUDA(cudaStreamSynchronize(stream));down_error=compare(a.pair_output,ref,(size_t)pairs*d,0);
        } else {
            lie_cuda_expert_args v={.plan=a.plan,.launch=launch,.k=width,.n=d,.input_stride=width,.epilogue=0,.x=a.act,.weights=down.packed,.output=ref};
            ok(lie_cuda_experts_enqueue(&v,&error),&error);
            CUDA(lie_test_expert_down_envelope(down.oracle.data,a.act.data,a.plan.picks.data,pairs,d,width,width,env.data,stream));CUDA(cudaStreamSynchronize(stream));
            values=malloc((size_t)pairs*d*4);CHECK(values);down_ratio=prefill_down(ref,env,(size_t)pairs*d,values);down_bf16_exact(a.pair_output,values,(size_t)pairs*d);free(values);
        }
        CUDA(lie_test_moe_combine(a.pair_output.data,a.weights.data,rows,slots,d,mode,combined_ref.data,stream));CUDA(cudaStreamSynchronize(stream));exact(a.output,combined_ref,s.output);
        cudaGraph_t graph;cudaGraphExec_t executable;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        ok(lie_cuda_moe_enqueue(&a,&error),&error);CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&executable,graph,0));
        CUDA(cudaGraphLaunch(executable,stream));CUDA(cudaStreamSynchronize(stream));exact(a.output,combined_ref,s.output);
        CUDA(cudaGraphExecDestroy(executable));CUDA(cudaGraphDestroy(graph));
        unsigned row=rows/2;void *saved=malloc(d*2),*got=malloc(d*2);CHECK(saved&&got);
        CUDA(cudaMemcpy(saved,(char*)a.output.data+(size_t)row*d*2,d*2,cudaMemcpyDeviceToHost));
        lie_cuda_moe_args one=a;one.plan.rows=1;one.x=(lie_cuda_span){(char*)dx.data+(size_t)row*stride*2,d*2};
        ok(lie_cuda_moe_enqueue(&one,&error),&error);CUDA(cudaStreamSynchronize(stream));CUDA(cudaMemcpy(got,a.output.data,d*2,cudaMemcpyDeviceToHost));CHECK(!memcmp(saved,got,d*2));free(got);free(saved);
        uint16_t nan=0x7fc0;CUDA(cudaMemcpyAsync(dx.data,&nan,2,cudaMemcpyHostToDevice,stream));CUDA(cudaMemsetAsync(a.output.data,0xa5,s.output,stream));
        ok(lie_cuda_moe_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));CUDA(cudaMemcpy(counts,a.plan.counts.data,12,cudaMemcpyDeviceToHost));CHECK(counts[2]);
        unsigned char *guard=malloc(s.output);CHECK(guard);CUDA(cudaMemcpy(guard,a.output.data,s.output,cudaMemcpyDeviceToHost));
        for (size_t i=0;i<s.output;++i) CHECK(guard[i]==0xa5);
        free(guard);upload(dx,x,(size_t)rows*stride*2,stream);CUDA(cudaStreamSynchronize(stream));
        printf("{\"rows\":%u,\"slots\":%u,\"experts\":%u,\"dims\":%u,\"width\":%u,\"prefill\":%u,\"original_weights\":%s,\"router_bound_ratio\":%.9g,\"gate_max_abs\":%.9g,\"down_max_abs\":%.9g,\"down_bound_ratio\":%.9g,\"selection_exact\":true,\"combine_exact\":true,\"row_exact\":true,\"graph_exact\":true,\"nonfinite_refused\":true}\n",rows,slots,experts,d,width,mode,idx?"true":"false",router_ratio,gate_error,down_error,down_ratio);
        release(a.plan.hist);release(a.plan.rank);release(a.plan.counts);release(a.plan.items);release(a.plan.members);release(a.plan.picks);
        release(a.output);release(a.pair_output);release(a.act);release(a.weights);release(a.logits);
    }
    release(combined_ref);release(weight_ref);release(pick_ref);release(env);release(ref);release(dx);free(x);free_weights(down);free_weights(gate);release(router);
}
int main(int argc,char **argv) {
    CHECK(argc==1 || (argc==3 && !strcmp(argv[1],"--model")));lie_error error={0};lie_weight_index *idx=NULL;
    if (argc==3) { ok(lie_weight_index_open(argv[2],&idx,&error),&error);lie_qwen_mlx_config c;ok(lie_qwen_mlx_config_load(idx,&c,&error),&error);CHECK(c.hidden==2560&&c.experts==512&&c.top_k==10&&c.moe_width==640&&c.shared_width==640); }
    CUDA(cudaSetDevice(0));cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));lie_cuda_expert_launch launch;ok(lie_cuda_experts_prepare(&launch,&error),&error);
    if (idx) run_moe(17,11,513,2560,640,idx,stream,launch);
    else { const unsigned rows[]={1,17,33,65,129,2049};for (unsigned i=0;i<sizeof(rows)/sizeof(*rows);++i) run_moe(rows[i],4,17,96,64,NULL,stream,launch); }
    CUDA(cudaStreamDestroy(stream));lie_weight_index_close(&idx);
    puts("CUDA composed MoE block: PASS (NOT FULL MODEL; NOT PERFORMANCE)");return 0;
}
