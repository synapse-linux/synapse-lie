/* SPDX-License-Identifier: MIT */
/* GPU operators only; optional original-weight slices, never CPU model forward. */
#include "lie/cuda_experts.h"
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
        char name[256];const char *part=expert==2?"shared_expert":"switch_mlp";
        snprintf(name,sizeof(name),"language_model.model.layers.0.mlp.%s.%s_proj",part,down?"down":matrix?"up":"gate");
        lie_affine4 *view=NULL;
        ok(lie_weight_index_affine4_plane(idx,name,expert==1?511:0,&view,&error),&error);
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
static void check_plan(const lie_cuda_expert_plan *p,const lie_cuda_expert_plan_sizes *s,const int *picks) {
    int counts[3];CUDA(cudaMemcpy(counts,p->counts.data,sizeof(counts),cudaMemcpyDeviceToHost));
    CHECK(!counts[2] && counts[0]>0 && (unsigned)counts[0]<=s->max_items);
    int *items=malloc(s->items_bytes),*members=malloc(s->members_bytes);unsigned char *seen=calloc(s->pairs,1);CHECK(items&&members&&seen);
    CUDA(cudaMemcpy(items,p->items.data,s->items_bytes,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(members,p->members.data,s->members_bytes,cudaMemcpyDeviceToHost));
    int previous=-1,last_pair=-1;unsigned offset=0,distinct=0;
    for (int i=0;i<counts[0];++i) {
        int expert=items[3*i],first=items[3*i+1],n=items[3*i+2];
        CHECK(expert>=previous && (unsigned)expert<p->experts && first==(int)offset && n>0 && (unsigned)n<=s->tile);
        if (expert!=previous) { ++distinct;last_pair=-1; }
        for (int j=0;j<n;++j) { int pair=members[first+j];CHECK(pair>last_pair && (unsigned)pair<s->pairs && picks[pair]==expert && !seen[pair]);seen[pair]=1;last_pair=pair; }
        offset+=(unsigned)n;previous=expert;
    }
    CHECK(offset==s->pairs && distinct==(unsigned)counts[1]);
    for (unsigned i=0;i<s->pairs;++i) CHECK(seen[i]);
    free(seen);free(members);free(items);
}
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
static void run(unsigned rows,unsigned slots,unsigned experts,unsigned d,unsigned width,lie_weight_index *idx,cudaStream_t stream,lie_cuda_expert_launch launch) {
    unsigned pairs=rows*slots,stride=d+8;lie_error error={0};
    weights gate=make_weights(width,d,experts,2,idx,0,stream),down=make_weights(d,width,experts,1,idx,1,stream);
    uint16_t *x=calloc((size_t)rows*stride,2);int *picks=malloc((size_t)pairs*4);CHECK(x&&picks);
    for (unsigned r=0;r<rows;++r) for (unsigned c=0;c<d;++c) x[(size_t)r*stride+c]=bf16((float)((int)((r*19+c*17)%31)-15)/64);
    for (unsigned r=0;r<rows;++r) for (unsigned s=0;s<slots;++s) picks[r*slots+s]=(int)(s==slots-1?experts-1:(r*17+s*5)%experts);
    lie_cuda_span dx=device((size_t)rows*stride*2),act=device((size_t)pairs*width*2),out=device((size_t)pairs*d*4+64);
    lie_cuda_span ref=device((size_t)pairs*(d>width?d:width)*4);
    lie_cuda_span envelope=device((size_t)pairs*d*2*sizeof(double));
    upload(dx,x,(size_t)rows*stride*2,stream);
    for (unsigned prefill=0;prefill<2;++prefill) {
        lie_cuda_expert_plan p={.abi_version=1,.struct_bytes=sizeof(p),.rows=rows,.slots=slots,.experts=experts,.prefill=prefill,.stream=stream};
        lie_cuda_expert_plan_sizes ps;ok(lie_cuda_expert_plan_layout(&p,&ps,&error),&error);
        p.picks=device(ps.picks_bytes);p.members=device(ps.members_bytes);p.items=device(ps.items_bytes);p.counts=device(ps.counts_bytes);p.rank=device(ps.rank_bytes);p.hist=device(ps.hist_bytes);
        upload(p.picks,picks,ps.picks_bytes,stream);ok(lie_cuda_experts_route_enqueue(&p,&error),&error);CUDA(cudaStreamSynchronize(stream));check_plan(&p,&ps,picks);
        lie_cuda_expert_args a={.plan=p,.launch=launch,.k=d,.n=width,.input_stride=stride,.epilogue=2,.x=dx,.weights=gate.packed,.output=act};
        ok(lie_cuda_experts_enqueue(&a,&error),&error);
        CUDA(lie_test_expert_reference(gate.oracle.data,dx.data,p.picks.data,pairs,slots,width,d,stride,prefill,2,0,ref.data,stream));CUDA(cudaStreamSynchronize(stream));
        double gate_error=compare(act,ref,(size_t)pairs*width,1);
        a.k=width;a.n=d;a.input_stride=width;a.epilogue=0;a.x=act;a.weights=down.packed;a.output=out;
        CUDA(cudaMemsetAsync(out.data,0xa5,out.bytes,stream));ok(lie_cuda_experts_enqueue(&a,&error),&error);
        CUDA(lie_test_expert_reference(down.oracle.data,act.data,p.picks.data,pairs,slots,d,width,width,prefill,0,0,ref.data,stream));CUDA(cudaStreamSynchronize(stream));
        double down_error=compare(out,ref,(size_t)pairs*d,0);
        unsigned char guard[64];CUDA(cudaMemcpy(guard,(char *)out.data+(size_t)pairs*d*4,64,cudaMemcpyDeviceToHost));for (unsigned i=0;i<64;++i) CHECK(guard[i]==0xa5);
        unsigned row=rows/2;size_t gate_bytes=(size_t)slots*width*2,down_bytes=(size_t)slots*d*4;
        void *gate_row=malloc(gate_bytes),*down_row=malloc(down_bytes),*copy=malloc(gate_bytes>down_bytes?gate_bytes:down_bytes);CHECK(gate_row&&down_row&&copy);
        CUDA(cudaMemcpy(gate_row,(char *)act.data+row*gate_bytes,gate_bytes,cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(down_row,(char *)out.data+row*down_bytes,down_bytes,cudaMemcpyDeviceToHost));
        double roundoff_ratio=0;
        if (prefill) {
            size_t count=(size_t)pairs*d;float *values=malloc(count*4);CHECK(values);
            CUDA(lie_test_expert_down_envelope(down.oracle.data,act.data,p.picks.data,pairs,d,width,width,envelope.data,stream));
            CUDA(cudaStreamSynchronize(stream));roundoff_ratio=prefill_down(out,envelope,count,values);
            a.epilogue=3;ok(lie_cuda_experts_enqueue(&a,&error),&error);
            CUDA(cudaStreamSynchronize(stream));down_bf16_exact(out,values,count);free(values);
        }
        /* Native exact row invariance; the independent scalar oracle may differ in accumulation order. */
        a.plan.rows=1;upload(p.picks,picks+row*slots,(size_t)slots*4,stream);ok(lie_cuda_experts_route_enqueue(&a.plan,&error),&error);
        a.k=d;a.n=width;a.input_stride=stride;a.epilogue=2;a.x=(lie_cuda_span){(char *)dx.data+(size_t)row*stride*2,(uint64_t)d*2};a.weights=gate.packed;a.output=ref;
        ok(lie_cuda_experts_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));CUDA(cudaMemcpy(copy,ref.data,gate_bytes,cudaMemcpyDeviceToHost));CHECK(!memcmp(copy,gate_row,gate_bytes));
        a.k=width;a.n=d;a.input_stride=width;a.epilogue=0;a.x=(lie_cuda_span){(char *)act.data+row*gate_bytes,gate_bytes};a.weights=down.packed;
        ok(lie_cuda_experts_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));CUDA(cudaMemcpy(copy,ref.data,down_bytes,cudaMemcpyDeviceToHost));CHECK(!memcmp(copy,down_row,down_bytes));
        free(copy);free(down_row);free(gate_row);
        /* Invalid IDs must set the asynchronous fault and leave output untouched. */
        upload(p.picks,picks,ps.picks_bytes,stream);int bad=-1;CUDA(cudaMemcpyAsync(p.picks.data,&bad,4,cudaMemcpyHostToDevice,stream));
        a.plan=p;a.x=act;a.output=out;CUDA(cudaMemsetAsync(out.data,0xa5,out.bytes,stream));
        ok(lie_cuda_experts_route_enqueue(&p,&error),&error);ok(lie_cuda_experts_enqueue(&a,&error),&error);CUDA(cudaStreamSynchronize(stream));
        int counts[3];CUDA(cudaMemcpy(counts,p.counts.data,12,cudaMemcpyDeviceToHost));CHECK(counts[2]);
        CUDA(cudaMemcpy(guard,out.data,64,cudaMemcpyDeviceToHost));for (unsigned i=0;i<64;++i) CHECK(guard[i]==0xa5);
        printf("{\"rows\":%u,\"slots\":%u,\"experts\":%u,\"dims\":%u,\"width\":%u,\"prefill\":%u,\"original_weights\":%s,\"gate_max_abs\":%.9g,\"down_max_abs\":%.9g,\"prefill_roundoff_ratio\":%.9g,\"row_exact\":true,\"invalid_pick_refused\":true}\n",rows,slots,experts,d,width,prefill,idx?"true":"false",gate_error,down_error,roundoff_ratio);
        release(p.hist);release(p.rank);release(p.counts);release(p.items);release(p.members);release(p.picks);
    }
    release(envelope);release(ref);release(out);release(act);release(dx);free(picks);free(x);free_weights(down);free_weights(gate);
}
int main(int argc,char **argv) {
    CHECK(argc==1 || argc==3);lie_weight_index *idx=NULL;lie_error error={0};
    if (argc==3) { CHECK(!strcmp(argv[1],"--model"));ok(lie_weight_index_open(argv[2],&idx,&error),&error);
        lie_qwen_mlx_config c;ok(lie_qwen_mlx_config_load(idx,&c,&error),&error);CHECK(c.hidden==2560 && c.moe_width==640 && c.shared_width==640 && c.experts==512); }
    CUDA(cudaSetDevice(0));int major,minor;CUDA(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0));CUDA(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,0));CHECK(major==12&&minor==1);
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));lie_cuda_expert_launch launch;ok(lie_cuda_experts_prepare(&launch,&error),&error);
    if (idx) run(3,3,3,2560,640,idx,stream,launch);
    else {
        const unsigned shapes[][5]={{1,1,1,32,32},{17,3,7,64,96},{129,3,7,96,32},{343,3,7,64,64},{1,11,513,32,32},{103,11,1024,32,32}};
        for (unsigned i=0;i<sizeof(shapes)/sizeof(*shapes);++i) run(shapes[i][0],shapes[i][1],shapes[i][2],shapes[i][3],shapes[i][4],NULL,stream,launch);
    }
    CUDA(cudaStreamDestroy(stream));lie_weight_index_close(&idx);
    puts("CUDA grouped-expert operators: PASS (NOT FULL MODEL INFERENCE; NOT PERFORMANCE)");return 0;
}
