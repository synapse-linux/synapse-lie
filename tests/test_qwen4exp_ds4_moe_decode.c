/* SPDX-License-Identifier: MIT */
/* Fixed-route source-codec oracle, packed parity and paired decode timing. */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "lie/qwen4exp_expert_pack.h"
#include "qwen4exp_quant_oracle.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

extern lie_status lie_test_qwen4exp_spark_expert_enqueue(
    const lie_cuda_qwen4exp_expert_args *,lie_error *);
extern lie_status lie_test_qwen4exp_spark_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *,lie_error *);

typedef struct { void *data;size_t bytes; } allocation;
static int gpu(cudaError_t s) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(s));return 0;
}
static int alloc(allocation *a,size_t n,const void *p) {
    a->bytes=n;
    return gpu(cudaMalloc(&a->data,n))&&(!p||gpu(cudaMemcpy(a->data,p,n,cudaMemcpyHostToDevice)));
}
static lie_cuda_span span(allocation a) {return (lie_cuda_span){a.data,a.bytes};}
static void release(allocation *a) {if(a->data)cudaFree(a->data);}

static double dot(const uint16_t *x,const uint8_t *row,unsigned K,int iq2,int q8,
    double *absolute) {
    double total=0.;*absolute=0.;
    for(unsigned i=0;i<K;++i) {
        float q,s,b;
        if(q8) {const uint8_t *p=row+(i/32u)*34u;q=(float)(int8_t)p[2u+i%32u];s=oracle_half(p);b=0.f;}
        else oracle_quant(row,i,iq2,&q,&s,&b);
        const double term=(double)oracle_bf16(x[i])*((double)q*s+b);
        total+=term;*absolute+=fabs(term);
    }
    return total;
}
static float activation(float a,float b) {
    a=oracle_bf16(oracle_bf16_bits(a));b=oracle_bf16(oracle_bf16_bits(b));
    a=fminf(a,7.f);b=fmaxf(-7.f,fminf(b,7.f));
    return oracle_bf16(oracle_bf16_bits(a/(1.f+expf(-a))))*b;
}
static lie_status launch(int gate,int source,lie_cuda_qwen4exp_gate_up_args *g,
    lie_cuda_qwen4exp_expert_args *d,lie_error *e) {
    if(gate)return source?lie_cuda_qwen4exp_gate_up_enqueue(g,e):
        lie_test_qwen4exp_spark_gate_up_enqueue(g,e);
    return source?lie_cuda_qwen4exp_expert_enqueue(d,e):
        lie_test_qwen4exp_spark_expert_enqueue(d,e);
}

static int correctness_only;
static unsigned cohort_rows=1u;
static uint32_t iq2_kind=LIE_EXPERT_PACK_IQ2_PAIR;
enum route_pattern { ROUTES_LEGACY, ROUTES_CONCENTRATED, ROUTES_DISPERSED, ROUTES_CAPTURED };
static enum route_pattern routes;
static int32_t captured_picks[8 * 11];

/* Fixture input is an exact row-major array of little-endian int32 IDs. */
static int load_picks(const char *path, unsigned rows) {
    FILE *input=fopen(path,"rb");
    if(!input)return 0;
    unsigned char bytes[sizeof captured_picks];
    const size_t size=rows*11u*sizeof(int32_t);
    int ok=fread(bytes,1,size,input)==size&&fgetc(input)==EOF&&!ferror(input);
    if(fclose(input)||!ok)return 0;
    for(unsigned row=0;row<rows;++row)for(unsigned slot=0;slot<11u;++slot) {
        const unsigned pair=row*11u+slot;
        const unsigned char *p=bytes+pair*sizeof(int32_t);
        const unsigned id=(unsigned)p[0]+256u*p[1];
        if(p[2]||p[3]||(slot==10u?id!=512u:id>=512u))return 0;
        for(unsigned prev=0;prev<slot;++prev)
            if(captured_picks[row*11u+prev]==(int32_t)id)return 0;
        captured_picks[pair]=(int32_t)id;
    }
    return 1;
}

static int run(cudaStream_t stream,int gate,int shared,unsigned odd) {
    const int cohort_timing=routes!=ROUTES_LEGACY;
    const unsigned E=gate||cohort_timing?512u:16u,T=11u,N=gate?640u:2560u,P=gate?2560u:768u;
    const unsigned K=gate?P:(odd?639u:640u),stride=K+odd;
    const unsigned inputs=gate?cohort_rows:cohort_rows*T;
    const size_t rb=(P/256u)*(gate?66u:84u),wb=(size_t)E*N*rb;
    const size_t sb=(size_t)N*(K/32u)*34u,xb=(size_t)inputs*stride*2u;
    const size_t ob=(size_t)cohort_rows*T*N*(gate?2u:4u);
    const size_t ids_bytes=(size_t)cohort_rows*T*sizeof(int32_t);
    uint16_t *hx=malloc(xb);uint8_t *hw[2]={malloc(wb),gate?malloc(wb):NULL};
    uint8_t *hs[2]={shared?malloc(sb):NULL,shared&&gate?malloc(sb):NULL};
    int32_t ids[8*11];void *output=malloc(ob),*raw_output=malloc(ob);
    allocation x={0},w[2]={{0}},s[2]={{0}},pw={0},picks={0},out={0},status={0};
    allocation members={0},items={0},counts={0};
    unsigned differing_outputs=0;
    int ok=0;lie_error e={0};
    if(!hx||!hw[0]||(gate&&!hw[1])||!output||!raw_output||
       (shared&&(!hs[0]||(gate&&!hs[1]))))goto done;
    for(unsigned r=0;r<inputs;++r)for(unsigned i=0;i<stride;++i)
        hx[(size_t)r*stride+i]=oracle_bf16_bits((float)((int)((i*31u+r*19u)%71u)-35)*.03125f);
    unsigned routed_experts=0;
    bool seen[512]={0};
    for(unsigned row=0;row<cohort_rows;++row) {
        const unsigned offset=routes==ROUTES_CONCENTRATED?0u:
            routes==ROUTES_DISPERSED?row*(T-1u):row*7u;
        for(unsigned t=0;t<T;++t) {
            const unsigned id=routes==ROUTES_CAPTURED?(unsigned)captured_picks[row*T+t]:
                t==T-1u?E:(t+offset)%E;
            ids[row*T+t]=(int32_t)id;
            if(t<T-1u&&!seen[id]) {
                seen[id]=true;
                ++routed_experts;
            }
        }
    }
    for(unsigned m=0;m<(gate?2u:1u);++m) {
        for(unsigned r=0;r<E*N;++r)for(unsigned block=0;block<P/256u;++block) {
            uint8_t *b=hw[m]+(size_t)r*rb+block*(gate?66u:84u);
            const uint16_t scale=(uint16_t)(0x1955u+(r*13u+block*71u+m*193u)%511u);
            if(gate) {
                memcpy(b,&scale,2u);
                for(unsigned j=0;j<8u;++j) {
                    uint8_t *p=b+2u+j*8u;uint32_t ss=((r+j+block+m)%16u)<<28u;
                    for(unsigned k=0;k<4u;++k) {
                        p[k]=(uint8_t)(r+37u*block+53u*j+71u*k+m*131u);
                        ss|=((r+11u*block+7u*j+29u*k+m*67u)&127u)<<(7u*k);
                    }
                    memcpy(p+4u,&ss,4u);
                }
            } else {
                for(unsigned j=0;j<16u;++j)b[j]=(uint8_t)((r+j*3u+block)%16u|
                    ((r*7u+j+block)%16u)<<4u);
                for(unsigned j=0;j<64u;++j)b[16u+j]=(uint8_t)(r*17u+block*23u+j*31u);
                const uint16_t minimum=(uint16_t)(scale-1024u);
                memcpy(b+80u,&scale,2u);memcpy(b+82u,&minimum,2u);
            }
        }
        if(!alloc(&w[m],wb+2u,NULL)||!gpu(cudaMemcpy((uint8_t *)w[m].data+2u,hw[m],wb,cudaMemcpyHostToDevice)))goto done;
        if(shared) {
            for(size_t block=0;block<sb/34u;++block) {
                uint8_t *b=hs[m]+block*34u;const uint16_t scale=(uint16_t)(0x1c55u+(block*71u+m*137u)%511u);
                memcpy(b,&scale,2u);
                for(unsigned j=0;j<32u;++j)b[2u+j]=(uint8_t)(block*19u+j*3u+m*23u);
            }
            if(!alloc(&s[m],sb,hs[m]))goto done;
        }
    }
    lie_expert_pack_layout layout;
    if(lie_expert_pack_plan(gate?iq2_kind:LIE_EXPERT_PACK_Q2_DOWN,
        N,P,K,&layout,&e)!=LIE_OK)goto done;
    uint8_t *packed=malloc((size_t)layout.packed_bytes*E);
    if(!packed)goto done;
    int packed_ok=1;
    for(unsigned id=0;id<E&&packed_ok;++id)
        packed_ok=lie_expert_pack(&layout,hw[0]+(size_t)id*layout.source_bytes,
            gate?hw[1]+(size_t)id*layout.source_bytes:NULL,
            packed+(size_t)id*layout.packed_bytes,(size_t)layout.packed_bytes,&e)==LIE_OK;
    if(packed_ok)packed_ok=alloc(&pw,(size_t)layout.packed_bytes*E,packed);
    free(packed);if(!packed_ok)goto done;
    if(!alloc(&x,xb,hx)||!alloc(&picks,ids_bytes,ids)||!alloc(&out,ob,NULL)||!alloc(&status,4u,NULL))goto done;
    lie_cuda_expert_plan route={.abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=cohort_rows,.slots=T,.experts=E+1u,.stream=stream,.picks=span(picks)};
    lie_cuda_expert_plan_sizes rs;
    if(lie_cuda_expert_plan_layout(&route,&rs,&e)!=LIE_OK||
       !alloc(&members,rs.members_bytes,NULL)||!alloc(&items,rs.items_bytes,NULL)||
       !alloc(&counts,rs.counts_bytes,NULL))goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);
    if(lie_cuda_experts_route_enqueue(&route,&e)!=LIE_OK)goto done;
    lie_cuda_qwen4exp_expert_launch setup;
    if(lie_cuda_qwen4exp_experts_prepare_shared(NULL,&setup,&e)!=LIE_OK)goto done;
    lie_cuda_qwen4exp_gate_up_args g={.abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
        .struct_bytes=sizeof(g),.rows=cohort_rows,.output_rows=N,.physical_k=P,.input_stride=stride,
        .experts=E,.top_k=T,.shared_expert_id=E,.swiglu_limit=7.f,.stream=stream,
        .x=span(x),.expert_ids=span(picks),.output=span(out),.status=span(status),
        .route_plan=route,.decode_launch=setup,.shared_gate_weights=span(s[0]),.shared_up_weights=span(s[1])};
    lie_cuda_qwen4exp_expert_args d={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(d),.rows=cohort_rows,.output_rows=N,.physical_k=P,.logical_k=K,
        .input_stride=stride,.experts=E,.top_k=T,.shared_expert_id=E,.input_per_route=1u,
        .weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,.stream=stream,
        .x=span(x),.expert_ids=span(picks),.output=span(out),.status=span(status),
        .route_plan=route,.decode_launch=setup,.shared_weights=span(s[0])};
    for(unsigned phase=0;phase<(cohort_timing?3u:2u);++phase) {
        const unsigned use_packed=phase&&(gate||K%64u==0u);
        g.grouped_decode=d.grouped_decode=phase!=0;
        g.gate_weights=d.weights=use_packed?(lie_cuda_span){0}:(lie_cuda_span){(uint8_t *)w[0].data+2u,wb};
        g.up_weights=(!gate||use_packed)?(lie_cuda_span){0}:(lie_cuda_span){(uint8_t *)w[1].data+2u,wb};
        g.packed_gate_up=d.packed_weights=use_packed?span(pw):(lie_cuda_span){0};
        g.packed_gate_up_kind=gate&&use_packed?iq2_kind:0u;
        uint32_t fault=1u;
        /* An unwritten F32 or BF16 cell must fail the finite-value oracle. */
        if(!gpu(cudaMemsetAsync(out.data,0xff,ob,stream))||
           launch(gate,phase!=2u,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream))||
           !gpu(cudaMemcpy(output,out.data,ob,cudaMemcpyDeviceToHost))||
           !gpu(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost))||fault)goto done;
        for(unsigned row=0;row<cohort_rows;++row)for(unsigned t=0;t<T;++t)for(unsigned col=0;col<N;++col) {
            double magnitude=0.,want=0.;
            if(t<T-1u||shared) {
                const uint16_t *xx=hx+(gate?row:row*T+t)*stride;
                const uint8_t *ww=t==T-1u?hs[0]+(size_t)col*(K/32u)*34u:
                    hw[0]+((size_t)ids[row*T+t]*N+col)*rb;
                want=dot(xx,ww,K,gate,t==T-1u,&magnitude);
                if(gate) {
                    double unused=0.;ww=t==T-1u?hs[1]+(size_t)col*(K/32u)*34u:
                        hw[1]+((size_t)ids[row*T+t]*N+col)*rb;
                    want=activation((float)want,(float)dot(xx,ww,K,1,t==T-1u,&unused));
                    want=oracle_bf16(oracle_bf16_bits((float)want));
                }
            }
            const size_t at=((size_t)row*T+t)*N+col;
            const double got=gate?oracle_bf16(((uint16_t *)output)[at]):((float *)output)[at];
            const double tolerance=gate?.00001+.015625*fabs(want):.000005+2e-6*magnitude+1e-5*fabs(want);
            if(!isfinite(got)||fabs(got-want)>tolerance) {
                fprintf(stderr,"DS4 oracle gate=%d shared=%d odd=%u phase=%u row=%u route=%u col=%u got=%.9g want=%.9g limit=%.9g\n",
                    gate,shared,odd,phase,row,t,col,got,want,tolerance);goto done;
            }
        }
        if(!phase)memcpy(raw_output,output,ob);
        else if(phase==1u) {
            if(memcmp(raw_output,output,ob)) {fputs("DS4 raw/packed output differs\n",stderr);goto done;}
        } else {
            const size_t element_bytes=gate?sizeof(uint16_t):sizeof(float);
            for(size_t offset=0;offset<ob;offset+=element_bytes)
                differing_outputs+=memcmp((uint8_t *)raw_output+offset,
                    (uint8_t *)output+offset,element_bytes)!=0;
        }
    }
    if(!odd&&!correctness_only) {
        cudaEvent_t start=NULL,stop=NULL;float ms[4]={0.f};
        int timed=gpu(cudaEventCreate(&start))&&gpu(cudaEventCreate(&stop));
        for(unsigned pass=0;pass<4u&&timed;++pass) {
            const int per_token=cohort_timing?(pass==0u||pass==3u):(int)(pass&1u);
            for(unsigned i=0;i<8u&&timed;++i)timed=launch(gate,per_token,&g,&d,&e)==LIE_OK;
            if(timed)timed=gpu(cudaEventRecord(start,stream));
            for(unsigned i=0;i<64u&&timed;++i)timed=launch(gate,per_token,&g,&d,&e)==LIE_OK;
            if(timed)timed=gpu(cudaEventRecord(stop,stream))&&gpu(cudaEventSynchronize(stop))&&
                gpu(cudaEventElapsedTime(&ms[pass],start,stop));
        }
        if(start)cudaEventDestroy(start);
        if(stop)cudaEventDestroy(stop);
        if(!timed)goto done;
        if(cohort_timing)
            printf("{\"ds4_moe_cohort\":{\"gate_up\":%d,\"rows\":%u,\"routed_experts\":%u,"
                "\"shared\":%d,\"compared_outputs\":%zu,\"different_outputs\":%u,\"calls\":64,"
                "\"per_token_ms\":[%.6f,%.6f],\"grouped_ms\":[%.6f,%.6f]}}\n",
                gate,cohort_rows,routed_experts,
                shared,ob/(gate?sizeof(uint16_t):sizeof(float)),differing_outputs,ms[0],ms[3],ms[1],ms[2]);
        else
            printf("{\"ds4_moe_fixed_routes\":{\"gate_up\":%d,\"shared\":%d,\"calls\":64,\"spark_ms\":[%.6f,%.6f],\"ds4_ms\":[%.6f,%.6f]}}\n",
                gate,shared,ms[0],ms[2],ms[1],ms[3]);
    }
    /* Planner faults suppress writes. Invalid signed IDs still set the
     * public fault word. The existing fixture covers sticky continuation. */
    const uint32_t route_fault=1u;
    if(!gpu(cudaMemsetAsync(out.data,0xa5,ob,stream))||
       !gpu(cudaMemcpyAsync((int32_t *)counts.data+2,&route_fault,4u,cudaMemcpyHostToDevice,stream))||
       launch(gate,1,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream)))goto done;
    uint32_t fault=0u;
    if(!gpu(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost))||fault!=1u||
       !gpu(cudaMemcpy(output,out.data,ob,cudaMemcpyDeviceToHost)))goto done;
    for(size_t i=0;i<ob;++i)if(((uint8_t *)output)[i]!=0xa5u)goto done;
    ids[0]=-1;
    if(!gpu(cudaMemcpy(picks.data,ids,ids_bytes,cudaMemcpyHostToDevice)))goto done;
    g.grouped_decode=d.grouped_decode=0u;
    if(launch(gate,1,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream))||
       !gpu(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost))||fault!=1u)goto done;
    ok=1;
done:
    if(!ok)fprintf(stderr,"DS4 MoE failed gate=%d shared=%d odd=%u: %s\n",gate,shared,odd,e.message);
    cudaStreamSynchronize(stream);free(hx);free(hw[0]);free(hw[1]);free(hs[0]);free(hs[1]);free(output);free(raw_output);
    release(&x);release(&w[0]);release(&w[1]);release(&s[0]);release(&s[1]);release(&pw);
    release(&picks);release(&out);release(&status);release(&members);release(&items);release(&counts);
    return ok;
}

int main(int argc,char **argv) {
    const int expanded=argc==2&&strcmp(argv[1],"--expanded-iq2")==0;
    const int cohort=argc==2&&strcmp(argv[1],"--cohort-correctness")==0;
    if(cohort)cohort_rows=8u;
    if(expanded)iq2_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    correctness_only=expanded||cohort||(argc==2&&strcmp(argv[1],"--correctness-only")==0);
    const int capture=argc==4&&strcmp(argv[1],"--cohort-route-file")==0;
    if(argc==4&&(capture||strcmp(argv[1],"--cohort-timing")==0)) {
        if(strlen(argv[2])!=1||strchr("248",argv[2][0])==NULL)return 2;
        cohort_rows=(unsigned)(argv[2][0]-'0');
        if(capture) {
            if(!load_picks(argv[3],cohort_rows))return 2;
            routes=ROUTES_CAPTURED;
        } else if(strcmp(argv[3],"concentrated")==0)routes=ROUTES_CONCENTRATED;
        else if(strcmp(argv[3],"dispersed")==0)routes=ROUTES_DISPERSED;
        else return 2;
    } else if(argc!=1&&!correctness_only)return 2;
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    cudaStream_t stream=NULL;if(!gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return 1;
    int ok=1;
    if(routes==ROUTES_LEGACY) {
        for(int gate=0;gate<2&&ok;++gate)for(int shared=0;shared<2&&ok;++shared)
            ok=run(stream,gate,shared,0u);
        if(ok)ok=run(stream,0,0,1u)&&run(stream,1,0,1u);
    } else if(routes==ROUTES_CAPTURED) {
        ok=run(stream,0,1,0u);
    } else {
        ok=run(stream,0,1,0u)&&run(stream,1,1,0u);
    }
    const int retired=gpu(cudaStreamDestroy(stream));
    if(ok&&retired)printf("{\"scope\":\"ds4-moe-decode\",\"rows\":%u,\"cases\":%d,\"source_codec_oracle\":true,\"packed_raw_exact\":true,\"planner_fault_suppression\":true,\"signed_invalid_id\":true}\n",
        cohort_rows,routes==ROUTES_LEGACY?6:routes==ROUTES_CAPTURED?1:2);
    return ok&&retired?0:1;
}
