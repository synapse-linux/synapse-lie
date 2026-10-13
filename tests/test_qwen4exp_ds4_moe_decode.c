/* SPDX-License-Identifier: MIT */
/* Fixed-route source-codec oracle, packed parity and paired decode timing. */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "lie/qwen4exp_expert_pack.h"
#include "qwen4exp_quant_oracle.h"
#include <cuda_runtime_api.h>
#include <float.h>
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
    double *absolute,int prefill) {
    double total=0.;*absolute=0.;
    for(unsigned i=0;i<K;++i) {
        float q,s,b;
        if(q8) {const uint8_t *p=row+(i/32u)*34u;q=(float)(int8_t)p[2u+i%32u];s=oracle_half(p);b=0.f;}
        else oracle_quant(row,i,iq2,&q,&s,&b);
        const double weight=prefill?oracle_bf16(oracle_bf16_bits(fmaf(q,s,b))):((double)q*s+b);
        const double term=(double)oracle_bf16(x[i])*weight;
        total+=term;*absolute+=fabs(term);
    }
    return total;
}
static float activation(float a,float b) {
    a=oracle_bf16(oracle_bf16_bits(a));b=oracle_bf16(oracle_bf16_bits(b));
    a=fminf(a,7.f);b=fmaxf(-7.f,fminf(b,7.f));
    return oracle_bf16(oracle_bf16_bits(a/(1.f+expf(-a))))*b;
}

/* A dot infinitesimally across a BF16 midpoint can change the negative-SiLU
 * result by more than a relative output tolerance. Propagate the standard
 * FP32 dot error bound through the actual BF16/clipped epilogue instead of
 * requiring a former reduction's rounding at that discontinuity. Products
 * of these BF16 operands are exact in F32; gamma(K) bounds their sum. */
static int gate_bound(const uint16_t *x,const uint8_t *wg,const uint8_t *wu,
    unsigned K,int shared,float candidate,float reference) {
    double ag=0.,au=0.;
    const double g=dot(x,wg,K,1,shared,&ag,1),u=dot(x,wu,K,1,shared,&au,1);
    const double n=(double)K*(double)FLT_EPSILON*.5,gamma=n/(1.-n);
    const double gl=g-gamma*ag,gh=g+gamma*ag,ul=u-gamma*au,uh=u+gamma*au;
    const double points[]={gl,gh,-1.28125,-1.2734375,0.};
    float low=INFINITY,high=-INFINITY;
    for(unsigned i=0;i<sizeof(points)/sizeof(points[0]);++i) {
        if(i>1u&&(points[i]<gl||points[i]>gh))continue;
        for(unsigned j=0;j<2u;++j) {
            const float out=oracle_bf16(oracle_bf16_bits(activation(
                (float)points[i],(float)(j?uh:ul))));
            low=fminf(low,out);high=fmaxf(high,out);
        }
    }
    /* One BF16 output step also covers host/device expf rounding. */
    const float epsilon=.00001f+.0078125f*fmaxf(fabsf(low),fabsf(high));
    return isfinite(candidate)&&isfinite(reference)&&
        candidate>=low-epsilon&&candidate<=high+epsilon&&
        reference>=low-epsilon&&reference<=high+epsilon;
}
static lie_status launch(int gate,int source,lie_cuda_qwen4exp_gate_up_args *g,
    lie_cuda_qwen4exp_expert_args *d,lie_error *e) {
    if(gate)return source?lie_cuda_qwen4exp_gate_up_enqueue(g,e):
        lie_test_qwen4exp_spark_gate_up_enqueue(g,e);
    return source?lie_cuda_qwen4exp_expert_enqueue(d,e):
        lie_test_qwen4exp_spark_expert_enqueue(d,e);
}

static int run(cudaStream_t stream,int gate,int shared,unsigned odd,int prefill) {
    const unsigned R=prefill?2048u:1u,E=(gate||prefill)?512u:16u,T=11u;
    const unsigned N=gate?640u:2560u,P=gate?2560u:768u;
    const unsigned K=gate?P:(odd?639u:640u),stride=K+odd;
    const unsigned inputs=R*(gate?1u:T),bf16_output=gate||prefill;
    const size_t rb=(P/256u)*(gate?66u:84u),wb=(size_t)E*N*rb;
    const size_t sb=(size_t)N*(K/32u)*34u,xb=(size_t)inputs*stride*2u;
    const size_t ob=(size_t)R*T*N*(bf16_output?2u:4u),ib=(size_t)R*T*sizeof(int32_t);
    uint16_t *hx=malloc(xb);uint8_t *hw[2]={malloc(wb),gate?malloc(wb):NULL};
    uint8_t *hs[2]={shared?malloc(sb):NULL,shared&&gate?malloc(sb):NULL};
    int32_t *ids=malloc(ib);void *output=malloc(ob),*raw_output=malloc(ob);
    allocation x={0},w[2]={{0}},s[2]={{0}},pw={0},picks={0},out={0},status={0};
    allocation members={0},items={0},counts={0},rank={0},hist={0};
    int ok=0;lie_error e={0};
    if(!ids||!hx||!hw[0]||(gate&&!hw[1])||!output||!raw_output||
       (shared&&(!hs[0]||(gate&&!hs[1]))))goto done;
    for(unsigned r=0;r<inputs;++r)for(unsigned i=0;i<stride;++i)
        hx[(size_t)r*stride+i]=oracle_bf16_bits((float)((int)((i*31u+r*19u)%71u)-35)*.03125f);
    for(unsigned r=0;r<R;++r)for(unsigned t=0;t<T;++t)
        ids[(size_t)r*T+t]=(int32_t)(t==T-1u?E:prefill?(r*17u+t*43u)%E:t);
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
    if(lie_expert_pack_plan(gate?LIE_EXPERT_PACK_IQ2_PAIR:LIE_EXPERT_PACK_Q2_DOWN,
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
    if(!alloc(&x,xb,hx)||!alloc(&picks,ib,ids)||!alloc(&out,ob,NULL)||!alloc(&status,4u,NULL))goto done;
    lie_cuda_expert_plan route={.abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=R,.slots=T,.experts=E+1u,.prefill=(unsigned)prefill,.stream=stream,.picks=span(picks)};
    lie_cuda_expert_plan_sizes rs;
    if(lie_cuda_expert_plan_layout(&route,&rs,&e)!=LIE_OK||
       !alloc(&members,rs.members_bytes,NULL)||!alloc(&items,rs.items_bytes,NULL)||
       !alloc(&counts,rs.counts_bytes,NULL)||
       (rs.rank_bytes&&!alloc(&rank,rs.rank_bytes,NULL))||
       (rs.hist_bytes&&!alloc(&hist,rs.hist_bytes,NULL)))goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);
    route.rank=span(rank);route.hist=span(hist);
    if(lie_cuda_experts_route_enqueue(&route,&e)!=LIE_OK)goto done;
    lie_cuda_qwen4exp_expert_launch setup;
    if(lie_cuda_qwen4exp_experts_prepare_shared(NULL,&setup,&e)!=LIE_OK)goto done;
    lie_cuda_qwen4exp_gate_up_args g={.abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
        .struct_bytes=sizeof(g),.rows=R,.grouped_prefill=(unsigned)prefill,.output_rows=N,.physical_k=P,.input_stride=stride,
        .experts=E,.top_k=T,.shared_expert_id=E,.swiglu_limit=7.f,.stream=stream,
        .x=span(x),.expert_ids=span(picks),.output=span(out),.status=span(status),
        .route_plan=route,.decode_launch=setup,.shared_gate_weights=span(s[0]),.shared_up_weights=span(s[1])};
    lie_cuda_qwen4exp_expert_args d={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(d),.rows=R,.grouped_prefill=(unsigned)prefill,.output_bf16=(unsigned)prefill,.output_rows=N,.physical_k=P,.logical_k=K,
        .input_stride=stride,.experts=E,.top_k=T,.shared_expert_id=E,.input_per_route=1u,
        .weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,.stream=stream,
        .x=span(x),.expert_ids=span(picks),.output=span(out),.status=span(status),
        .route_plan=route,.decode_launch=setup,.shared_weights=span(s[0])};
    for(unsigned phase=prefill?1u:0u;phase<2u;++phase) {
        const unsigned use_packed=phase&&(gate||K%64u==0u);
        g.grouped_decode=d.grouped_decode=prefill?0u:phase;
        g.gate_weights=d.weights=use_packed?(lie_cuda_span){0}:(lie_cuda_span){(uint8_t *)w[0].data+2u,wb};
        g.up_weights=(!gate||use_packed)?(lie_cuda_span){0}:(lie_cuda_span){(uint8_t *)w[1].data+2u,wb};
        g.packed_gate_up=d.packed_weights=use_packed?span(pw):(lie_cuda_span){0};
        uint32_t fault=1u;
        if(launch(gate,1,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream))||
           !gpu(cudaMemcpy(output,out.data,ob,cudaMemcpyDeviceToHost))||
           !gpu(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost))||fault)goto done;
        for(unsigned r=0;r<R;r+=prefill?293u:1u)
        for(unsigned t=0;t<T;++t)for(unsigned col=0;col<N;col+=prefill?37u:1u) {
            double magnitude=0.,want=0.;
            if(t<T-1u||shared) {
                const uint16_t *xx=hx+((size_t)r*(gate?1u:T)+(gate?0u:t))*stride;
                const uint8_t *ww=t==T-1u?hs[0]+(size_t)col*(K/32u)*34u:
                    hw[0]+((size_t)ids[(size_t)r*T+t]*N+col)*rb;
                want=dot(xx,ww,K,gate,t==T-1u,&magnitude,prefill);
                if(gate) {
                    double unused=0.;ww=t==T-1u?hs[1]+(size_t)col*(K/32u)*34u:
                        hw[1]+((size_t)ids[(size_t)r*T+t]*N+col)*rb;
                    want=activation((float)want,(float)dot(xx,ww,K,1,t==T-1u,&unused,prefill));
                    want=oracle_bf16(oracle_bf16_bits((float)want));
                }
            }
            if(prefill&&!gate)want=oracle_bf16(oracle_bf16_bits((float)want));
            const size_t at=((size_t)r*T+t)*N+col;
            const double got=bf16_output?oracle_bf16(((uint16_t *)output)[at]):((float *)output)[at];
            const double tolerance=bf16_output?.00001+.015625*fabs(want):.000005+2e-6*magnitude+1e-5*fabs(want);
            int within=isfinite(got)&&fabs(got-want)<=tolerance;
            if(!within&&prefill&&gate) {
                const size_t row=t==T-1u?(size_t)col*(K/32u)*34u:
                    ((size_t)ids[(size_t)r*T+t]*N+col)*rb;
                within=gate_bound(hx+(size_t)r*stride,
                    (t==T-1u?hs[0]:hw[0])+row,(t==T-1u?hs[1]:hw[1])+row,
                    K,t==T-1u,(float)got,(float)want);
            }
            if(!within) {
                fprintf(stderr,"DS4 oracle gate=%d shared=%d odd=%u phase=%u route=%u col=%u got=%.9g want=%.9g limit=%.9g\n",
                    gate,shared,odd,phase,t,col,got,want,tolerance);goto done;
            }
        }
        if(!phase)memcpy(raw_output,output,ob);
        else if(!prefill&&memcmp(raw_output,output,ob)) {fputs("DS4 raw/packed output differs\n",stderr);goto done;}
    }
    if(prefill) {
        if(launch(gate,0,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream))||
           !gpu(cudaMemcpy(raw_output,out.data,ob,cudaMemcpyDeviceToHost)))goto done;
        const uint16_t *candidate=output,*reference=raw_output;
        size_t midpoint_cases=0;
        for(size_t i=0;i<ob/2u;++i) {
            const float a=oracle_bf16(candidate[i]),b=oracle_bf16(reference[i]);
            if(!isfinite(a)||!isfinite(b)||fabsf(a-b)>.00002f+.015625f*fmaxf(fabsf(a),fabsf(b))) {
                const unsigned r=(unsigned)(i/(T*N)),t=(unsigned)(i/N%T),col=(unsigned)(i%N);
                const size_t row=t==T-1u?(size_t)col*(K/32u)*34u:
                    ((size_t)ids[(size_t)r*T+t]*N+col)*rb;
                if(gate&&gate_bound(hx+(size_t)r*stride,
                    (t==T-1u?hs[0]:hw[0])+row,(t==T-1u?hs[1]:hw[1])+row,
                    K,t==T-1u,a,b)) {++midpoint_cases;continue;}
                fprintf(stderr,"DS4 prefill comparison gate=%d index=%zu got=%.9g want=%.9g\n",gate,i,a,b);goto done;
            }
        }
        printf("{\"prefill_full_output_check\":{\"rows\":2048,\"gate_up\":%d,\"elements\":%zu,\"propagated_bf16_boundary_cases\":%zu}}\n",
            gate,ob/2u,midpoint_cases);
    }
    if(!odd) {
        const unsigned calls=prefill?2u:64u,warmups=prefill?1u:8u;
        cudaEvent_t start=NULL,stop=NULL;float ms[4]={0.f};
        int timed=gpu(cudaEventCreate(&start))&&gpu(cudaEventCreate(&stop));
        for(unsigned pass=0;pass<4u&&timed;++pass) {
            for(unsigned i=0;i<warmups&&timed;++i)timed=launch(gate,pass&1u,&g,&d,&e)==LIE_OK;
            if(timed)timed=gpu(cudaEventRecord(start,stream));
            for(unsigned i=0;i<calls&&timed;++i)timed=launch(gate,pass&1u,&g,&d,&e)==LIE_OK;
            if(timed)timed=gpu(cudaEventRecord(stop,stream))&&gpu(cudaEventSynchronize(stop))&&
                gpu(cudaEventElapsedTime(&ms[pass],start,stop));
        }
        if(start)cudaEventDestroy(start);
        if(stop)cudaEventDestroy(stop);
        if(!timed)goto done;
        printf("{\"ds4_moe_fixed_routes\":{\"gate_up\":%d,\"shared\":%d,\"rows\":%u,\"prefill\":%d,\"calls\":%u,\"spark_ms\":[%.6f,%.6f],\"ds4_ms\":[%.6f,%.6f]}}\n",
            gate,shared,R,prefill,calls,ms[0],ms[2],ms[1],ms[3]);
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
    if(prefill) {ok=1;goto done;}
    ids[0]=-1;
    if(!gpu(cudaMemcpy(picks.data,ids,ib,cudaMemcpyHostToDevice)))goto done;
    g.grouped_decode=d.grouped_decode=0u;
    if(launch(gate,1,&g,&d,&e)!=LIE_OK||!gpu(cudaStreamSynchronize(stream))||
       !gpu(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost))||fault!=1u)goto done;
    ok=1;
done:
    if(!ok)fprintf(stderr,"DS4 MoE failed gate=%d shared=%d odd=%u: %s\n",gate,shared,odd,e.message);
    cudaStreamSynchronize(stream);free(ids);free(hx);free(hw[0]);free(hw[1]);free(hs[0]);free(hs[1]);free(output);free(raw_output);
    release(&x);release(&w[0]);release(&w[1]);release(&s[0]);release(&s[1]);release(&pw);
    release(&picks);release(&out);release(&status);release(&members);release(&items);release(&counts);release(&rank);release(&hist);
    return ok;
}

int main(int argc,char **argv) {
    const int prefill=argc==2&&!strcmp(argv[1],"--prefill-2048");
    if(argc!=1&&!prefill) {fputs("Usage: test-qwen4exp-ds4-moe-decode [--prefill-2048]\n",stderr);return 2;}
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    cudaStream_t stream=NULL;if(!gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return 1;
    int ok=1;
    if(prefill)ok=run(stream,1,1,0u,1)&&run(stream,0,1,0u,1);
    else {
        for(int gate=0;gate<2&&ok;++gate)for(int shared=0;shared<2&&ok;++shared)
            ok=run(stream,gate,shared,0u,0);
        if(ok)ok=run(stream,0,0,1u,0)&&run(stream,1,0,1u,0);
    }
    const int retired=gpu(cudaStreamDestroy(stream));
    if(ok&&retired&&prefill)puts("{\"scope\":\"ds4-moe-prefill-2048\",\"full_chunk\":2048,\"shared_q8\":true,\"gate_up_and_down\":true,\"sampled_double_dot_oracle\":true,\"all_outputs_spark_comparison\":true}");
    if(ok&&retired&&!prefill)puts("{\"scope\":\"ds4-moe-decode\",\"cases\":6,\"source_codec_oracle\":true,\"packed_raw_exact\":true,\"planner_fault_suppression\":true,\"signed_invalid_id\":true}");
    return ok&&retired?0:1;
}
