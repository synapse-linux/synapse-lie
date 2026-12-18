/* SPDX-License-Identifier: MIT */
/* Independent GPU numerical checks for decode and grouped prefill experts. */
#include "lie/cuda_experts.h"
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "lie/qwen4exp_expert_pack.h"
#include <cuda_runtime_api.h>
#include "qwen4exp_quant_oracle.h"
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
#include "cuda_spark_iq2_header_cache.h"
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
#include "cuda_spark_q2_native_params.h"
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ROWS = 32,
    OUTPUT_ROWS = 137,
    PHYSICAL_K = 768,
    LOGICAL_K = 640,
    INPUT_STRIDE = 640,
    EXPERTS = 16,
    TOP_K = 11,
    SHARED_EXPERT = EXPERTS,
    Q2_BLOCK_BYTES = 84
};
enum {
    GATE_ROWS = 65,
    GATE_OUTPUT_ROWS = 640,
    GATE_PHYSICAL_K = 2560,
    GATE_EXPERTS = 512,
    GATE_SHARED_EXPERT = GATE_EXPERTS,
    IQ2_BLOCK_BYTES = 66
};

typedef struct { void *data; size_t bytes; } allocation;
static lie_cuda_qwen4exp_expert_launch prepared_launch;
static uint32_t iq2_kind=LIE_EXPERT_PACK_IQ2_PAIR;

static int cuda_ok(cudaError_t status, const char *where) {
    if (status == cudaSuccess) return 1;
    fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
    return 0;
}

static int device_alloc(allocation *a, size_t bytes, const void *host) {
    a->bytes = bytes;
    if (!bytes) return host == NULL;
    if (!cuda_ok(cudaMalloc(&a->data, bytes), "cudaMalloc")) return 0;
    return !host || cuda_ok(cudaMemcpy(a->data, host, bytes,
                                       cudaMemcpyHostToDevice), "H2D");
}

static void device_free(allocation *a) {
    if (a->data) cudaFree(a->data);
    *a = (allocation){0};
}

static lie_cuda_span span(allocation a) {
    return (lie_cuda_span){a.data, a.bytes};
}

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits,&value,sizeof(bits));
    bits+=UINT32_C(0x7fff)+((bits>>16u)&1u);
    return (uint16_t)(bits>>16u);
}

static int make_inputs(allocation *x, allocation *weights, allocation *ids,
                       int32_t **host_ids_out) {
    const size_t input_bytes = (size_t)ROWS * TOP_K * INPUT_STRIDE * 2u;
    const size_t row_bytes = (PHYSICAL_K / 256u) * Q2_BLOCK_BYTES;
    const size_t weight_bytes = (size_t)EXPERTS * OUTPUT_ROWS * row_bytes;
    const size_t id_count = (size_t)ROWS * TOP_K;
    uint16_t *host_x = malloc(input_bytes);
    uint8_t *host_weights = calloc(1u, weight_bytes);
    int32_t *host_ids = malloc(id_count * sizeof(*host_ids));
    if (!host_x || !host_weights || !host_ids) {
        free(host_x); free(host_weights); free(host_ids);
        return 0;
    }

    for (size_t i = 0; i < input_bytes / sizeof(*host_x); ++i)
        host_x[i] = UINT16_C(0x3f80); /* BF16 1.0 */
    for (uint32_t expert = 0; expert < EXPERTS; ++expert)
        for (uint32_t row = 0; row < OUTPUT_ROWS; ++row)
            for (uint32_t block_index = 0; block_index < PHYSICAL_K / 256u;
                 ++block_index) {
                uint8_t *block = host_weights +
                    ((size_t)expert * OUTPUT_ROWS + row) * row_bytes +
                    (size_t)block_index * Q2_BLOCK_BYTES;
                memset(block, 0x01, 16u); /* one positive scale per group */
                memset(block + 16u, 0x55, 64u); /* every two-bit q is one */
                block[80] = 0x00; block[81] = 0x3c; /* FP16 d = 1 */
                block[82] = 0x00; block[83] = 0x00; /* FP16 dmin = 0 */
            }
    for (uint32_t row = 0; row < ROWS; ++row) {
        for (uint32_t slot = 0; slot < TOP_K; ++slot)
            host_ids[(size_t)row * TOP_K + slot] =
                (int32_t)((row + slot) % EXPERTS);
        if ((row % 4u) == 0u)
            host_ids[(size_t)row * TOP_K + TOP_K - 1u] = SHARED_EXPERT;
    }

    const int ok = device_alloc(x, input_bytes, host_x) &&
        device_alloc(weights, weight_bytes, host_weights) &&
        device_alloc(ids, id_count * sizeof(*host_ids), host_ids);
    free(host_x); free(host_weights);
    if (!ok) { free(host_ids); return 0; }
    *host_ids_out = host_ids;
    return 1;
}

static int run_case(cudaStream_t stream,uint32_t route_tile) {
    allocation x={0}, weights={0}, ids={0}, direct={0}, grouped={0};
    allocation direct_status={0}, grouped_status={0};
    allocation members={0}, items={0}, counts={0};
    int32_t *host_ids=NULL;
    int ok=0;
    const size_t output_bytes=(size_t)ROWS*TOP_K*OUTPUT_ROWS*2u;
    if (!make_inputs(&x,&weights,&ids,&host_ids) ||
        !device_alloc(&direct,output_bytes,NULL) ||
        !device_alloc(&grouped,output_bytes,NULL) ||
        !device_alloc(&direct_status,sizeof(uint32_t),NULL) ||
        !device_alloc(&grouped_status,sizeof(uint32_t),NULL)) goto done;

    lie_cuda_expert_plan route={
        .abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=ROWS,.slots=TOP_K,.experts=EXPERTS+1u,.prefill=1u,
        .stream=stream,.picks=span(ids),.route_tile=route_tile
    };
    lie_cuda_expert_plan_sizes route_sizes;
    lie_error error={0};
    if (lie_cuda_expert_plan_layout(&route,&route_sizes,&error)!=LIE_OK) {
        fprintf(stderr,"route layout: %s\n",error.message); goto done;
    }
    if (!device_alloc(&members,(size_t)route_sizes.members_bytes,NULL) ||
        !device_alloc(&items,(size_t)route_sizes.items_bytes,NULL) ||
        !device_alloc(&counts,(size_t)route_sizes.counts_bytes,NULL)) goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);

    lie_cuda_qwen4exp_expert_args args={
        .abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(args),.rows=ROWS,.output_rows=OUTPUT_ROWS,
        .physical_k=PHYSICAL_K,.logical_k=LOGICAL_K,
        .input_stride=INPUT_STRIDE,.experts=EXPERTS,.top_k=TOP_K,
        .weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,
        .shared_expert_id=SHARED_EXPERT,.input_per_route=1u,
        .output_bf16=1u,.stream=stream,.x=span(x),.weights=span(weights),
        .expert_ids=span(ids)
    };
    args.output=span(direct);args.status=span(direct_status);
    if (!cuda_ok(cudaMemsetAsync(direct.data,0xff,direct.bytes,stream),
                 "initialize direct output")) goto done;
    if (lie_cuda_qwen4exp_expert_enqueue(&args,&error)!=LIE_OK) {
        fprintf(stderr,"direct Q2_K enqueue: %s\n",error.message); goto done;
    }

    if (lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK) {
        fprintf(stderr,"grouped route enqueue: %s\n",error.message); goto done;
    }
    args.output=span(grouped);args.status=span(grouped_status);
    args.grouped_prefill=1u;args.route_plan=route;
    if (!cuda_ok(cudaMemsetAsync(grouped.data,0xff,grouped.bytes,stream),
                 "initialize grouped output")) goto done;
    if (lie_cuda_qwen4exp_expert_enqueue(&args,&error)!=LIE_OK) {
        fprintf(stderr,"grouped Q2_K enqueue: %s\n",error.message); goto done;
    }
    if (!cuda_ok(cudaStreamSynchronize(stream),"synchronize grouped Q2_K")) goto done;

    uint16_t *host_direct=malloc(output_bytes),*host_grouped=malloc(output_bytes);
    uint32_t direct_fault=UINT32_MAX,grouped_fault=UINT32_MAX;
    if (!host_direct || !host_grouped) {
        free(host_direct);free(host_grouped);goto done;
    }
    const int copied=cuda_ok(cudaMemcpy(host_direct,direct.data,output_bytes,
            cudaMemcpyDeviceToHost),"copy direct output") &&
        cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,
            cudaMemcpyDeviceToHost),"copy grouped output") &&
        cuda_ok(cudaMemcpy(&direct_fault,direct_status.data,sizeof(direct_fault),
            cudaMemcpyDeviceToHost),"copy direct status") &&
        cuda_ok(cudaMemcpy(&grouped_fault,grouped_status.data,sizeof(grouped_fault),
            cudaMemcpyDeviceToHost),"copy grouped status");
    ok=copied && direct_fault==0u && grouped_fault==0u &&
       memcmp(host_direct,host_grouped,output_bytes)==0;
    if (ok) {
        for (uint32_t row=0;row<ROWS && ok;++row)
            for (uint32_t slot=0;slot<TOP_K && ok;++slot) {
                const uint16_t expected=host_ids[(size_t)row*TOP_K+slot]==
                    SHARED_EXPERT ? 0u : UINT16_C(0x4420); /* BF16 640 */
                for (uint32_t out=0;out<OUTPUT_ROWS;++out)
                    if (host_grouped[((size_t)row*TOP_K+slot)*OUTPUT_ROWS+out]!=expected) {
                        fprintf(stderr,"Q2_K output mismatch at row=%u slot=%u out=%u\n",
                                row,slot,out);ok=0;break;
                    }
            }
    }
    if (!ok) fprintf(stderr,"grouped Q2_K output differs from direct/oracle output\n");
    free(host_direct);free(host_grouped);
done:
    cudaStreamSynchronize(stream);
    device_free(&x);device_free(&weights);device_free(&ids);
    device_free(&direct);device_free(&grouped);
    device_free(&direct_status);device_free(&grouped_status);
    device_free(&members);device_free(&items);device_free(&counts);
    free(host_ids);
    return ok;
}

/* Varied native F16 scales, every Q2 code, nonzero minima, all IQ2 codebook
 * entries, signs, partial groups, N tails, F32/BF16 and nonaligned strides.
 * Each phase is checked against its own reference, not the other phase. */
static int run_quant_case_ex(cudaStream_t stream,int iq2,int output_bf16,
                          int odd_stride,uint32_t route_tile,unsigned weight_offset,int packed,
                          const char *real_slice) {
    enum { R=33,E=3,T=2,K=768 };
    const unsigned N=packed?256u:137u;
    const unsigned logical=iq2?K:(odd_stride?639u:640u),stride=logical+(odd_stride?(iq2?1u:2u):0u);
    const size_t row_bytes=3u*(iq2?66u:84u),wb=E*N*row_bytes;
    const size_t xb=R*T*stride*2u,ob=R*T*N*(output_bf16?2u:4u);
    uint16_t *hx=malloc(xb);uint8_t *hw=calloc(1u,wb);
    int32_t hi[R*T];void *ho[6]={malloc(ob),malloc(ob),malloc(ob),packed?malloc(ob):NULL,
        packed?malloc(ob):NULL,packed?malloc(ob):NULL};
    allocation x={0},w={0},pw={0},ids={0},out[6]={{0}},status[6]={{0}};
    allocation members={0},items={0},counts={0};
    int ok=0;lie_error error={0};
    if(!hx||!hw||!ho[0]||!ho[1]||!ho[2]||
       (packed&&(!ho[3]||!ho[4]||!ho[5])))goto done;
    for(unsigned r=0;r<R*T;++r) {
        hi[r]=real_slice?0:(r%7u==0u?E:(int32_t)(r%E));
        for(unsigned k=0;k<stride;++k)
            hx[(size_t)r*stride+k]=bf16_bits((float)((int)((r*7u+k*3u)%17u)-8)*.125f);
    }
    for(unsigned r=0;r<E*N;++r)for(unsigned block_index=0;block_index<3u;++block_index) {
        uint8_t *b=hw+(size_t)r*row_bytes+block_index*(iq2?66u:84u);
        if(iq2) {
            const uint16_t scale=(uint16_t)(0x2555u+(r*13u+block_index*71u)%511u);
            memcpy(b,&scale,2u);
            for(unsigned group=0;group<8u;++group) {
                uint8_t *qs=b+2u+group*8u;
                uint32_t aux=((r+group+block_index)%16u)<<28u;
                for(unsigned sub=0;sub<4u;++sub) {
                    qs[sub]=(uint8_t)(r+37u*block_index+53u*group+71u*sub);
                    aux|=((r+11u*block_index+7u*group+29u*sub)&127u)<<(7u*sub);
                }
                memcpy(qs+4u,&aux,4u);
            }
        } else {
            for(unsigned group=0;group<16u;++group)
                b[group]=(uint8_t)(((r+group*3u+block_index)%16u)|
                    (((r*7u+group+block_index)%16u)<<4u));
            for(unsigned q=0;q<64u;++q)b[16u+q]=(uint8_t)(r*17u+block_index*23u+q*31u);
            const uint16_t scale=(uint16_t)(0x2555u+(r*13u+block_index*71u)%511u);
            const uint16_t minimum=(uint16_t)(0x2155u+(r*29u+block_index*11u)%511u);
            memcpy(b+80u,&scale,2u);memcpy(b+82u,&minimum,2u);
        }
    }
    if(real_slice) {
        /* SP02's immutable GGUF fixture has a 256-byte header followed by
         * 32 gate rows, 32 up rows and 32 physical Q2 down rows. */
        FILE *file=fopen(real_slice,"rb");
        if(!file)goto done;
        const int read_ok=fseek(file,42496L,SEEK_SET)==0 &&
            fread(hw,1u,32u*row_bytes,file)==32u*row_bytes;
        fclose(file);
        if(!read_ok)goto done;
    }
    if(packed) {
        lie_expert_pack_layout layout={0};
        if(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,N,K,logical,&layout,&error)!=LIE_OK)
            goto done;
        uint8_t *host_packed=malloc((size_t)layout.packed_bytes*E);
        if(!host_packed)goto done;
        for(unsigned expert=0;expert<E;++expert) {
            if(lie_expert_pack(&layout,hw+(size_t)expert*layout.source_bytes,NULL,
                host_packed+(size_t)expert*layout.packed_bytes,
                (size_t)layout.packed_bytes,&error)!=LIE_OK) {
                free(host_packed);goto done;
            }
        }
        const int copied=device_alloc(&pw,(size_t)layout.packed_bytes*E,host_packed);
        free(host_packed);
        if(!copied)goto done;
    }
    if(!device_alloc(&x,xb,hx)||!device_alloc(&w,wb+weight_offset,NULL)||
       !cuda_ok(cudaMemcpy((uint8_t *)w.data+weight_offset,hw,wb,cudaMemcpyHostToDevice),
            "copy offset encoded weights")||!device_alloc(&ids,sizeof(hi),hi))goto done;
    lie_cuda_expert_plan route={.abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=R,.slots=T,.experts=E+1u,.prefill=1u,.stream=stream,.picks=span(ids),.route_tile=route_tile};
    lie_cuda_expert_plan_sizes rs;
    if(lie_cuda_expert_plan_layout(&route,&rs,&error)!=LIE_OK)goto done;
    lie_cuda_expert_plan decode_route=route;decode_route.prefill=0u;decode_route.route_tile=0u;
    lie_cuda_expert_plan_sizes ds;
    if(lie_cuda_expert_plan_layout(&decode_route,&ds,&error)!=LIE_OK)goto done;
    if(ds.items_bytes>rs.items_bytes)rs.items_bytes=ds.items_bytes;
    if(!device_alloc(&members,rs.members_bytes,NULL)||!device_alloc(&items,rs.items_bytes,NULL)||
       !device_alloc(&counts,rs.counts_bytes,NULL))goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);
    if(lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK)goto done;
    for(unsigned phase=0;phase<(packed?6u:3u);++phase) {
        if(phase==2u||phase==4u) {
            route.prefill=0u;route.route_tile=0u;
            if(lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK)goto done;
        }
        if(phase==3u) {
            route.prefill=1u;route.route_tile=route_tile;
            if(lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK)goto done;
        }
        if(!device_alloc(&out[phase],ob,NULL)||!device_alloc(&status[phase],4u,NULL))goto done;
        lie_cuda_qwen4exp_expert_args a={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
            .struct_bytes=sizeof(a),.rows=R,.output_rows=N,.physical_k=K,.logical_k=logical,
            .input_stride=stride,.experts=E,.top_k=T,
            .weight_type=iq2?LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS:LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,
            .shared_expert_id=E,.input_per_route=1u,.output_bf16=(unsigned)output_bf16,
            .grouped_prefill=phase==1u||phase==3u,
            .grouped_decode=phase==2u||phase==4u,.stream=stream,.x=span(x),
            .weights=phase>=3u?(lie_cuda_span){0}:(lie_cuda_span){(uint8_t *)w.data+weight_offset,wb},.expert_ids=span(ids),
            .output=span(out[phase]),.status=span(status[phase]),.route_plan=route,
            .packed_weights=(phase>=3u)?span(pw):(lie_cuda_span){0},
            .decode_launch=prepared_launch};
        if(phase==2u||phase==4u)a.decode_launch.iq2_blocks=a.decode_launch.q2_blocks=a.decode_launch.packed_q2_blocks=1u;
        if(!cuda_ok(cudaMemsetAsync(out[phase].data,0xff,ob,stream),"poison varied projection")||
           lie_cuda_qwen4exp_expert_enqueue(&a,&error)!=LIE_OK)goto done;
    }
    if(!cuda_ok(cudaStreamSynchronize(stream),"complete varied projection"))goto done;
    for(unsigned phase=0;phase<(packed?6u:3u);++phase) {
        uint32_t fault=UINT32_MAX;
        if(!cuda_ok(cudaMemcpy(ho[phase],out[phase].data,ob,cudaMemcpyDeviceToHost),"projection output")||
           !cuda_ok(cudaMemcpy(&fault,status[phase].data,4u,cudaMemcpyDeviceToHost),"projection fault")||fault)goto done;
    }
    unsigned phase_differences=0;ok=1;
    for(unsigned r=0;r<R*T&&ok;++r)for(unsigned col=0;col<N&&ok;++col) {
        float expected[6];
        for(unsigned phase=0;phase<(packed?6u:3u);++phase) {
            const float want=hi[r]==E?0.f:oracle_projection(hx+(size_t)r*stride,
                hw+((size_t)hi[r]*N+col)*row_bytes,logical,iq2,phase!=1u&&phase!=3u);
            expected[phase]=want;
            const size_t at=(size_t)r*N+col;
            const int good=output_bf16?((uint16_t *)ho[phase])[at]==bf16_bits(want):
                fabsf(((float *)ho[phase])[at]-want)<=1.e-5f+2.e-6f*fabsf(want);
            if(!good) {
                const float got=output_bf16?oracle_bf16(((uint16_t *)ho[phase])[at]):((float *)ho[phase])[at];
                fprintf(stderr,"quant oracle mismatch iq2=%d bf16=%d odd=%d phase=%u r=%u col=%u got=%.9g want=%.9g\n",
                    iq2,output_bf16,odd_stride,phase,r,col,(double)got,(double)want);ok=0;break;
            }
        }
        if(ok)phase_differences+=bf16_bits(expected[0])!=bf16_bits(expected[1]);
    }
    if(ok&&memcmp(ho[0],ho[2],ob)) {
        fputs("Grouped decode differs bitwise from direct decode\n",stderr);ok=0;
    }
    if(ok&&packed&&memcmp(ho[1],ho[3],ob)) {
        fputs("Packed Q2 down differs bitwise from raw grouped prefill\n",stderr);ok=0;
    }
    if(ok&&packed&&memcmp(ho[2],ho[4],ob)) {
        fputs("Packed Q2 down differs bitwise from raw grouped decode\n",stderr);ok=0;
    }
    if(ok&&packed&&memcmp(ho[0],ho[5],ob)) {
        fputs("Packed Q2 down differs bitwise from raw direct decode\n",stderr);ok=0;
    }
    if(ok&&!phase_differences) {fputs("Quant fixture does not distinguish phases\n",stderr);ok=0;}
    if(ok) {
        if(packed){route.prefill=0u;route.route_tile=0u;}
        const uint32_t earlier_fault=2u,route_fault=1u;uint32_t fault=0u;
        lie_cuda_qwen4exp_tensor_view view={.type=iq2?LIE_GGUF_IQ2_XXS:LIE_GGUF_Q2_K,
            .rank=3u,.dimensions={K,N,E},.encoded={(uint8_t *)w.data+weight_offset,wb}};
        lie_cuda_qwen4exp_expert_args a={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
            .struct_bytes=sizeof(a),.rows=R,.output_rows=N,.physical_k=K,.logical_k=logical,
            .input_stride=stride,.experts=E,.top_k=T,.shared_expert_id=E,
            .input_per_route=1u,.output_bf16=(unsigned)output_bf16,.grouped_decode=1u,
            .stream=stream,.x=span(x),.expert_ids=span(ids),.output=span(out[2]),
            .status=span(status[2]),.route_plan=route,.decode_launch=prepared_launch};
        ok=cuda_ok(cudaMemcpyAsync(status[2].data,&earlier_fault,4u,cudaMemcpyHostToDevice,stream),"set sticky gate fault")&&
            cuda_ok(cudaMemcpyAsync((uint8_t *)counts.data+8u,&route_fault,4u,cudaMemcpyHostToDevice,stream),"set grouped route fault")&&
            cuda_ok(cudaMemsetAsync(out[2].data,0x5a,ob,stream),"poison sticky grouped down")&&
            lie_cuda_qwen4exp_expert_enqueue_view_sticky(&view,&a,&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete sticky grouped down")&&
            cuda_ok(cudaMemcpy(&fault,status[2].data,4u,cudaMemcpyDeviceToHost),"sticky grouped down status")&&
            cuda_ok(cudaMemcpy(ho[2],out[2].data,ob,cudaMemcpyDeviceToHost),"sticky grouped down poison")&&fault==3u;
        for(size_t i=0;ok&&i<ob;++i)if(((uint8_t *)ho[2])[i]!=0x5au)ok=0;
    }
done:
    if(!ok&&error.message[0])fprintf(stderr,"varied projection: %s\n",error.message);
    cudaStreamSynchronize(stream);free(hx);free(hw);
    for(unsigned phase=0;phase<6u;++phase)free(ho[phase]);
    device_free(&x);device_free(&w);device_free(&pw);device_free(&ids);
    for(unsigned phase=0;phase<6u;++phase) {device_free(&out[phase]);device_free(&status[phase]);}
    device_free(&members);device_free(&items);device_free(&counts);return ok;
}
static int run_quant_case(cudaStream_t stream,int iq2,int output_bf16,
                          int odd_stride,uint32_t route_tile,unsigned weight_offset) {
    return run_quant_case_ex(stream,iq2,output_bf16,odd_stride,route_tile,weight_offset,0,NULL);
}

/* The production gate/up ABI has fixed Qwen geometry and a 512-expert source
 * extent. Only ten experts are selected by this fixture; all other rows stay
 * uninitialized and therefore also catch an unexpected route-map read. */
static int run_gate_up_case(cudaStream_t stream, uint32_t varied,uint32_t route_tile,
                           uint32_t odd_stride,FILE *output,uint32_t gate_rows) {
    allocation x={0},gate_weights={0},up_weights={0},ids={0};
    allocation packed_gate_up={0};
    allocation direct={0},grouped={0},direct_status={0},grouped_status={0};
    allocation members={0},items={0},counts={0},rank={0},hist={0};
    uint16_t *host_x=NULL,*host_direct=NULL,*host_grouped=NULL,*host_packed=NULL;
    int32_t *host_ids=NULL;
    uint8_t *host_expert=NULL,*host_up=NULL;
    int ok=0;
    const uint64_t expert_row_bytes=
        (uint64_t)(GATE_PHYSICAL_K/256u)*IQ2_BLOCK_BYTES;
    const size_t one_expert_bytes=(size_t)GATE_OUTPUT_ROWS*(size_t)expert_row_bytes;
    const size_t all_weights_bytes=(size_t)GATE_EXPERTS*one_expert_bytes;
    const uint32_t stride=GATE_PHYSICAL_K+odd_stride;
    const size_t input_bytes=(size_t)gate_rows*stride*2u;
    const size_t id_bytes=(size_t)gate_rows*11u*sizeof(int32_t);
    const size_t output_bytes=(size_t)gate_rows*11u*GATE_OUTPUT_ROWS*2u;
    const int fixed = gate_rows == 2048u;
    const unsigned selected_experts = fixed ? 50u : 10u;
    const int check_packed=varied&&!odd_stride;
    host_x=malloc(input_bytes);host_ids=malloc(id_bytes);
    host_expert=calloc(1u,one_expert_bytes);
    host_up=calloc(1u,one_expert_bytes);
    if(!host_x||!host_ids||!host_expert||!host_up)goto done;
    for(uint32_t row=0;row<gate_rows;++row)
        for(uint32_t col=0;col<stride;++col)
            host_x[(size_t)row*stride+col]=varied?bf16_bits((float)(1u+col%5u)*.125f):UINT16_C(0x3f80);
    for(uint32_t row=0;row<gate_rows;++row) {
        /* At fixed2048 the first 160 rows reach the 16/32/48/64-row
         * kernels with disjoint expert sets. The rest exercise full
         * compact64 routes and a tail in a fifth set. */
        const unsigned base = !fixed ? 0u : row < 16u ? 0u : row < 48u ? 10u :
            row < 96u ? 20u : row < 160u ? 30u : 40u;
        for(uint32_t slot=0;slot<10u;++slot)
            host_ids[(size_t)row*11u+slot]=(int32_t)(base+slot);
        host_ids[(size_t)row*11u+10u]=GATE_SHARED_EXPERT;
    }
    for(uint32_t row=0;row<GATE_OUTPUT_ROWS;++row)
        for(uint32_t block_index=0;block_index<GATE_PHYSICAL_K/256u;++block_index) {
            uint8_t *block=host_expert+(size_t)row*(size_t)expert_row_bytes+
                (size_t)block_index*IQ2_BLOCK_BYTES;
            uint8_t *up_block=host_up+(size_t)row*(size_t)expert_row_bytes+
                (size_t)block_index*IQ2_BLOCK_BYTES;
            const uint16_t gate_scale=varied?(uint16_t)(0x1400u+
                (row%8u)*0x400u+(block_index%2u)*0x10u):UINT16_C(0x3c00);
            const uint16_t up_scale=varied?(uint16_t)(0x1800u+
                ((row*3u+block_index)%6u)*0x400u+(row%7u)*0x20u):UINT16_C(0x3c00);
            memcpy(block,&gate_scale,sizeof(gate_scale));
            memcpy(up_block,&up_scale,sizeof(up_scale));
            if(varied) {
                /* Cover every original codebook entry and lane, with distinct
                 * gate/up signs/scales, rather than varying only grid-zero d. */
                for(uint32_t group=0;group<8u;++group) {
                    uint8_t *gate_qs=block+2u+group*8u;
                    uint8_t *up_qs=up_block+2u+group*8u;
                    uint32_t gate_aux=((row+block_index+group)%16u)<<28u;
                    uint32_t up_aux=((row*3u+block_index+group)%16u)<<28u;
                    for(uint32_t sub=0;sub<4u;++sub) {
                        gate_qs[sub]=(uint8_t)(row+37u*block_index+53u*group+71u*sub);
                        up_qs[sub]=(uint8_t)(3u*row+19u*block_index+47u*group+61u*sub+17u);
                        gate_aux|=((row+11u*block_index+7u*group+29u*sub)&127u)<<(7u*sub);
                        up_aux|=((5u*row+13u*block_index+23u*group+31u*sub)&127u)<<(7u*sub);
                    }
                    memcpy(gate_qs+4u,&gate_aux,sizeof(gate_aux));
                    memcpy(up_qs+4u,&up_aux,sizeof(up_aux));
                }
            }
        }
    if(!device_alloc(&x,input_bytes,host_x)||
       !device_alloc(&ids,id_bytes,host_ids)||
       !device_alloc(&gate_weights,all_weights_bytes,NULL)||
       !device_alloc(&up_weights,all_weights_bytes,NULL)||
       !device_alloc(&direct,output_bytes,NULL)||
       !device_alloc(&grouped,output_bytes,NULL)||
       !device_alloc(&direct_status,sizeof(uint32_t),NULL)||
       !device_alloc(&grouped_status,sizeof(uint32_t),NULL))goto done;
    for(uint32_t expert=0;expert<selected_experts;++expert) {
        uint8_t *gate_at=(uint8_t *)gate_weights.data+
            (size_t)expert*one_expert_bytes;
        uint8_t *up_at=(uint8_t *)up_weights.data+
            (size_t)expert*one_expert_bytes;
        if(!cuda_ok(cudaMemcpy(gate_at,host_expert,one_expert_bytes,
                cudaMemcpyHostToDevice),"upload selected IQ2_XXS gate expert")||
           !cuda_ok(cudaMemcpy(up_at,host_up,one_expert_bytes,
                cudaMemcpyHostToDevice),"upload selected IQ2_XXS up expert"))goto done;
    }

    lie_cuda_expert_plan route={
        .abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=gate_rows,.slots=11u,.experts=GATE_EXPERTS+1u,.prefill=1u,
        .stream=stream,.picks=span(ids),.route_tile=route_tile
    };
    lie_cuda_expert_plan_sizes route_sizes;
    lie_error error={0};
    if(lie_cuda_expert_plan_layout(&route,&route_sizes,&error)!=LIE_OK) {
        fprintf(stderr,"IQ2 route layout: %s\n",error.message);goto done;
    }
    lie_cuda_expert_plan decode_route=route;decode_route.prefill=0u;decode_route.route_tile=0u;
    lie_cuda_expert_plan_sizes ds;
    if(lie_cuda_expert_plan_layout(&decode_route,&ds,&error)!=LIE_OK)goto done;
    if(ds.items_bytes>route_sizes.items_bytes)route_sizes.items_bytes=ds.items_bytes;
    if(!device_alloc(&members,(size_t)route_sizes.members_bytes,NULL)||
       !device_alloc(&items,(size_t)route_sizes.items_bytes,NULL)||
       !device_alloc(&counts,(size_t)route_sizes.counts_bytes,NULL)||
       !device_alloc(&rank,(size_t)route_sizes.rank_bytes,NULL)||
       !device_alloc(&hist,(size_t)route_sizes.hist_bytes,NULL))goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);
    route.rank=span(rank);route.hist=span(hist);
    const lie_cuda_qwen4exp_tensor_view gate={
        .encoded=span(gate_weights),.type=LIE_GGUF_IQ2_XXS,.rank=3,
        .dimensions={GATE_PHYSICAL_K,GATE_OUTPUT_ROWS,GATE_EXPERTS}};
    const lie_cuda_qwen4exp_tensor_view up={
        .encoded=span(up_weights),.type=LIE_GGUF_IQ2_XXS,.rank=3,
        .dimensions={GATE_PHYSICAL_K,GATE_OUTPUT_ROWS,GATE_EXPERTS}};
    lie_cuda_qwen4exp_tensor_view packed_gate=gate,packed_up=up;
    packed_gate.encoded=packed_up.encoded=(lie_cuda_span){0};
    packed_gate.packed_only=packed_up.packed_only=iq2_kind;
    lie_cuda_qwen4exp_gate_up_args args={
        .abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
        .struct_bytes=sizeof(args),.rows=gate_rows,
        .output_rows=GATE_OUTPUT_ROWS,.physical_k=GATE_PHYSICAL_K,
        .input_stride=stride,.experts=GATE_EXPERTS,.top_k=11u,
        .shared_expert_id=GATE_SHARED_EXPERT,.swiglu_limit=0.f,.stream=stream,
        .x=span(x),.expert_ids=span(ids)
    };
    args.output=span(direct);args.status=span(direct_status);
    if(!cuda_ok(cudaMemsetAsync(direct.data,0xff,direct.bytes,stream),
                "initialize direct IQ2_XXS output"))goto done;
    if(lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)!=LIE_OK) {
        fprintf(stderr,"direct IQ2_XXS gate/up enqueue: %s\n",error.message);goto done;
    }
    if(lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK) {
        fprintf(stderr,"IQ2 grouped route enqueue: %s\n",error.message);goto done;
    }
    args.output=span(grouped);args.status=span(grouped_status);
    args.grouped_prefill=1u;args.route_plan=route;
    if(!cuda_ok(cudaMemsetAsync(grouped.data,0xff,grouped.bytes,stream),
                "initialize grouped IQ2_XXS output"))goto done;
    if(lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)!=LIE_OK) {
        fprintf(stderr,"grouped IQ2_XXS gate/up enqueue: %s\n",error.message);goto done;
    }
    if(!cuda_ok(cudaStreamSynchronize(stream),"synchronize grouped IQ2_XXS"))goto done;

    host_direct=malloc(output_bytes);host_grouped=malloc(output_bytes);
    uint32_t direct_fault=UINT32_MAX,grouped_fault=UINT32_MAX;
    if(!host_direct||!host_grouped)goto done;
    const int copied=cuda_ok(cudaMemcpy(host_direct,direct.data,output_bytes,
            cudaMemcpyDeviceToHost),"copy direct IQ2_XXS output")&&
        cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,
            cudaMemcpyDeviceToHost),"copy grouped IQ2_XXS output")&&
        cuda_ok(cudaMemcpy(&direct_fault,direct_status.data,sizeof(direct_fault),
            cudaMemcpyDeviceToHost),"copy direct IQ2_XXS status")&&
        cuda_ok(cudaMemcpy(&grouped_fault,grouped_status.data,sizeof(grouped_fault),
            cudaMemcpyDeviceToHost),"copy grouped IQ2_XXS status");
    ok=copied&&direct_fault==0u&&grouped_fault==0u;
    if(ok&&check_packed) {
        lie_expert_pack_layout layout={0};
        if(lie_expert_pack_plan(iq2_kind,GATE_OUTPUT_ROWS,
            GATE_PHYSICAL_K,GATE_PHYSICAL_K,&layout,&error)!=LIE_OK)goto done;
        uint8_t *host_tiles=malloc((size_t)layout.packed_bytes);
        if(!host_tiles ||
           lie_expert_pack(&layout,host_expert,host_up,host_tiles,
               (size_t)layout.packed_bytes,&error)!=LIE_OK ||
           !device_alloc(&packed_gate_up,(size_t)GATE_EXPERTS*(size_t)layout.packed_bytes,NULL)) {
            free(host_tiles);goto done;
        }
        for(unsigned expert=0;expert<selected_experts;++expert)
            if(!cuda_ok(cudaMemcpy((uint8_t *)packed_gate_up.data+
                    (size_t)expert*(size_t)layout.packed_bytes,host_tiles,
                    (size_t)layout.packed_bytes,cudaMemcpyHostToDevice),
                    "upload selected packed IQ2 pair")) {
                free(host_tiles);goto done;
            }
        free(host_tiles);
        host_packed=malloc(output_bytes);
        if(!host_packed)goto done;
        args.packed_gate_up=span(packed_gate_up);
        args.packed_gate_up_kind=iq2_kind;
        if (fixed) {
            /* Bypass the typed selector to run the stock packed kernel on
             * the same route. Its full output must match the raw control. */
            ok = cuda_ok(cudaMemsetAsync(grouped.data,0xff,grouped.bytes,stream),
                         "poison stock packed gate/up output") &&
                lie_cuda_qwen4exp_gate_up_enqueue(&args,&error)==LIE_OK &&
                cuda_ok(cudaStreamSynchronize(stream),"complete stock packed gate/up") &&
                cuda_ok(cudaMemcpy(host_packed,grouped.data,output_bytes,
                         cudaMemcpyDeviceToHost),"copy stock packed gate/up") &&
                cuda_ok(cudaMemcpy(&grouped_fault,grouped_status.data,4u,cudaMemcpyDeviceToHost),
                         "copy stock packed gate/up status") &&
                grouped_fault==0u && memcmp(host_grouped,host_packed,output_bytes)==0;
            if (!ok) {
                fprintf(stderr,"Stock fixed2048 IQ2 control failed: %s\n",error.message);
                goto done;
            }
        }
        if(!cuda_ok(cudaMemsetAsync(grouped.data,0xff,grouped.bytes,stream),
                    "poison packed gate/up output") ||
           lie_cuda_qwen4exp_gate_up_enqueue_views(&packed_gate,&packed_up,&args,&error)!=LIE_OK ||
           !cuda_ok(cudaStreamSynchronize(stream),"complete packed gate/up") ||
           !cuda_ok(cudaMemcpy(host_packed,grouped.data,output_bytes,
                    cudaMemcpyDeviceToHost),"copy packed gate/up output") ||
           !cuda_ok(cudaMemcpy(&grouped_fault,grouped_status.data,4u,cudaMemcpyDeviceToHost),
                    "copy packed gate/up status") ||
           grouped_fault!=0u || memcmp(host_grouped,host_packed,output_bytes)!=0) {
            fprintf(stderr,"packed IQ2 gate/up differs from raw grouped prefill: %s\n",
                error.message);ok=0;
        }
        if(ok && !fixed && iq2_kind!=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED) {
            cudaEvent_t start=NULL,stop=NULL;
            float elapsed[2]={0.f,0.f};
            if(!cuda_ok(cudaEventCreate(&start),"create gate/up timer") ||
               !cuda_ok(cudaEventCreate(&stop),"create gate/up timer"))ok=0;
            for(unsigned path=0;ok&&path<2u;++path) {
                args.packed_gate_up=path?span(packed_gate_up):(lie_cuda_span){0};
                args.packed_gate_up_kind=path?iq2_kind:0u;
                if(lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)!=LIE_OK ||
                   !cuda_ok(cudaStreamSynchronize(stream),"warm gate/up route")) {ok=0;break;}
                if(!cuda_ok(cudaEventRecord(start,stream),"start gate/up timer")) {ok=0;break;}
                for(unsigned repeat=0;repeat<16u;++repeat)
                    if(lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)!=LIE_OK) {
                        ok=0;break;
                    }
                if(ok && (!cuda_ok(cudaEventRecord(stop,stream),"stop gate/up timer") ||
                          !cuda_ok(cudaEventSynchronize(stop),"complete gate/up timer") ||
                          !cuda_ok(cudaEventElapsedTime(&elapsed[path],start,stop),
                              "read gate/up timer")))ok=0;
            }
            if(start)cudaEventDestroy(start);
            if(stop)cudaEventDestroy(stop);
            if(ok)fprintf(stderr,"{\"scope\":\"sp03-gate-up-fixed-route\","
                "\"rows\":%u,\"route_tile\":%u,\"raw_ms\":%.6f,"
                "\"packed_ms\":%.6f,\"calls\":16}\n",
                gate_rows,route_sizes.tile,elapsed[0]/16.f,elapsed[1]/16.f);
        }
        args.packed_gate_up=(lie_cuda_span){0};
        args.packed_gate_up_kind=0u;
    }
    uint32_t phase_differences=0;
    if(ok&&varied) {
        /* All token rows and selected experts share data. Compute each unique
         * output once, using independently decoded original bytes. Decode and
         * prefill intentionally have different arithmetic references. */
        for(uint32_t col=0;col<GATE_OUTPUT_ROWS&&ok;++col) {
            uint16_t expected[2];
            for(uint32_t phase=0;phase<2u;++phase) {
                const float g=oracle_projection(host_x,host_expert+(size_t)col*expert_row_bytes,
                    GATE_PHYSICAL_K,1,phase==0u);
                const float u=oracle_projection(host_x,host_up+(size_t)col*expert_row_bytes,
                    GATE_PHYSICAL_K,1,phase==0u);
                const float gv=oracle_bf16(bf16_bits(g)),uv=oracle_bf16(bf16_bits(u));
                const float silu=oracle_bf16(bf16_bits(gv/(1.f+expf(-gv))));
                expected[phase]=bf16_bits(silu*uv);
            }
            phase_differences+=expected[0]!=expected[1];
            for(uint32_t row=0;row<gate_rows&&ok;++row)
                for(uint32_t slot=0;slot<11u&&ok;++slot)
                    for(uint32_t phase=0;phase<2u;++phase) {
                        const uint16_t actual=(phase?host_grouped:host_direct)[
                            ((size_t)row*11u+slot)*GATE_OUTPUT_ROWS+col];
                        const uint16_t want=slot==10u?0u:expected[phase];
                        const unsigned distance=actual>want?actual-want:want-actual;
                        /* At most one BF16 ULP for the CUDA expf epilogue;
                         * raw projections have stricter separate checks. */
                        if((slot==10u&&actual!=0u)||distance>1u) {
                            fprintf(stderr,"IQ2 phase oracle mismatch: phase=%u row=%u slot=%u col=%u got=%04x want=%04x\n",
                                phase,row,slot,col,actual,want);ok=0;break;
                        }
                    }
        }
        if(!phase_differences) {fputs("IQ2 fixture does not distinguish phases\n",stderr);ok=0;}
    }
    if(fixed) goto done;
    if(ok&&!varied) {
        ok=memcmp(host_direct,host_grouped,output_bytes)==0;
        const uint16_t expert_expected=bf16_bits(6553600.f);
        for(uint32_t row=0;row<gate_rows&&ok;++row)
            for(uint32_t slot=0;slot<11u&&ok;++slot) {
                const uint16_t expected=slot==10u?0u:expert_expected;
                for(uint32_t out_row=0;out_row<GATE_OUTPUT_ROWS;++out_row)
                    if(host_grouped[((size_t)row*11u+slot)*GATE_OUTPUT_ROWS+out_row]!=expected) {
                        fprintf(stderr,"IQ2_XXS output mismatch at row=%u slot=%u out=%u\n",
                            row,slot,out_row);ok=0;break;
                    }
            }
    }
    // Distinct gate/up planes expose missing CTA publication barriers that
    // identical constant matrices conceal. Repeat only this regression case,
    // poisoning the destination each time and comparing every BF16 element.
    for(uint32_t repeat=0;ok&&varied&&repeat<3u;++repeat) {
        args.output=span(direct);args.status=span(direct_status);
        args.grouped_prefill=0u;args.route_plan=(lie_cuda_expert_plan){0};
        ok=cuda_ok(cudaMemsetAsync(direct.data,0xff,direct.bytes,stream),
                   "poison repeated IQ2_XXS output")&&
            lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete repeated IQ2_XXS")&&
            cuda_ok(cudaMemcpy(host_grouped,direct.data,output_bytes,
                cudaMemcpyDeviceToHost),"copy repeated IQ2_XXS")&&
            memcmp(host_direct,host_grouped,output_bytes)==0;
    }
    /* Reuse the same original bytes with the decode16 route map. A bounded
     * two-CTA launch forces the grouped warp-unit stride. Compare all BF16
     * values with direct decode, already checked against an independent oracle. */
    if(ok) {
        route.prefill=0u;route.route_tile=0u;
        args.grouped_prefill=0u;args.grouped_decode=1u;args.route_plan=route;
        args.decode_launch=prepared_launch;args.decode_launch.gate_up_blocks=args.decode_launch.packed_gate_up_blocks=2u;
        args.output=span(grouped);args.status=span(grouped_status);
        ok=lie_cuda_experts_route_enqueue(&route,&error)==LIE_OK&&
            cuda_ok(cudaMemsetAsync(grouped.data,0xff,output_bytes,stream),"poison grouped decode")&&
            lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete grouped decode")&&
            cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,cudaMemcpyDeviceToHost),"copy grouped decode")&&
            cuda_ok(cudaMemcpy(&grouped_fault,grouped_status.data,4u,cudaMemcpyDeviceToHost),"grouped decode fault")&&
            !grouped_fault&&memcmp(host_direct,host_grouped,output_bytes)==0;
    }
    if(ok&&check_packed) {
        args.packed_gate_up=span(packed_gate_up);
        args.packed_gate_up_kind=iq2_kind;
        ok=cuda_ok(cudaMemsetAsync(grouped.data,0xff,output_bytes,stream),
                "poison packed grouped decode")&&
            lie_cuda_qwen4exp_gate_up_enqueue_views(&packed_gate,&packed_up,&args,&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete packed grouped decode")&&
            cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,cudaMemcpyDeviceToHost),
                "copy packed grouped decode")&&
            memcmp(host_direct,host_grouped,output_bytes)==0;
        if(ok) {
            args.grouped_decode=0u;args.route_plan=(lie_cuda_expert_plan){0};
            ok=cuda_ok(cudaMemsetAsync(grouped.data,0xff,output_bytes,stream),
                    "poison packed direct decode")&&
                lie_cuda_qwen4exp_gate_up_enqueue_views(&packed_gate,&packed_up,&args,&error)==LIE_OK&&
                cuda_ok(cudaStreamSynchronize(stream),"complete packed direct decode")&&
                cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,cudaMemcpyDeviceToHost),
                    "copy packed direct decode")&&
                memcmp(host_direct,host_grouped,output_bytes)==0;
            args.grouped_decode=1u;args.route_plan=route;
        }
        args.packed_gate_up=(lie_cuda_span){0};
        args.packed_gate_up_kind=0u;
    }
    /* Invalid route picks poison the complete grouped operation; no matrix or
     * activation output may be consumed, and the leaf propagates counts[2]. */
    if(ok&&varied) {
        const int32_t invalid=-1;uint32_t fault=0;
        ok=cuda_ok(cudaMemcpyAsync(ids.data,&invalid,4u,cudaMemcpyHostToDevice,stream),"inject route fault")&&
            lie_cuda_experts_route_enqueue(&route,&error)==LIE_OK&&
            cuda_ok(cudaMemsetAsync(grouped.data,0x5a,output_bytes,stream),"poison invalid grouped decode")&&
            lie_cuda_qwen4exp_gate_up_enqueue_views(&gate,&up,&args,&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete invalid grouped decode")&&
            cuda_ok(cudaMemcpy(&fault,grouped_status.data,4u,cudaMemcpyDeviceToHost),"invalid grouped decode fault")&&
            cuda_ok(cudaMemcpy(host_grouped,grouped.data,output_bytes,cudaMemcpyDeviceToHost),"invalid grouped decode poison")&&
            fault==1u;
        for(size_t i=0;ok&&i<output_bytes/2u;++i)if(host_grouped[i]!=0x5a5au)ok=0;
    }
    if(ok&&output&&fwrite(host_direct,1u,output_bytes,output)!=output_bytes)ok=0;
    if(!ok)fprintf(stderr,"IQ2_XXS gate/up grouped/direct/oracle/repeat comparison failed (varied=%u odd_stride=%u)\n",varied,odd_stride);
done:
    cudaStreamSynchronize(stream);
    free(host_x);free(host_expert);free(host_up);free(host_ids);
    free(host_direct);free(host_grouped);free(host_packed);
    device_free(&x);device_free(&gate_weights);device_free(&up_weights);device_free(&ids);
    device_free(&packed_gate_up);
    device_free(&direct);device_free(&grouped);
    device_free(&direct_status);device_free(&grouped_status);
    device_free(&members);device_free(&items);device_free(&counts);
    device_free(&rank);device_free(&hist);
    return ok;
}

/* Force a second warp-unit stride beyond the bounded65535-block grid. The
 * constant Q2 fixture also checks odd N stores, partial K and signed invalid
 * IDs without reading any original model. */
static int run_decode_stride_case(cudaStream_t stream) {
    enum { R=65535,N=129,K=256,L=250 };
    const size_t xb=(size_t)R*K*2u,wb=N*84u,ob=(size_t)R*N*4u;
    uint16_t *hx=malloc(xb);uint8_t *hw=calloc(1u,wb);
    int32_t *hi=calloc(R,4u);float *ho=malloc(ob);
    allocation x={0},w={0},ids={0},out={0},status={0};int ok=0;
    lie_error e={0};
    if(!hx||!hw||!hi||!ho)goto done;
    for(size_t i=0;i<xb/2u;++i)hx[i]=UINT16_C(0x3f80);
    for(unsigned col=0;col<N;++col) {
        uint8_t *b=hw+col*84u;memset(b,1,16u);memset(b+16u,0x55,64u);
        b[80]=0u;b[81]=0x3cu;
    }
    hi[31]=1;hi[R-2]=2;hi[R-1]=-1;
    if(!device_alloc(&x,xb,hx)||!device_alloc(&w,wb,hw)||
       !device_alloc(&ids,(size_t)R*4u,hi)||!device_alloc(&out,ob,NULL)||
       !device_alloc(&status,4u,NULL)||
       !cuda_ok(cudaMemsetAsync(out.data,0xff,ob,stream),"poison stride output"))goto done;
    lie_cuda_qwen4exp_expert_args a={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(a),.rows=R,.output_rows=N,.physical_k=K,.logical_k=L,
        .input_stride=K,.experts=1u,.top_k=1u,.shared_expert_id=1u,
        .weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,.stream=stream,
        .x=span(x),.weights=span(w),.expert_ids=span(ids),.output=span(out),.status=span(status)};
    if(lie_cuda_qwen4exp_expert_enqueue(&a,&e)!=LIE_OK||
       !cuda_ok(cudaStreamSynchronize(stream),"complete stride output"))goto done;
    uint32_t fault=0;
    if(!cuda_ok(cudaMemcpy(ho,out.data,ob,cudaMemcpyDeviceToHost),"stride output")||
       !cuda_ok(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost),"stride fault")||fault!=1u)goto done;
    ok=1;
    for(unsigned row=0;row<R&&ok;++row)for(unsigned col=0;col<N;++col) {
        const float expected=hi[row]?0.f:(float)L;
        if(ho[(size_t)row*N+col]!=expected) {
            fprintf(stderr,"decode stride mismatch row=%u col=%u got=%.9g expected=%.9g\n",
                row,col,(double)ho[(size_t)row*N+col],(double)expected);ok=0;break;
        }
    }
done:
    if(!ok)fprintf(stderr,"decode stride/invalid-ID fixture failed: %s\n",e.message);
    cudaStreamSynchronize(stream);free(hx);free(hw);free(hi);free(ho);
    device_free(&x);device_free(&w);device_free(&ids);device_free(&out);device_free(&status);
    return ok;
}

static unsigned shared_q8_checks;
static float shared_q8_oracle(const uint16_t *x,const uint8_t *w,unsigned k,int decode) {
    float sum=0.f;
    for(unsigned group=0;group<k/32u;++group) {
        const uint8_t *b=w+group*34u;const float scale=oracle_half(b);
        float dot=0.f;
        for(unsigned i=0;i<32u;++i) {
            const float a=oracle_bf16(x[group*32u+i]),q=(float)(int8_t)b[2u+i];
            if(decode)dot=fmaf(a,q,dot);
            else sum=fmaf(a,oracle_bf16(bf16_bits(q*scale)),sum);
        }
        if(decode)sum=fmaf(dot,scale,sum);
    }
    return sum;
}

/* Actual heterogeneous launches, checked against an independent Q8 oracle
 * and the retained routed specialization. Non-shared routes must be bitwise
 * unchanged. Shared route activations differ from their token rows on down. */
static int run_shared_q8_case(cudaStream_t stream,int gate,unsigned rows,
    unsigned columns,unsigned logical,unsigned odd,unsigned tile) {
    const unsigned top=11u,experts=gate?512u:16u,physical=gate?2560u:768u;
    const unsigned stride=logical+odd,input_rows=rows*(gate?1u:top);
    const size_t xb=(size_t)input_rows*stride*2u;
    const size_t wb=(size_t)experts*columns*(physical/256u)*(gate?66u:84u);
    const size_t sb=(size_t)columns*(logical/32u)*34u,count=(size_t)rows*top*columns;
    uint16_t *hx=malloc(xb);uint8_t *hw=calloc(1u,wb),*hs[2]={malloc(sb),gate?malloc(sb):NULL};
    int32_t *hi=malloc((size_t)rows*top*4u);
    void *ho=malloc(count*4u),*baseline=malloc(count*4u);
    allocation x={0},w[2]={{0},{0}},shared[2]={{0},{0}},ids={0},out={0},base={0},status={0};
    allocation members={0},items={0},counts={0};lie_error e={0};int ok=0;
    if(!hx||!hw||!hs[0]||(gate&&!hs[1])||!hi||!ho||!baseline)goto done;
    for(unsigned r=0;r<input_rows;++r)for(unsigned c=0;c<stride;++c)
        hx[(size_t)r*stride+c]=bf16_bits((float)((int)((c*7u+(r%3u)*11u)%33u)-16)/16.f);
    /* Routed weights have a nonzero, exactly representable reference. */
    for(size_t b=0;b<wb/(gate?66u:84u);++b) {
        uint8_t *p=hw+b*(gate?66u:84u);
        if(gate) {p[1]=0x20u;for(unsigned i=2;i<66u;++i)p[i]=(uint8_t)(i*17u+b%7u);}
        else {memset(p,1,16u);memset(p+16u,0x55,64u);p[81]=0x30u;}
    }
    for(unsigned m=0;m<(gate?2u:1u);++m)for(unsigned c=0;c<columns;++c)
        for(unsigned g=0;g<logical/32u;++g) {
            uint8_t *b=hs[m]+((size_t)c*(logical/32u)+g)*34u;
            const unsigned scale=0x2155u+((c%7u)*37u+g*71u+m*137u)%511u;
            b[0]=(uint8_t)scale;b[1]=(uint8_t)(scale>>8u);
            for(unsigned i=0;i<32u;++i)b[2u+i]=(uint8_t)((c%7u)*11u+g*19u+i*3u+m*23u);
        }
    for(unsigned r=0;r<rows;++r)for(unsigned t=0;t<top;++t)
        hi[(size_t)r*top+t]=(int32_t)(t==10u?experts:(r+t)%experts);
    if(!device_alloc(&x,xb,hx)||!device_alloc(&w[0],wb,hw)||
       (gate&&!device_alloc(&w[1],wb,hw))||!device_alloc(&shared[0],sb+2u,NULL)||
       (gate&&!device_alloc(&shared[1],sb+2u,NULL))||
       !device_alloc(&ids,(size_t)rows*top*4u,hi)||!device_alloc(&out,count*4u,NULL)||
       !device_alloc(&base,count*4u,NULL)||!device_alloc(&status,4u,NULL))goto done;
    for(unsigned m=0;m<(gate?2u:1u);++m)
        if(!cuda_ok(cudaMemcpy((uint8_t *)shared[m].data+2u,hs[m],sb,cudaMemcpyHostToDevice),"shared Q8 offset upload"))goto done;
    lie_cuda_expert_plan route={.abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=rows,.slots=top,.experts=experts+1u,.prefill=1u,.stream=stream,
        .picks=span(ids),.route_tile=tile};
    lie_cuda_expert_plan_sizes ps;
    /* Decode16 can have more route items than prefill64 for the same IDs. */
    lie_cuda_expert_plan decode_route=route;decode_route.prefill=0u;decode_route.route_tile=0u;
    lie_cuda_expert_plan_sizes ds;
    if(lie_cuda_expert_plan_layout(&route,&ps,&e)!=LIE_OK||
       lie_cuda_expert_plan_layout(&decode_route,&ds,&e)!=LIE_OK)goto done;
    if(ds.items_bytes>ps.items_bytes)ps.items_bytes=ds.items_bytes;
    if(
       !device_alloc(&members,ps.members_bytes,NULL)||!device_alloc(&items,ps.items_bytes,NULL)||
       !device_alloc(&counts,ps.counts_bytes,NULL))goto done;
    route.members=span(members);route.items=span(items);route.counts=span(counts);
    for(unsigned phase=0;phase<3u;++phase) {
        const unsigned prefill=phase==1u,grouped=phase==2u,bf16=gate||prefill;
        const size_t bytes=count*(bf16?2u:4u);
        route.prefill=prefill;route.route_tile=prefill?tile:0u;
        if((prefill||grouped)&&lie_cuda_experts_route_enqueue(&route,&e)!=LIE_OK)goto done;
        for(unsigned fused=0;fused<2u;++fused) {
            lie_cuda_span dest=fused?span(out):span(base);
            if(!cuda_ok(cudaMemsetAsync(dest.data,0xff,bytes,stream),"poison shared expert output"))goto done;
            if(gate) {
                lie_cuda_qwen4exp_gate_up_args a={.abi_version=LIE_CUDA_QWEN4EXP_GATE_UP_ABI,
                    .struct_bytes=sizeof(a),.rows=rows,.output_rows=columns,.physical_k=physical,
                    .input_stride=stride,.experts=experts,.top_k=top,.shared_expert_id=experts,
                    .grouped_prefill=prefill,.grouped_decode=grouped,.swiglu_limit=7.f,.stream=stream,
                    .x=span(x),.gate_weights=span(w[0]),.up_weights=span(w[1]),.expert_ids=span(ids),
                    .output=dest,.status=span(status),.route_plan=route,.decode_launch=prepared_launch};
                if(fused) {
                    a.shared_gate_weights=(lie_cuda_span){(uint8_t *)shared[0].data+2u,sb};
                    a.shared_up_weights=(lie_cuda_span){(uint8_t *)shared[1].data+2u,sb};
                    a.decode_launch.shared_gate_up_blocks=a.decode_launch.packed_shared_gate_up_blocks=2u;
                }
                if(lie_cuda_qwen4exp_gate_up_enqueue(&a,&e)!=LIE_OK)goto done;
            } else {
                lie_cuda_qwen4exp_expert_args a={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
                    .struct_bytes=sizeof(a),.rows=rows,.output_rows=columns,.physical_k=physical,
                    .logical_k=logical,.input_stride=stride,.experts=experts,.top_k=top,
                    .weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,.shared_expert_id=experts,
                    .input_per_route=1u,.output_bf16=bf16,.grouped_prefill=prefill,.grouped_decode=grouped,
                    .stream=stream,.x=span(x),.weights=span(w[0]),.expert_ids=span(ids),
                    .output=dest,.status=span(status),.route_plan=route,.decode_launch=prepared_launch};
                if(fused) {
                    a.shared_weights=(lie_cuda_span){(uint8_t *)shared[0].data+2u,sb};
                    a.decode_launch.shared_q2_blocks=a.decode_launch.packed_shared_q2_blocks=2u;
                }
                if(lie_cuda_qwen4exp_expert_enqueue(&a,&e)!=LIE_OK)goto done;
            }
        }
        uint32_t fault=UINT32_MAX;
        if(!cuda_ok(cudaStreamSynchronize(stream),"shared expert complete")||
           !cuda_ok(cudaMemcpy(ho,out.data,bytes,cudaMemcpyDeviceToHost),"shared expert output")||
           !cuda_ok(cudaMemcpy(baseline,base.data,bytes,cudaMemcpyDeviceToHost),"routed baseline output")||
           !cuda_ok(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost),"shared expert status")||fault)goto done;
        float expected[3][7];
        for(unsigned r=0;r<3u;++r)for(unsigned c=0;c<7u;++c) {
            uint16_t reference_x[GATE_PHYSICAL_K];
            for(unsigned k=0;k<logical;++k)
                reference_x[k]=bf16_bits((float)((int)((k*7u+r*11u)%33u)-16)/16.f);
            float g=shared_q8_oracle(reference_x,hs[0]+(size_t)c*(logical/32u)*34u,logical,!prefill);
            if(gate) {
                float u=shared_q8_oracle(reference_x,hs[1]+(size_t)c*(logical/32u)*34u,logical,!prefill);
                g=oracle_bf16(bf16_bits(g));u=oracle_bf16(bf16_bits(u));
                g=fminf(g,7.f);u=fmaxf(-7.f,fminf(u,7.f));
                g=oracle_bf16(bf16_bits(g/(1.f+expf(-g))))*u;
            }
            expected[r][c]=g;
        }
        for(unsigned r=0;r<rows;++r)for(unsigned t=0;t<top;++t)for(unsigned c=0;c<columns;++c) {
            const size_t at=((size_t)r*top+t)*columns+c;
            if(t!=10u) {
                if(memcmp((uint8_t *)ho+at*(bf16?2u:4u),(uint8_t *)baseline+at*(bf16?2u:4u),bf16?2u:4u)) {
                    fprintf(stderr,"fused routed change gate=%d phase=%u row=%u slot=%u col=%u\n",gate,phase,r,t,c);goto done;
                }
            } else {
                const float want=expected[(gate?r:r*top+t)%3u][c%7u];
                if(bf16) {
                    const uint16_t got=((uint16_t *)ho)[at],bits=bf16_bits(want);
                    const unsigned delta=got>bits?got-bits:bits-got;
                    if(delta>(gate?1u:0u)) {
                        fprintf(stderr,"shared Q8 BF16 oracle gate=%d phase=%u row=%u col=%u got=%04x want=%04x\n",gate,phase,r,c,got,bits);goto done;
                    }
                } else if(!isfinite(((float *)ho)[at])||fabsf(((float *)ho)[at]-want)>1e-5f*fmaxf(1.f,fabsf(want))) {
                    fprintf(stderr,"shared Q8 F32 oracle phase=%u row=%u col=%u got=%.9g want=%.9g\n",phase,r,c,(double)((float *)ho)[at],(double)want);goto done;
                }
            }
        }
        ++shared_q8_checks;
    }
    ok=1;
done:
    if(!ok)fprintf(stderr,"Shared Q8 fixture failed gate=%d rows=%u N=%u K=%u odd=%u tile=%u: %s\n",gate,rows,columns,logical,odd,tile,e.message);
    cudaStreamSynchronize(stream);free(hx);free(hw);free(hs[0]);free(hs[1]);free(hi);free(ho);free(baseline);
    device_free(&x);device_free(&w[0]);device_free(&w[1]);device_free(&shared[0]);device_free(&shared[1]);
    device_free(&ids);device_free(&out);device_free(&base);device_free(&status);
    device_free(&members);device_free(&items);device_free(&counts);
    return ok;
}

#if LIE_SPARK_Q2_FIXED2048_PREFILL
static int run_fixed_q2_down(cudaStream_t stream) {
    enum { R=2048, N=2560, K=768, L=640, E=512, T=11, SELECTED=50 };
    const size_t output_bytes=(size_t)R*T*N*sizeof(uint16_t);
    const size_t one_expert_bytes=N*3u*84u;
    const size_t ids_bytes=R*T*sizeof(int32_t);
    allocation x={0}, weights={0}, picks={0}, outputs[2]={{0}}, status={0};
    allocation items={0}, members={0}, counts={0}, rank={0}, hist={0};
    uint16_t *input=malloc((size_t)R*T*L*sizeof(*input));
    uint16_t *reference=malloc(output_bytes), *candidate=malloc(output_bytes);
    int32_t *ids=malloc(ids_bytes);
    uint8_t *raw=malloc(one_expert_bytes), *packed=NULL;
    lie_error error={0};
    lie_expert_pack_layout layout={0};
    int ok=0;
    if(!input||!reference||!candidate||!ids||!raw)goto done;
    for(unsigned row=0;row<R;++row) {
        const unsigned base=row<16u?0u:row<48u?10u:row<96u?20u:row<160u?30u:40u;
        for(unsigned slot=0;slot<T;++slot) {
            unsigned index=row*T+slot;
            ids[index]=(int32_t)(slot==10u?E:base+slot);
            for(unsigned k=0;k<L;++k)
                input[(size_t)index*L+k]=bf16_bits((float)((int)((k+row)%8u)-4)*.125f);
        }
    }
    for(unsigned row=0;row<N;++row)for(unsigned b=0;b<3u;++b) {
        uint8_t *block=raw+(row*3u+b)*84u;
        for(unsigned group=0;group<16u;++group)
            block[group]=(uint8_t)((row+3u*group+b)%256u);
        for(unsigned byte=0;byte<64u;++byte)
            block[16u+byte]=(uint8_t)((row*3u+byte*59u+b)%256u);
        const uint16_t scale=0x2000u,minimum=0x1c00u;
        memcpy(block+80u,&scale,2u);
        memcpy(block+82u,&minimum,2u);
    }
    if(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,N,K,L,&layout,&error)!=LIE_OK)goto done;
    packed=malloc(layout.packed_bytes);
    if(!packed||lie_expert_pack(&layout,raw,NULL,packed,layout.packed_bytes,&error)!=LIE_OK||
       !device_alloc(&weights,E*layout.packed_bytes,NULL)||
       !device_alloc(&picks,ids_bytes,ids)||
       !device_alloc(&x,(size_t)R*T*L*sizeof(*input),input)||
       !device_alloc(&outputs[0],output_bytes,NULL)||!device_alloc(&outputs[1],output_bytes,NULL)||
       !device_alloc(&status,4u,NULL))goto done;
    for(unsigned expert=0;expert<SELECTED;++expert)
        if(!cuda_ok(cudaMemcpy((uint8_t *)weights.data+expert*layout.packed_bytes,
            packed,layout.packed_bytes,cudaMemcpyHostToDevice),"upload Q2 down fixture"))goto done;
    lie_cuda_expert_plan route={.abi_version=LIE_CUDA_EXPERT_ABI,.struct_bytes=sizeof(route),
        .rows=R,.slots=T,.experts=E+1u,.prefill=1u,.stream=stream,.picks=span(picks)};
    lie_cuda_expert_plan_sizes rs;
    if(lie_cuda_expert_plan_layout(&route,&rs,&error)!=LIE_OK||
       !device_alloc(&members,rs.members_bytes,NULL)||!device_alloc(&items,rs.items_bytes,NULL)||
       !device_alloc(&counts,rs.counts_bytes,NULL)||!device_alloc(&rank,rs.rank_bytes,NULL)||
       !device_alloc(&hist,rs.hist_bytes,NULL))goto done;
    route.items=span(items);route.members=span(members);route.counts=span(counts);
    route.rank=span(rank);route.hist=span(hist);
    if(lie_cuda_q2_native_params_prepare(&error)!=LIE_OK||
       lie_cuda_experts_route_enqueue(&route,&error)!=LIE_OK)goto done;
    lie_cuda_qwen4exp_expert_args a={.abi_version=LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI,
        .struct_bytes=sizeof(a),.rows=R,.output_rows=N,.physical_k=K,.logical_k=L,
        .input_stride=L,.experts=E,.top_k=T,.weight_type=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K,
        .shared_expert_id=E,.input_per_route=1u,.output_bf16=1u,.grouped_prefill=1u,
        .stream=stream,.x=span(x),.expert_ids=span(picks),.status=span(status),
        .route_plan=route,.packed_weights=span(weights)};
    const lie_cuda_qwen4exp_tensor_view view={.type=LIE_GGUF_Q2_K,.rank=3u,
        .dimensions={K,N,E},.packed_only=LIE_EXPERT_PACK_Q2_DOWN};
    uint16_t *host_output[]={reference,candidate};
    for(unsigned arm=0;arm<2u;++arm) {
        a.output=span(outputs[arm]);
        const uint32_t sticky=arm?2u:0u;
        if(!cuda_ok(cudaMemcpyAsync(status.data,&sticky,4u,cudaMemcpyHostToDevice,stream),
                   "seed Q2 sticky status")||
           !cuda_ok(cudaMemsetAsync(a.output.data,0xff,output_bytes,stream),"poison Q2 output"))goto done;
        const lie_status submitted=arm?lie_cuda_qwen4exp_expert_enqueue_view_sticky(&view,&a,&error):
                                       lie_cuda_qwen4exp_expert_enqueue(&a,&error);
        uint32_t fault=UINT32_MAX;
        if(submitted!=LIE_OK||!cuda_ok(cudaStreamSynchronize(stream),"complete Q2 down")||
           !cuda_ok(cudaMemcpy(&fault,status.data,4u,cudaMemcpyDeviceToHost),"read Q2 down status")||
           fault!=sticky||!cuda_ok(cudaMemcpy(host_output[arm],a.output.data,output_bytes,
                      cudaMemcpyDeviceToHost),"read complete Q2 down output"))goto done;
    }
    if(memcmp(reference,candidate,output_bytes)!=0)goto done;
    for(unsigned row=0;row<R;row+=47u)for(unsigned col=0;col<N;col+=13u) {
        const size_t at=(size_t)row*T;
        const float want=oracle_projection(input+at*L,raw+col*3u*84u,L,0,0);
        if(candidate[at*N+col]!=bf16_bits(want)||candidate[(at+10u)*N+col]!=0u)goto done;
    }
    ok=1;
done:
    cudaStreamSynchronize(stream);
    free(input);free(reference);free(candidate);free(ids);free(raw);free(packed);
    device_free(&x);device_free(&weights);device_free(&picks);device_free(&outputs[0]);
    device_free(&outputs[1]);device_free(&status);device_free(&items);device_free(&members);
    device_free(&counts);device_free(&rank);device_free(&hist);
    if(!ok)fprintf(stderr,"Q2 fixed2048 numerical or sticky status check: %s\n",error.message);
    return ok;
}
#endif

int main(int argc,char **argv) {
    const int expanded=argc==2&&!strcmp(argv[1],"--expanded-iq2");
    if(expanded)iq2_kind=LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
    const int fixed_iq2=argc==2&&!strcmp(argv[1],"--fixed2048-iq2");
#else
    const int fixed_iq2=0;
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
    const int fixed_q2=argc==2&&!strcmp(argv[1],"--fixed2048-q2-down");
#else
    const int fixed_q2=0;
#endif
    const int packed_only=argc==2&&!strcmp(argv[1],"--packed-down-only");
    const int real_down=argc==3&&!strcmp(argv[1],"--real-down-slice");
    if(argc!=1&&!expanded&&!fixed_iq2&&!fixed_q2&&!packed_only&&!real_down&&(argc!=3||strcmp(argv[1],"--iq2-output")!=0)) {
        fputs("Usage: test-qwen4exp-q2-grouped [--expanded-iq2|--iq2-output PATH|--packed-down-only|--real-down-slice PATH]\n",stderr);
        return 2;
    }
    int devices=0;
    const cudaError_t query=cudaGetDeviceCount(&devices);
    if (query!=cudaSuccess) {
        fprintf(stderr,"CUDA device query: %s\n",cudaGetErrorString(query));return 77;
    }
    if (!devices) return 77;
    cudaStream_t stream=NULL;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),
                 "create stream")) return 1;
    lie_error prepare_error={0};
    if(lie_cuda_qwen4exp_experts_prepare_shared(NULL,&prepared_launch,&prepare_error)!=LIE_OK) {
        fprintf(stderr,"Prepare grouped expert decode: %s\n",prepare_error.message);
        cudaStreamDestroy(stream);return 1;
    }
#if LIE_SPARK_IQ2_FIXED2048_PREFILL
    if (fixed_iq2) {
        const int valid = lie_cuda_iq2_prefill_prepare(&prepare_error) == LIE_OK &&
            run_gate_up_case(stream,1u,0u,0u,NULL,2048u);
        const int retired = cuda_ok(cudaStreamDestroy(stream),"retire IQ2 fixed2048 fixture");
        if (valid && retired)
            puts("{\"scope\":\"synthetic-iq2-fixed2048\",\"packed_matches_raw_bf16\":true,"
                 "\"independent_oracle\":true,\"row_buckets\":[16,32,48,64]}");
        else
            fprintf(stderr,"IQ2 fixed2048 fixture failed: %s\n", prepare_error.message);
        return valid && retired ? 0 : 1;
    }
#endif
#if LIE_SPARK_Q2_FIXED2048_PREFILL
    if(fixed_q2) {
        const int valid=run_fixed_q2_down(stream);
        const int retired=cuda_ok(cudaStreamDestroy(stream),"retire Q2 down fixture");
        if(valid&&retired)
            puts("{\"scope\":\"synthetic-q2-down-fixed2048\",\"packed_matches_stock_bf16\":true,"
                 "\"independent_oracle\":true,\"sticky_status\":true,\"row_buckets\":[16,32,48,64]}");
        return valid&&retired?0:1;
    }
#endif
    if(expanded) {
        const int ok=run_gate_up_case(stream,1u,0u,1u,NULL,GATE_ROWS)&&
            run_gate_up_case(stream,1u,16u,1u,NULL,GATE_ROWS);
        const int retired=cuda_ok(cudaStreamDestroy(stream),"retire expanded IQ2 fixture");
        return ok&&retired?0:1;
    }
    if(packed_only) {
        const int ok=run_quant_case_ex(stream,0,1,0u,0u,0u,1,NULL);
        cudaStreamDestroy(stream);
        return ok?0:1;
    }
    if(real_down) {
        const int ok=run_quant_case_ex(stream,0,1,0u,0u,0u,1,argv[2]);
        cudaStreamDestroy(stream);
        return ok?0:1;
    }
    FILE *output=argc==3?fopen(argv[2],"wb"):NULL;
    if(argc==3&&!output) {
        perror("IQ2 output file");cudaStreamDestroy(stream);return 1;
    }
    int q2_down=run_case(stream,16u)&&run_case(stream,0u);
    for(int iq2=0;iq2<2&&q2_down;++iq2)
        for(int bf16=0;bf16<2&&q2_down;++bf16)
            for(int odd=0;odd<2&&q2_down;++odd)
                for(unsigned tile=0;tile<2u&&q2_down;++tile)
                    q2_down=run_quant_case(stream,iq2,bf16,odd,tile?16u:0u,0u);
    for(int bf16=0;bf16<2&&q2_down;++bf16)
        q2_down=run_quant_case(stream,0,bf16,1,0u,2u);
    for(int bf16=0;bf16<2&&q2_down;++bf16)
        q2_down=run_quant_case_ex(stream,0,bf16,0u,0u,0u,1,NULL);
    for(int bf16=0;bf16<2&&q2_down;++bf16)
        q2_down=run_quant_case_ex(stream,0,bf16,0u,16u,0u,1,NULL);
    if(q2_down)q2_down=run_decode_stride_case(stream);
    const int iq2_gate_up=q2_down&&run_gate_up_case(stream,0u,16u,0u,output,GATE_ROWS)&&
        run_gate_up_case(stream,1u,16u,0u,output,GATE_ROWS)&&run_gate_up_case(stream,0u,0u,0u,output,GATE_ROWS)&&
        run_gate_up_case(stream,1u,0u,0u,output,GATE_ROWS)&&
        run_gate_up_case(stream,1u,0u,1u,output,GATE_ROWS);
    const int shared_q8=iq2_gate_up&&
        run_shared_q8_case(stream,0,1u,137u,640u,0u,0u)&&
        run_shared_q8_case(stream,0,17u,67u,640u,1u,0u)&&
        run_shared_q8_case(stream,0,65u,137u,672u,0u,0u)&&
        run_shared_q8_case(stream,0,17u,137u,640u,0u,16u)&&
        run_shared_q8_case(stream,1,1u,640u,2560u,0u,0u)&&
        run_shared_q8_case(stream,1,17u,640u,2560u,0u,16u)&&
        run_shared_q8_case(stream,1,65u,640u,2560u,0u,0u)&&
        run_shared_q8_case(stream,1,65u,640u,2560u,1u,0u);
    const int sync_ok=cuda_ok(cudaStreamSynchronize(stream),"final synchronize");
    const int destroy_ok=cuda_ok(cudaStreamDestroy(stream),"destroy stream");
    const int output_ok=!output||fclose(output)==0;
    if (iq2_gate_up && sync_ok && destroy_ok && output_ok)
        puts("{\"scope\":\"synthetic-qwen-q2-phase-experts\",\"q2_k_down_grouped_vs_direct_exact\":true,\"packed_q2_down_grouped_bitwise\":true,\"packed_down_cases\":4,\"iq2_xxs_gate_up_separate_phase_oracles\":true,\"bf16_oracles\":true,\"distinct_gate_up_repeat_exact\":true,\"unaligned_gate_up\":true,\"all_iq2_codes\":true,\"packed_route_tiles\":[16,64],\"route_tiles\":[16,64],\"gate_rows\":65,\"wide_route_weight_reuse\":true,\"grouped_n128\":true,\"down_output_rows\":137,\"projection_phase_cases\":18,\"grouped_decode_exact\":true,\"grouped_decode_rows_per_item\":16,\"prepared_launch_stride\":true,\"grouped_route_fault\":true,\"two_byte_q2_weights\":true,\"decode_grid_stride_rows\":65535,\"signed_invalid_ids\":true,\"decode_columns_per_warp\":32,\"decode_register_stages\":2}");
    if(shared_q8)printf("{\"shared_q8_phase_checks\":%u,\"routed_baseline_bitwise\":true,\"shared_q8_independent_oracles\":true}\n",shared_q8_checks);
    return q2_down&&iq2_gate_up&&shared_q8&&sync_ok&&destroy_ok&&output_ok?0:1;
}
