/* SPDX-License-Identifier: MIT */
/* HOST deferred-queue/contract fixture, no model data or numerical oracle. */
#include "lie/cuda_qwen4exp_q4_experts.h"
#include "lie/cuda_qwen4exp_moe.h"
#include "../src/cuda_qwen4exp_q4_experts_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int queue;
static lie_cuda_qwen4exp_q4_experts_args args;
static unsigned calls, fail_at, pending;
static bool expected_direct_words;
static lie_cuda_q4_gate_up_variant expected_gate_up = LIE_CUDA_Q4_GATE_UP_SINGLE;
static lie_cuda_q4_down_variant expected_down = LIE_CUDA_Q4_DOWN_SINGLE;
static struct { unsigned kind; lie_cuda_qwen4exp_q4_experts_args args; void *flag; } events[3];
static void *allocated[24]; static unsigned allocations;
static lie_cuda_span loan(uint64_t n) {
    void *p=NULL;assert(allocations<24&&!posix_memalign(&p,16,(size_t)n));
    allocated[allocations++]=p;memset(p,0x6d,(size_t)n);return(lie_cuda_span){p,n};
}
static lie_cuda_qwen4exp_tensor_view view(uint32_t type,uint32_t rank,uint64_t k,uint64_t n,uint64_t e) {
    static uintptr_t address=UINT64_C(0x10000000000);
    lie_cuda_qwen4exp_tensor_view v={.encoded={(void *)address,0},.type=type,.rank=rank,.dimensions={k,n,e}};
    address+=UINT64_C(0x200000000);return v;
}
static lie_status submit(unsigned kind,const lie_cuda_qwen4exp_q4_experts_args *a,void *flag) {
    if(++calls==fail_at)return LIE_BACKEND_FAILED;
    assert(pending<3);events[pending].kind=kind;events[pending].flag=flag;
    if(a)events[pending].args=*a;
    ++pending;return LIE_OK;
}
cudaError_t cudaMemsetAsync(void *p,int value,size_t n,cudaStream_t q) {
    assert(q==&queue&&!value&&n==4);return submit(1,NULL,p)==LIE_OK?cudaSuccess:7;
}
const char *cudaGetErrorString(cudaError_t c) {assert(c==7);return "injected HOST queue error";}
lie_status lie_cuda_qwen4exp_q4_gate_up_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, bool words, lie_error *e) {
    lie_cuda_qwen4exp_q4_experts_sizes z;assert(lie_cuda_qwen4exp_q4_experts_validate(a,&z,e)==LIE_OK);
    assert(words == expected_direct_words);
    assert(z.gate_blocks==160&&z.down_blocks==640&&z.slots==11);return submit(2,a,NULL);
}
lie_status lie_cuda_qwen4exp_q4_down_kernel(const lie_cuda_qwen4exp_q4_experts_args *a,lie_error *e) {
    lie_cuda_qwen4exp_q4_experts_sizes z;assert(lie_cuda_qwen4exp_q4_experts_validate(a,&z,e)==LIE_OK);
    return submit(3,a,NULL);
}
lie_status lie_cuda_qwen4exp_q4_decode_c1_kernels(
    const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    assert(a->rows == 1 && a->output_f32 == 1);
    lie_status s = lie_cuda_qwen4exp_q4_gate_up_kernel(a, false, e);
    return s == LIE_OK ? lie_cuda_qwen4exp_q4_down_kernel(a, e) : s;
}
lie_status lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *p,
    uint32_t max_items, lie_cuda_q4_gate_up_variant variant, lie_error *e) {
    assert(p->route_tile == 16u && max_items == 35u && variant == expected_gate_up);
    return lie_cuda_qwen4exp_q4_gate_up_kernel(a, false, e);
}
lie_status lie_cuda_qwen4exp_q4_down_grouped_kernel(
    const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *p,
    uint32_t max_items, lie_cuda_q4_down_variant variant, lie_error *e) {
    assert(p->route_tile == 16u && max_items == 35u && variant == expected_down);
    return lie_cuda_qwen4exp_q4_down_kernel(a, e);
}
static void drain(void) {
    for(unsigned i=0;i<pending;++i) {
        if(events[i].kind==1){*(unsigned *)events[i].flag=0;continue;}
        const lie_cuda_qwen4exp_q4_experts_args *a=&events[i].args;
        unsigned *flag=a->status.data;const int32_t *ids=a->expert_ids.data;
        if(events[i].kind==2) {
            if(a->upstream_status.data&&*(unsigned *)a->upstream_status.data){*flag|=LIE_Q4_EXPERT_UPSTREAM;continue;}
            uint16_t *act=a->activations.data;
            for(unsigned r=0;r<a->rows*11;++r) {
                if(ids[r]<0||ids[r]>512)*flag|=LIE_Q4_EXPERT_ID;
                for(unsigned n=0;n<640;++n)act[(size_t)r*640+n]=ids[r]>=0&&ids[r]<512?0x3f80:0;
            }
        } else {
            if(*flag)continue;
            for(unsigned r=0;r<a->rows*11;++r)for(unsigned n=0;n<2560;++n) {
                const size_t at=(size_t)r*2560+n;
                if(a->output_f32)((float *)a->output.data)[at]=ids[r]==512?0.f:1.f;
                else ((uint16_t *)a->output.data)[at]=ids[r]==512?0:0x3f80;
            }
        }
    }
    pending=0;
}
static void reset(void) {
    assert(!pending);calls=fail_at=0;memset(args.output.data,0x6d,(size_t)args.output.bytes);
    *(unsigned *)args.status.data=99;*(unsigned *)args.upstream_status.data=0;
}
static void refused(const lie_cuda_qwen4exp_q4_experts_args *a) {
    lie_cuda_qwen4exp_q4_experts_sizes z,before;memset(&z,0xa5,sizeof(z));memcpy(&before,&z,sizeof(z));
    assert(lie_cuda_qwen4exp_q4_experts_validate(a,&z,NULL)==LIE_INVALID&&!memcmp(&z,&before,sizeof(z)));
    assert(lie_cuda_qwen4exp_q4_experts_enqueue(a,NULL)==LIE_INVALID&&!calls&&!pending);
}
static void check_direct_words_route(void) {
    const struct { unsigned rows, output_f32, gate_offset, up_offset; bool disable, expected; } cases[] = {
        {1, 1, 0, 0, false, false}, {2, 1, 0, 0, false, true},
        {8, 1, 0, 0, false, true}, {9, 1, 0, 0, false, false},
        {8, 0, 0, 0, false, false}, {8, 1, 2, 0, false, false},
        {8, 1, 0, 2, false, false}, {8, 1, 0, 0, true, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
        lie_cuda_qwen4exp_q4_experts_args direct = args;
        direct.rows = cases[i].rows;
        direct.output_f32 = cases[i].output_f32;
        direct.gate.encoded.data = (char *)direct.gate.encoded.data + cases[i].gate_offset;
        direct.up.encoded.data = (char *)direct.up.encoded.data + cases[i].up_offset;
        lie_cuda_qwen4exp_q4_experts_sizes sizes;
        assert(lie_cuda_qwen4exp_q4_experts_plan(&direct, &sizes, NULL) == LIE_OK);
        /* These ranges are loans for submission inspection only. */
        direct.x = (lie_cuda_span){(void *)UINT64_C(0x20000000000), sizes.input_bytes};
        direct.expert_ids = (lie_cuda_span){(void *)UINT64_C(0x21000000000), sizes.id_bytes};
        direct.activations = (lie_cuda_span){(void *)UINT64_C(0x22000000000), sizes.activation_bytes};
        direct.output = (lie_cuda_span){(void *)UINT64_C(0x23000000000), sizes.output_bytes};
        assert((cases[i].disable ? setenv("LIE_DIAG_SPARK_Q4_COHORT_GATE_WORDS", "0", 1) :
                unsetenv("LIE_DIAG_SPARK_Q4_COHORT_GATE_WORDS")) == 0);
        expected_direct_words = cases[i].expected;
        reset();
        assert(lie_cuda_qwen4exp_q4_experts_enqueue(&direct, NULL) == LIE_OK && calls == 3 && pending == 3);
        pending = 0;
    }
    assert(unsetenv("LIE_DIAG_SPARK_Q4_COHORT_GATE_WORDS") == 0);
}
static void check_paired_word_route(void) {
    lie_cuda_qwen4exp_q4_experts_args full = args;
    full.rows = 2048;
    full.output_f32 = 0;
    lie_cuda_qwen4exp_q4_experts_sizes sizes;
    assert(lie_cuda_qwen4exp_q4_experts_plan(&full, &sizes, NULL) == LIE_OK);
    // The test observes the submission only. The queue never dereferences
    // these synthetic device address ranges.
    full.x = (lie_cuda_span){(void *)UINT64_C(0x20000000000), sizes.input_bytes};
    full.expert_ids = (lie_cuda_span){(void *)UINT64_C(0x21000000000), sizes.id_bytes};
    full.activations = (lie_cuda_span){(void *)UINT64_C(0x22000000000), sizes.activation_bytes};
    full.output = (lie_cuda_span){(void *)UINT64_C(0x23000000000), sizes.output_bytes};
    const lie_cuda_expert_plan plan = {.route_tile = 16u, .prefill = true};
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_GATE_UP_TWO_OUTPUTS", "1", 1) == 0);
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_DOWN_TWO_OUTPUTS", "1", 1) == 0);
    assert(setenv("LIE_DIAG_SPARK_Q4_DOWN_MMA", "0", 1) == 0);
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GATE_UP_WORDS") == 0);
    expected_gate_up = LIE_CUDA_Q4_GATE_UP_PAIRED_WORDS;
    expected_down = LIE_CUDA_Q4_DOWN_PAIRED;
    reset();
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(&full, &plan, 35u, NULL) == LIE_OK);
    assert(calls == 3 && pending == 3);
    pending = 0;
    assert(setenv("LIE_DIAG_SPARK_Q4_GATE_UP_WORDS", "0", 1) == 0);
    expected_gate_up = LIE_CUDA_Q4_GATE_UP_PAIRED;
    reset();
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(&full, &plan, 35u, NULL) == LIE_OK);
    assert(calls == 3 && pending == 3);
    pending = 0;
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GATE_UP_WORDS") == 0);
    full.gate.encoded.data = (char *)full.gate.encoded.data + 2;
    reset();
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(&full, &plan, 35u, NULL) == LIE_OK);
    assert(calls == 3 && pending == 3);
    pending = 0;
    full.gate.encoded.data = (char *)full.gate.encoded.data - 2;
    assert(setenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL", "1", 1) == 0);
    assert(setenv("LIE_DIAG_SPARK_Q4_DOWN_MMA", "1", 1) == 0);
    expected_gate_up = LIE_CUDA_Q4_GATE_UP_PAIRED_WORDS;
    const uint32_t tails[] = {512u, 739u, 803u, 1023u, 2047u};
    for (size_t i = 0; i < sizeof(tails) / sizeof(*tails); ++i) {
        full.rows = tails[i];
        reset();
        assert(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(&full, &plan, 35u, NULL) == LIE_OK);
        assert(calls == 3 && pending == 3);
        pending = 0;
    }
    assert(unsetenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL") == 0);
    assert(setenv("LIE_DIAG_SPARK_Q4_DOWN_MMA", "0", 1) == 0);
    expected_gate_up = LIE_CUDA_Q4_GATE_UP_SINGLE;
    expected_down = LIE_CUDA_Q4_DOWN_SINGLE;
}
int main(void) {
    args=(lie_cuda_qwen4exp_q4_experts_args){.abi_version=LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI,
        .struct_bytes=sizeof(args),.rows=3,.input_stride=2568,.output_f32=1,.stream=&queue,.swiglu_limit=7.f,
        .gate=view(LIE_GGUF_Q4_K,3,2560,640,512),.up=view(LIE_GGUF_Q4_K,3,2560,640,512),
        .down=view(LIE_GGUF_MXFP4,3,640,2560,512)};
    /* Resident owners publish the global dense budget on routed views too. */
    args.gate.fp8_prefill_budget_bytes = args.up.fp8_prefill_budget_bytes =
        args.down.fp8_prefill_budget_bytes = UINT64_C(4096) * 1024 * 1024;
    lie_cuda_qwen4exp_q4_experts_sizes z;
    assert(lie_cuda_qwen4exp_q4_experts_plan(&args,&z,NULL)==LIE_OK);
    assert(z.gate_bytes==471859200&&z.up_bytes==z.gate_bytes&&z.down_bytes==445644800);
    args.gate.encoded.bytes=z.gate_bytes;args.up.encoded.bytes=z.up_bytes;args.down.encoded.bytes=z.down_bytes;
    args.x=loan(z.input_bytes);args.expert_ids=loan(z.id_bytes);args.activations=loan(z.activation_bytes);
    args.output=loan(z.output_bytes);args.status=loan(4);args.upstream_status=loan(4);
    int32_t *ids=args.expert_ids.data;for(unsigned r=0;r<33;++r)ids[r]=(int32_t)(r*17%512);ids[10]=ids[21]=ids[32]=512;
    check_direct_words_route();
    for(unsigned f32=0;f32<2;++f32) {
        expected_direct_words = f32 != 0;
        args.output_f32=f32;reset();assert(lie_cuda_qwen4exp_q4_experts_enqueue(&args,NULL)==LIE_OK&&calls==3&&pending==3);
        assert(((unsigned char *)args.output.data)[0]==0x6d);drain();assert(!*(unsigned *)args.status.data);
        for(unsigned r=0;r<33;++r)for(unsigned n=0;n<2560;++n) {
            size_t at=(size_t)r*2560+n;
            if(f32)assert(((float *)args.output.data)[at]==(ids[r]==512?0.f:1.f));
            else assert(((uint16_t *)args.output.data)[at]==(ids[r]==512?0:0x3f80));
        }
        for(unsigned fault=0;fault<3;++fault) {
            reset();int32_t saved=ids[3];if(!fault)*(unsigned *)args.upstream_status.data=1;else ids[3]=fault==1?-1:513;
            assert(lie_cuda_qwen4exp_q4_experts_enqueue(&args,NULL)==LIE_OK);drain();
            assert(*(unsigned *)args.status.data==(!fault?LIE_Q4_EXPERT_UPSTREAM:LIE_Q4_EXPERT_ID));
            for(uint64_t i=0;i<args.output.bytes;++i)assert(((unsigned char *)args.output.data)[i]==0x6d);
            ids[3]=saved;
        }
    }
    for(unsigned f=1;f<=3;++f){reset();fail_at=f;assert(lie_cuda_qwen4exp_q4_experts_enqueue(&args,NULL)==LIE_BACKEND_FAILED&&calls==f);drain();}
    expected_direct_words = false;
    lie_cuda_qwen4exp_q4_experts_args c1 = args;
    reset();
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(&c1, NULL) == LIE_INVALID && !calls);
    c1.rows = 1;
    c1.output_f32 = 0;
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(&c1, NULL) == LIE_INVALID && !calls);
    c1.output_f32 = 1;
    for (unsigned f = 1; f <= 3; ++f) {
        reset(); fail_at = f;
        assert(lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(&c1, NULL) == LIE_BACKEND_FAILED && calls == f);
        drain();
    }
    reset();
    assert(lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(&c1, NULL) == LIE_OK && calls == 3 && pending == 3);
    drain();
    args.output_f32 = 0u;
    const lie_cuda_expert_plan plan = {.route_tile = 16u};
    for (unsigned f = 1; f <= 3; ++f) {
        reset(); fail_at = f;
        assert(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(&args, &plan, 35u, NULL) ==
            LIE_BACKEND_FAILED && calls == f);
        drain();
    }
    check_paired_word_route();
    args.output_f32 = 1u;
    reset();lie_cuda_span *all[]={&args.x,&args.gate.encoded,&args.up.encoded,&args.down.encoded,&args.expert_ids,&args.activations,&args.output,&args.status,&args.upstream_status};
    /* MXFP4 raw base is byte aligned; use short/extents/alias tests for it. */
    for(unsigned i=0;i<9;++i) {
        lie_cuda_span save=*all[i];
        uint64_t used=i==6?(uint64_t)args.rows*11*2560*(args.output_f32?4:2):save.bytes;
        all[i]->bytes=used-1;refused(&args);*all[i]=save;
        all[i]->data=NULL;refused(&args);*all[i]=save;
        all[i]->data=(void *)(UINTPTR_MAX-3u);refused(&args);*all[i]=save;
        if(i!=3){all[i]->data=(char *)save.data+1;refused(&args);*all[i]=save;}
        for(unsigned j=0;j<9;++j)if(j!=i){all[i]->data=all[j]->data;refused(&args);*all[i]=save;}
    }
    for(unsigned k=0;k<17;++k) {
        lie_cuda_qwen4exp_q4_experts_args b=args;
        switch(k){case 0:b.abi_version++;break;case 1:b.struct_bytes--;break;case 2:b.rows=0;break;
        case 3:b.rows=2049;break;case 4:b.input_stride=2559;break;case 5:b.output_f32=2;break;
        case 6:b.swiglu_limit=NAN;break;case 7:b.swiglu_limit=-1;break;case 8:b.stream=NULL;break;
        case 9:b.gate.type=LIE_GGUF_Q4_0;break;case 10:b.up.type=LIE_GGUF_IQ2_XXS;break;
        case 11:b.down.dimensions[0]=768;break;case 12:b.down.type=LIE_GGUF_Q2_K;break;
        case 13:b.gate.dimensions[2]=511;break;case 14:b.down.packed_only=1;break;
        case 15:b.up.packed_joint_q8_columns=1;break;default:b.down.dimensions[3]=1;break;}refused(&b);
    }
    /* The common MoE contract selects the expert route and sizes output by phase. */
    lie_cuda_qwen4exp_moe_args m={.abi_version=LIE_CUDA_QWEN4EXP_MOE_ABI,.struct_bytes=sizeof(m),
        .rows=3,.input_stride=2560,.stream=&queue,.swiglu_limit=7.f,
        .router=view(LIE_GGUF_F32,2,2560,512,0),.shared_router=view(LIE_GGUF_F32,1,2560,0,0),
        .gate_experts=args.gate,.up_experts=args.up,.down_experts=args.down,
        .shared_gate=view(LIE_GGUF_Q8_0,2,2560,640,0),.shared_up=view(LIE_GGUF_Q8_0,2,2560,640,0),
        .shared_down=view(LIE_GGUF_Q8_0,2,640,2560,0),.x=args.x,.expert_ids=args.expert_ids,
        .routed_activations=args.activations,.expert_outputs=args.output,.status=args.status};
    lie_cuda_qwen4exp_moe_sizes mz;assert(lie_cuda_qwen4exp_moe_plan(&m,&mz,NULL)==LIE_OK);
    m.router.encoded.bytes=mz.router_weight_bytes;m.shared_router.encoded.bytes=mz.shared_router_weight_bytes;
    m.shared_gate.encoded.bytes=mz.shared_gate_weight_bytes;m.shared_up.encoded.bytes=mz.shared_up_weight_bytes;m.shared_down.encoded.bytes=mz.shared_down_weight_bytes;
    m.router_logits=loan(mz.router_logits_bytes);m.shared_logit=loan(mz.shared_logit_bytes);m.logits=loan(mz.logits_bytes);
    m.route_weights=loan(mz.route_weight_bytes);m.shared_gate_logits=loan(mz.shared_gate_logits_bytes);
    m.shared_up_logits=loan(mz.shared_up_logits_bytes);m.shared_activations=loan(mz.shared_activation_bytes);m.shared_down_output=loan(mz.shared_down_bytes);
    for(unsigned mode=0;mode<2;++mode){m.mode=mode;assert(lie_cuda_qwen4exp_moe_validate(&m,&mz,NULL)==LIE_OK);assert(!mz.route_plan.pairs&&mz.gate_weight_bytes==z.gate_bytes&&mz.down_weight_bytes==z.down_bytes);}
    for(unsigned k=0;k<5;++k){lie_cuda_qwen4exp_moe_args bad=m;
        if(k==0)bad.shared_expert_fused=1;else if(k==1)bad.route_counts=(lie_cuda_span){NULL,12};
        else if(k==2)bad.shared_gate.type=LIE_GGUF_F16;else if(k==3)bad.input_stride=2559;else bad.down_experts.dimensions[0]=768;
        assert(lie_cuda_qwen4exp_moe_plan(&bad,&mz,NULL)==LIE_INVALID);}
    assert(!pending&&!calls);for(unsigned i=0;i<allocations;++i)free(allocated[i]);
    puts("Q4_K/MXFP4 HOST contracts: typed profile, deferred output, guards/invalid IDs, sticky down, and submission faults PASS; NOT numerical/GPU evidence");return 0;
}
