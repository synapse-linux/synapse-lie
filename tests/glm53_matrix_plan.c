/* SPDX-License-Identifier: MIT */
/* Dispatch contract fixture; no model payload, GPU launch or CPU forward. */
#include "../src/models/glm53/matrix_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM matrix plan check failed at line %d\n",__LINE__);exit(1); \
}} while(0)

static lie_gguf_tensor tensor(uint32_t type,uint32_t rank,
    uint64_t k,uint64_t m,uint64_t experts) {
    lie_gguf_tensor t={0};
    t.type=type;t.rank=rank;t.ne[0]=k;t.ne[1]=m;t.ne[2]=experts;
    return t;
}
static void single_paths(void) {
    const uint32_t types[]={GLM53_GGUF_Q8_0,GLM53_GGUF_Q2_K,
        GLM53_GGUF_Q4_K,GLM53_GGUF_IQ2_XXS};
    for(unsigned phase=0;phase<2;++phase)
    for(unsigned i=0;i<sizeof(types)/sizeof(types[0]);++i) {
        lie_gguf_tensor t=tensor(types[i],2,4096,8192,0);
        lie_glm53_matrix_request request={&t,LIE_GLM53_KDA_Q,0,phase,1,1,0};
        lie_glm53_matrix_plan plan;
        CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
        CHECK(plan.gguf_type==types[i] && plan.k==4096 && plan.m==8192);
        CHECK(plan.experts==1 && plan.bank==0 && plan.decode_split==1);
        CHECK(plan.reason==GLM53_MATRIX_SELECTED);
        CHECK(plan.decode==!!phase);
        CHECK(plan.variant==(phase && types[i]==GLM53_GGUF_Q8_0?
            GLM53_MATRIX_QWEN_DECODE_BATCH1:GLM53_MATRIX_QWEN_SINGLE));
        request.qwen_prefill_enabled=0;request.qwen_decode_enabled=0;
        CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
        CHECK(plan.variant==GLM53_MATRIX_GENERIC);
        CHECK(plan.reason==GLM53_MATRIX_PROFILE_DISABLED);
        request.qwen_prefill_enabled=1;
        CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
        CHECK(plan.variant==(phase?GLM53_MATRIX_GENERIC:GLM53_MATRIX_QWEN_SINGLE));
    }
    lie_gguf_tensor t=tensor(GLM53_GGUF_Q2_K,3,2048,4096,288);
    lie_glm53_matrix_request request={&t,LIE_GLM53_FFN_DOWN_EXPS,7,true,true,true,0};
    lie_glm53_matrix_plan plan;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_QWEN_SINGLE);
    CHECK(plan.decode_split==4 && plan.experts==288 && plan.bank==7);
    request.decode=false;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.decode_split==1);
    t.type=30;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    CHECK(plan.reason==GLM53_MATRIX_STORAGE_UNSUPPORTED);
    t.type=GLM53_GGUF_Q8_0;t.ne[0]=128;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    CHECK(plan.reason==GLM53_MATRIX_K_UNALIGNED);
    t.ne[0]=UINT64_C(1)<<32;
    memset(&plan,0x5a,sizeof(plan));lie_glm53_matrix_plan old=plan;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&plan,&old,sizeof(plan)));
}
static void paired_paths(void) {
    lie_gguf_tensor a=tensor(GLM53_GGUF_Q4_K,3,4096,2048,288);
    lie_gguf_tensor b=tensor(GLM53_GGUF_IQ2_XXS,3,4096,2048,288);
    lie_glm53_matrix_request left={&a,LIE_GLM53_FFN_GATE_EXPS,3,false,true,true,0};
    lie_glm53_matrix_request right={&b,LIE_GLM53_FFN_UP_EXPS,3,false,true,true,0};
    lie_glm53_matrix_pair_plan plan;
    CHECK(lie_glm53_matrix_pair_plan_make(&left,&right,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_QWEN_PAIR_PREFILL);
    CHECK(plan.reason==GLM53_MATRIX_SELECTED);
    CHECK(plan.first.gguf_type==GLM53_GGUF_Q4_K);
    CHECK(plan.second.gguf_type==GLM53_GGUF_IQ2_XXS);
    left.decode=true;right.decode=true;
    CHECK(lie_glm53_matrix_pair_plan_make(&left,&right,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_QWEN_PAIR_DECODE);
    lie_glm53_matrix_pair_plan cached;
    CHECK(lie_glm53_matrix_pair_plan_from_resolved(&plan.first,&plan.second,
        true,&cached,NULL)==LIE_OK);
    CHECK(cached.variant==plan.variant && cached.first.k==plan.first.k);
    lie_glm53_matrix_pair_plan mismatched=plan;
    CHECK(lie_glm53_matrix_pair_plan_from_resolved(&plan.first,&plan.second,
        false,&mismatched,NULL)==LIE_BACKEND_FAILED);
    CHECK(mismatched.variant==plan.variant);
    b.ne[0]=8192;
    CHECK(lie_glm53_matrix_pair_plan_make(&left,&right,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    CHECK(plan.reason==GLM53_MATRIX_PAIR_K_MISMATCH);
    b.ne[0]=4096;b.type=30;
    CHECK(lie_glm53_matrix_pair_plan_make(&left,&right,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    CHECK(plan.reason==GLM53_MATRIX_PAIR_MEMBER_FALLBACK);
    right.bank=4;
    memset(&plan,0x5a,sizeof(plan));lie_glm53_matrix_pair_plan old=plan;
    CHECK(lie_glm53_matrix_pair_plan_make(&left,&right,&plan,NULL)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&plan,&old,sizeof(plan)));
}
static void kda_actual_types(void) {
    lie_gguf_tensor q=tensor(GLM53_GGUF_Q4_K,2,4096,8192,0);
    lie_gguf_tensor k=q;
    lie_gguf_tensor v=tensor(GLM53_GGUF_Q8_0,2,4096,8192,0);
    bool grouped=false;
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,true,
        &grouped,NULL)==LIE_OK && grouped);
    q.type=GLM53_GGUF_Q8_0;
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    q.type=GLM53_GGUF_Q4_K;
    v.type=GLM53_GGUF_Q4_K;
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    v.type=GLM53_GGUF_Q8_0;
    k.ne[1]=4096;
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    k.ne[1]=8192;
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,false,true,
        &grouped,NULL)==LIE_OK && !grouped);
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,false,
        &grouped,NULL)==LIE_OK && !grouped);
    CHECK(lie_glm53_kda_qkv_group_plan_make(&q,&k,&v,true,true,
        NULL,NULL)==LIE_BACKEND_FAILED);
}
static void kda_lowrank_group_actual_types(void) {
    lie_gguf_tensor fa=tensor(GLM53_GGUF_Q8_0,2,4096,128,0);
    lie_gguf_tensor beta=tensor(GLM53_GGUF_Q8_0,2,4096,64,0);
    lie_gguf_tensor ga=fa;
    bool grouped=false;
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,true,
        &grouped,NULL)==LIE_OK && grouped);
    fa.type=GLM53_GGUF_Q4_K;
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    fa.type=GLM53_GGUF_Q8_0;
    beta.ne[1]=128;
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    beta.ne[1]=64;
    ga.ne[0]=2048;
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    ga.ne[0]=4096;
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,false,true,
        &grouped,NULL)==LIE_OK && !grouped);
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,false,
        &grouped,NULL)==LIE_OK && !grouped);
    CHECK(lie_glm53_kda_lowrank_group_plan_make(NULL,&beta,&ga,true,true,
        &grouped,NULL)==LIE_OK && !grouped);
    CHECK(lie_glm53_kda_lowrank_group_plan_make(&fa,&beta,&ga,true,true,
        NULL,NULL)==LIE_BACKEND_FAILED);
}
static void kda_prefill_host_route(void) {
    const uint32_t tokens[]={1,511,512,2048,4096};
    for(unsigned half=0;half<2;++half)
    for(unsigned chunk=0;chunk<2;++chunk)
    for(unsigned i=0;i<sizeof(tokens)/sizeof(tokens[0]);++i) {
        const lie_glm53_kda_prefill_route route=
            lie_glm53_kda_prefill_route_make(tokens[i],half,chunk);
        CHECK(route.half_qkv==(half && tokens[i]>=512));
        CHECK(route.chunk==(chunk && tokens[i]>=512));
    }
    lie_gguf_tensor q=tensor(GLM53_GGUF_Q4_K,2,4096,8192,0);
    lie_gguf_tensor k=q;
    lie_gguf_tensor v=tensor(GLM53_GGUF_Q8_0,2,4096,8192,0);
    CHECK(lie_glm53_kda_qkv_half_binding_matches(&q,&k,&v));
    CHECK(!lie_glm53_kda_qkv_half_binding_matches(NULL,&k,&v));
    q.type=GLM53_GGUF_Q8_0;
    CHECK(!lie_glm53_kda_qkv_half_binding_matches(&q,&k,&v));
    q.type=GLM53_GGUF_Q4_K;v.ne[1]=4096;
    CHECK(!lie_glm53_kda_qkv_half_binding_matches(&q,&k,&v));
    lie_gguf_tensor output=tensor(GLM53_GGUF_Q8_0,2,8192,4096,0);
    CHECK(lie_glm53_kda_packed_output_binding_matches(&output));
    CHECK(!lie_glm53_kda_packed_output_binding_matches(NULL));
    output.type=GLM53_GGUF_Q4_K;
    CHECK(!lie_glm53_kda_packed_output_binding_matches(&output));
    output.type=GLM53_GGUF_Q8_0;output.ne[0]=4096;
    CHECK(!lie_glm53_kda_packed_output_binding_matches(&output));
    output.ne[0]=8192;output.rank=3;
    CHECK(!lie_glm53_kda_packed_output_binding_matches(&output));
}
static void specialized_decode(void) {
    lie_gguf_tensor hc=tensor(GLM53_GGUF_BF16,2,16384,24,0);
    lie_glm53_matrix_request request={&hc,LIE_GLM53_HC_ATTN_FN,0,
        true,false,false,true};
    lie_glm53_matrix_plan plan;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_HC_DECODE);
    request.decode=false;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    request.decode=true;request.batch_prefill_enabled=false;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    request.batch_prefill_enabled=true;hc.ne[1]=25;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_BACKEND_FAILED);
    hc.ne[1]=24;
    lie_gguf_tensor low=tensor(GLM53_GGUF_Q8_0,2,128,8192,0);
    request=(lie_glm53_matrix_request){&low,LIE_GLM53_KDA_F_B,0,
        true,false,true,true};
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_LOWRANK_DECODE);
    request.qwen_decode_enabled=false;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_OK);
    CHECK(plan.variant==GLM53_MATRIX_GENERIC);
    request.qwen_decode_enabled=true;low.type=GLM53_GGUF_Q4_K;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_BACKEND_FAILED);
    low.type=GLM53_GGUF_Q8_0;low.ne[0]=256;
    CHECK(lie_glm53_matrix_plan_make(&request,&plan,NULL)==LIE_BACKEND_FAILED);
}
static void catalog_roles_and_phases(void) {
    lie_gguf_tensor q=tensor(GLM53_GGUF_Q4_K,2,4096,8192,0);
    lie_gguf_tensor k=q;
    lie_gguf_tensor v=tensor(GLM53_GGUF_Q8_0,2,4096,8192,0);
    lie_gguf_tensor hc=tensor(GLM53_GGUF_BF16,2,16384,24,0);
    lie_gguf_tensor low=tensor(GLM53_GGUF_Q8_0,2,128,8192,0);
    const lie_gguf_tensor *roles[LIE_GLM53_ROLE_COUNT]={0};
    roles[LIE_GLM53_KDA_Q]=&q;
    roles[LIE_GLM53_KDA_K]=&k;
    roles[LIE_GLM53_KDA_V]=&v;
    roles[LIE_GLM53_HC_ATTN_FN]=&hc;
    roles[LIE_GLM53_KDA_F_B]=&low;
    const lie_glm53_matrix_profile profile={true,true,true,true};
    lie_glm53_matrix_catalog catalog;
    CHECK(lie_glm53_matrix_catalog_make(roles,&profile,&catalog,NULL)==LIE_OK);
    CHECK(catalog.kda_qkv_grouped);
    CHECK(catalog.valid[LIE_GLM53_KDA_Q] &&
          !catalog.valid[LIE_GLM53_FFN_DOWN_EXPS]);
    CHECK(catalog.plans[0][LIE_GLM53_KDA_Q].variant==GLM53_MATRIX_QWEN_SINGLE);
    CHECK(catalog.plans[1][LIE_GLM53_HC_ATTN_FN].variant==GLM53_MATRIX_HC_DECODE);
    CHECK(catalog.plans[1][LIE_GLM53_KDA_F_B].variant==GLM53_MATRIX_LOWRANK_DECODE);
    lie_glm53_matrix_catalog old=catalog;
    hc.ne[1]=0;
    CHECK(lie_glm53_matrix_catalog_make(roles,&profile,&catalog,NULL)==LIE_BACKEND_FAILED);
    CHECK(!memcmp(&catalog,&old,sizeof(catalog)));
    hc.ne[1]=24;
    lie_glm53_matrix_profile disabled={0};
    CHECK(lie_glm53_matrix_catalog_make(roles,&disabled,&catalog,NULL)==LIE_OK);
    CHECK(!catalog.kda_qkv_grouped);
    CHECK(catalog.plans[1][LIE_GLM53_HC_ATTN_FN].variant==GLM53_MATRIX_GENERIC);
}
static void batched_prefill_routes(void) {
    lie_gguf_tensor t=tensor(GLM53_GGUF_Q8_0,2,4096,8192,0);
    lie_glm53_batch_matrix_request request={
        .tensor=&t,.role=LIE_GLM53_KDA_Q,.tokens=1024,
        .q8_recon_enabled=true,.bf16_matrix_enabled=true,
        .router_matrix_enabled=true};
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_Q8_RECON);
    request.tokens=1023;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_Q8_DENSE);
    request.tokens=1024;t.ne[1]=4096;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_Q8_DENSE);
    t.ne[0]=8192;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_Q8_RECON);
    request.q8_recon_enabled=false;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_Q8_DENSE);
    request.unique=true;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_QWEN_MMQ);
    request.unique=false;t=tensor(GLM53_GGUF_Q2_K,3,4096,2048,288);
    request.routed=true;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_QWEN_MMQ);
    t.ne[2]=287;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_INVALID_BANK);
    t.ne[2]=288;request.routed=false;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_INVALID_BANK);
    t=tensor(GLM53_GGUF_Q4_K,2,4096,8192,0);
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_QWEN_MMQ);
    t.type=GLM53_GGUF_IQ2_XXS;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_QWEN_MMQ);
    t=tensor(GLM53_GGUF_BF16,2,16384,24,0);
    request.tokens=31;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_BF16_DIRECT);
    request.tokens=32;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_BF16_MATRIX);
    request.bf16_matrix_enabled=false;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_BF16_DIRECT);
    t=tensor(0,2,4096,288,0);request.role=LIE_GLM53_FFN_GATE_INP;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_ROUTER_MATRIX);
    request.router_matrix_enabled=false;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_ROUTER_DIRECT);
    request.role=LIE_GLM53_KDA_Q;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_UNSUPPORTED);
    request.tensor=NULL;
    CHECK(lie_glm53_batch_matrix_route_make(&request)==GLM53_BATCH_UNSUPPORTED);
}
static void batched_prefill_pair_routes(void) {
    lie_gguf_tensor a=tensor(GLM53_GGUF_Q8_0,2,4096,8192,0);
    lie_gguf_tensor b=a;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,false)==
        GLM53_BATCH_PAIR_Q8_DENSE);
    b.ne[1]=4096;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,false)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
    b=a;b.type=GLM53_GGUF_Q2_K;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,false)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
    b=a;b.rank=3;b.ne[2]=288;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,false)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
    a.rank=3;a.ne[2]=288;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,true)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
    b.ne[2]=287;
    CHECK(lie_glm53_batch_matrix_pair_route_make(&a,&b,true)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
    CHECK(lie_glm53_batch_matrix_pair_route_make(NULL,&b,true)==
        GLM53_BATCH_PAIR_QWEN_MMQ);
}
static void per_head_bindings(void) {
    lie_gguf_tensor t=tensor(GLM53_GGUF_Q8_0,3,256,512,64);
    lie_glm53_heads_binding binding={17,19};
    CHECK(lie_glm53_heads_binding_make(LIE_GLM53_ATTN_K_B,&t,&binding));
    CHECK(binding.k==256 && binding.m==512);
    t.ne[0]=512;t.ne[1]=256;
    CHECK(lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,&binding));
    CHECK(binding.k==512 && binding.m==256);
    t.type=GLM53_GGUF_Q4_K;
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,&binding));
    CHECK(binding.k==512 && binding.m==256);
    t.type=GLM53_GGUF_Q8_0;t.rank=2;
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,&binding));
    t.rank=3;t.ne[2]=63;
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,&binding));
    t.ne[2]=64;t.ne[1]=257;
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,&binding));
    t.ne[1]=256;
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_FFN_GATE,&t,&binding));
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,NULL,&binding));
    CHECK(!lie_glm53_heads_binding_make(LIE_GLM53_ATTN_V_B,&t,NULL));
}
static void compact_expert_bindings(void) {
    lie_gguf_tensor up=tensor(GLM53_GGUF_IQ2_XXS,3,4096,2048,288);
    lie_gguf_tensor down=tensor(GLM53_GGUF_Q2_K,3,2048,4096,288);
    CHECK(lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_GATE_EXPS,&up));
    CHECK(lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_UP_EXPS,&up));
    CHECK(lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_DOWN_EXPS,&down));
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_GATE_EXPS,&down));
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_DOWN_EXPS,&up));
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_GATE_EXPS,NULL));
    up.ne[2]=287;
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_UP_EXPS,&up));
    up.ne[2]=288;up.ne[1]=2049;
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_UP_EXPS,&up));
    down.rank=2;
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_FFN_DOWN_EXPS,&down));
    CHECK(!lie_glm53_compact_expert_binding_matches(
        LIE_GLM53_ATTN_K_B,&down));
}
int main(void) {
    single_paths();paired_paths();kda_actual_types();
    kda_lowrank_group_actual_types();kda_prefill_host_route();specialized_decode();
    catalog_roles_and_phases();
    batched_prefill_routes();batched_prefill_pair_routes();per_head_bindings();
    compact_expert_bindings();
    printf("GLM matrix selection fixture: %u checks pass; no GPU or model forward\n",checks);
    return 0;
}
