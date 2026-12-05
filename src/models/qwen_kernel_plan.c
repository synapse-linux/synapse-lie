/* SPDX-License-Identifier: MIT */
#include "lie/qwen_matrix.h"
#include "lie/qwen_q8_planar.h"
#include <stdio.h>
#include <string.h>

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_BACKEND_FAILED;
}
static uint64_t word(uint64_t hash,uint32_t value) {
    for(unsigned i=0;i<4;++i){hash^=(uint8_t)(value>>(8*i));hash*=UINT64_C(1099511628211);}
    return hash;
}
static uint32_t policy(uint32_t type) {
    switch(type){
    case LIE_GGUF_Q8_0:return LIE_QWEN_POLICY_Q8;
    case LIE_GGUF_F32:return LIE_QWEN_POLICY_F32;
    case LIE_GGUF_F16:return LIE_QWEN_POLICY_F16;
    case LIE_GGUF_BF16:return LIE_QWEN_POLICY_BF16;
    default:return 0;
    }
}
static uint64_t routes(uint32_t type) {
    if(type==LIE_GGUF_Q8_0)return (UINT64_C(1)<<LIE_QWEN_DENSE_Q8_VEC)|
        (UINT64_C(1)<<LIE_QWEN_DENSE_Q8_F16)|(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_I8);
    uint64_t mask=UINT64_C(1)<<LIE_QWEN_DENSE_SMALL;
    return mask|(UINT64_C(1)<<(type==LIE_GGUF_F32?LIE_QWEN_DENSE_F32_BLAS:
        type==LIE_GGUF_F16?LIE_QWEN_DENSE_F16_BLASLT:LIE_QWEN_DENSE_BF16_BLASLT));
}
/* These role names are bound by the shared model owner, not supplied by clients.
 * The fused epilogue remains an F16 storage policy, with its own actual route. */
static bool hc_down_binding(const lie_kernel_plan_entry *entry,uint32_t type) {
    return entry->phase==0&&type==LIE_GGUF_F16&&entry->k==10240&&entry->m==320&&
        (!strcmp(entry->name,"hc.attn.down")||!strcmp(entry->name,"hc.ffn.down"));
}
static bool q8_input_binding(const lie_kernel_plan_entry *entry,uint32_t type) {
    return entry->phase==1&&entry->storage_type==LIE_GGUF_Q8_0&&
        type==LIE_GGUF_Q8_0&&entry->k==2560&&
        ((entry->m==16384&&!strcmp(entry->name,"ssm.input.stack"))||
         (entry->m==13312&&!strcmp(entry->name,"attn.qkv.stack")));
}
static bool q8_generic_cu_binding(const lie_kernel_plan_entry *entry,uint32_t type) {
    return entry->phase==1&&entry->storage_type==LIE_GGUF_Q8_0&&type==LIE_GGUF_Q8_0&&
        ((entry->k==2560&&entry->m==512&&!strcmp(entry->name,"indexer.q"))||
         (entry->k==2560&&entry->m==128&&!strcmp(entry->name,"indexer.k"))||
         (entry->k==640&&entry->m==2560&&!strcmp(entry->name,"shared.down")));
}
static bool router_fused_binding(const lie_kernel_plan_entry *entry,uint32_t type) {
    return entry->phase==1 && type==LIE_GGUF_F16 && entry->k==2560 && entry->m==513 &&
        !strcmp(entry->name,"router.stack");
}
static bool moe_q8_reuse_binding(const lie_kernel_plan_entry *entry,uint32_t type) {
    return entry->phase==1 && entry->storage_type==LIE_GGUF_Q8_0 &&
        type==LIE_GGUF_Q8_0 && entry->k==2560 && entry->m==640 &&
        !strcmp(entry->name,"shared.up");
}
void lie_qwen_matrix_observer_init(lie_qwen_matrix_observer *o,uint64_t half) {
    memset(o,0,sizeof(*o));lie_kernel_plan_info_init(&o->plan);
    snprintf(o->plan.provider,sizeof(o->plan.provider),"qwen-dense");o->max_half_cols=half;
}
lie_status lie_qwen_matrix_observer_bind(lie_qwen_matrix_observer *o,const char *role,
    uint32_t source_type,uint32_t type,uint32_t k,uint32_t m,uint16_t indices[2],lie_error *e) {
    if(!o||!role||!*role||strlen(role)>=LIE_KERNEL_PLAN_NAME_BYTES||!indices)
        return invalid(e,"Invalid Qwen matrix observer binding");
    const lie_qwen_dense_request probe={type,k,m,1,false,o->max_half_cols};
    lie_qwen_dense_route route;
    lie_status status=lie_qwen_dense_route_make(&probe,&route,e);
    if(status!=LIE_OK)return status;
    for(uint32_t i=0;i<o->plan.count;i+=2){const lie_kernel_plan_entry *entry=&o->plan.entries[i];
        if(entry->storage_type==source_type&&o->device_type[i]==type&&entry->k==k&&entry->m==m&&
           !strcmp(entry->name,role)){indices[0]=(uint16_t)i;indices[1]=(uint16_t)(i+1);return LIE_OK;}
    }
    if(o->plan.count>LIE_KERNEL_PLAN_MAX_ENTRIES-2)
        return invalid(e,"Qwen matrix observer catalog capacity exceeded");
    uint32_t role_id=UINT32_C(2166136261);
    for(const char *p=role;*p;++p){role_id^=(unsigned char)*p;role_id*=UINT32_C(16777619);}
    if(role_id==UINT32_MAX)--role_id;
    uint64_t hash=o->plan.supported?o->plan.fingerprint:UINT64_C(14695981039346656037);
    for(uint32_t phase=0;phase<2;++phase){uint32_t index=o->plan.count++;
        lie_kernel_plan_entry *entry=&o->plan.entries[index];
        *entry=(lie_kernel_plan_entry){.role=role_id,.phase=phase,.storage_type=source_type,
            .k=k,.m=m,.experts=1,.selected_variant=policy(type),.requested=true,.compiled=true};
        snprintf(entry->name,sizeof(entry->name),"%s",role);o->device_type[index]=type;o->allowed_routes[index]=routes(type);
        if(hc_down_binding(entry,type)&&o->max_half_cols>=k)
            o->allowed_routes[index]|=UINT64_C(1)<<LIE_QWEN_DENSE_HC_DOWN_SILU_HALF;
        if(q8_input_binding(entry,type))
            o->allowed_routes[index]|=(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_K_COOPERATIVE)|
                (UINT64_C(1)<<LIE_QWEN_DENSE_Q8_K_CU_MODE);
        const uint32_t facts[]={role_id,phase,source_type,type,k,m,entry->selected_variant};
        for(size_t f=0;f<sizeof(facts)/sizeof(*facts);++f)hash=word(hash,facts[f]);
        indices[phase]=(uint16_t)index;
    }
    o->plan.fingerprint=hash?hash:1;o->plan.supported=true;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_planar(lie_qwen_matrix_observer *o,
    const uint16_t indices[2],lie_error *e) {
    if(!o||o->failed||!indices||indices[0]%2||indices[1]!=indices[0]+1||indices[1]>=o->plan.count)
        return invalid(e,"Invalid planar vocabulary observer binding");
    for(uint32_t i=0;i<o->plan.count;++i)
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Planar vocabulary must be bound before dispatch");
    for(unsigned i=0;i<2;++i){
        const lie_kernel_plan_entry *entry=&o->plan.entries[indices[i]];
        lie_qwen_q8_planar_plan p;
        const lie_qwen_dense_request r={o->device_type[indices[i]],entry->k,entry->m,1,false,o->max_half_cols};
        if(strcmp(entry->name,"output")||entry->storage_type!=LIE_GGUF_Q8_0||
           !lie_qwen_q8_planar_plan_make(r.m,r.k,SIZE_MAX,&p)||
           !lie_qwen_q8_planar_vocabulary_eligible(&r,&p))
            return invalid(e,"Planar vocabulary disagrees with the bound output");
    }
    /* Index zero is semantic prefill, including its singleton output head.
     * The measured variant is selected only for ordinary decode. */
    const uint16_t index=indices[1];
    if(o->allowed_routes[index]&(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR))return LIE_OK;
    if(o->plan.entries[index].selected_variant==LIE_QWEN_POLICY_Q8_GREEDY)
        return invalid(e,"Planar vocabulary cannot replace an active raw binding");
    lie_kernel_plan_entry *entry=&o->plan.entries[index];
    entry->selected_variant=LIE_QWEN_POLICY_Q8_PLANAR;
    o->allowed_routes[index]|=UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR;
    o->plan.fingerprint=word(word(o->plan.fingerprint,index),entry->selected_variant);
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_greedy(lie_qwen_matrix_observer *o,
    uint16_t index,lie_error *e) {
    if(!o||o->failed||index>=o->plan.count)
        return invalid(e,"Invalid greedy vocabulary observer binding");
    const lie_kernel_plan_entry *bound=&o->plan.entries[index];
    if(bound->phase!=1||strcmp(bound->name,"output")||bound->storage_type!=LIE_GGUF_Q8_0||
       o->device_type[index]!=LIE_GGUF_Q8_0||bound->k!=2560||bound->m!=248320||
       (bound->selected_variant!=LIE_QWEN_POLICY_Q8_PLANAR&&bound->selected_variant!=LIE_QWEN_POLICY_Q8))
        return invalid(e,"Greedy vocabulary requires a bound original Q8_0 decode output");
    for(uint32_t i=0;i<o->plan.count;++i)
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Greedy vocabulary must be bound before dispatch");
    lie_kernel_plan_entry *entry=&o->plan.entries[index];
    entry->selected_variant=LIE_QWEN_POLICY_Q8_GREEDY;
    o->allowed_routes[index]|=UINT64_C(1)<<LIE_QWEN_DENSE_Q8_GREEDY;
    o->plan.fingerprint=word(word(o->plan.fingerprint,index),entry->selected_variant);
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_fused_router(lie_qwen_matrix_observer *o,lie_error *e) {
    if(!o||o->failed)return invalid(e,"Invalid fused router observer binding");
    unsigned count=0;
    for(uint32_t i=0;i<o->plan.count;++i) {
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Fused router must be bound before dispatch");
        count+=router_fused_binding(&o->plan.entries[i],o->device_type[i]);
    }
    if(!count)return invalid(e,"Fused router requires a bound F16 router stack");
    for(uint32_t i=0;i<o->plan.count;++i) {
        lie_kernel_plan_entry *entry=&o->plan.entries[i];
        if(!router_fused_binding(entry,o->device_type[i])||
           entry->selected_variant==LIE_QWEN_POLICY_F16_ROUTER_FUSED)continue;
        entry->selected_variant=LIE_QWEN_POLICY_F16_ROUTER_FUSED;
        o->allowed_routes[i]|=UINT64_C(1)<<LIE_QWEN_DENSE_F16_ROUTER_FUSED;
        o->plan.fingerprint=word(word(o->plan.fingerprint,i),entry->selected_variant);
    }
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_moe_q8_reuse(lie_qwen_matrix_observer *o,lie_error *e) {
    if(!o||o->failed)return invalid(e,"Invalid Q8_1 MoE reuse observer binding");
    unsigned count=0;
    for(uint32_t i=0;i<o->plan.count;++i) {
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Q8_1 MoE reuse must be bound before dispatch");
        count+=moe_q8_reuse_binding(&o->plan.entries[i],o->device_type[i]);
    }
    if(!count)return invalid(e,"Q8_1 MoE reuse requires a bound native Q8 shared up");
    for(uint32_t i=0;i<o->plan.count;++i) {
        lie_kernel_plan_entry *entry=&o->plan.entries[i];
        if(!moe_q8_reuse_binding(entry,o->device_type[i])||
           entry->selected_variant==LIE_QWEN_POLICY_Q8_MOE_REUSE)continue;
        entry->selected_variant=LIE_QWEN_POLICY_Q8_MOE_REUSE;
        o->allowed_routes[i]|=UINT64_C(1)<<LIE_QWEN_DENSE_Q8_MOE_REUSE;
        o->plan.fingerprint=word(word(o->plan.fingerprint,i),entry->selected_variant);
    }
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_generic_cu(lie_qwen_matrix_observer *o,lie_error *e) {
    if(!o||o->failed)return invalid(e,"Invalid generic Q8 CU observer binding");
    unsigned count=0;
    for(uint32_t i=0;i<o->plan.count;++i) {
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Generic Q8 CU must be bound before dispatch");
        count+=q8_generic_cu_binding(&o->plan.entries[i],o->device_type[i]);
    }
    if(!count) {
        if(e)snprintf(e->message,sizeof(e->message),"No eligible original Q8 CU model roles");
        return LIE_UNSUPPORTED;
    }
    for(uint32_t i=0;i<o->plan.count;++i) {
        lie_kernel_plan_entry *entry=&o->plan.entries[i];
        if(!q8_generic_cu_binding(entry,o->device_type[i])||
           entry->selected_variant==LIE_QWEN_POLICY_Q8_GENERIC_CU)continue;
        entry->selected_variant=LIE_QWEN_POLICY_Q8_GENERIC_CU;
        o->allowed_routes[i]|=UINT64_C(1)<<LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE;
        o->plan.fingerprint=word(word(o->plan.fingerprint,i),entry->selected_variant);
    }
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
lie_status lie_qwen_matrix_observer_bind_q8_weight_hint(lie_qwen_matrix_observer *o,lie_error *e) {
    if(!o||o->failed)return invalid(e,"Invalid Q8 weight-hint observer binding");
    unsigned count=0;
    for(uint32_t i=0;i<o->plan.count;++i) {
        if(o->plan.entries[i].dispatch_count)
            return invalid(e,"Q8 weight hints must be bound before dispatch");
        count+=q8_input_binding(&o->plan.entries[i],o->device_type[i]);
    }
    if(!count) {
        if(e)snprintf(e->message,sizeof(e->message),"No eligible original Q8 weight-hint roles");
        return LIE_UNSUPPORTED;
    }
    for(uint32_t i=0;i<o->plan.count;++i) {
        lie_kernel_plan_entry *entry=&o->plan.entries[i];
        if(!q8_input_binding(entry,o->device_type[i])||
           entry->selected_variant==LIE_QWEN_POLICY_Q8_WEIGHT_HINT)continue;
        entry->selected_variant=LIE_QWEN_POLICY_Q8_WEIGHT_HINT;
        o->allowed_routes[i]|=UINT64_C(1)<<LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT;
        o->plan.fingerprint=word(word(o->plan.fingerprint,i),entry->selected_variant);
    }
    if(!o->plan.fingerprint)o->plan.fingerprint=1;
    return LIE_OK;
}
void lie_qwen_matrix_observer_record(lie_qwen_matrix_observer *o,uint16_t index,
    const lie_qwen_dense_request *r,lie_qwen_dense_route route) {
    if(!o||o->failed)return;
    /* Selection already occurred once at the numerical boundary. Do not
     * repeat shape resolution, allocation or synchronization while observing. */
    if(!r||!r->rows||index>=o->plan.count||route<1||route>LIE_QWEN_DENSE_Q8_MOE_REUSE||
       !(o->allowed_routes[index]&(UINT64_C(1)<<route))){o->failed=true;return;}
    lie_kernel_plan_entry *entry=&o->plan.entries[index];
    if(r->storage_type!=o->device_type[index]||r->k!=entry->k||r->m!=entry->m||
       r->max_half_cols!=o->max_half_cols||entry->dispatch_count==UINT64_MAX){o->failed=true;return;}
    if(route==LIE_QWEN_DENSE_HC_DOWN_SILU_HALF&&
       (!hc_down_binding(entry,r->storage_type)||!r->prefill||r->rows!=2048)){
        o->failed=true;return;
    }
    if((route==LIE_QWEN_DENSE_Q8_K_COOPERATIVE||route==LIE_QWEN_DENSE_Q8_K_CU_MODE)&&
       (!q8_input_binding(entry,r->storage_type)||r->prefill||r->rows!=1)){
        o->failed=true;return;
    }
    if(route==LIE_QWEN_DENSE_Q8_GENERIC_CU_MODE&&
       (entry->selected_variant!=LIE_QWEN_POLICY_Q8_GENERIC_CU||
        !q8_generic_cu_binding(entry,r->storage_type)||r->prefill||r->rows!=1)){
        o->failed=true;return;
    }
    if(route==LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT&&
       (entry->selected_variant!=LIE_QWEN_POLICY_Q8_WEIGHT_HINT||
        !q8_input_binding(entry,r->storage_type)||r->prefill||r->rows!=1)){
        o->failed=true;return;
    }
    if(route==LIE_QWEN_DENSE_F16_ROUTER_FUSED&&
       (entry->selected_variant!=LIE_QWEN_POLICY_F16_ROUTER_FUSED||
        !router_fused_binding(entry,r->storage_type)||r->prefill||r->rows!=1)) {
        o->failed=true;return;
    }
    if(route==LIE_QWEN_DENSE_Q8_MOE_REUSE&&
       (entry->selected_variant!=LIE_QWEN_POLICY_Q8_MOE_REUSE||
        !moe_q8_reuse_binding(entry,r->storage_type)||r->prefill||r->rows!=1)) {
        o->failed=true;return;
    }
    const bool singleton=r->rows==1&&!r->prefill;
    const bool planar=singleton&&(o->allowed_routes[index]&(UINT64_C(1)<<LIE_QWEN_DENSE_Q8_PLANAR));
    if(route==LIE_QWEN_DENSE_Q8_GREEDY) {
        if(!singleton||entry->selected_variant!=LIE_QWEN_POLICY_Q8_GREEDY){o->failed=true;return;}
    }else if((route==LIE_QWEN_DENSE_Q8_PLANAR)!=planar){o->failed=true;return;}
    ++entry->dispatch_count;entry->observed_route_mask|=UINT64_C(1)<<route;
}
lie_status lie_qwen_matrix_observer_snapshot(const lie_qwen_matrix_observer *o,
    lie_kernel_plan_info *out,lie_error *e) {
    if(!o||!out||out->abi_version!=LIE_KERNEL_PLAN_ABI||out->struct_bytes!=sizeof(*out))
        return invalid(e,"Invalid Qwen matrix observer snapshot");
    if(o->failed)return invalid(e,"Qwen reached matrix launcher disagrees with admitted catalog");
    *out=o->plan;return LIE_OK;
}
