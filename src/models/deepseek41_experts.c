/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_experts.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static lie_status operand_error(lie_error *error,const char *message){
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return LIE_INVALID;
}

static lie_status route_error(lie_error *error,lie_status status,const char *message){
    if(error)snprintf(error->message,sizeof(error->message),"%s",message);
    return status;
}

lie_status lie_deepseek41_route_keys(const lie_deepseek41_config *config,
        uint32_t layer,const uint32_t *expert_ids,size_t expert_count,
        uint32_t *out_keys,size_t capacity,lie_error *error){
    enum { ROUTED_EXPERTS=384u, ROUTE_COUNT=6u };
    if(error)error->message[0]=0;
    if(!config||!expert_ids||!out_keys||
       config->abi_version!=LIE_DEEPSEEK41_CONFIG_ABI||
       config->struct_bytes!=sizeof(*config))
        return route_error(error,LIE_INVALID,"Invalid DeepSeek V4.1 route-key arguments");
    if(config->layers!=LIE_DEEPSEEK41_LAYERS||config->experts!=ROUTED_EXPERTS||
       config->experts_per_token!=ROUTE_COUNT)
        return route_error(error,LIE_UNSUPPORTED,"DeepSeek V4.1 route-key geometry is unsupported");
    if(layer>=config->layers||expert_count!=ROUTE_COUNT)
        return route_error(error,LIE_INVALID,"Invalid DeepSeek V4.1 routed layer or top-k count");
    if(capacity<ROUTE_COUNT)
        return route_error(error,LIE_BUFFER_SMALL,"DeepSeek V4.1 route-key output capacity is too small");
    uint32_t candidate[ROUTE_COUNT];
    for(uint32_t slot=0;slot<ROUTE_COUNT;++slot){
        const uint32_t expert=expert_ids[slot];
        if(expert>=config->experts)
            return route_error(error,LIE_INVALID,"DeepSeek V4.1 router returned an out-of-range expert");
        for(uint32_t prior=0;prior<slot;++prior)
            if(expert_ids[prior]==expert)
                return route_error(error,LIE_INVALID,"DeepSeek V4.1 router returned a duplicate top-k expert");
        const uint64_t key=(uint64_t)layer*config->experts+expert;
        if(key>UINT32_MAX)
            return route_error(error,LIE_RESOURCE_LIMIT,"DeepSeek V4.1 dense expert key overflows");
        candidate[slot]=(uint32_t)key;
    }
    memcpy(out_keys,candidate,sizeof(candidate));
    return LIE_OK;
}

lie_status lie_deepseek41_expert_operand_project(
        const lie_deepseek41_gguf_catalog *catalog,uint64_t model_domain,
        uint32_t key,const lie_expert_view *view,uint32_t route,
        const uint64_t arena_bytes[LIE_DEEPSEEK41_EXPERT_PARTS],
        lie_deepseek41_expert_operand *out,lie_error *error){
    if(error)error->message[0]=0;
    if(!catalog||!model_domain||!view||!arena_bytes||!out||
       view->model_domain!=model_domain||view->part_count!=LIE_DEEPSEEK41_EXPERT_PARTS||
       !view->slots||route>=view->count)
        return operand_error(error,"Invalid core-ready DeepSeek V4.1 expert view");
    lie_deepseek41_expert_operand_plan plan;
    lie_status status=lie_deepseek41_expert_plan(catalog,key,&plan,error);
    if(status!=LIE_OK)return status;
    lie_deepseek41_expert_operand operand={.layer=plan.layer,.expert=plan.expert,
        .slot=view->slots[route]};
    for(uint32_t part=0;part<LIE_DEEPSEEK41_EXPERT_PARTS;++part){
        const uint64_t bytes=plan.part[part].bytes,stride=view->stride[part];
        const uintptr_t base=(uintptr_t)view->parts[part];
        const uint64_t slot=operand.slot;
        if(!base||stride<bytes||(stride&&slot>UINT64_MAX/stride))
            return operand_error(error,"Invalid DeepSeek V4.1 expert cache plane geometry");
        const uint64_t offset=slot*stride;
        if(offset>arena_bytes[part]||bytes>arena_bytes[part]-offset||
           offset>UINTPTR_MAX||offset>UINTPTR_MAX-base)
            return operand_error(error,"DeepSeek V4.1 expert plane exceeds its actual allocation");
        const uintptr_t address=base+(uintptr_t)offset;
        if(bytes>UINTPTR_MAX-address)
            return operand_error(error,"DeepSeek V4.1 expert pointer range overflows");
        operand.part[part]=(const void *)address;
        operand.format[part]=plan.part[part];
    }
    *out=operand;
    return LIE_OK;
}
