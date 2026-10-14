/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_state.h"
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status state_config(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen_state_options *options,lie_qwen_mlx_config *config,
    lie_error *e) {
    if(!model || !options || !config)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp state adapter input");
    const lie_qwen4exp_config *facts=lie_qwen4exp_gguf_config(model);
    if(!facts || !options->capacity || options->capacity>facts->context_length)
        return fail(e,LIE_INVALID,"Qwen4Exp state capacity exceeds model context");
    return lie_qwen4exp_state_config(model,config,e);
}

lie_status lie_cuda_qwen4exp_state_plan(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen_state_options *options,uint32_t reserve,
    lie_cuda_qwen_state_sizes *out,lie_error *e) {
    lie_qwen_mlx_config config;
    lie_status status=state_config(model,options,&config,e);
    if(status!=LIE_OK)return status;
    return lie_cuda_qwen_state_plan_dynamic_reserved(&config,options,reserve,out,e);
}

lie_status lie_cuda_qwen4exp_state_create(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen_state_options *options,uint32_t reserve,
    lie_cuda_qwen_state **out,lie_error *e) {
    lie_qwen_mlx_config config;
    lie_status status=state_config(model,options,&config,e);
    if(status!=LIE_OK)return status;
    return lie_cuda_qwen_state_create_dynamic_reserved(&config,options,reserve,out,e);
}

lie_status lie_cuda_qwen4exp_state_create_shared(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen_state_options *options,uint32_t reserve,
    lie_cuda_memory *memory,lie_cuda_qwen_state **out,lie_error *e) {
    lie_qwen_mlx_config config;
    lie_status status=state_config(model,options,&config,e);
    if(status!=LIE_OK)return status;
    return lie_cuda_qwen_state_create_dynamic_shared_reserved(
        &config,options,reserve,memory,out,e);
}
