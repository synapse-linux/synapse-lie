/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen_weights.h"
#include "lie/qwen_ple_pipeline.h"
#include <stdio.h>
typedef struct {lie_qwen_ple_pipeline *pipeline;lie_cuda_qwen_weight_load_control client;} text_pages;
static lie_status before(void *context,lie_cuda_qwen_weight_load_phase phase,uint32_t ordinal,lie_error *e) {
    text_pages *p=context;lie_status r=LIE_OK;
    if(p->client.before)r=p->client.before(p->client.context,phase,ordinal,e);
    if(r!=LIE_OK)return r;
    uint32_t ready;r=lie_qwen_ple_pipeline_startup_poll(p->pipeline,&ready,e);if(r!=LIE_OK)return r;
    return phase==LIE_QW_LOAD_PLE?lie_qwen_ple_pipeline_startup_start(p->pipeline,ordinal,e):LIE_OK;
}
lie_status lie_cuda_qwen_weights_load_text_tables(lie_cuda_qwen_weights *w,lie_qwen_ple_pipeline *p,
    const lie_cuda_qwen_weight_load_control *client,lie_error *e) {
    if(client && ((uintptr_t)client%_Alignof(lie_cuda_qwen_weight_load_control) ||
                  sizeof(*client)>UINTPTR_MAX-(uintptr_t)client || client->abi_version!=1 || client->struct_bytes!=sizeof(*client))) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid complete-table text loading control");return LIE_INVALID;
    }
    lie_status r=lie_qwen_ple_pipeline_startup_bind(p,lie_cuda_qwen_weights_catalogue(w),e);if(r!=LIE_OK)return r;
    text_pages pages={.pipeline=p};if(client)pages.client=*client;
    lie_cuda_qwen_weight_load_control control={1,sizeof(control),&pages,before};
    r=lie_cuda_qwen_weights_load_text(w,&control,e);
    lie_error cleanup={0};lie_status sealed=lie_qwen_ple_pipeline_startup_seal(p,r==LIE_OK,&cleanup);
    if(r!=LIE_OK)return r;if(sealed!=LIE_OK && e)*e=cleanup;return sealed;
}
