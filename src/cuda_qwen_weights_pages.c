/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen_weights.h"
#include "lie/qwen_ple_pipeline.h"
#include <stdio.h>
typedef struct {lie_qwen_ple_pipeline *pipeline;lie_cuda_qwen_weight_load_control client;} text_pages;
lie_status lie_cuda_qwen_weights_reader_plan(const lie_qwen_model_weights *host,lie_cuda_qwen_weight_reader_sizes *out,lie_error *e) {
    if(!host || !out) {if(e)snprintf(e->message,sizeof(e->message),"Missing original weight reader plan destination");return LIE_INVALID;}
    lie_qwen_io_weight_layout io;lie_status r=lie_qwen_io_weights_layout(lie_qwen_model_weights_io(host),&io,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_weight_reader_sizes p={0};r=lie_direct_reader_plan(&p.reader,e);if(r!=LIE_OK)return r;
    p.fallback_bytes=io.embedding_raw.words_bytes;
    if(p.fallback_bytes>UINT64_MAX-p.reader.total_bytes)return LIE_RESOURCE_LIMIT;
    p.total_bytes=p.reader.total_bytes+p.fallback_bytes;*out=p;return LIE_OK;
}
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
        if(e)snprintf(e->message,sizeof(e->message),"Invalid complete-table text loading control");
        return LIE_INVALID;
    }
    lie_status r=lie_qwen_ple_pipeline_startup_bind(p,lie_cuda_qwen_weights_catalogue(w),e);if(r!=LIE_OK)return r;
    text_pages pages={.pipeline=p};if(client)pages.client=*client;
    lie_cuda_qwen_weight_load_control control={1,sizeof(control),&pages,before};
    lie_cuda_qwen_weight_reader_sizes plan;r=lie_cuda_qwen_weights_reader_plan(lie_cuda_qwen_weights_catalogue(w),&plan,e);
    if(r==LIE_OK)r=lie_cuda_qwen_weights_load_text_direct(w,&control,plan.total_bytes,e);
    lie_error cleanup={0};lie_status sealed=lie_qwen_ple_pipeline_startup_seal(p,r==LIE_OK,&cleanup);
    if(r!=LIE_OK)return r;
    if(sealed!=LIE_OK && e)*e=cleanup;
    return sealed;
}
