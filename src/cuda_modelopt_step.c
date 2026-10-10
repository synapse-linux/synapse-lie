/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::forward/stage/compute/commit at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE C17 owns admission, queue order and reactive progress. */
#include "lie/cuda_modelopt_step.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status ngram_ids(lie_qwen_ple_pipeline *pipeline,
    const lie_qwen_modelopt_text_weights *catalogue,const int64_t *history,
    const int32_t *tokens,uint32_t rows,uint64_t *ids,size_t capacity,
    uint32_t *count,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(catalogue);
    const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(catalogue,0);
    const lie_qwen_ple_weights *table=lie_qwen_ple_pipeline_table_binding(pipeline,0);
    if(!cfg || cfg->ple_count!=1 || !view || !table ||
       view->ngram!=lie_qwen_ple_weights_ngram(table) ||
       !history || !tokens || !rows || !ids || !count)
        return bad(e,"Invalid ModelOpt mapped n-gram request");
    lie_qwen_ngram_info ng;
    lie_status s=lie_qwen_ngram_get_info(view->ngram,&ng,e);if(s!=LIE_OK)return s;
    if(!ng.n || ng.n>LIE_QWEN_NGRAM_MAX || !ng.heads ||
       rows>UINT32_MAX/ng.heads || capacity<(size_t)rows*ng.heads)
        return bad(e,"ModelOpt n-gram rows exceed caller index storage");
    int32_t h[LIE_QWEN_NGRAM_MAX];
    for(uint32_t i=0;i<ng.n-1;++i) {
        if(history[i]<0 || history[i]>=ng.vocab)
            return bad(e,"ModelOpt n-gram history has an invalid token");
        h[i]=(int32_t)history[i];
    }
    s=lie_qwen_ngram_ids(view->ngram,h,tokens,rows,ids,capacity,e);
    if(s==LIE_OK)*count=rows*ng.heads;
    return s;
}
lie_status lie_cuda_modelopt_rows_gather(lie_qwen_ple_pipeline *pipeline,
    const lie_qwen_modelopt_text_weights *catalogue,const int64_t *history,
    const int32_t *tokens,uint32_t rows,uint64_t *ids,size_t capacity,
    lie_qwen_ple_pipeline_ticket *ticket,uint32_t *accepted,lie_error *e) {
    if(!ticket || !accepted)return bad(e,"Missing ModelOpt row-gather result");
    uint32_t count=0;
    lie_status s=ngram_ids(pipeline,catalogue,history,tokens,rows,ids,capacity,&count,e);
    return s==LIE_OK?lie_qwen_ple_pipeline_gather(pipeline,0,ids,count,ticket,accepted,e):s;
}
lie_status lie_cuda_modelopt_rows_prefetch(lie_qwen_ple_pipeline *pipeline,
    const lie_qwen_modelopt_text_weights *catalogue,const int64_t *history,
    const int32_t *tokens,uint32_t rows,uint64_t *ids,size_t capacity,
    uint32_t *accepted,lie_error *e) {
    if(!accepted)return bad(e,"Missing ModelOpt row-prefetch result");
    uint32_t count=0;
    lie_status s=ngram_ids(pipeline,catalogue,history,tokens,rows,ids,capacity,&count,e);
    return s==LIE_OK?lie_qwen_ple_pipeline_prefetch(pipeline,0,ids,count,accepted,e):s;
}
lie_status lie_cuda_modelopt_step_submit(const lie_cuda_modelopt_step_args *a,
    lie_cuda_modelopt_compute_args *out,uint32_t *ready,lie_error *e) {
    const lie_qwen_mlx_config *cfg=a?lie_qwen_modelopt_text_weights_config(a->catalogue):NULL;
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_STEP_ABI ||
       a->struct_bytes!=sizeof(*a) || !cfg || !a->weights ||
       !a->resources || !a->resources->buffers ||
       !a->resources->buffers->layout || !a->tokens ||
       !a->layers || !a->faults || !out || !ready ||
       a->fault_series>LIE_MODELOPT_FAULT_LAST ||
       (a->fault_series!=LIE_MODELOPT_FAULT_SINGLE &&
           (!a->resources->buffers->layout->options.prefill || a->graph ||
            a->commit.keep!=a->resources->rows)) ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->ple_count>1 || a->ple_count!=cfg->ple_count ||
       (a->graph && (a->resources->buffers->layout->options.prefill ||
                     a->commit.keep || a->kept)) ||
       (cfg->ple_count && (!a->tables || !a->ple)) ||
       a->commit.buffers!=a->resources->buffers ||
       a->commit.layout!=a->resources->state_layout ||
       a->commit.state!=a->resources->state ||
       a->commit.cur!=a->resources->cur ||
       !a->commit.position ||
       a->resources->position!=*a->commit.position ||
       a->commit.keep>a->resources->rows ||
       (a->kept && (!a->resources->buffers->layout->options.prefill ||
                    !a->commit.keep || a->kept->row>a->resources->rows ||
                    (a->kept->row<a->resources->rows &&
                     a->resources->cut_row!=a->kept->row))) ||
       (!a->commit.keep && a->resources->buffers->layout->options.prefill))
        return bad(e,"Invalid ModelOpt serial stage/compute/commit window");
    *ready=0;
    lie_cuda_modelopt_compute_args compute;
    lie_status s=a->graph?
        lie_cuda_modelopt_graph_bind(a->graph,a->catalogue,a->weights,
            a->resources,a->layers,a->layer_capacity,&compute,e):
        lie_cuda_modelopt_bind_serial_compute(a->catalogue,a->weights,
            a->resources,a->layers,a->layer_capacity,&compute,e);
    if(s!=LIE_OK)return s;
    if(a->kept) {
        s=lie_cuda_modelopt_kept_validate(&a->commit,&compute,a->kept,e);
        if(s!=LIE_OK)return s;
    }
    if(cfg->ple_count) {
        const lie_qwen_ple_weights *table=lie_qwen_ple_pipeline_table_binding(a->tables,0);
        lie_qwen_ngram_info ng;
        const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(a->catalogue,0);
        if(!table || !view || lie_qwen_ple_weights_ngram(table)!=view->ngram)
            return bad(e,"ModelOpt staged PLE table is not cold-bound");
        s=lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(table),&ng,e);
        if(s!=LIE_OK)return s;
        if(!ng.heads || a->resources->rows>UINT32_MAX/ng.heads ||
           !a->ple[0].ready || a->ple[0].cancelled ||
           a->ple[0].status!=LIE_OK)
            return bad(e,"ModelOpt PLE row result is not ready for staging");
    }
    s=lie_cuda_modelopt_stage_ready(a->resources->buffers,ready,e);
    if(s!=LIE_OK || !*ready)return s;
    *ready=0;
    /* This event also covers the previous pinned status-descriptor copy.
     * Only now may faults_prepare rewrite host_sources for the next chunk. */
    s=lie_cuda_modelopt_faults_prepare(&compute,a->faults,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_stage_tokens(a->resources->buffers,a->tokens,
        a->resources->rows,e);
    if(s!=LIE_OK)return s;
    if(cfg->ple_count) {
        const lie_qwen_ple_weights *table=lie_qwen_ple_pipeline_table_binding(a->tables,0);
        lie_qwen_ngram_info ng;
        s=lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(table),&ng,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_modelopt_stage_ple_rows(a->resources->buffers,table,a->ple,
            0,a->resources->rows*ng.heads,e);
        if(s!=LIE_OK)return s;
    }
    s=lie_cuda_status_collect_stage_enqueue(a->faults,
        a->fault_series==LIE_MODELOPT_FAULT_SINGLE ||
        a->fault_series==LIE_MODELOPT_FAULT_FIRST,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_stage_finish(a->resources->buffers,e);
    if(s!=LIE_OK)return s;
    s=a->graph?lie_cuda_modelopt_graph_forward(a->graph,a->catalogue,
        a->weights,a->resources,&compute,e):
        lie_cuda_modelopt_compute_enqueue(&compute,e);
    if(s!=LIE_OK)return s;
    if(a->kept && a->kept->row<a->resources->rows) {
        s=lie_cuda_modelopt_kept_interior_enqueue(&a->commit,&compute,a->kept,e);
        if(s!=LIE_OK)return s;
    }
    if(a->commit.keep) {
        lie_cuda_modelopt_commit_args commit=a->commit;
        commit.compute=&compute;
        s=lie_cuda_modelopt_serial_commit_enqueue(&commit,e);
        if(s!=LIE_OK)return s;
        if(a->kept && a->kept->row==a->resources->rows) {
            s=lie_cuda_modelopt_kept_boundary_enqueue(&commit,&compute,a->kept,e);
            if(s!=LIE_OK)return s;
        }
    }
    s=lie_cuda_status_collect_finish_enqueue(a->faults,
        a->fault_series==LIE_MODELOPT_FAULT_SINGLE ||
        a->fault_series==LIE_MODELOPT_FAULT_LAST,e);
    if(s!=LIE_OK)return s;
    *out=compute;*ready=1;
    return LIE_OK;
}
