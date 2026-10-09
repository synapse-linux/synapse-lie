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
lie_status lie_cuda_modelopt_step_submit(const lie_cuda_modelopt_step_args *a,
    lie_cuda_modelopt_compute_args *out,uint32_t *ready,lie_error *e) {
    const lie_qwen_mlx_config *cfg=a?lie_qwen_modelopt_text_weights_config(a->catalogue):NULL;
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_STEP_ABI ||
       a->struct_bytes!=sizeof(*a) || !cfg || !a->weights ||
       !a->resources || !a->resources->buffers || !a->tokens ||
       !a->layers || !out || !ready ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->ple_count>1 || a->ple_count!=cfg->ple_count ||
       (cfg->ple_count && (!a->tables || !a->ple)) ||
       a->commit.buffers!=a->resources->buffers ||
       a->commit.layout!=a->resources->state_layout ||
       a->commit.state!=a->resources->state ||
       a->commit.keep>a->resources->rows)
        return bad(e,"Invalid ModelOpt serial stage/compute/commit window");
    *ready=0;
    lie_cuda_modelopt_compute_args compute;
    lie_status s=lie_cuda_modelopt_bind_serial_compute(a->catalogue,a->weights,
        a->resources,a->layers,a->layer_capacity,&compute,e);
    if(s!=LIE_OK)return s;
    if(cfg->ple_count) {
        const lie_qwen_ple_weights *table=lie_qwen_ple_pipeline_table_binding(a->tables,0);
        lie_qwen_ngram_info ng;
        if(!table)return bad(e,"ModelOpt staged PLE table is not cold-bound");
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
    s=lie_cuda_modelopt_stage_finish(a->resources->buffers,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_compute_enqueue(&compute,e);
    if(s!=LIE_OK)return s;
    lie_cuda_modelopt_commit_args commit=a->commit;
    commit.compute=&compute;
    s=lie_cuda_modelopt_serial_commit_enqueue(&commit,e);
    if(s!=LIE_OK)return s;
    *out=compute;*ready=1;
    return LIE_OK;
}
