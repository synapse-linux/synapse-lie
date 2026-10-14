/* SPDX-License-Identifier: MIT */
/* Reactive C17 control for the pinned ModelOpt serial stage/compute/commit. */
#include "lie/cuda_modelopt_flow.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_cuda_modelopt_flow {
    pthread_t owner;
    int device;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_completion *completion;
    lie_cuda_modelopt_step_args step;
    lie_cuda_modelopt_compute_args compute;
    lie_qwen_ple_pipeline_ticket row_ticket;
    lie_qwen_ple_pipeline_result row_result;
    lie_cuda_completion_ticket gpu_ticket;
    lie_cuda_modelopt_flow_phase phase;
    uint32_t row_held,output_held,gpu_armed,failed,queued_count;
    void *queued_stream;
    uint64_t submissions,completed;
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status check(lie_cuda_modelopt_flow *r,uint32_t allow_failed,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Missing ModelOpt flow");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt flow belongs to another thread");
    int device;
    cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess) {
        r->failed=1;r->phase=LIE_MODELOPT_FLOW_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt flow CUDA device");
    }
    if(device!=r->device)return fail(e,LIE_WRONG_OWNER,"ModelOpt flow belongs to another CUDA device");
    if(!allow_failed && r->failed)return fail(e,LIE_BACKEND_FAILED,"ModelOpt flow is poisoned");
    return LIE_OK;
}
static lie_status poison(lie_cuda_modelopt_flow *r,lie_status status) {
    r->failed=1;r->phase=LIE_MODELOPT_FLOW_FAILED;return status;
}
lie_status lie_cuda_modelopt_flow_create(lie_qwen_ple_pipeline *tables,
    lie_cuda_completion *completion,lie_cuda_modelopt_flow **out,lie_error *e) {
    if(!completion || !out || *out)
        return fail(e,LIE_INVALID,"Invalid ModelOpt flow dependencies or destination");
    int device;
    cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot inspect ModelOpt flow CUDA device");
    lie_cuda_modelopt_flow *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt flow");
    r->owner=pthread_self();r->device=device;r->tables=tables;
    r->completion=completion;r->phase=LIE_MODELOPT_FLOW_IDLE;
    *out=r;return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_start(lie_cuda_modelopt_flow *r,
    const lie_cuda_modelopt_step_args *step,uint64_t *ids,size_t capacity,
    uint32_t *accepted,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!step || !accepted || r->phase!=LIE_MODELOPT_FLOW_IDLE ||
       step->abi_version!=LIE_CUDA_MODELOPT_STEP_ABI ||
       step->struct_bytes!=sizeof(*step) || !step->catalogue ||
       !step->resources || !step->resources->buffers ||
       !step->tokens || !step->faults || step->tables!=r->tables)
        return fail(e,LIE_INVALID,"Invalid ModelOpt flow window or current phase");
    *accepted=0;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(step->catalogue);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->ple_count>1 || step->ple_count!=cfg->ple_count ||
       (r->queued_count && step->fault_series!=LIE_MODELOPT_FAULT_MIDDLE &&
           step->fault_series!=LIE_MODELOPT_FAULT_LAST) ||
       (!r->queued_count && (step->fault_series==LIE_MODELOPT_FAULT_MIDDLE ||
           step->fault_series==LIE_MODELOPT_FAULT_LAST)) ||
       !step->resources->buffers->layout ||
       (!step->commit.keep && step->resources->buffers->layout->options.prefill) ||
       (cfg->ple_count && (!r->tables || !ids)))
        return fail(e,LIE_INVALID,"ModelOpt flow table shape differs from catalogue");
    void *stream=NULL;
    s=lie_cuda_completion_stream(r->completion,&stream,e);if(s!=LIE_OK)return s;
    lie_cuda_completion_state cs;
    s=lie_cuda_completion_snapshot(r->completion,&cs,e);if(s!=LIE_OK)return s;
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE ||
       stream!=step->resources->buffers->stream ||
       stream!=step->faults->stream ||
       (r->queued_count && stream!=r->queued_stream))
        return fail(e,LIE_INVALID,"ModelOpt flow requires the idle compute completion queue");
    if(cfg->ple_count) {
        s=lie_cuda_modelopt_rows_gather(r->tables,step->catalogue,
            step->commit.history,step->tokens,step->resources->rows,
            ids,capacity,&r->row_ticket,accepted,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!*accepted)return LIE_OK;
        r->row_held=1;r->phase=LIE_MODELOPT_FLOW_ROWS;
    } else {
        *accepted=1;r->phase=LIE_MODELOPT_FLOW_STAGE;
    }
    r->step=*step;
    r->step.ple=NULL;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_advance(lie_cuda_modelopt_flow *r,
    uint32_t *ready,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!ready || r->phase==LIE_MODELOPT_FLOW_IDLE)
        return fail(e,LIE_INVALID,"ModelOpt flow has no active window");
    *ready=0;
    if(r->phase==LIE_MODELOPT_FLOW_ROWS) {
        s=lie_qwen_ple_pipeline_observe(r->tables,r->row_ticket,&r->row_result,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!r->row_result.ready)return LIE_OK;
        if(r->row_result.cancelled || r->row_result.status!=LIE_OK)
            return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt n-gram row gather failed"));
        r->step.ple=&r->row_result;
        r->phase=LIE_MODELOPT_FLOW_STAGE;
    }
    if(r->phase==LIE_MODELOPT_FLOW_STAGE) {
        uint32_t submitted=0;
        s=lie_cuda_modelopt_step_submit(&r->step,&r->compute,&submitted,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!submitted)return LIE_OK;
        ++r->submissions;
        if(r->step.fault_series==LIE_MODELOPT_FAULT_FIRST ||
           r->step.fault_series==LIE_MODELOPT_FAULT_MIDDLE) {
            ++r->queued_count;
            r->queued_stream=r->step.resources->buffers->stream;
            r->phase=LIE_MODELOPT_FLOW_OUTPUT;
            *ready=1;
        } else {
            s=lie_cuda_completion_arm(r->completion,&r->gpu_ticket,e);
            if(s!=LIE_OK)return poison(r,s);
            r->gpu_armed=1;r->phase=LIE_MODELOPT_FLOW_GPU;
        }
        if(r->row_held) {
            s=lie_qwen_ple_pipeline_release(r->tables,r->row_ticket,e);
            if(s!=LIE_OK)return poison(r,s);
            r->row_held=0;
        }
        return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_FLOW_GPU) {
        uint32_t done=0;
        s=lie_cuda_completion_observe(r->completion,r->gpu_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_completion_retire(r->completion,r->gpu_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->gpu_armed=0;
        if(*r->step.faults->host_result)
            return poison(r,fail(e,LIE_BACKEND_FAILED,"ModelOpt GPU fault rejected the completed window"));
        r->completed+=(uint64_t)r->queued_count+1;
        r->queued_count=0;r->queued_stream=NULL;
        r->phase=LIE_MODELOPT_FLOW_OUTPUT;
        *ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_FLOW_COMMIT_GPU) {
        uint32_t done=0;
        s=lie_cuda_completion_observe(r->completion,r->gpu_ticket,&done,e);
        if(s!=LIE_OK)return poison(r,s);
        if(!done)return LIE_OK;
        s=lie_cuda_completion_retire(r->completion,r->gpu_ticket,e);
        if(s!=LIE_OK)return poison(r,s);
        r->gpu_armed=0;r->phase=LIE_MODELOPT_FLOW_IDLE;
        memset(&r->step,0,sizeof(r->step));memset(&r->compute,0,sizeof(r->compute));
        *ready=1;return LIE_OK;
    }
    if(r->phase==LIE_MODELOPT_FLOW_OUTPUT) {*ready=1;return LIE_OK;}
    return fail(e,LIE_INVALID,"ModelOpt flow has an invalid phase");
}
lie_status lie_cuda_modelopt_flow_output(lie_cuda_modelopt_flow *r,
    lie_cuda_modelopt_compute_args *out,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(!out || r->phase!=LIE_MODELOPT_FLOW_OUTPUT || r->output_held)
        return fail(e,LIE_INVALID,"ModelOpt completed output is absent or borrowed");
    *out=r->compute;r->output_held=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_output_retire(lie_cuda_modelopt_flow *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_FLOW_OUTPUT || !r->output_held)
        return fail(e,LIE_INVALID,"ModelOpt flow has no borrowed completed output");
    r->output_held=0;
    if(!r->step.commit.keep)r->phase=LIE_MODELOPT_FLOW_AWAIT_COMMIT;
    else {
        r->phase=LIE_MODELOPT_FLOW_IDLE;
        memset(&r->step,0,sizeof(r->step));memset(&r->compute,0,sizeof(r->compute));
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_commit(lie_cuda_modelopt_flow *r,
    uint32_t keep,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_FLOW_AWAIT_COMMIT || !r->step.resources ||
       !keep || keep>r->step.resources->rows)
        return fail(e,LIE_INVALID,"ModelOpt decode has no deferred prefix to commit");
    lie_cuda_modelopt_commit_args commit=r->step.commit;
    commit.compute=&r->compute;commit.keep=keep;
    s=lie_cuda_modelopt_serial_commit_validate(&commit,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_serial_commit_enqueue(&commit,e);
    if(s!=LIE_OK)return poison(r,s);
    s=lie_cuda_completion_arm(r->completion,&r->gpu_ticket,e);
    if(s!=LIE_OK)return poison(r,s);
    r->gpu_armed=1;r->phase=LIE_MODELOPT_FLOW_COMMIT_GPU;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_discard(lie_cuda_modelopt_flow *r,lie_error *e) {
    lie_status s=check(r,0,e);if(s!=LIE_OK)return s;
    if(r->phase!=LIE_MODELOPT_FLOW_AWAIT_COMMIT)
        return fail(e,LIE_INVALID,"ModelOpt decode has no deferred candidate to discard");
    r->phase=LIE_MODELOPT_FLOW_IDLE;
    memset(&r->step,0,sizeof(r->step));memset(&r->compute,0,sizeof(r->compute));
    return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_snapshot(lie_cuda_modelopt_flow *r,
    lie_cuda_modelopt_flow_state *out,lie_error *e) {
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt flow state destination");
    *out=(lie_cuda_modelopt_flow_state){r->phase,r->row_held,r->output_held,
        r->failed,r->submissions,r->completed};return LIE_OK;
}
lie_status lie_cuda_modelopt_flow_close(lie_cuda_modelopt_flow **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt flow close destination");
    lie_cuda_modelopt_flow *r=*out;if(!r)return LIE_OK;
    lie_status s=check(r,1,e);if(s!=LIE_OK)return s;
    if(r->output_held)return fail(e,LIE_INVALID,"ModelOpt output borrower must retire before close");
    if(r->phase==LIE_MODELOPT_FLOW_AWAIT_COMMIT)
        return fail(e,LIE_INVALID,"ModelOpt deferred decode must commit or discard before close");
    if(r->gpu_armed) {
        lie_cuda_completion_state state;
        s=lie_cuda_completion_snapshot(r->completion,&state,e);if(s!=LIE_OK)return s;
        if(state.phase!=LIE_CUDA_COMPLETION_FAILED) {
            uint32_t done=0;
            s=lie_cuda_completion_observe(r->completion,r->gpu_ticket,&done,e);
            if(s!=LIE_OK)return s;
            if(!done)return fail(e,LIE_INVALID,"ModelOpt flow retains live GPU work");
            s=lie_cuda_completion_retire(r->completion,r->gpu_ticket,e);
            if(s!=LIE_OK)return s;
        } else r->failed=1;
        r->gpu_armed=0;
    }
    void *drain_stream=r->queued_count?r->queued_stream:
        r->failed && r->step.resources && r->step.resources->buffers?
            r->step.resources->buffers->stream:NULL;
    if(r->queued_count && !drain_stream)
        return fail(e,LIE_INVALID,"ModelOpt queued prompt lost its CUDA stream");
    if(drain_stream) {
        cudaError_t code=cudaStreamSynchronize((cudaStream_t)drain_stream);
        if(code!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"ModelOpt failed queue did not drain");
        r->queued_count=0;r->queued_stream=NULL;
    }
    if(r->row_held) {
        if(!r->row_result.ready) {
            s=lie_qwen_ple_pipeline_cancel(r->tables,r->row_ticket,e);
            if(s!=LIE_OK)return s;
            lie_qwen_ple_pipeline_result result;
            s=lie_qwen_ple_pipeline_observe(r->tables,r->row_ticket,&result,e);
            if(s!=LIE_OK)return s;
            if(!result.ready)
                return fail(e,LIE_INVALID,"ModelOpt flow retains a cancelled n-gram gather");
        }
        s=lie_qwen_ple_pipeline_release(r->tables,r->row_ticket,e);
        if(s!=LIE_OK)return s;
        r->row_held=0;
    }
    free(r);*out=NULL;return LIE_OK;
}
