/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/forward.py::cut_snapshot and State.snapshot at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained. */
#include "lie/cuda_modelopt_kept.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status copy(void *stream,lie_cuda_span dst,lie_cuda_span src,
    uint64_t bytes,lie_error *e) {
    if(!bytes)return LIE_OK;
    if(!dst.data || !src.data || bytes>dst.bytes || bytes>src.bytes ||
       bytes>SIZE_MAX)
        return fail(e,LIE_INVALID,"ModelOpt kept State copy exceeds a retained span");
    cudaError_t code=cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,
        cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
    if(code!=cudaSuccess) {
        if(e)snprintf(e->message,sizeof(e->message),
            "ModelOpt kept State CUDA copy failed: %s",cudaGetErrorString(code));
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
static int overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!x || !y || !a.bytes || !b.bytes)return 0;
    return x<=y?y-x<a.bytes:x-y<b.bytes;
}
static lie_status base(const lie_cuda_modelopt_commit_args *commit,
    const lie_cuda_modelopt_compute_args *compute,
    const lie_cuda_modelopt_kept_point *point,lie_error *e) {
    const lie_qwen_mlx_config *cfg=compute?
        lie_qwen_modelopt_text_weights_config(compute->catalogue):NULL;
    if(!commit || !compute || !point || !cfg ||
       point->abi_version!=LIE_CUDA_MODELOPT_KEPT_ABI ||
       point->struct_bytes!=sizeof(*point) || !commit->layout ||
       !commit->state || !commit->buffers || !commit->buffers->layout ||
       !commit->buffers->layout->options.prefill ||
       !commit->buffers->stream || !commit->cur || !commit->position ||
       !point->row || point->row>compute->rows ||
       point->history_rows!=commit->layout->history_rows ||
       point->history_capacity<point->history_rows ||
       (point->history_rows && (!point->history || !commit->history || !commit->tokens)) ||
       point->recurrent.bytes<commit->state->rec.bytes/2 ||
       point->convolution.bytes<commit->state->conv.bytes ||
       point->ple_tail.bytes<commit->state->ple_tail.bytes ||
       (commit->state->rec.bytes && !point->recurrent.data) ||
       (commit->state->conv.bytes && !point->convolution.data) ||
       (commit->state->ple_tail.bytes && !point->ple_tail.data))
        return fail(e,LIE_INVALID,"Invalid ModelOpt kept State snapshot payload");
    lie_cuda_span kept[]={
        {point->recurrent.data,commit->state->rec.bytes/2},
        {point->convolution.data,commit->state->conv.bytes},
        {point->ple_tail.data,commit->state->ple_tail.bytes}};
    lie_cuda_span state[]={commit->state->rec,commit->state->conv,
        commit->state->ple_tail};
    for(unsigned i=0;i<3;++i) {
        for(unsigned j=0;j<i;++j)if(overlap(kept[i],kept[j]))
            return fail(e,LIE_INVALID,"ModelOpt kept State tensors overlap");
        for(unsigned j=0;j<3;++j)if(overlap(kept[i],state[j]))
            return fail(e,LIE_INVALID,"ModelOpt kept snapshot aliases live State");
    }
    if(point->history_rows && point->history==commit->history)
        return fail(e,LIE_INVALID,"ModelOpt kept HOST history aliases live State");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_kept_validate(
    const lie_cuda_modelopt_commit_args *commit,
    const lie_cuda_modelopt_compute_args *compute,
    const lie_cuda_modelopt_kept_point *point,lie_error *e) {
    lie_status s=base(commit,compute,point,e);if(s!=LIE_OK)return s;
    uint32_t linear=commit->layout->linear_layers;
    if(point->row<compute->rows) {
        if(!linear || commit->state->rec.bytes%((uint64_t)2*linear) ||
           commit->state->conv.bytes%linear)
            return fail(e,LIE_INVALID,"ModelOpt interior Cut has invalid State geometry");
        uint64_t rec=commit->state->rec.bytes/(2*linear);
        uint64_t conv=commit->state->conv.bytes/linear;
        for(uint32_t i=0;i<compute->layer_count;++i) {
            const lie_cuda_modelopt_layer_args *layer=compute->layer+i;
            if(layer->weights->kind!=LIE_QWEN_LINEAR)continue;
            uint32_t li=commit->layout->linear_index[i];
            if(li>=linear || layer->gdn.cut.row!=point->row ||
               layer->gdn.cut.recurrent.data!=(char*)point->recurrent.data+(uint64_t)li*rec ||
               layer->gdn.cut.convolution.data!=(char*)point->convolution.data+(uint64_t)li*conv)
                return fail(e,LIE_INVALID,"ModelOpt interior Cut is not bound to retained State");
        }
        if(point->history_rows) {
            const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(compute->catalogue);
            if(!cfg->hc_streams || cfg->hidden>UINT32_MAX/cfg->hc_streams ||
               !cfg->ngram_size || cfg->ple_kernel<2 ||
               cfg->ngram_size>UINT32_MAX/(cfg->ple_kernel-1))
                return fail(e,LIE_INVALID,"ModelOpt kept PLE shift geometry overflows");
            uint32_t channels=cfg->hidden*cfg->hc_streams;
            lie_cuda_window_shift_serial_args shift={
                .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,.struct_bytes=sizeof(shift),
                .layers=1,.rows=point->row,.max_rows=point->row,.keep=point->row,
                .channels=channels,.taps=(cfg->ple_kernel-1)*cfg->ngram_size,
                .row_stride=channels,.layer_stride=(uint64_t)point->row*channels,
                .launch=commit->shift_launch,.stream=commit->buffers->stream,
                .old=point->ple_tail,
                .new_rows=commit->buffers->tensors[LIE_QWB_PLE_NROW]};
            lie_cuda_window_shift_sizes sizes;
            s=lie_cuda_window_shift_serial_validate(&shift,&sizes,e);
            if(s!=LIE_OK)return s;
        }
    } else for(uint32_t i=0;i<compute->layer_count;++i)
        if(compute->layer[i].weights->kind==LIE_QWEN_LINEAR &&
           compute->layer[i].gdn.cut.row)
            return fail(e,LIE_INVALID,"ModelOpt boundary snapshot unexpectedly splits GDN");
    if(point->row==compute->rows && linear) {
        uint32_t bank=commit->cur[0];
        if(bank>1)return fail(e,LIE_INVALID,"ModelOpt boundary recurrent bank is invalid");
        for(uint32_t i=1;i<linear;++i)
            if(commit->cur[i]!=bank)
                return fail(e,LIE_INVALID,"ModelOpt boundary recurrent layers are out of step");
    }
    return LIE_OK;
}
static void history(const lie_cuda_modelopt_commit_args *commit,
    lie_cuda_modelopt_kept_point *point,uint32_t rows) {
    uint32_t n=point->history_rows;
    for(uint32_t j=0;j<n;++j) {
        int64_t at=(int64_t)rows-(int64_t)n+j;
        point->history[j]=at>=0?commit->tokens[at]:commit->history[n+at];
    }
}
lie_status lie_cuda_modelopt_kept_interior_enqueue(
    const lie_cuda_modelopt_commit_args *commit,
    const lie_cuda_modelopt_compute_args *compute,
    lie_cuda_modelopt_kept_point *point,lie_error *e) {
    lie_status s=lie_cuda_modelopt_kept_validate(commit,compute,point,e);
    if(s!=LIE_OK)return s;
    if(point->row>=compute->rows)
        return fail(e,LIE_INVALID,"ModelOpt kept Cut must lie inside the prompt chunk");
    uint32_t old=*commit->position;
    if(point->row>UINT32_MAX-old)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt kept point position overflows");
    s=copy(commit->buffers->stream,point->ple_tail,commit->state->ple_tail,
        commit->state->ple_tail.bytes,e);if(s!=LIE_OK)return s;
    if(point->history_rows) {
        const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(compute->catalogue);
        uint32_t channels=cfg->hidden*cfg->hc_streams;
        lie_cuda_window_shift_serial_args shift={
            .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,.struct_bytes=sizeof(shift),
            .layers=1,.rows=point->row,.max_rows=point->row,.keep=point->row,
            .channels=channels,.taps=(cfg->ple_kernel-1)*cfg->ngram_size,
            .row_stride=channels,.layer_stride=(uint64_t)point->row*channels,
            .launch=commit->shift_launch,.stream=commit->buffers->stream,
            .old=point->ple_tail,
            .new_rows=commit->buffers->tensors[LIE_QWB_PLE_NROW]};
        s=lie_cuda_window_shift_serial_enqueue(&shift,e);if(s!=LIE_OK)return s;
        history(commit,point,point->row);
    }
    point->position=old+point->row;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_kept_boundary_enqueue(
    const lie_cuda_modelopt_commit_args *commit,
    const lie_cuda_modelopt_compute_args *compute,
    lie_cuda_modelopt_kept_point *point,lie_error *e) {
    lie_status s=lie_cuda_modelopt_kept_validate(commit,compute,point,e);
    if(s!=LIE_OK)return s;
    if(point->row!=compute->rows)
        return fail(e,LIE_INVALID,"ModelOpt kept boundary must end the prompt chunk");
    uint32_t linear=commit->layout->linear_layers;
    uint32_t bank=linear?commit->cur[0]:0;
    if(bank>1)return fail(e,LIE_INVALID,"ModelOpt kept recurrent bank is invalid");
    for(uint32_t i=1;i<linear;++i)
        if(commit->cur[i]!=bank)
            return fail(e,LIE_INVALID,"ModelOpt kept recurrent layers are out of step");
    uint64_t recurrent=commit->state->rec.bytes/2;
    lie_cuda_span selected={recurrent?
        (char*)commit->state->rec.data+(uint64_t)bank*recurrent:NULL,recurrent};
    s=copy(commit->buffers->stream,point->recurrent,selected,recurrent,e);
    if(s!=LIE_OK)return s;
    s=copy(commit->buffers->stream,point->convolution,commit->state->conv,
        commit->state->conv.bytes,e);if(s!=LIE_OK)return s;
    s=copy(commit->buffers->stream,point->ple_tail,commit->state->ple_tail,
        commit->state->ple_tail.bytes,e);if(s!=LIE_OK)return s;
    if(point->history_rows)
        memcpy(point->history,commit->history,(size_t)point->history_rows*8);
    point->position=*commit->position;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_kept_clone_enqueue(
    const lie_cuda_modelopt_kept_point *source,
    lie_cuda_modelopt_kept_point *destination,void *stream,lie_error *e) {
    if(!source || !destination || !stream || source==destination ||
       source->abi_version!=LIE_CUDA_MODELOPT_KEPT_ABI ||
       destination->abi_version!=LIE_CUDA_MODELOPT_KEPT_ABI ||
       source->struct_bytes!=sizeof(*source) ||
       destination->struct_bytes!=sizeof(*destination) ||
       !source->row || !source->position ||
       source->history_rows!=destination->history_rows ||
       source->history_capacity<source->history_rows ||
       destination->history_capacity<source->history_rows ||
       (source->history_rows && (!source->history || !destination->history ||
                                source->history==destination->history)))
        return fail(e,LIE_INVALID,"Invalid ModelOpt kept point clone descriptors");
    lie_cuda_span src[]={source->recurrent,source->convolution,
        source->ple_tail};
    lie_cuda_span dst[]={destination->recurrent,destination->convolution,
        destination->ple_tail};
    for(unsigned i=0;i<3;++i) {
        if(src[i].bytes>dst[i].bytes ||
           (src[i].bytes && (!src[i].data || !dst[i].data)))
            return fail(e,LIE_INVALID,"ModelOpt kept point clone exceeds destination");
        for(unsigned j=0;j<3;++j)if(overlap(dst[i],src[j]))
            return fail(e,LIE_INVALID,"ModelOpt kept point clone aliases its source");
        for(unsigned j=0;j<i;++j)if(overlap(dst[i],dst[j]))
            return fail(e,LIE_INVALID,"ModelOpt kept point clone destinations overlap");
    }
    for(unsigned i=0;i<3;++i) {
        lie_status s=copy(stream,dst[i],src[i],src[i].bytes,e);
        if(s!=LIE_OK)return s;
    }
    if(source->history_rows)
        memcpy(destination->history,source->history,
            (size_t)source->history_rows*sizeof(*source->history));
    destination->row=source->row;
    destination->position=source->position;
    return LIE_OK;
}
