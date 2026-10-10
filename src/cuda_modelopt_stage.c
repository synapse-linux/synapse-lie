/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::stage/stage_ple_rows at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained.
 * The C17 resource and reactive admission contracts are LIE-owned. */
#include "lie/cuda_modelopt_stage.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static lie_status cuda_result(cudaError_t code,lie_error *e) {
    return code==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static int window(const lie_cuda_qwen_buffers_view *b) {
    return b && b->layout && b->stream && b->staged_event &&
        b->layout->options.abi_version==LIE_CUDA_QWEN_BUFFERS_ABI &&
        b->layout->options.struct_bytes==sizeof(b->layout->options) &&
        b->layout->options.world==1;
}
lie_status lie_cuda_modelopt_stage_ready(const lie_cuda_qwen_buffers_view *b,
    uint32_t *ready,lie_error *e) {
    if(!window(b) || !ready)return fail(e,LIE_INVALID,"Invalid ModelOpt stage event");
    cudaError_t code=cudaEventQuery((cudaEvent_t)b->staged_event);
    if(code==cudaErrorNotReady) {*ready=0;return LIE_OK;}
    if(code!=cudaSuccess)return cuda_result(code,e);
    *ready=1;return LIE_OK;
}
lie_status lie_cuda_modelopt_stage_tokens(const lie_cuda_qwen_buffers_view *b,
    const int32_t *tokens,uint32_t rows,lie_error *e) {
    if(!window(b) || !tokens || !rows || rows>b->layout->options.rows)
        return fail(e,LIE_INVALID,"Invalid ModelOpt token staging window");
    uint32_t ready=0;
    lie_status s=lie_cuda_modelopt_stage_ready(b,&ready,e);
    if(s!=LIE_OK)return s;
    if(!ready)return fail(e,LIE_INVALID,"Previous ModelOpt pinned staging copy is still active");
    size_t bytes=(size_t)rows*sizeof(*tokens);
    lie_cuda_span host=b->tensors[LIE_QWB_IDS_HOST],device=b->tensors[LIE_QWB_IDS];
    if(!host.data || !device.data || host.bytes<bytes || device.bytes<bytes ||
       !b->layout->tensors[LIE_QWB_IDS_HOST].pinned)
        return fail(e,LIE_BUFFER_SMALL,"ModelOpt token staging storage is too small");
    memmove(host.data,tokens,bytes);
    return cuda_result(cudaMemcpyAsync(device.data,host.data,bytes,
        cudaMemcpyHostToDevice,(cudaStream_t)b->stream),e);
}
lie_status lie_cuda_modelopt_stage_ple_rows(const lie_cuda_qwen_buffers_view *b,
    const lie_qwen_ple_weights *table,const lie_qwen_ple_pipeline_result *result,
    uint32_t at,uint32_t count,lie_error *e) {
    if(!window(b) || !table || !result || !result->ready || result->cancelled ||
       result->status!=LIE_OK || !result->data || !count)
        return fail(e,LIE_INVALID,"Invalid ModelOpt n-gram row staging loan");
    uint32_t ready=0;
    lie_status s=lie_cuda_modelopt_stage_ready(b,&ready,e);
    if(s!=LIE_OK)return s;
    if(!ready)return fail(e,LIE_INVALID,"Previous ModelOpt pinned staging copy is still active");
    lie_qwen_ngram_info ng;
    s=lie_qwen_ngram_get_info(lie_qwen_ple_weights_ngram(table),&ng,e);
    if(s!=LIE_OK)return s;
    if(ng.head_dim!=b->layout->tensors[LIE_QWB_PLE_V].shape[1] ||
       (uint64_t)b->layout->options.rows*ng.heads!=
           b->layout->tensors[LIE_QWB_PLE_V].shape[0])
        return fail(e,LIE_INVALID,"ModelOpt n-gram geometry differs from GPU staging buffers");
    lie_affine4_layout shape;size_t scratch;
    s=lie_qwen_ple_weights_gather_layout(table,count,&shape,&scratch,e);
    if(s!=LIE_OK)return s;
    if(result->bytes!=shape.bytes || shape.columns!=ng.head_dim ||
       !shape.bytes || !shape.words_bytes ||
       (uint64_t)at+count>b->layout->tensors[LIE_QWB_PLE_V].shape[0])
        return fail(e,LIE_INVALID,"ModelOpt n-gram rows differ from buffer window");
    uint32_t bf16=lie_qwen_ple_weights_table_bits(table)==16;
    uint32_t planes=bf16?1:3;
    const uint32_t host_id[3]={bf16?LIE_QWB_PLE_HV:LIE_QWB_PLE_HW,
        LIE_QWB_PLE_HS,LIE_QWB_PLE_HB};
    const uint32_t device_id[3]={bf16?LIE_QWB_PLE_V:LIE_QWB_PLE_W,
        LIE_QWB_PLE_S,LIE_QWB_PLE_B};
    const uint64_t starts[3]={0,shape.scales_offset,shape.biases_offset};
    const uint64_t ends[3]={shape.words_bytes,shape.biases_offset,shape.bytes};
    uint64_t offsets[3],sizes[3];
    for(uint32_t i=0;i<planes;++i) {
        if(ends[i]<starts[i] || ends[i]>result->bytes ||
           (ends[i]-starts[i])%count)
            return fail(e,LIE_INVALID,"ModelOpt n-gram plane layout is invalid");
        uint64_t row_bytes=(ends[i]-starts[i])/count;
        offsets[i]=(uint64_t)at*row_bytes;sizes[i]=(uint64_t)count*row_bytes;
        lie_cuda_span host=b->tensors[host_id[i]],device=b->tensors[device_id[i]];
        if(!row_bytes || !host.data || !device.data ||
           !b->layout->tensors[host_id[i]].pinned ||
           offsets[i]>host.bytes || sizes[i]>host.bytes-offsets[i] ||
           offsets[i]>device.bytes || sizes[i]>device.bytes-offsets[i])
            return fail(e,LIE_BUFFER_SMALL,"ModelOpt n-gram plane exceeds pinned or device storage");
    }
    for(uint32_t i=0;i<planes;++i)
        memcpy((char*)b->tensors[host_id[i]].data+offsets[i],
            (const char*)result->data+starts[i],(size_t)sizes[i]);
    for(uint32_t i=0;i<planes;++i) {
        s=cuda_result(cudaMemcpyAsync((char*)b->tensors[device_id[i]].data+offsets[i],
            (char*)b->tensors[host_id[i]].data+offsets[i],(size_t)sizes[i],
            cudaMemcpyHostToDevice,(cudaStream_t)b->stream),e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_stage_finish(const lie_cuda_qwen_buffers_view *b,lie_error *e) {
    if(!window(b))return fail(e,LIE_INVALID,"Invalid ModelOpt stage completion event");
    return cuda_result(cudaEventRecord((cudaEvent_t)b->staged_event,
        (cudaStream_t)b->stream),e);
}
