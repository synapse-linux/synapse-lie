/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_generic_cu.h"

bool lie_qwen_q8_generic_cu_eligible(const lie_qwen_dense_request *r,
    bool ordinary_decode,lie_gpu_graph_body_route route) {
    if(!r||!ordinary_decode||r->prefill||r->rows!=1||
       r->storage_type!=LIE_GGUF_Q8_0||
       (route!=LIE_GPU_GRAPH_BODY_EAGER&&route!=LIE_GPU_GRAPH_BODY_CAPTURE))return false;
    if(r->k==2560&&r->m==128)return true;
    return route==LIE_GPU_GRAPH_BODY_CAPTURE&&
        ((r->k==2560&&r->m==512)||(r->k==640&&r->m==2560));
}
