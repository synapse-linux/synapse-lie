/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_generic_cu.h"
#include <stdatomic.h>
#include <threads.h>

/* The model composition binds these to the already qualified numerical
 * object and its exact HIP host key; no independent mathematical body. */
int lie_hip_qwen_q8_generic_cu_resident(void);
int lie_hip_qwen_q8_generic_cu_enqueue(const void *,const void *,float *,
    const lie_qwen_dense_request *,bool,void *);
static once_flag initialization=ONCE_FLAG_INIT;
static atomic_bool initialized;
static int ready_status;
static void initialize(void) {
    ready_status=lie_hip_qwen_q8_generic_cu_resident();
    atomic_store_explicit(&initialized,true,memory_order_release);
}
int lie_hip_qwen_q8_generic_cu_try(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *r,bool ordinary_decode,
    void *stream,bool *selected) {
    if(!selected)return -1;
    *selected=false;
    /* Only reached measured shapes pay for the creator-thread observation.
     * Use CAPTURE here as the union of the four qualified envelopes. */
    if(!lie_qwen_q8_generic_cu_eligible(r,ordinary_decode,LIE_GPU_GRAPH_BODY_CAPTURE))return 0;
    if(!weights||!input||!output)return -1;
    const lie_gpu_graph_body_route route=lie_gpu_graphs_current_body_route(stream);
    if(route==LIE_GPU_GRAPH_BODY_UNKNOWN)return 0;
    if(route==LIE_GPU_GRAPH_BODY_EAGER)call_once(&initialization,initialize);
    else if(!atomic_load_explicit(&initialized,memory_order_acquire))return 0;
    if(ready_status)return ready_status;
    if(!lie_qwen_q8_generic_cu_eligible(r,ordinary_decode,route))return 0;
    const int rc=lie_hip_qwen_q8_generic_cu_enqueue(weights,input,output,r,true,stream);
    if(!rc)*selected=true;
    return rc;
}
