/* SPDX-License-Identifier: MIT */
/* Model-only diagnostic. Observe actual driver launches on the calling
 * thread/borrowed stream without capture, replay or stream reassignment.
 * No CUDA API is called inside the CUPTI callback. Exclude diagnostic timing. */
#include "cuda_attn_multi_diag.h"
#include <cuda.h>
#include <cupti.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    CUpti_SubscriberHandle subscriber;
    CUstream stream;
    lie_test_multi_trace trace;
    int active, subscribed, error;
} trace_owner;

static _Thread_local trace_owner owner;

static int same_stream(CUstream got,CUstream wanted) {
    if(got==wanted)return 1;
    return (got==NULL || got==CU_STREAM_LEGACY) &&
           (wanted==NULL || wanted==CU_STREAM_LEGACY);
}

static void CUPTIAPI launch(void *unused,CUpti_CallbackDomain domain,
                            CUpti_CallbackId id,const void *data) {
    (void)unused;(void)id;
    if(!owner.active || domain!=CUPTI_CB_DOMAIN_DRIVER_API)return;
    const CUpti_CallbackData *cb=data;
    CUstream stream;
    unsigned gx,gy,gz,bx,by,bz,shared;
    if(!strcmp(cb->functionName,"cuLaunchKernel") ||
       !strcmp(cb->functionName,"cuLaunchKernel_ptsz")) {
        const cuLaunchKernel_params *p=cb->functionParams;
        stream=p->hStream;
        gx=p->gridDimX;gy=p->gridDimY;gz=p->gridDimZ;
        bx=p->blockDimX;by=p->blockDimY;bz=p->blockDimZ;shared=p->sharedMemBytes;
    } else if(!strcmp(cb->functionName,"cuLaunchKernelEx") ||
              !strcmp(cb->functionName,"cuLaunchKernelEx_ptsz")) {
        const cuLaunchKernelEx_params *p=cb->functionParams;
        const CUlaunchConfig *q=p->config;
        stream=q->hStream;
        gx=q->gridDimX;gy=q->gridDimY;gz=q->gridDimZ;
        bx=q->blockDimX;by=q->blockDimY;bz=q->blockDimZ;shared=q->sharedMemBytes;
    } else return;
    if(!same_stream(stream,owner.stream)) { owner.error=125;return; }
    if(cb->callbackSite==CUPTI_API_EXIT) {
        if(!cb->functionReturnValue || *(const CUresult *)cb->functionReturnValue!=CUDA_SUCCESS)
            owner.error=125;
        return;
    }
    if(cb->callbackSite!=CUPTI_API_ENTER)return;
    if(owner.trace.count==64) { owner.error=125;return; }
    unsigned at=owner.trace.count++;
    lie_test_multi_node *node=&owner.trace.nodes[at];
    if(!cb->symbolName || strlen(cb->symbolName)>=sizeof(node->name)) {
        owner.error=125;return;
    }
    /* Callback symbol/parameter loans are valid only during this callback.
     * Copy the actual supplied name; no CUfunction/CUkernel reinterpretation. */
    memcpy(node->name,cb->symbolName,strlen(cb->symbolName)+1);
    node->kind=CU_GRAPH_NODE_TYPE_KERNEL;
    node->grid_x=gx;node->grid_y=gy;node->grid_z=gz;
    node->block_x=bx;node->block_y=by;node->block_z=bz;
    node->dynamic_shared_bytes=shared;
}

int lie_test_qwen_multi_trace_begin(void *stream) {
    if(owner.active || owner.subscribed)return 125;
    memset(&owner,0,sizeof(owner));owner.stream=(CUstream)stream;
    CUptiResult cr=cuptiSubscribe(&owner.subscriber,launch,NULL);
    if(cr!=CUPTI_SUCCESS)return 1000+(int)cr;
    owner.subscribed=1;
    cr=cuptiEnableDomain(1,owner.subscriber,CUPTI_CB_DOMAIN_DRIVER_API);
    if(cr!=CUPTI_SUCCESS) {
        CUptiResult retired=cuptiUnsubscribe(owner.subscriber);
        if(retired==CUPTI_SUCCESS)owner.subscribed=0;
        return retired==CUPTI_SUCCESS?1000+(int)cr:1000+(int)retired;
    }
    owner.active=1;
    return 0;
}

int lie_test_qwen_multi_trace_end(void *stream,lie_test_multi_trace *out,char *error) {
    if(!owner.active || !same_stream((CUstream)stream,owner.stream)) {
        snprintf(error,256,"Trace owner/stream differs");return 125;
    }
    owner.active=0;
    CUptiResult cr=cuptiUnsubscribe(owner.subscriber);
    if(cr!=CUPTI_SUCCESS) {
        snprintf(error,256,"Trace unsubscribe: %d",(int)cr);return 1000+(int)cr;
    }
    owner.subscribed=0;
    if(owner.error || !owner.trace.count) {
        snprintf(error,256,"Driver launch failed, stream differs or trace empty/overflow");return 125;
    }
    *out=owner.trace;
    return 0;
}

uint64_t lie_test_qwen_multi_trace_size(void) { return sizeof(lie_test_multi_trace); }
