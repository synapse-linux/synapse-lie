// SPDX-License-Identifier: MIT
#include "lie/hip_gpu_graphs.h"
#include <hip/hip_runtime.h>
#include <cstdio>
namespace {
lie_status result(hipError_t rc,const char *operation,lie_error *e) {
    if(rc==hipSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s: %s",operation,hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}
lie_status begin(void *stream,lie_error *e) {
    return result(hipStreamBeginCapture(static_cast<hipStream_t>(stream),
        hipStreamCaptureModeThreadLocal),"graph capture",e);
}
lie_status end(void *stream,void **graph,bool *ended,lie_error *e) {
    if(*graph) {
        // A previous failed EndCapture published a handle but its capture
        // status was uncertain. Observe it without overwriting the handle.
        hipStreamCaptureStatus status=hipStreamCaptureStatusNone;
        hipError_t rc=hipStreamIsCapturing(static_cast<hipStream_t>(stream),&status);
        if(rc!=hipSuccess)return result(rc,"graph capture retirement status",e);
        if(status==hipStreamCaptureStatusNone){*ended=true;return LIE_OK;}
        if(e)std::snprintf(e->message,sizeof(e->message),"Graph handle retained while capture remains active");
        return LIE_BACKEND_FAILED;
    }
    hipGraph_t captured=nullptr;
    hipError_t rc=hipStreamEndCapture(static_cast<hipStream_t>(stream),&captured);
    if(captured)*graph=captured;
    if(rc==hipSuccess)*ended=true;
    else {
        // Failure-only observation: retain uncertain capture/handles until
        // a checked retry; add no query to the successful capture path.
        hipStreamCaptureStatus status=hipStreamCaptureStatusNone;
        if(hipStreamIsCapturing(static_cast<hipStream_t>(stream),&status)==hipSuccess)
            *ended=status==hipStreamCaptureStatusNone;
    }
    return result(rc,"graph capture end",e);
}
lie_status instantiate(void *,void *graph,void **out,lie_error *e) {
    hipGraphExec_t executable=nullptr;
    hipError_t rc=hipGraphInstantiate(&executable,static_cast<hipGraph_t>(graph),nullptr,nullptr,0);
    *out=executable;
    return result(rc,"graph instantiate",e);
}
lie_status destroy_graph(void *,void *graph,lie_error *e) {
    return result(hipGraphDestroy(static_cast<hipGraph_t>(graph)),"graph destruction",e);
}
lie_status destroy_executable(void *,void *exec,lie_error *e) {
    return result(hipGraphExecDestroy(static_cast<hipGraphExec_t>(exec)),"graph executable destruction",e);
}
lie_status launch(void *stream,void *exec,lie_error *e) {
    return result(hipGraphLaunch(static_cast<hipGraphExec_t>(exec),static_cast<hipStream_t>(stream)),"graph launch",e);
}
lie_status drain(void *stream,lie_error *e) {
    return result(hipStreamSynchronize(static_cast<hipStream_t>(stream)),"forward/graph retirement",e);
}
}
extern "C" lie_status lie_hip_gpu_graphs_open(uint32_t device,void *stream,
    lie_gpu_graphs **out,lie_error *e) {
    const lie_gpu_graph_operations ops{stream,begin,end,instantiate,destroy_graph,destroy_executable,launch,drain};
    const lie_gpu_graph_options options{LIE_GPU_GRAPHS_ABI,sizeof(lie_gpu_graph_options),0,{}};
    return lie_gpu_graphs_open(device,stream,&ops,&options,out,e);
}
