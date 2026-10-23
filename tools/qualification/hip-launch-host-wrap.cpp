// SPDX-License-Identifier: MIT
// HIP ABI bridge only; bounded clock/record/file ownership is C17.
#include "hip-launch-host-log.h"
#include <hip/hip_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
extern "C" hipError_t __real_hipLaunchKernel(const void*,dim3,dim3,void**,
                                             std::size_t,hipStream_t);
extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" int __real_main(int,char**);
extern "C" hipError_t __wrap_hipLaunchKernel(const void *fn,dim3 grid,dim3 block,
                                            void **args,std::size_t shared,hipStream_t stream) {
    const unsigned g[3]={grid.x,grid.y,grid.z},b[3]={block.x,block.y,block.z};
    const auto token=lie_diag_hip_host_begin(LIE_DIAG_HIP_LAUNCH,
        reinterpret_cast<std::uintptr_t>(fn),g,b);
    const auto result=__real_hipLaunchKernel(fn,grid,block,args,shared,stream);
    lie_diag_hip_host_end(token,static_cast<int>(result));
    return result;
}
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    const auto token=lie_diag_hip_host_begin(LIE_DIAG_HIP_STREAM_SYNC,0,nullptr,nullptr);
    const auto result=__real_hipStreamSynchronize(stream);
    lie_diag_hip_host_end(token,static_cast<int>(result));
    return result;
}
extern "C" int __wrap_main(int argc,char **argv) {
    const char *path=std::getenv("LIE_DIAG_HIP_HOST_LOG");
    if (!path || !*path) return __real_main(argc,argv);
    Dl_info image{};
    if (!dladdr(reinterpret_cast<const void*>(&__wrap_main),&image) ||
        !image.dli_fbase || !lie_diag_hip_host_start(path,
            reinterpret_cast<std::uintptr_t>(image.dli_fbase))) {
        std::fputs("HIP host observation could not start\n",stderr); return 1;
    }
    const int actual=__real_main(argc,argv);
    const bool recorded=lie_diag_hip_host_finish(actual);
    if (!recorded) std::fputs("HIP host observation incomplete\n",stderr);
    return actual ? actual : recorded ? 0 : 1;
}
