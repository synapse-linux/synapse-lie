// SPDX-License-Identifier: MIT
// CPU-only HIP ABI mocks: no runtime/device/model dependency.
#include "hip-launch-host-log.h"
#include <hip/hip_runtime_api.h>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
extern "C" hipError_t __wrap_hipLaunchKernel(const void*,dim3,dim3,void**,std::size_t,hipStream_t);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t);
extern "C" int __wrap_main(int,char**);
static int main_result, launch_count, sync_count;
static bool main_calls;
static int value;
static void *arguments[1]={&value};
static hipStream_t stream=reinterpret_cast<hipStream_t>(&value);
extern "C" hipError_t __real_hipLaunchKernel(const void *fn,dim3 g,dim3 b,
                                            void **args,std::size_t shared,hipStream_t s) {
    assert(fn==&value && g.x==10 && g.y==7 && g.z==1);
    assert(b.x==256 && b.y==1 && b.z==1 && args==arguments && shared==32 && s==stream);
    ++launch_count; return hipErrorInvalidValue;
}
extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t s) {
    assert(s==stream);++sync_count;return hipSuccess;
}
extern "C" int __real_main(int,char**) {
    if(main_calls) {
        assert(__wrap_hipLaunchKernel(&value,dim3(10,7,1),dim3(256),arguments,32,stream)==hipErrorInvalidValue);
        assert(__wrap_hipStreamSynchronize(stream)==hipSuccess);
    }
    return main_result;
}
static std::string read(const std::string& path) {
    std::ifstream f(path);return std::string(std::istreambuf_iterator<char>(f),{});
}
int main() {
    char pattern[]="/tmp/lie-hip-host-test-XXXXXX";char *root=mkdtemp(pattern);assert(root);
    const std::string base=root;
    unsetenv("LIE_DIAG_HIP_HOST_LOG");main_calls=true;main_result=9;
    assert(__wrap_main(0,nullptr)==9 && launch_count==1 && sync_count==1);
    assert(!lie_diag_hip_host_start(nullptr,0) && !lie_diag_hip_host_start("relative",0));
    const auto good=base+"/good.jsonl";setenv("LIE_DIAG_HIP_HOST_LOG",good.c_str(),1);
    assert(__wrap_main(0,nullptr)==9 && launch_count==2 && sync_count==2);
    auto text=read(good);assert(text.find("\"actual_main_exit\":9")!=text.npos);
    assert(text.find("\"passed\":true")!=text.npos && text.find("\"records\":2")!=text.npos);
    assert(text.find("\"actual_result\":1")!=text.npos && text.find("\"grid\":[10,7,1]")!=text.npos);
    main_result=0;assert(__wrap_main(0,nullptr)==1); // Existing file never overwritten.
    assert(read(good)==text);
    const auto overflow=base+"/overflow.jsonl";assert(lie_diag_hip_host_start(overflow.c_str(),4096));
    assert(!lie_diag_hip_host_start(overflow.c_str(),4096));
    for(int i=0;i<9;++i) { auto t=lie_diag_hip_host_begin(LIE_DIAG_HIP_STREAM_SYNC,0,nullptr,nullptr);lie_diag_hip_host_end(t,0); }
    assert(!lie_diag_hip_host_finish(0));text=read(overflow);
    assert(text.find("\"overflow\":1")!=text.npos && text.find("\"passed\":false")!=text.npos);
    const auto incomplete=base+"/incomplete.jsonl";assert(lie_diag_hip_host_start(incomplete.c_str(),4096));
    assert(lie_diag_hip_host_begin(LIE_DIAG_HIP_STREAM_SYNC,0,nullptr,nullptr));
    assert(!lie_diag_hip_host_finish(0));assert(read(incomplete).find("\"event\":\"incomplete\"")!=text.npos);
    const auto duplicate=base+"/duplicate.jsonl";assert(lie_diag_hip_host_start(duplicate.c_str(),4096));
    auto t=lie_diag_hip_host_begin(LIE_DIAG_HIP_STREAM_SYNC,0,nullptr,nullptr);
    lie_diag_hip_host_end(t,0);lie_diag_hip_host_end(t,0);assert(!lie_diag_hip_host_finish(0));
    for(const auto& p:{good,overflow,incomplete,duplicate})assert(unlink(p.c_str())==0);
    assert(rmdir(root)==0);std::puts("Host clock/ABI/return/lifetime/overflow/refusal controls pass; no GPU");
}
