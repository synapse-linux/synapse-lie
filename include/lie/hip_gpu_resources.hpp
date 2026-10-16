// SPDX-License-Identifier: MIT
// Borrowed typed/error glue only. C17 owns registration, sizes and retirement.
#ifndef LIE_HIP_GPU_RESOURCES_HPP
#define LIE_HIP_GPU_RESOURCES_HPP
#include "lie/hip_gpu_resources.h"
#include <string>
namespace lie::hip_resources {
inline bool Status(lie_status rc,const lie_error &e,std::string *out) {
    if(rc==LIE_OK)return true;
    if(out)*out=e.message;
    return false;
}
inline bool Open(uint32_t device,void *stream,lie_gpu_resources **out,std::string *error) {
    lie_error e{};return Status(lie_hip_gpu_resources_open(device,stream,out,&e),e,error);
}
template<class T> bool Take(lie_gpu_resources *r,lie_gpu_resource_kind kind,size_t bytes,
    uint32_t order,T **out,std::string *error,uint32_t flags=0) {
    const lie_gpu_resource_request q{kind,bytes,flags,order,false};
    void *p=nullptr;lie_error e{};
    if(!Status(lie_gpu_resources_take(r,&q,&p,&e),e,error))return false;
    *out=static_cast<T*>(p);return true;
}
template<class T> T *Alloc(lie_gpu_resources *r,size_t count,std::string *error,
    size_t *allocated_bytes=nullptr) {
    void *p=nullptr;size_t bytes=0;lie_error e{};
    if(!Status(lie_gpu_resources_array(r,count,sizeof(T),100,&p,&bytes,&e),e,error))return nullptr;
    if(allocated_bytes)*allocated_bytes+=bytes;
    return static_cast<T*>(p);
}
inline bool Good(lie_gpu_resources *r,std::string *error) {
    lie_gpu_resource_info info{};lie_error e{};
    if(!Status(lie_gpu_resources_inspect(r,&info,&e),e,error))return false;
    if(!info.failed&&!info.failed_requests)return true;
    if(error&&error->empty())*error="GPU resource creation contains failed requests";
    return false;
}
inline bool Zero(lie_gpu_resources *r,void *p,size_t bytes,std::string *error) {
    lie_error e{};return Status(lie_gpu_resources_zero(r,p,bytes,&e),e,error);
}
inline bool ZeroAsync(lie_gpu_resources *r,void *p,size_t bytes,void *stream,std::string *error) {
    lie_error e{};return Status(lie_gpu_resources_zero_async(r,p,bytes,stream,&e),e,error);
}
inline bool Release(lie_gpu_resources *r,void *p,std::string *error) {
    lie_error e{};return Status(lie_gpu_resources_release(r,p,false,&e),e,error);
}
inline bool Close(lie_gpu_resources **r,std::string *error) {
    if(!*r)return true;
    lie_error e{};return Status(lie_gpu_resources_close(r,&e),e,error);
}
}
#endif
