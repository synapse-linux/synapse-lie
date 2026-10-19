// SPDX-License-Identifier: MIT
// Transitional borrowed C++ views/error projection. C17 owns all resources.
#ifndef LIE_HIP_VISION_RESOURCES_HPP
#define LIE_HIP_VISION_RESOURCES_HPP
#include "lie/hip_gpu_resources.h"
#include "lie/hip_gpu_transfers.h"
#include <stdexcept>
#include <string>
namespace lie::vision_resources {
inline void Check(lie_status rc,const lie_error &e) {
    if(rc!=LIE_OK)throw std::runtime_error(e.message);
}
inline void *Allocate(lie_gpu_resources *memory,size_t bytes,uint32_t order=100) {
    const lie_gpu_resource_request q{LIE_GPU_DEVICE,bytes,0,order,false};
    void *p=nullptr;lie_error e{};Check(lie_gpu_resources_take(memory,&q,&p,&e),e);return p;
}
inline void OpenChild(lie_gpu_resources *parent,void *stream,lie_gpu_resources **out) {
    lie_gpu_resource_info info{};lie_error e{};
    Check(lie_gpu_resources_inspect(parent,&info,&e),e);
    Check(lie_hip_gpu_resources_open(info.device,stream,out,&e),e);
}
inline void *Stage(lie_gpu_transfers *t,size_t bytes) {
    void *p=nullptr;lie_error e{};Check(lie_gpu_transfers_stage(t,bytes,&p,&e),e);return p;
}
inline void Copy(lie_gpu_transfers *t,void *dst,const void *src,size_t bytes,
    lie_gpu_transfer_direction direction) {
    lie_error e{};Check(lie_gpu_transfers_copy(t,dst,src,bytes,direction,&e),e);
}
inline void Drain(lie_gpu_transfers *t) {
    lie_error e{};Check(lie_gpu_transfers_drain(t,&e),e);
}
inline void ReleaseStage(lie_gpu_transfers *t,void *p) {
    lie_error e{};Check(lie_gpu_transfers_release(t,p,&e),e);
}
inline void Complete(lie_gpu_transfers *t,lie_gpu_resources *memory) {
    lie_error e{};Check(lie_gpu_transfers_prepare_release(t,memory,&e),e);
}
inline bool Close(lie_gpu_transfers **transfers,lie_gpu_resources **memory,std::string *error) {
    lie_error e{};lie_status rc=LIE_OK;
    if(*memory)rc=*transfers?lie_gpu_transfers_prepare_release(*transfers,*memory,&e):
        lie_gpu_resources_prepare_close(*memory,&e);
    if(rc==LIE_OK&&*transfers)rc=lie_gpu_transfers_close(transfers,&e);
    if(rc==LIE_OK&&*memory)rc=lie_gpu_resources_close(memory,&e);
    if(rc!=LIE_OK&&error)*error=e.message;
    return rc==LIE_OK;
}
inline bool CloseEmbedding(lie_gpu_resources **memory,void *address,std::string *error) {
    lie_error e{};lie_status rc=LIE_OK;
    // Caller has retired all later consumers. Preserve the original hipFree;
    // an already-completed embedding needs no extra encoding-queue drain.
    if(*memory&&address)rc=lie_gpu_resources_release(*memory,address,false,&e);
    if(rc==LIE_OK&&*memory)rc=lie_gpu_resources_close(memory,&e);
    if(rc!=LIE_OK&&error)*error=e.message;
    return rc==LIE_OK;
}
}
#endif
