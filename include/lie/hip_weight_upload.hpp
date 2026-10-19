// SPDX-License-Identifier: MIT
// Borrowed region/error projection only; C17 owns files, threads and staging.
#ifndef LIE_HIP_WEIGHT_UPLOAD_HPP
#define LIE_HIP_WEIGHT_UPLOAD_HPP
#include "lie/hip_weight_upload.h"
#include <string>
namespace lie::weight_upload {
inline bool Status(lie_status rc,const lie_error& e,std::string *error) {
    if(rc==LIE_OK)return true;
    if(error)*error=e.message;
    return false;
}
inline bool Copy(lie_weight_upload *p,uint32_t shard,uint64_t offset,size_t bytes,
    void *destination,std::string *error) {
    lie_error e{};return Status(lie_weight_upload_copy(p,shard,offset,bytes,destination,&e),e,error);
}
inline bool Finish(lie_weight_upload *p,std::string *error) {
    lie_error e{};return Status(lie_weight_upload_finish(p,&e),e,error);
}
inline bool Close(lie_weight_upload **p,std::string *error) {
    lie_error e{};return Status(lie_weight_upload_close(p,&e),e,error);
}
}
#endif
