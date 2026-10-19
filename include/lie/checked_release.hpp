// SPDX-License-Identifier: MIT
// Borrowed C++ error projection only; C17 owns retirement progress and faults.
#ifndef LIE_CHECKED_RELEASE_HPP
#define LIE_CHECKED_RELEASE_HPP
#include "lie/release_plan.h"
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
namespace lie::release {
inline void Init(lie_release_plan *p,const lie_release_step *steps,size_t count,void *context) {
    lie_error error{};
    if(lie_release_plan_init(p,steps,count,context,&error)!=LIE_OK)
        throw std::logic_error(error.message);
}
template<class F> lie_status Step(F callback,lie_error *error) noexcept {
    try {
        std::string detail;
        if(callback(&detail))return LIE_OK;
        if(error)std::snprintf(error->message,sizeof(error->message),"%s",
            detail.empty()?"Provider release failed":detail.c_str());
    } catch(const std::exception &ex) {
        if(error)std::snprintf(error->message,sizeof(error->message),"%s",ex.what());
    } catch(...) {
        if(error)std::snprintf(error->message,sizeof(error->message),"Unknown provider release exception");
    }
    return LIE_BACKEND_FAILED;
}
inline bool Run(lie_release_plan *p,std::string *detail) {
    lie_error error{};const auto rc=lie_release_plan_run(p,&error);
    if(rc!=LIE_OK&&detail)*detail=error.message;
    return rc==LIE_OK;
}
}
#endif
