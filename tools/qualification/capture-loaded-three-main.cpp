// SPDX-License-Identifier: MIT
// Same post-main image capture, with the existing strict three-role contract.
#include "capture-loaded-hip-code.hpp"
#include <cstdio>
#include <cstdlib>
#include <exception>
extern "C" int __real_main(int,char**);
extern "C" int __wrap_main(int argc,char** argv) {
    const int result=__real_main(argc,argv);
    const char* path=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
    if(result!=0||!path||!*path)return result;
    try {
        lie::qualify::capture_loaded_images(std::filesystem::path(path),
            lie::qualify::LoadedImageScope::three_arm_carry);
        return result;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"Loaded-image qualification failed: %s\n",error.what());return 1;
    }
}
