// SPDX-License-Identifier: MIT
// Qualification-only link wrapper. Capture follows the unchanged client main
// and its measured requests, before global HIP image deregistration at exit.
// No preload, helper process, extra kernel, allocation policy or client patch.
#include "capture-loaded-hip-code.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
extern "C" int __real_main(int, char**);
extern "C" int __wrap_main(int argc, char** argv) {
    // CPU metadata stays CPU-only even if a surrounding diagnostic process
    // inherits a capture directory. Always preserve the real client's exit.
    const bool metadata=argc==2 && argv && argv[1] &&
        std::strcmp(argv[1],"--build-info")==0;
    const int result=__real_main(argc,argv);
    if(metadata) return result;
    const char* path=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
    if(!path || !*path) return result;
#ifndef LIE_CAPTURE_FAILED_QUALIFICATION
    if(result!=0) return result;
#endif
    try {
        lie::qualify::capture_loaded_images(std::filesystem::path(path));
        return result;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"Loaded-image qualification failed: %s\n",error.what());
        return result!=0 ? result : 1;
    }
}
