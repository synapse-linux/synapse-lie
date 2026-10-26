// SPDX-License-Identifier: MIT
// Host-only HSA inspection; neither preload nor dummy launch is permitted.
#include "attention-mask-observer.h"
#include "capture-loaded-hip-code.hpp"
#include <cstdio>
#include <exception>

extern "C" bool lie_attn_mask_capture_modules(const char *directory) {
    try {
        lie::qualify::capture_loaded_images(directory,
            lie::qualify::LoadedImageScope::native_and_candidate);
        return true;
    } catch(const std::exception &error) {
        std::fprintf(stderr,"Attention mask image capture failed: %s\n",error.what());
        return false;
    }
}
