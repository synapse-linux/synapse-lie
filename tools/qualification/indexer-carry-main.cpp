// SPDX-License-Identifier: MIT
// Qualification only: bind modules used by this arm after the measured work.
// A disabled HIP kernel may remain unloaded. Never preload or launch it to
// manufacture evidence; the OFF arm requires the native image only.
#include "capture-loaded-hip-code.hpp"
#include "prefill-boundary-probe.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

extern "C" int __real_main(int, char **);
extern "C" int __wrap_main(int argc, char **argv) {
    const char *path = std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
    const bool capture = path && *path;
    const char *option = std::getenv("LIE_DIAG_INDEXER_FLOAT_CARRY");
#if defined(LIE_QUALIFY_INDEXER_NORMAL_DELIVERY)
    // Normal-delivery traces must reach the qualified 8K..256K envelope.
    // This affects evidence capture only; no private selector is enabled here.
    if (capture && option) {
        std::fprintf(stderr, "Normal indexer qualification requires no diagnostic override\n");
        return 1;
    }
    const auto scope = lie::qualify::LoadedImageScope::native_and_candidate;
#else
    if (capture && (!option || (std::strcmp(option, "0") && std::strcmp(option, "1")))) {
        std::fprintf(stderr, "Loaded-image qualification requires an explicit indexer OFF/ON arm\n");
        return 1;
    }
    const auto scope = capture && !std::strcmp(option, "1")
        ? lie::qualify::LoadedImageScope::native_and_candidate
        : lie::qualify::LoadedImageScope::native_only;
#endif
    const int result = lie_diag_prefill_run(argc, argv, __real_main);
    if (result || !capture) return result;
    try {
        lie::qualify::capture_loaded_images(std::filesystem::path(path), scope);
        return result;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Loaded-image qualification failed: %s\n", error.what());
        return 1;
    }
}
