// SPDX-License-Identifier: MIT
// Only the unchanged HSA image reader needs C++ types. The phase owner is C17.
#include "capture-loaded-hip-code.hpp"
#include "prefill-boundary-probe.h"
#include <cstdio>
#include <cstdlib>
#include <exception>
extern "C" int __real_main(int, char **);
extern "C" int __wrap_main(int argc, char **argv) {
    const int result = lie_diag_prefill_run(argc, argv, __real_main);
    const char *path = std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");
    if (result || !path || !*path) return result;
    try {
        lie::qualify::capture_loaded_images(std::filesystem::path(path));
        return result;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Loaded-image qualification failed: %s\n", error.what());
        return 1;
    }
}
