// SPDX-License-Identifier: MIT
// CPU-only interception of the actual host bridge. No numerical kernel runs.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_iq2_header_reuse_model.h"
#include <cassert>
#include <cstdio>
static const void* symbols[2];
static unsigned calls, fail_call;
extern "C" hipError_t __wrap_hipFuncGetAttributes(hipFuncAttributes* attributes,
                                                const void* function) {
    assert(attributes && function && calls < 2);
    symbols[calls++] = function;
    return calls == fail_call ? hipErrorInvalidDeviceFunction : hipSuccess;
}
int main() {
    fail_call = 0; calls = 0;
    assert(lie_hip_qwen_iq2_header_reuse_resident());
    assert(calls == 2 && symbols[0] != symbols[1]);
    const void* native = symbols[0];
    const void* candidate = symbols[1];
    for (unsigned failed = 1; failed <= 2; ++failed) {
        fail_call = failed; calls = 0;
        assert(!lie_hip_qwen_iq2_header_reuse_resident());
        assert(calls == failed && symbols[0] == native);
        if (failed == 2) assert(symbols[1] == candidate);
    }
    fail_call = 0; calls = 0;
    assert(lie_hip_qwen_iq2_header_reuse_resident());
    assert(calls == 2 && symbols[0] == native && symbols[1] == candidate);
    std::puts("Actual host bridge PASS: two distinct native/candidate symbols, both error positions sticky, no GPU calls; CPU interception only");
}
