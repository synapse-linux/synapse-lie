// SPDX-License-Identifier: MIT
// Actual saved HIP objects, intercepted before any runtime/device launch.
#include "hc-up-subwave-binding.h"
#include <hip/hip_runtime_api.h>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
extern "C" const void* lie_qualify_hcu_function(unsigned, bool);

static dim3 saved_grid, saved_block;
static std::size_t saved_shared;
static hipStream_t saved_stream;
static bool configuration;
static unsigned calls, refusals, arm;
static hipError_t injected_error = hipSuccess, last_error = hipSuccess;
static const lie_hcu_binding *expected;

extern "C" hipError_t __wrap___hipPushCallConfiguration(dim3 grid, dim3 block,
    std::size_t shared, hipStream_t stream) {
    assert(!configuration);
    configuration = true;
    saved_grid = grid; saved_block = block; saved_shared = shared; saved_stream = stream;
    return hipSuccess;
}
extern "C" hipError_t __wrap___hipPopCallConfiguration(dim3 *grid, dim3 *block,
    std::size_t *shared, hipStream_t *stream) {
    assert(configuration);
    configuration = false;
    *grid = saved_grid; *block = saved_block; *shared = saved_shared; *stream = saved_stream;
    return hipSuccess;
}
extern "C" hipError_t __wrap_hipLaunchKernel(const void *function, dim3 grid,
    dim3 block, void **args, std::size_t shared, hipStream_t stream) {
    assert(!configuration && expected);
    assert(function == lie_qualify_hcu_function(arm, expected->witness));
    assert(grid.x == (arm ? 160U : 320U) && grid.y == 1 && grid.z == 1);
    assert(block.x == 256 && block.y == 1 && block.z == 1 && shared == 0);
    assert(stream == saved_stream);
    for (unsigned role = 0; role < LIE_HCU_ROLE_COUNT; ++role) {
        void *argument;
        std::memcpy(&argument, args[role], sizeof argument);
        assert(argument == expected->spans[role].data);
    }
    ++calls;
    last_error = injected_error;
    return injected_error;
}
extern "C" hipError_t __wrap_hipGetLastError() {
    const hipError_t value = last_error;
    last_error = hipSuccess;
    return value;
}

static lie_hcu_binding good(bool inject, bool witness) {
    lie_hcu_binding b{};
    b.injected = inject; b.witness = witness;
    for (unsigned role = 0; role < LIE_HCU_ROLE_COUNT; ++role) {
        if ((!inject && (role == LIE_HCU_INJECT || role == LIE_HCU_INJECT_WEIGHTS)) ||
            (!witness && role == LIE_HCU_GATES)) continue;
        b.spans[role] = {reinterpret_cast<void*>(std::uintptr_t{0x10000000} * (role + 1)),
                         lie_hcu_required_bytes(role)};
    }
    return b;
}
static void refuse(const lie_hcu_binding *b, unsigned candidate = 0) {
    const unsigned before = calls;
    assert(!lie_qualify_hcu_submit(b, candidate, nullptr));
    assert(calls == before && !configuration);
    ++refusals;
}

int main() {
    auto *queue = reinterpret_cast<void*>(std::uintptr_t{0x12340000});
    for (arm = 0; arm < 2; ++arm) {
        for (bool inject : {false, true}) for (bool witness : {false, true}) {
            const auto b = good(inject, witness);
            expected = &b;
            assert(lie_hcu_binding_valid(&b));
            injected_error = hipSuccess;
            assert(lie_qualify_hcu_submit(&b, arm, queue));
            injected_error = hipErrorInvalidValue;
            assert(!lie_qualify_hcu_submit(&b, arm, queue));
        }
    }
    injected_error = hipSuccess;
    const auto original = good(true, true);
    refuse(nullptr); refuse(&original, 2);
    assert(lie_hcu_required_bytes(LIE_HCU_ROLE_COUNT) == 0);
    assert(lie_qualify_hcu_function(2, false) == nullptr);
    for (unsigned role = 0; role < LIE_HCU_ROLE_COUNT; ++role) {
        auto b = original; b.spans[role].data = nullptr; refuse(&b);
        b = original; --b.spans[role].bytes; refuse(&b);
        b = original; b.spans[role].data = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(b.spans[role].data) + 1U); refuse(&b);
        b = original; b.spans[role].data = reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() & ~std::uintptr_t{15}); refuse(&b);
        for (unsigned other = 0; other < role; ++other) {
            b = original; b.spans[role].data = b.spans[other].data; refuse(&b);
        }
    }
    auto b = good(false, false);
    b.spans[LIE_HCU_GATES] = original.spans[LIE_HCU_GATES]; refuse(&b);
    b = good(false, false); b.spans[LIE_HCU_INJECT] = original.spans[LIE_HCU_INJECT]; refuse(&b);
    b = good(false, false); b.spans[LIE_HCU_INJECT_WEIGHTS] = original.spans[LIE_HCU_INJECT_WEIGHTS]; refuse(&b);
    assert(calls == 16 && !configuration);
    std::printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"actual_object_launches_intercepted\":%u,\"refusals_before_enqueue\":%u,\"seven_pointer_positions_checked\":true,\"enqueue_errors_preserved\":true,\"GPU_numerics\":false}\n", calls, refusals);
}
