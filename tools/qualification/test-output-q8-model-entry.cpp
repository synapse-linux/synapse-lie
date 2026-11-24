// SPDX-License-Identifier: MIT
// Exercise the actual shared selector and private C ABI against opaque buffers.
#include "lie/qwen_output_q8_address.h"
#include "lie/kernel_plan.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static unsigned native_calls, buffer_calls;
static bool native_ok = true, buffer_ok = true;
static std::array<uintptr_t, 7> seen{};
extern "C" bool lie_hip_qwen_dense_f16_retained(const void *w, const void *x,
    float *y, size_t rows, size_t m, size_t k, void *stream) {
    ++native_calls;
    seen = {(uintptr_t)w, (uintptr_t)x, (uintptr_t)y, rows, m, k, (uintptr_t)stream};
    return native_ok;
}
extern "C" bool lie_qualify_output_q8_buffer32(const void *w, const void *x,
    float *y, uint32_t rows, uint32_t m, uint32_t k, void *stream) {
    ++buffer_calls;
    seen = {(uintptr_t)w, (uintptr_t)x, (uintptr_t)y, rows, m, k, (uintptr_t)stream};
    return buffer_ok;
}
#include "output-q8-model-entry.cpp"

int main() {
    const bool enabled = lie_kernel_variant_enabled(false, std::getenv("LIE_DIAG_OUTPUT_Q8_BUFFER"));
    unsigned checks = 0, refusals = 0, sticky = 0;
    const auto pointer = [](uintptr_t v) { return reinterpret_cast<void *>(v); };
    auto call = [&](std::array<uintptr_t, 7> args, bool expected) {
        const auto native_before = native_calls, buffer_before = buffer_calls;
        const bool result = lie_hip_qwen_dense_f16(pointer(args[0]), pointer(args[1]),
            static_cast<float *>(pointer(args[2])), args[3], args[4], args[5], pointer(args[6]));
        assert(seen == args);
        assert(native_calls - native_before == (expected ? 0u : 1u));
        assert(buffer_calls - buffer_before == (expected ? 1u : 0u));
        assert(result == (expected ? buffer_ok : native_ok));
        ++checks;
    };
    const std::array<uintptr_t, 7> good{0x10000000, 0x20000000, 0x30000000, 2048, 2560, 6144, 0x70000000};
    for (uintptr_t rows : {uintptr_t(1), 2ul, 8ul, 32ul, 1024ul, 1025ul, 2047ul, 2048ul,
                            2049ul, 8192ul, uintptr_t(UINT32_MAX) + 2049ul}) {
        for (uintptr_t phase = 0; phase < 16; ++phase) {
            auto args = good; args[0] += phase; args[3] = rows;
            call(args, enabled && rows == 2048 && phase % 2 == 0);
        }
    }
    for (size_t field : {0ul, 1ul, 2ul}) {
        for (uintptr_t value : {uintptr_t(0), uintptr_t(3), uintptr_t(UINTPTR_MAX - 1)}) {
            auto args = good; args[field] = value; call(args, false);
        }
    }
    for (size_t field : {4ul, 5ul}) {
        for (uintptr_t value : {uintptr_t(0), 2561ul, 6145ul, uintptr_t(SIZE_MAX)}) {
            auto args = good; args[field] = value; call(args, false);
        }
    }
    for (size_t dst : {0ul, 1ul, 2ul}) for (size_t src : {0ul, 1ul, 2ul}) {
        if (dst == src) continue;
        auto args = good; args[dst] = args[src]; call(args, false);
    }
    for (bool selected : {false, true}) {
        lie_qwen_f16_projection_plan p, untouched;
        std::memset(&p, 0xa5, sizeof p); untouched = p;
        const bool ok = lie_qwen_output_q8_buffer_plan(selected, pointer(good[0]),
            pointer(good[1]), pointer(good[2]), good[3], good[4], good[5], &p);
        assert(ok == selected);
        if (ok) assert(p.grid_x == 16 && p.grid_y == 10 && p.threads == 256);
        else assert(std::memcmp(&p, &untouched, sizeof p) == 0);
        assert(!lie_qwen_output_q8_buffer_plan(selected, pointer(good[0]),
            pointer(good[1]), pointer(good[2]), good[3], good[4], good[5], nullptr));
        ++refusals;
    }
    native_ok = buffer_ok = false;
    call(good, enabled); ++sticky;
    auto tail = good; tail[3] = 2047; call(tail, false); ++sticky;
    std::printf("{\"passed\":true,\"GPU_used\":false,\"model_entry_checks\":%u,"
        "\"plan_refusals\":%u,\"sticky_failures\":%u,\"enabled\":%s}\n",
        checks, refusals, sticky, enabled ? "true" : "false");
}
