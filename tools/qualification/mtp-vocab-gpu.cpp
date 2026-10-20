// SPDX-License-Identifier: MIT
// Synthetic fixed-operand qualification only. No model or throughput claim.
#include "lie/hip_mtp_vocab.h"
#include <hip/hip_runtime_api.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Storage {
    std::vector<void*> buffers;
    template<class T> T *take(std::size_t count) {
        void *p = nullptr; check(hipMalloc(&p, count * sizeof(T)));
        buffers.push_back(p); return static_cast<T*>(p);
    }
    bool close() {
        bool ok = hipDeviceSynchronize() == hipSuccess;
        for (void *p : buffers) if (hipFree(p) != hipSuccess) ok = false;
        buffers.clear(); return ok;
    }
};
static bool equal(const std::vector<float>& actual, const std::vector<float>& expected) {
    if (actual.size() != expected.size()) return false;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i]))
            return false;
    return true;
}
int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
        std::puts("{\"target\":\"" LIE_HIP_ARCHITECTURE "\",\"synthetic\":true,\"model_inference\":false}");
        return 0;
    }
    if (argc != 1) return 2;
    Storage owned;
    unsigned cases = 0;
    std::uint64_t compared = 0;
    bool passed = false;
    try {
        owned.buffers.reserve(3);
        hipDeviceProp_t props{}; check(hipGetDeviceProperties(&props, 0));
        if (std::strncmp(props.gcnArchName, LIE_HIP_ARCHITECTURE, std::strlen(LIE_HIP_ARCHITECTURE)) != 0 || props.maxThreadsPerBlock < 1024)
            throw std::runtime_error("Fixture requires its compiled GPU target and 1024-thread blocks");
        auto *device_logits = owned.take<float>(4096);
        auto *device_table = owned.take<std::int32_t>(1024);
        auto *device_ids = owned.take<std::uint32_t>(1026);
        for (std::uint32_t slots : {1u, 2u, 3u, 31u, 32u, 255u, 256u, 1023u, 1024u}) {
            const std::uint32_t prefix = 257;
            std::vector<float> original(4096), actual(4096), expected;
            std::vector<std::int32_t> table(slots);
            std::vector<std::uint32_t> ids(1026, prefix), wanted;
            for (std::size_t i = 0; i < original.size(); ++i)
                original[i] = static_cast<float>(static_cast<int>(i * 17u % 10007u) - 5000) * 0.125F;
            for (std::uint32_t i = 0; i < slots; ++i) {
                table[i] = i % 4 == 0 ? -1 : i % 4 == 1 ? static_cast<std::int32_t>(prefix + (i + 257) % slots)
                    : i % 4 == 2 ? static_cast<std::int32_t>(prefix - 1) : static_cast<std::int32_t>(i * 7 % prefix);
                ids[i] = i % 3 == 0 ? i % prefix : prefix + i;
            }
            wanted = ids;
            for (std::uint32_t i = 0; i < slots; ++i)
                wanted[i] = ids[i] < prefix ? ids[i] : static_cast<std::uint32_t>(table[i]);
            check(hipMemcpy(device_table, table.data(), slots * sizeof(table[0]), hipMemcpyHostToDevice));
            check(hipMemcpy(device_logits, original.data(), original.size() * sizeof(float), hipMemcpyHostToDevice));
            expected = original;
            for (std::uint32_t i = 0; i < slots; ++i)
                if (table[i] < 0) expected[i] = -__builtin_inff();
            if (!lie_hip_mtp_vocab_mask(device_logits, device_table, slots, nullptr)) throw std::runtime_error("Mask binding refused");
            check(hipDeviceSynchronize());
            check(hipMemcpy(actual.data(), device_logits, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
            if (!equal(actual, expected)) throw std::runtime_error("Mask output or guard differs");
            ++cases; compared += actual.size();
            check(hipMemcpy(device_logits, original.data(), original.size() * sizeof(float), hipMemcpyHostToDevice));
            expected = original;
            for (std::uint32_t i = 0; i < slots; ++i)
                expected[prefix + i] = table[i] < 0 ? -__builtin_inff() : original[static_cast<std::uint32_t>(table[i])];
            if (!lie_hip_mtp_vocab_gather(device_logits, device_table, prefix, slots, nullptr)) throw std::runtime_error("Gather binding refused");
            check(hipDeviceSynchronize());
            check(hipMemcpy(actual.data(), device_logits, actual.size() * sizeof(float), hipMemcpyDeviceToHost));
            if (!equal(actual, expected)) throw std::runtime_error("Aliasing gather output or guard differs");
            ++cases; compared += actual.size();
            check(hipMemcpy(device_ids, ids.data(), ids.size() * sizeof(ids[0]), hipMemcpyHostToDevice));
            if (!lie_hip_mtp_vocab_remap(device_ids, slots, prefix, device_table, nullptr)) throw std::runtime_error("Remap binding refused");
            check(hipDeviceSynchronize());
            check(hipMemcpy(ids.data(), device_ids, ids.size() * sizeof(ids[0]), hipMemcpyDeviceToHost));
            if (ids != wanted) throw std::runtime_error("Remapped token IDs differ");
            ++cases; compared += ids.size();
        }
        passed = true;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Synthetic MTP vocabulary fixture: %s\n", error.what());
    }
    const bool retired = owned.close();
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,\"cases\":%u,\"compared_elements\":%llu,\"bitwise_equal\":%s,\"retired\":%s}\n",
        cases, static_cast<unsigned long long>(compared), passed ? "true" : "false", retired ? "true" : "false");
    return passed && retired ? 0 : 1;
}
