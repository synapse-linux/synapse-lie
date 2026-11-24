// SPDX-License-Identifier: MIT
// CPU-only control flow using the actual composed helper and enqueue site.
// GPU entries are test doubles; this proves no numerical or launch property.
#include "lie/qwen_indexer_pair.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

static unsigned native_calls, selected_calls;
static bool producer_ok = true;

[[maybe_unused]] static void AssignError(std::string* out, const char* text) { *out = text; }
static void SelectBlocks(const float*, const void*, std::uint32_t*, float*,
    std::uint32_t, const std::uint32_t*, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    void*) { ++native_calls; }

#if defined(TEST_CARRY_ENTRY) || defined(TEST_PAIR_ENTRY)
static bool enqueue(const lie_qwen_indexer_pair_binding* binding, void* stream) {
    assert(stream == nullptr);
    lie_qwen_indexer_plan plan;
    assert(lie_qwen_indexer_pair_plan_make(binding, &plan));
    ++selected_calls;
    return producer_ok;
}
#if defined(TEST_PAIR_ENTRY)
extern "C" bool lie_hip_qwen_indexer_pair(
    const lie_qwen_indexer_pair_binding* binding, void* stream) {
    return enqueue(binding, stream);
}
#else
extern "C" bool lie_hip_qwen_indexer_float_carry(
    const lie_qwen_indexer_pair_binding* binding, void* stream) {
    return enqueue(binding, stream);
}
#endif
#endif
// The unqualified-target test defines neither HIP entry. At -O0 it must link
// and use native execution without relying on optimizer dead-code elimination.
struct Probe {
    struct Config {
        std::uint32_t indexer_heads = 4, indexer_head_dim = 128;
        std::uint32_t compress_ratio = 4, indexer_top_k = 2048;
    } c;
    struct State { const void* block_k; } s;
    struct Scratch { float* iq; std::uint32_t* mask; float* scores; } s_;
    struct Route { std::uint32_t max_blocks = 65600; } attention_route;
    std::uint32_t mask_words_ = 2050;
    void* stream_ = nullptr;
    bool run(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
             const std::uint32_t*, bool, bool, std::string*);
};
#include LIE_INDEXER_CALLER_FRAGMENT

using Allocation = std::unique_ptr<void, decltype(&std::free)>;
static Allocation allocate(std::size_t bytes) {
    Allocation result(std::malloc(bytes), &std::free);
    assert(result);
    return result;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    for (const char* name : {"LIE_DIAG_INDEXER_FLOAT_CARRY", "LIE_DIAG_INDEXER_QUERY_PAIR"}) {
        const int code = std::strcmp(argv[1], "unset") == 0
            ? unsetenv(name) : setenv(name, argv[1], 1);
        assert(code == 0);
    }
#if defined(TEST_NORMAL)
    const bool enabled = true; // Private switches cannot disable normal delivery.
#elif defined(TEST_DIAGNOSTIC)
    const bool enabled = std::strcmp(argv[1], "1") == 0;
#else
    const bool enabled = false;
#endif
#if defined(TEST_PAIR_ENTRY)
    constexpr std::uint32_t maximum = 32768;
#else
    constexpr std::uint32_t maximum = 262144;
#endif
    auto query = allocate(std::size_t{2048} * 4 * 128 * 4);
    auto keys = allocate(std::size_t{65600} * 128 * 2);
    auto mask = allocate(std::size_t{2048} * 2050 * 4);
    auto scores = allocate(std::size_t{512} * 65600 * 4);
    Probe probe;
    probe.s.block_k = keys.get();
    probe.s_ = {static_cast<float*>(query.get()),
                static_cast<std::uint32_t*>(mask.get()), static_cast<float*>(scores.get())};
    std::uint32_t position = 0;
    unsigned checked = 0;
    auto check = [&](std::uint32_t end, std::uint32_t token, bool selected,
                     std::uint32_t rows = 512, std::uint32_t batch = 2048,
                     bool ordinary = true, bool prefill = true) {
        native_calls = selected_calls = 0;
        std::string error;
        const bool ok = probe.run(batch, end - batch, rows, token, &position,
                                  ordinary, prefill, &error);
        assert(ok == (!selected || producer_ok));
        assert(native_calls == (selected ? 0u : 1u));
        assert(selected_calls == (selected ? 1u : 0u));
        assert(error.empty() == ok);
        ++checked;
    };
    for (std::uint32_t end : {2048u, 4096u, 6144u, 8192u, 16384u, 32768u,
                              65536u, 131072u, 262144u, 264192u}) {
        for (std::uint32_t token : {0u, 512u, 1024u, 1536u})
            check(end, token, enabled && end >= 8192 && end <= maximum);
    }
    check(8192, 0, false, 511);                    // Tail.
    check(8192, 0, false, 512, 1);                 // Decode/middle rows.
    check(8192, 0, false, 512, 2048, false);        // Nonordinary session.
    check(8192, 0, false, 512, 2048, true, false); // Captured route.
    probe.c.indexer_head_dim = 64;
    check(8192, 0, false);
    probe.c.indexer_head_dim = 128;
    probe.mask_words_ = 2049;
    check(8192, 0, false);
    probe.mask_words_ = 2050;
    probe.attention_route.max_blocks = 65536;
    check(8192, 0, false);
    probe.attention_route.max_blocks = 65600;
    producer_ok = false;
    check(8192, 0, enabled); // Accepted failure cannot retry native.
    producer_ok = true;
    check(8192, 0, enabled); // No sticky selector state from prior contexts.
    std::printf("Indexer composed dispatch: %u cases, enabled=%u; CPU-only\n",
                checked, static_cast<unsigned>(enabled));
}
