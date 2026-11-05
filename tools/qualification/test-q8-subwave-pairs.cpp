// SPDX-License-Identifier: MIT
// CPU coordinate/reduction/actual enqueue contracts; no GPU or model forward.
#include "q8-subwave-pairs-map.h"
#include "q8-subwave-pairs-binding.h"
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

namespace lie::qwen_hip::vector {
struct block_q8_0 {};
struct block_q8_1 {};
inline constexpr int mul_mat_vec_q8_subwave_pairs = 41;
}
using hipStream_t = void *;
struct dim3 {
    unsigned x, y, z;
    explicit dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
static unsigned launches, errors;
static int launch_error;
static dim3 seen_grid, seen_block;
static void *seen_stream;
static std::array<std::uintptr_t, 3> seen_arguments;
static void record(int kernel, dim3 grid, dim3 block, unsigned shared, void *stream,
    const void *weights, const void *input, void *output) {
    assert(kernel == 41 && shared == 0);
    ++launches;
    seen_grid = grid;
    seen_block = block;
    seen_stream = stream;
    seen_arguments = {reinterpret_cast<std::uintptr_t>(weights),
        reinterpret_cast<std::uintptr_t>(input), reinterpret_cast<std::uintptr_t>(output)};
}
static int last_error() { ++errors; return launch_error; }
constexpr int hipSuccess = 0;
#define hipGetLastError last_error
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    record(kernel, grid, block, shared, stream, __VA_ARGS__)
#include "q8-subwave-pairs-entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL

template<class T> using Rows = std::array<std::array<T, 32>, 2>;
template<class T, class Add>
static std::array<T, 2> native_tree(Rows<T> rows, Add add) {
    for (unsigned offset : {16u, 8u, 4u, 2u, 1u}) {
        const auto before = rows;
        for (unsigned row = 0; row < 2; ++row)
            for (unsigned lane = 0; lane < 32; ++lane)
                rows[row][lane] = add(before[row][lane], before[row][lane ^ offset]);
    }
    return {rows[0][0], rows[1][0]};
}
template<class T, class Add>
static std::array<T, 2> mapped_tree(const Rows<T> &rows, Add add,
    bool cross_rows = false, bool reverse_levels = false) {
    std::array<std::array<T, 2>, 32> state;
    for (unsigned thread = 0; thread < 32; ++thread)
        for (unsigned part = 0; part < 2; ++part) {
            const auto c = lie_q8_subwave_coordinate(thread, part, 0);
            state[thread][part] = rows[c.row_in_pair][c.logical_lane];
        }
    const std::array<unsigned, 4> ordered{8, 4, 2, 1}, reversed{1, 2, 4, 8};
    for (unsigned offset : reverse_levels ? reversed : ordered) {
        const auto before = state;
        for (unsigned thread = 0; thread < 32; ++thread)
            for (unsigned part = 0; part < 2; ++part)
                state[thread][part] = add(before[thread][part],
                    before[thread ^ ((cross_rows && offset == 8) ? 16 : offset)][part]);
    }
    return {add(state[0][0], state[0][1]), add(state[16][0], state[16][1])};
}
static float rounded_add(float a, float b) {
    volatile float result = a + b;
    return result;
}
int main() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::array<std::array<unsigned char, 2560>, 2> covered{};
    for (unsigned thread = 0; thread < 32; ++thread)
        for (unsigned step = 0; step < 10; ++step) {
            const auto first = lie_q8_subwave_coordinate(thread, 0, step);
            const auto second = lie_q8_subwave_coordinate(thread, 1, step);
            assert(first.kb == second.kb && first.row_in_pair == second.row_in_pair);
            for (unsigned part = 0; part < 2; ++part) {
                const auto c = lie_q8_subwave_coordinate(thread, part, step);
                assert(c.row_in_pair < 2 && c.logical_lane < 32 && c.kb < 80);
                assert(c.kqs < 8 && c.kqs % 2 == 0);
                for (unsigned byte = 0; byte < 8; ++byte) {
                    const unsigned k = c.kb * 32 + c.kqs * 4 + byte;
                    assert(k < 2560 && ++covered[c.row_in_pair][k] == 1);
                }
            }
        }
    for (const auto &row : covered) for (unsigned count : row) assert(count == 1);
    Rows<std::string> labels;
    for (unsigned row = 0; row < 2; ++row)
        for (unsigned lane = 0; lane < 32; ++lane)
            labels[row][lane] = "r" + std::to_string(row) + "l" + std::to_string(lane);
    const auto node = [](const std::string &a, const std::string &b) {
        return "(" + a + "+" + b + ")";
    };
    const auto reference = native_tree(labels, node);
    assert(mapped_tree(labels, node) == reference);
    assert(mapped_tree(labels, node, true) != reference);
    assert(mapped_tree(labels, node, false, true) != reference);
    std::uint32_t random = 0x6e27a15bu;
    unsigned float_pairs = 0;
    for (unsigned trial = 0; trial < 4096; ++trial) {
        Rows<float> input;
        for (unsigned row = 0; row < 2; ++row)
            for (unsigned lane = 0; lane < 32; ++lane) {
                random ^= random << 13; random ^= random >> 17; random ^= random << 5;
                const auto bits = (random & 0x807fffffu) | ((96u + (random % 64u)) << 23);
                input[row][lane] = std::bit_cast<float>(bits);
                if ((trial + lane + row) % 29 == 0)
                    input[row][lane] = std::bit_cast<float>(random & 0x80000000u);
            }
        const auto expected = native_tree(input, rounded_add);
        const auto actual = mapped_tree(input, rounded_add);
        for (unsigned row = 0; row < 2; ++row) {
            assert(std::bit_cast<std::uint32_t>(expected[row]) ==
                   std::bit_cast<std::uint32_t>(actual[row]));
            ++float_pairs;
        }
    }
    const auto pointer = [](std::uintptr_t x) { return reinterpret_cast<void *>(x); };
    unsigned valid = 0, refused = 0;
    for (unsigned m : {16384u, 13312u}) {
        lie_qwen_dense_request request{8, 2560, m, 1, false, 2560};
        lie_q8_subwave_pairs_binding binding{pointer(0x10000000), pointer(0x20000000),
            static_cast<float *>(pointer(0x21000000)), std::size_t(m) * 80 * 34,
            80 * 36, std::size_t(m) * 4};
        void *stream = pointer(0x30000000);
        assert(lie_qualify_q8_subwave_pairs(&binding, &request, true, stream) == 0);
        ++valid;
        assert(seen_grid.x == m / 2 && seen_grid.y == 1 && seen_grid.z == 1);
        assert(seen_block.x == 32 && seen_block.y == 1 && seen_block.z == 1);
        assert(seen_stream == stream);
        assert((seen_arguments == std::array<std::uintptr_t, 3>{0x10000000, 0x20000000, 0x21000000}));
        for (unsigned block = 0; block < m / 2; ++block)
            for (unsigned row = 0; row < 2; ++row)
                assert(block * 2 + row < m);
        const auto refuse = [&](const lie_q8_subwave_pairs_binding *b,
                                const lie_qwen_dense_request *r, bool ordinary) {
            const auto before = launches, queried = errors;
            assert(lie_qualify_q8_subwave_pairs(b, r, ordinary, stream) == -1);
            assert(launches == before && errors == queried);
            ++refused;
        };
        refuse(nullptr, &request, true);
        refuse(&binding, nullptr, true);
        refuse(&binding, &request, false);
        assert(!lie_q8_subwave_pairs_bind(&binding, &request, true, nullptr));
        for (unsigned field = 0; field < 6; ++field) {
            auto bad = request;
            switch (field) {
                case 0: bad.storage_type = 1; break;
                case 1: bad.k = 2048; break;
                case 2: bad.m = 640; break;
                case 3: bad.rows = 2; break;
                case 4: bad.prefill = true; break;
                default: bad.rows = 0; break;
            }
            refuse(&binding, &bad, true);
        }
        for (unsigned field = 0; field < 12; ++field) {
            auto bad = binding;
            switch (field) {
                case 0: bad.weights = nullptr; break;
                case 1: bad.input = nullptr; break;
                case 2: bad.output = nullptr; break;
                case 3: --bad.weight_bytes; break;
                case 4: --bad.input_bytes; break;
                case 5: --bad.output_bytes; break;
                case 6: bad.weights = pointer(0x10000001); break;
                case 7: bad.input = pointer(0x20000002); break;
                case 8: bad.output = static_cast<float *>(pointer(0x21000002)); break;
                case 9: bad.input = bad.weights; break;
                case 10: bad.output = static_cast<float *>(const_cast<void *>(bad.input)); break;
                default: bad.weights = pointer(UINTPTR_MAX - 1); break;
            }
            refuse(&bad, &request, true);
        }
        lie_q8_subwave_pairs_plan poison;
        std::memset(&poison, 0xa5, sizeof poison);
        const auto before = poison;
        assert(!lie_q8_subwave_pairs_bind(&binding, &request, false, &poison));
        assert(std::memcmp(&poison, &before, sizeof poison) == 0);
        launch_error = 1;
        const auto count = launches, queried = errors;
        assert(lie_qualify_q8_subwave_pairs(&binding, &request, true, stream) == -3);
        assert(launches == count + 1 && errors == queried + 1);
        launch_error = 0;
    }
    std::printf("{\"CPU_only\":true,\"GPU_used\":false,\"model_inference\":false,"
        "\"owned_weight_positions\":5120,\"exact_symbolic_trees\":2,"
        "\"rejected_wrong_trees\":2,\"bit_exact_FP32_reductions\":%u,"
        "\"actual_enqueue_recordings\":%u,\"pre_enqueue_refusals\":%u,"
        "\"sticky_enqueue_error\":true}\n", float_pairs, valid, refused);
}
