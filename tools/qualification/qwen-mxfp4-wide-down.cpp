// SPDX-License-Identifier: MIT
#include "lie/gguf.h"
#include "lie/hip_qwen_moe_vector.h"
#include "lie/hip_qwen_routed.h"
#include <hip/hip_runtime_api.h>
#if LIE_QWEN_MXFP4_MMQ_ENABLED
#include "lie/hip_gpu_scratch.h"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr unsigned input_width = 640, output_width = 2560, groups = input_width / 32;
constexpr unsigned blocks = 17, experts = 3, tokens = 236;
constexpr float untouched = -10000000.0f;
constexpr uint16_t untouched_half = 0x7e00;
constexpr std::array<int, 16> decoder{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

void check(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(hipGetErrorString(status));
}

template<typename T>
class Device {
public:
    explicit Device(const std::vector<T>& host) : size_(host.size()) {
        check(hipMalloc(reinterpret_cast<void **>(&data), size_ * sizeof(T)));
        const hipError_t status = hipMemcpy(data, host.data(), size_ * sizeof(T), hipMemcpyHostToDevice);
        if (status != hipSuccess) {
            (void)hipFree(data);
            check(status);
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)hipFree(data); }
    std::vector<T> read() const {
        std::vector<T> values(size_);
        check(hipMemcpy(values.data(), data, size_ * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }
    T *data = nullptr;
private:
    size_t size_;
};

size_t weight_block(unsigned e, unsigned row, unsigned group) {
    return ((size_t)e * output_width * groups + row * groups + group) * blocks;
}

struct Inputs {
    const std::vector<int32_t> bounds{0, 0, 176, 256};
    const std::array<unsigned, experts> counts{0, 171, 65};
    std::vector<uint8_t> weights;
    std::vector<uint16_t> half = std::vector<uint16_t>(tokens * input_width);
    std::vector<float> original = std::vector<float>(tokens * input_width);
    std::vector<int32_t> rows_in = std::vector<int32_t>(bounds.back(), -1);
    std::vector<int32_t> rows_out = std::vector<int32_t>(bounds.back(), -1);
    std::vector<float> expected = std::vector<float>((tokens + 1) * output_width, untouched);
    std::vector<double> absolute_sum = std::vector<double>(expected.size());
};

Inputs routed_inputs() {
    Inputs in;
    constexpr std::array<uint16_t, 5> half_bits{0,0x3400,0xb800,0x3c00,0xc000};
    constexpr std::array<float, 5> float_values{0,0.25f,-0.5f,1.0f,-2.0f};
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned k = 0; k < input_width; ++k) {
            const auto value = (t * 7 + k * 3 + k / 17) % half_bits.size();
            in.half[t * input_width + k] = half_bits[value];
            in.original[t * input_width + k] = float_values[value];
        }
    unsigned slot = 0;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned t = 0; t < in.counts[e]; ++t, ++slot) {
            in.rows_in[in.bounds[e] + t] = (slot * 37 + 19) % tokens;
            in.rows_out[in.bounds[e] + t] = (slot * 67 + 11) % tokens;
        }
    return in;
}

Inputs generate() {
    auto in = routed_inputs();
    in.weights.resize(experts * output_width * groups * blocks);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned row = 0; row < output_width; ++row)
            for (unsigned g = 0; g < groups; ++g) {
                const size_t offset = weight_block(e, row, g);
                in.weights[offset] = row % 113u == 0 || (row + e + g) % 31u == 0 ? 0 :
                    116 + (row * 7 + e * 9 + g * 3) % 20;
                for (unsigned col = 0; col < 16; ++col) {
                    const unsigned lo = (row + 3 * col + e * 5 + g * 7) & 15u;
                    const unsigned hi = (row * 5 + 7 * col + e * 9 + g * 3 + 1) & 15u;
                    in.weights[offset + 1 + col] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
    return in;
}

void reference(Inputs& in) {
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned t = 0; t < in.counts[e]; ++t) {
            const auto src = in.rows_in[in.bounds[e] + t], dst = in.rows_out[in.bounds[e] + t];
            for (unsigned row = 0; row < output_width; ++row) {
                double sum = 0.0, absolute = 0.0;
                for (unsigned g = 0; g < groups; ++g) {
                    const auto *block = in.weights.data() + weight_block(e, row, g);
                    const double scale = std::ldexp(1.0, (int)block[0] - 128);
                    for (unsigned col = 0; col < 32; ++col) {
                        const unsigned code = (block[1 + (col & 15u)] >> (col < 16 ? 0 : 4)) & 15u;
                        const double product = decoder[code] * scale * in.original[src * input_width + g * 32 + col];
                        sum += product;
                        absolute += std::abs(product);
                    }
                }
                in.expected[dst * output_width + row] = static_cast<float>(sum);
                in.absolute_sum[dst * output_width + row] = absolute;
            }
        }
}


bool compare(const Inputs& in, const std::vector<float>& actual, double *max_abs, size_t *bad) {
    *max_abs = 0.0;
    *bad = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs((double)actual[i] - in.expected[i]);
        *max_abs = std::max(*max_abs, error);
        const double limit = 2e-6 * in.absolute_sum[i] + std::ldexp(1.0, -144);
        if (!std::isfinite(actual[i]) || (in.expected[i] == untouched ? actual[i] != untouched : error > limit)) {
            if (++*bad == 1)
                std::cerr << "first mismatch index=" << i << " actual=" << actual[i] <<
                    " expected=" << in.expected[i] << " limit=" << limit << '\n';
        }
    }
    return *bad == 0;
}

template<typename T>
void write(const std::string& name, const std::vector<T>& values) {
    std::ofstream file(name, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
    if (!file)
        throw std::runtime_error("could not save numerical output");
}

struct alignas(4) Q8Block {
    uint16_t delta, sum;
    std::array<int8_t, 32> quants;
};
static_assert(sizeof(Q8Block) == 36);

#if LIE_QWEN_MXFP4_MMQ_ENABLED
bool mxfp4_mmq_trial() {
    auto in = generate();
    for (unsigned t = 0; t < tokens; ++t)
        for (unsigned g = 0; g < groups; ++g) {
            const float step = std::ldexp(1.0f, -10 + static_cast<int>((t + g) % 8));
            float *input = in.original.data() + t * input_width + g * 32;
            for (unsigned k = 0; k < 32; ++k)
                input[k] = k == 0 ? 127.0f * step :
                    static_cast<float>(static_cast<int>((13*t + 27*g + 17*k) % 251) - 125) * step;
        }
    // The two launchers consume slot-major input. Preserve the
    // fixture's nontrivial source, expert and destination permutations.
    std::vector<float> slot_input(tokens * input_width);
    std::vector<int32_t> ids(tokens);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned t = 0; t < in.counts[e]; ++t) {
            const auto src = in.rows_in[in.bounds[e] + t];
            const auto dst = in.rows_out[in.bounds[e] + t];
            std::copy_n(in.original.data() + src * input_width, input_width,
                        slot_input.data() + dst * input_width);
            ids[dst] = static_cast<int32_t>(e);
        }
    reference(in);
    Device weights(in.weights);
    Device input(slot_input);
    Device route(ids);
    const std::vector<float> guard(in.expected.size(), untouched);
    Device vector_output(guard), mmq_output(guard);
    lie_gpu_scratch *scratch = nullptr;
    lie_error status{};
    if (qfn_mmq_init(0) != 0 ||
        lie_hip_gpu_scratch_open(0, nullptr, &scratch, &status) != LIE_OK)
        throw std::runtime_error("MMQ scratch initialization failed");
    const int vector_rc = lie_qwen_mmq_moe_vec(scratch, LIE_GGUF_MXFP4, weights.data,
        input.data, route.data, vector_output.data, output_width, input_width, tokens, experts, 1, nullptr);
    const int matrix_rc = vector_rc == 0 ?
        lie_qwen_mmq_mxfp4_moe_raw(scratch, weights.data, input.data, route.data,
            mmq_output.data, output_width, input_width, tokens, experts, 1, nullptr, {171, 64}) : -1;
    const auto close_rc = lie_gpu_scratch_close(&scratch, &status);
    if (vector_rc != 0 || matrix_rc != 0 || close_rc != LIE_OK)
        throw std::runtime_error("MXFP4 fixture projection or retirement failed");
    const auto vector = vector_output.read();
    const auto matrix = mmq_output.read();
    write("mxfp4-mmq-reference.f32", in.expected);
    write("mxfp4-mmq-absolute-sum.f64", in.absolute_sum);
    write("mxfp4-mmq-vector.f32", vector);
    write("mxfp4-mmq-matrix.f32", matrix);
    double vector_error = 0.0, matrix_error = 0.0, delta = 0.0;
    size_t vector_bad = 0, matrix_bad = 0;
    const bool before = compare(in, vector, &vector_error, &vector_bad);
    const bool after = compare(in, matrix, &matrix_error, &matrix_bad);
    for (size_t i = 0; i < vector.size(); ++i)
        delta = std::max(delta, static_cast<double>(std::abs(vector[i] - matrix[i])));
    auto corrupted = matrix;
    corrupted.back() = 0.0f;
    double corrupt_error = 0.0;
    size_t corrupt_bad = 0;
    const bool negative = !compare(in, corrupted, &corrupt_error, &corrupt_bad);
    std::cout << "mmq values=" << (size_t)tokens * output_width << " guard=" << output_width
              << " vector_bad=" << vector_bad << " matrix_bad=" << matrix_bad
              << " vector_max_abs=" << vector_error << " matrix_max_abs=" << matrix_error
              << " vector_matrix_max_abs=" << delta << " negative_rejected=" << negative << '\n';
    return before && after && negative && corrupt_bad == 1;
}
#endif

void mxfp4_q8_vector_trial() {
    constexpr uint32_t slots = 2048 * 10;
    constexpr uint32_t input_stride = 32;
    constexpr uint32_t guard = 0x7fc12345u;
    constexpr std::array<uint16_t, 7> scales{0, 1, 0x2800, 0x3555, 0x3c00, 0x4200, 0x7bff};
    const auto weights = generate().weights;
    std::vector<Q8Block> activations(size_t(slots) * input_stride);
    std::vector<int32_t> ids(slots);
    for (uint32_t slot = 0; slot < slots; ++slot) {
        ids[slot] = slot % 127 == 0 ? -1 : int32_t((slot * 7 + slot / 13) % experts);
        for (uint32_t group = 0; group < input_stride; ++group) {
            auto& block = activations[size_t(slot) * input_stride + group];
            block.delta = scales[(slot * 3 + group * 5 + slot / 41) % scales.size()];
            for (uint32_t k = 0; k < block.quants.size(); ++k)
                block.quants[k] = int8_t(int((slot * 37 + group * 19 + k * 17 + k * k) % 255) - 127);
        }
    }
    Device device_weights(weights);
    Device input(activations);
    Device routed(ids);
    Device output(std::vector<float>(size_t(slots + 1) * output_width, std::bit_cast<float>(guard)));
    const lie_qwen_moe_vector_shape shape{LIE_GGUF_MXFP4, input_width, output_width,
                                         slots, 1, input_stride, false, false};
    if (!lie_hip_qwen_moe_vector(&shape, device_weights.data, nullptr, input.data,
                                routed.data, nullptr, output.data, nullptr))
        throw std::runtime_error("MXFP4 Q8_1 vector dispatch refused the original geometry");
    check(hipDeviceSynchronize());
    const auto actual = output.read();
    for (uint32_t slot = 0; slot < slots; ++slot) {
        for (uint32_t row = 0; row < output_width; ++row) {
            const float value = actual[size_t(slot) * output_width + row];
            if (!std::isfinite(value) || (ids[slot] < 0 && value != 0.0f))
                throw std::runtime_error("Invalid MXFP4 output slot");
        }
    }
    for (size_t i = size_t(slots) * output_width; i < actual.size(); ++i)
        if (std::bit_cast<uint32_t>(actual[i]) != guard)
            throw std::runtime_error("MXFP4 output guard changed");
    write("mxfp4-q8-vector.f32", actual);
    std::cout << "MXFP4 Q8_1 values=" << size_t(slots) * output_width
              << " guard=" << output_width << '\n';
}

std::vector<int32_t> tile_map(const Inputs& in, unsigned tile_rows) {
    std::vector<int32_t> tiles;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned j = 0; j < (in.counts[e] + tile_rows - 1) / tile_rows; ++j)
            tiles.push_back((int32_t)(e | (j << 16)));
    return tiles;
}

bool trial(const Inputs& in, unsigned tile_rows) {
    const auto tiles = tile_map(in, tile_rows);
    Device weights(in.weights);
    Device input(in.half);
    Device tile(tiles), bounds(in.bounds), rows_in(in.rows_in), rows_out(in.rows_out);
    Device output(std::vector<float>(in.expected.size(), untouched));
    const lie_qwen_routed_request request{LIE_QWEN_ROUTED_MXFP4_WIDE_DOWN,
        LIE_GGUF_MXFP4, tile_rows, (uint32_t)tiles.size(), output_width, input_width, false};
    const lie_qwen_routed_bindings binding{weights.data, nullptr, input.data, nullptr, nullptr,
        tile.data, bounds.data, rows_in.data, rows_out.data, output.data, nullptr};
    if (!lie_hip_qwen_routed(&request, &binding, nullptr))
        throw std::runtime_error("MXFP4 dispatch refused the exact fixture geometry");
    check(hipDeviceSynchronize());
    auto actual = output.read();
    write("mxfp4-bn" + std::to_string(tile_rows) + ".f32", actual);
    double max_abs;
    size_t bad;
    const bool pass = compare(in, actual, &max_abs, &bad);
    std::cout << "bn=" << tile_rows << " tiles=" << tiles.size() <<
        " compared=" << actual.size() << " errors=" << bad << " max_abs=" << max_abs << '\n';
    return pass;
}

void store_half(uint8_t *out, float value) {
    const auto bits = std::bit_cast<uint16_t>(static_cast<_Float16>(value));
    out[0] = static_cast<uint8_t>(bits);
    out[1] = static_cast<uint8_t>(bits >> 8);
}

float load_half(const uint8_t *in) {
    const auto bits = static_cast<uint16_t>(in[0] | (in[1] << 8));
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

// Use exact dyadic scales, biases and activations. The dot then fits in
// the F32 significand before the single round-to-nearest binary16 store.
template<bool Q5>
void gufo_operands(Inputs& in) {
    constexpr unsigned bytes = Q5 ? 24 : 34;
    in.weights.assign(experts * output_width * groups * bytes, 0);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned r = 0; r < output_width; ++r)
            for (unsigned g = 0; g < groups; ++g) {
                auto *block = in.weights.data() + ((e * output_width + r) * groups + g) * bytes;
                const float scale = std::ldexp(1.0f, -8 - static_cast<int>((e + r + g) % 3));
                store_half(block, scale);
                if constexpr (Q5)
                    store_half(block + 2, scale * static_cast<float>(static_cast<int>((r + g) % 9) - 4));
                for (unsigned col = 0; col < 32; ++col) {
                    const unsigned code = (r * 19 + e * 41 + g * 29 + col * 53 + col / 3) & 255u;
                    if constexpr (Q5) {
                        block[4 + col / 8] |= static_cast<uint8_t>(((code >> 4) & 1u) << (col & 7u));
                        block[8 + col % 16] |= static_cast<uint8_t>((code & 15u) << (col < 16 ? 0 : 4));
                    } else {
                        block[2 + col] = static_cast<uint8_t>(code);
                    }
                }
            }
}

template<bool Q5>
std::vector<uint16_t> gufo_reference(const Inputs& in) {
    constexpr unsigned bytes = Q5 ? 24 : 34;
    std::vector<uint16_t> expected((tokens + 1) * output_width, untouched_half);
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned t = 0; t < in.counts[e]; ++t) {
            const auto src = in.rows_in[in.bounds[e] + t], dst = in.rows_out[in.bounds[e] + t];
            const float *input = in.original.data() + src * input_width;
            for (unsigned r = 0; r < output_width; ++r) {
                float sum = 0.0f;
                for (unsigned g = 0; g < groups; ++g) {
                    const auto *block = in.weights.data() + ((e * output_width + r) * groups + g) * bytes;
                    const float scale = load_half(block);
                    const float bias = Q5 ? load_half(block + 2) : 0.0f;
                    for (unsigned col = 0; col < 32; ++col) {
                        int code;
                        if constexpr (Q5) {
                            const int low = (block[8 + col % 16] >> (col < 16 ? 0 : 4)) & 15;
                            const int high = (block[4 + col / 8] >> (col & 7)) & 1;
                            code = low | (high << 4);
                        } else {
                            const int raw = block[2 + col];
                            code = raw >= 128 ? raw - 256 : raw;
                        }
                        sum += (scale * code + bias) * input[g * 32 + col];
                    }
                }
                expected[dst * output_width + r] = std::bit_cast<uint16_t>(static_cast<_Float16>(sum));
            }
        }
    return expected;
}

template<bool Q5>
bool gufo_trial(bool run_device) {
    auto in = routed_inputs();
    gufo_operands<Q5>(in);
    const auto expected = gufo_reference<Q5>(in);
    const std::string name = Q5 ? "q5_1" : "q8_0";
    const size_t stores = std::count_if(expected.begin(), expected.end(),
        [](uint16_t bits) { return bits != untouched_half; });
    if (stores != tokens * output_width)
        throw std::runtime_error("Gufo oracle did not preserve the output guard row");
    constexpr std::array<size_t, 4> samples{
        11 * output_width, 73 * output_width + 127,
        140 * output_width + 128, 180 * output_width + 2559};
    // Independent rational dot products rounded to binary16.
    constexpr std::array<uint16_t, 4> known = Q5 ?
        std::array<uint16_t, 4>{0xc559, 0xc5a9, 0xc59a, 0xc52e} :
        std::array<uint16_t, 4>{0xc59c, 0xc65c, 0xc683, 0xc6f0};
    for (size_t i = 0; i < samples.size(); ++i)
        if (expected[samples[i]] != known[i])
            throw std::runtime_error("Gufo oracle differs from the exact dot product");
    std::cout << name << " oracle_stores=" << stores << " guard=" << output_width << '\n';
    if (!run_device)
        return true;
    Device weights(in.weights);
    Device input(in.half);
    Device bounds(in.bounds), rows_in(in.rows_in), rows_out(in.rows_out);
    bool ok = true;
    write(name + "-reference.f16", expected);
    for (const unsigned bn : {64u, 128u}) {
        const auto tiles = tile_map(in, bn);
        Device tile(tiles);
        Device output(std::vector<uint16_t>(expected.size(), untouched_half));
        const lie_qwen_routed_request request{
            bn == 64 ? LIE_QWEN_ROUTED_F16 : LIE_QWEN_ROUTED_F16_WIDE_DOWN,
            Q5 ? LIE_GGUF_Q5_1 : LIE_GGUF_Q8_0, bn, static_cast<uint32_t>(tiles.size()),
            output_width, input_width, false};
        const lie_qwen_routed_bindings binding{weights.data, nullptr, input.data, nullptr, nullptr,
            tile.data, bounds.data, rows_in.data, rows_out.data, nullptr, output.data};
        if (!lie_hip_qwen_routed(&request, &binding, nullptr))
            throw std::runtime_error("Gufo down dispatch refused the exact fixture geometry");
        check(hipDeviceSynchronize());
        const auto actual = output.read();
        write(name + "-bn" + std::to_string(bn) + ".f16", actual);
        size_t differences = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i] && ++differences == 1)
                std::cerr << name << " bn=" << bn << " first mismatch index=" << i
                          << " actual_bits=" << actual[i] << " expected_bits=" << expected[i] << '\n';
        }
        std::cout << name << " bn=" << bn << " compared=" << actual.size()
                  << " bit_errors=" << differences << '\n';
        ok &= differences == 0;
    }
    return ok;
}
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const std::string_view mode(argv[1]);
    if (mode == "--build-info") {
        std::cout << "qwen-mxfp4-wide-down gfx1151 exact-shape fixture v1\n";
        return 0;
    }
    if (mode != "--run" && mode != "--run-gufo" && mode != "--verify-gufo-oracle" &&
#if LIE_QWEN_MXFP4_MMQ_ENABLED
        mode != "--run-mxfp4-mmq" &&
#endif
        mode != "--run-q8-mxfp4")
        return 2;
    try {
        if (mode == "--verify-gufo-oracle")
            return gufo_trial<true>(false) && gufo_trial<false>(false) ? 0 : 1;
        hipDeviceProp_t props{};
        check(hipGetDeviceProperties(&props, 0));
        if (std::string_view(props.gcnArchName).substr(0, 7) != "gfx1151")
            throw std::runtime_error("fixture requires gfx1151");
#if LIE_QWEN_MXFP4_MMQ_ENABLED
        if (mode == "--run-mxfp4-mmq")
            return mxfp4_mmq_trial() ? 0 : 1;
#endif
        if (mode == "--run-q8-mxfp4") {
            mxfp4_q8_vector_trial();
            return 0;
        }
        if (mode == "--run-gufo") {
            const bool q5 = gufo_trial<true>(true);
            const bool q8 = gufo_trial<false>(true);
            return q5 && q8 ? 0 : 1;
        }
        auto inputs = generate();
        reference(inputs);
        write("mxfp4-reference.f32", inputs.expected);
        auto corrupted = inputs.expected;
        corrupted[0] += 1.0f;
        double max_abs;
        size_t errors;
        if (compare(inputs, corrupted, &max_abs, &errors) || errors != 1)
            throw std::runtime_error("oracle did not reject its negative control");
        std::cout << "negative_control=PASS\n";
        const bool first = trial(inputs, 64);
        const bool second = trial(inputs, 128);
        return first && second ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
