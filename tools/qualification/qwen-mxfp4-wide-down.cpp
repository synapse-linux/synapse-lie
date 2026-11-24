// SPDX-License-Identifier: MIT
#include "lie/gguf.h"
#include "lie/hip_qwen_routed.h"
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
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
    std::vector<uint8_t> weights = std::vector<uint8_t>(experts * output_width * groups * blocks);
    std::vector<uint16_t> half = std::vector<uint16_t>(tokens * input_width);
    std::vector<float> original = std::vector<float>(tokens * input_width);
    std::vector<int32_t> rows_in = std::vector<int32_t>(bounds.back(), -1);
    std::vector<int32_t> rows_out = std::vector<int32_t>(bounds.back(), -1);
    std::vector<float> expected = std::vector<float>((tokens + 1) * output_width, untouched);
    std::vector<double> absolute_sum = std::vector<double>(expected.size());
};

Inputs generate() {
    Inputs in;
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

void write(const std::string& name, const std::vector<float>& values) {
    std::ofstream file(name, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    if (!file)
        throw std::runtime_error("could not save numerical output");
}

bool trial(const Inputs& in, unsigned tile_rows) {
    std::vector<int32_t> tiles;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned j = 0; j < (in.counts[e] + tile_rows - 1) / tile_rows; ++j)
            tiles.push_back((int32_t)(e | (j << 16)));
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
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const std::string_view mode(argv[1]);
    if (mode == "--build-info") {
        std::cout << "qwen-mxfp4-wide-down gfx1151 exact-shape fixture v1\n";
        return 0;
    }
    if (mode != "--run")
        return 2;
    try {
        hipDeviceProp_t props{};
        check(hipGetDeviceProperties(&props, 0));
        if (std::string_view(props.gcnArchName).substr(0, 7) != "gfx1151")
            throw std::runtime_error("fixture requires gfx1151");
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
