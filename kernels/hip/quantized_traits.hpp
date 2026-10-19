// SPDX-License-Identifier: MIT
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Selected ggml-org/llama.cpp MIT helpers, via the pinned Gufo HIP adaptation.
// ggml pin5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a; see port provenance.
// Shared numerical primitives only; no upstream runtime/model/state types.
#ifndef LIE_HIP_QUANTIZED_TRAITS_HPP
#define LIE_HIP_QUANTIZED_TRAITS_HPP
#include "lie/quantized_geometry.h"
#include <cstdint>
namespace lie::hip_quantized {
template<int block_values, int ratio, int words> struct format_geometry {
    static constexpr int qk=block_values, qr=ratio, qi=words;
};
template<int block_values, int ratio> struct format_geometry<block_values,ratio,0> {
    static constexpr int qk=block_values, qr=ratio;
};
template<std::uint32_t storage> struct format_traits;
#pragma push_macro("LIE_DEFINE_QUANTIZED_TRAIT")
#undef LIE_DEFINE_QUANTIZED_TRAIT
#define LIE_DEFINE_QUANTIZED_TRAIT(storage, block_values, ratio, words) \
    template<> struct format_traits<storage>:format_geometry<block_values,ratio,words>{};
LIE_QUANTIZED_GEOMETRY(LIE_DEFINE_QUANTIZED_TRAIT)
#pragma pop_macro("LIE_DEFINE_QUANTIZED_TRAIT")
}
#endif
