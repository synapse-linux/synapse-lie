// SPDX-License-Identifier: MIT
// Fixture-only access to the hash-bound original generic row quantizer.
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq_prelude.h"
#include "lie/qwen_vector.h"
namespace qfn_mmq {
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/quantize.hpp"
}
extern "C" void lie_fixture_original_q8_1(const float* x,void* output,
    const lie_qwen_q8_1_view* v,void* stream) {
  qfn_mmq::quantize_row_q8_1_hip(x,nullptr,output,qfn_mmq::GGML_TYPE_Q8_0,
    v->columns,v->stride_row,v->stride_plane,v->stride_group,v->padded_columns,
    v->rows,v->planes,v->groups,static_cast<hipStream_t>(stream));
}
