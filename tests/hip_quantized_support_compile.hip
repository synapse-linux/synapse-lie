// SPDX-License-Identifier: MIT
// Compiler-only original metadata and owned support. No GPU command runs.
#include "qfn_mmq_prelude.h"
namespace original_support {
#include "common.hpp"
}
#include "quantized_support.hpp"
#include "quantized_traits.hpp"
#include "lie/fast_division.h"
namespace owned=lie::hip_quantized;
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_F16>::qk==owned::format_traits<1>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_F16>::qr==owned::format_traits<1>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q1_0>::qk==owned::format_traits<41>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q1_0>::qr==owned::format_traits<41>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q1_0>::qi==owned::format_traits<41>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_0>::qk==owned::format_traits<2>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_0>::qr==owned::format_traits<2>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_0>::qi==owned::format_traits<2>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_1>::qk==owned::format_traits<3>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_1>::qr==owned::format_traits<3>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_1>::qi==owned::format_traits<3>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_0>::qk==owned::format_traits<6>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_0>::qr==owned::format_traits<6>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_0>::qi==owned::format_traits<6>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_1>::qk==owned::format_traits<7>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_1>::qr==owned::format_traits<7>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_1>::qi==owned::format_traits<7>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q8_0>::qk==owned::format_traits<8>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q8_0>::qr==owned::format_traits<8>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q8_0>::qi==owned::format_traits<8>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_MXFP4>::qk==owned::format_traits<39>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_MXFP4>::qr==owned::format_traits<39>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_MXFP4>::qi==owned::format_traits<39>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_NVFP4>::qk==owned::format_traits<40>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_NVFP4>::qr==owned::format_traits<40>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_NVFP4>::qi==owned::format_traits<40>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q2_K>::qk==owned::format_traits<10>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q2_K>::qr==owned::format_traits<10>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q2_K>::qi==owned::format_traits<10>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q3_K>::qk==owned::format_traits<11>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q3_K>::qr==owned::format_traits<11>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q3_K>::qi==owned::format_traits<11>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_K>::qk==owned::format_traits<12>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_K>::qr==owned::format_traits<12>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q4_K>::qi==owned::format_traits<12>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_K>::qk==owned::format_traits<13>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_K>::qr==owned::format_traits<13>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q5_K>::qi==owned::format_traits<13>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q6_K>::qk==owned::format_traits<14>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q6_K>::qr==owned::format_traits<14>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_Q6_K>::qi==owned::format_traits<14>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XXS>::qk==owned::format_traits<16>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XXS>::qr==owned::format_traits<16>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XXS>::qi==owned::format_traits<16>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XS>::qk==owned::format_traits<17>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XS>::qr==owned::format_traits<17>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_XS>::qi==owned::format_traits<17>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_S>::qk==owned::format_traits<22>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_S>::qr==owned::format_traits<22>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ2_S>::qi==owned::format_traits<22>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_XXS>::qk==owned::format_traits<18>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_XXS>::qr==owned::format_traits<18>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_XXS>::qi==owned::format_traits<18>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_S>::qk==owned::format_traits<19>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_S>::qr==owned::format_traits<19>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_S>::qi==owned::format_traits<19>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_M>::qk==owned::format_traits<29>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_M>::qr==owned::format_traits<29>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ1_M>::qi==owned::format_traits<29>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_NL>::qk==owned::format_traits<20>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_NL>::qr==owned::format_traits<20>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_NL>::qi==owned::format_traits<20>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_XS>::qk==owned::format_traits<23>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_XS>::qr==owned::format_traits<23>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ4_XS>::qi==owned::format_traits<23>::qi);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_S>::qk==owned::format_traits<21>::qk);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_S>::qr==owned::format_traits<21>::qr);
static_assert(original_support::ggml_hip_type_traits<original_support::GGML_TYPE_IQ3_S>::qi==owned::format_traits<21>::qi);
template<typename T>concept has_words=requires{T::qi;};
static_assert(!has_words<owned::format_traits<1>>);
