// SPDX-License-Identifier: MIT
// Private GB10 candidate. No exceptional arithmetic or new finite approximation.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "cuda_spark_hc_gate_literal_domain.h"
namespace lie_hc_bf16_gate_literal {
static __device__ const unsigned short values[LIE_HC_GATE_VALUES]={
#include "hc_bf16_gate_values.inc"
};
static __device__ __forceinline__ __nv_bfloat16 lookup(__nv_bfloat16 x) {
    const uint32_t code=lie_spark_hc_gate_literal_policy(__bfloat16_as_ushort(x));
    if(code&LIE_HC_GATE_LITERAL)return __ushort_as_bfloat16((unsigned short)code);
    return __ushort_as_bfloat16(__ldg(values+code));
}
}
