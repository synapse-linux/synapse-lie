/* SPDX-License-Identifier: MIT */
/* Actual provider delivery capability, independent of adapter compile flags. */
#include "lie/qwen_matrix.h"
#ifndef LIE_QWEN_Q8_CU_MODE_ENABLED
#define LIE_QWEN_Q8_CU_MODE_ENABLED 0
#endif
#ifndef LIE_QWEN_Q8_WEIGHT_HINT_ENABLED
#define LIE_QWEN_Q8_WEIGHT_HINT_ENABLED 0
#endif
#if LIE_QWEN_Q8_WEIGHT_HINT_ENABLED && !LIE_QWEN_Q8_CU_MODE_ENABLED
#error "The qualified weight hint requires the selected CU delivery"
#endif
lie_qwen_dense_route lie_qwen_model_q8_cu_route(void) {
#if LIE_QWEN_Q8_WEIGHT_HINT_ENABLED
    return LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT;
#elif LIE_QWEN_Q8_CU_MODE_ENABLED
    return LIE_QWEN_DENSE_Q8_K_CU_MODE;
#else
    return LIE_QWEN_DENSE_Q8_VEC;
#endif
}
