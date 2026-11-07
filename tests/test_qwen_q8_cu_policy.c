/* SPDX-License-Identifier: MIT */
/* Link the real provider capability under each supported build configuration. */
#include "lie/qwen_matrix.h"
#include <assert.h>
#include <stdio.h>
#ifndef LIE_TEST_Q8_EXPECTED_ROUTE
#error "Declare the expected linked provider route"
#endif
int main(void) {
    assert(lie_qwen_model_q8_cu_route()==LIE_TEST_Q8_EXPECTED_ROUTE);
    printf("{\"passed\":true,\"GPU_used\":false,\"linked_route\":%u}\n",
        (unsigned)lie_qwen_model_q8_cu_route());
    return 0;
}
