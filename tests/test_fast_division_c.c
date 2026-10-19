/* SPDX-License-Identifier: MIT */
#include "lie/fast_division.h"
_Static_assert(sizeof(lie_fast_division_values)==3*sizeof(uint32_t),
               "Unexpected host division metadata layout");
bool lie_test_fast_division_c(uint64_t divisor, lie_fast_division_values *out) {
    return lie_fast_division_make(divisor,out);
}
