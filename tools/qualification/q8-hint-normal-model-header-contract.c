/* SPDX-License-Identifier: MIT */
/* Bind qualification-reader literals to the actual shared C17 public headers. */
#include "lie/qwen_matrix.h"
_Static_assert(LIE_KERNEL_PLAN_ABI == 2u, "Kernel-plan ABI changed");
_Static_assert(LIE_KERNEL_PLAN_MAX_ENTRIES == 128u, "Kernel-plan bound changed");
_Static_assert(LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT == 13, "Hint route changed");
_Static_assert(LIE_QWEN_POLICY_Q8_WEIGHT_HINT == 14, "Hint policy changed");
