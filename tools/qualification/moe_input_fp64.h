/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_MOE_INPUT_FP64_H
#define LIE_QUAL_MOE_INPUT_FP64_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
/* Inputs: router weights/input F32, shared gate/up Q8_0, input Q8 tiles,
 * native shared output F16, shared down Q8_0. No CPU neural arithmetic. */
size_t lie_qual_moe_fp64_count(uint32_t,uint32_t,uint32_t,uint32_t);
bool lie_qual_moe_fp64(const void *const [7],uint32_t,uint32_t,uint32_t,uint32_t,double *);
bool lie_qual_moe_fp64_fixture(void);
#endif
