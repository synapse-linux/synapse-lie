/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_HC_FFN_FP64_H
#define LIE_QUAL_HC_FFN_FP64_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
/* Nine borrowed input spans: down weights/input F16, native down F32,
 * up weights/low F16, normalized/inject weights/native mixed F32, packed Q8.
 * Original model arithmetic is GPU only; no fallback after failure. */
size_t lie_qual_ffn_fp64_count(uint32_t rows,uint32_t hidden,uint32_t rank);
bool lie_qual_ffn_fp64(const void *const inputs[9],uint32_t rows,uint32_t hidden,
    uint32_t rank,double *output);
bool lie_qual_ffn_fp64_fixture(void);
#endif
