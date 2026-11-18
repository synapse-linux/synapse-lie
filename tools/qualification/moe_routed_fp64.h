/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_MOE_ROUTED_FP64_H
#define LIE_QUAL_MOE_ROUTED_FP64_H
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
size_t lie_qual_mr_fp64_count(unsigned,unsigned,unsigned,unsigned);
bool lie_qual_mr_fp64(const void *const [12],unsigned,unsigned,unsigned,unsigned,double *);
bool lie_qual_mr_fp64_fixture(void);
#endif
