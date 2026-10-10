/* SPDX-License-Identifier: MIT */
#ifndef LIE_JSON_FLOAT_H
#define LIE_JSON_FLOAT_H
#include "lie/executor.h"
size_t lie_json_float_storage(void);
lie_status lie_json_float_init(void *,size_t,lie_error *);
/* Input is a validated, NUL-terminated finite JSON number (or Python's JSON
 * NaN/Infinity extension). Output copies the original json float repr.
 * Fixed owner storage and finite scratch are independent of model memory. */
lie_status lie_json_float_format(void *,const char *,char *,size_t,size_t *,double *,lie_error *);
void lie_json_float_close(void *);
size_t lie_json_float_peak(void *);
#endif
