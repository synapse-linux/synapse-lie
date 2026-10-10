/* SPDX-License-Identifier: MIT */
/* Private runtime bindings for unchanged CPython3.12.3 numerical source.
 * No interpreter, model forward, locale-dependent strtod or worker thread. */
#ifndef LIE_JSON_FLOAT_PYTHON_H
#define LIE_JSON_FLOAT_PYTHON_H
#include <assert.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define Py_BUILD_CORE 1
#define PyAPI_FUNC(type) type
typedef ptrdiff_t Py_ssize_t;
typedef struct lie_unused_python_object PyObject;
#define _Py_dg_strtod lie_original_json_strtod
#define _Py_dg_dtoa lie_original_json_dtoa
#define _Py_dg_freedtoa lie_original_json_freedtoa
#define PyOS_double_to_string lie_original_json_double_to_string
void *lie_json_float_malloc(size_t);
void lie_json_float_free(void *);
void lie_json_float_runtime_error(void);
#define PyMem_Malloc lie_json_float_malloc
#define PyMem_Free lie_json_float_free
#define PyErr_NoMemory() lie_json_float_runtime_error()
#define PyErr_BadInternalCall() lie_json_float_runtime_error()
#define Py_ISDIGIT(c) ((unsigned char)(c)>='0' && (unsigned char)(c)<='9')
#define Py_UNREACHABLE() abort()
#include "../../third_party/cpython-f6650f9ad7-json-float/Include/pymath.h"
#include "../../third_party/cpython-f6650f9ad7-json-float/Include/pystrtod.h"
#include "pycore_dtoa.h"
_Static_assert(sizeof(double)==8 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024 && FLT_RADIX==2,
               "Original JSON numbers require IEEE754 binary64");
_Static_assert(FLT_EVAL_METHOD==0,"Original JSON numbers require binary64 expression precision");
#endif
