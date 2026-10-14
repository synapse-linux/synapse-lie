/* SPDX-License-Identifier: MIT */
#ifndef LIE_JSON_FLOAT_PYSTATE_H
#define LIE_JSON_FLOAT_PYSTATE_H
#include "Python.h"
/* Original dtoa requires only this state, not a Python interpreter. */
typedef struct {struct _dtoa_state dtoa;} PyInterpreterState;
PyInterpreterState *lie_json_float_current_state(void);
#define _PyInterpreterState_GET lie_json_float_current_state
#endif
