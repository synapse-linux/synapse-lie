/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_PLE_TABLE_INTERNAL_H
#define LIE_QWEN4EXP_PLE_TABLE_INTERNAL_H
#include "lie/qwen4exp_ple_table.h"
lie_status lie_qwen4exp_ple_table_async_retain(lie_qwen4exp_ple_table *,lie_error *);
void lie_qwen4exp_ple_table_async_release(lie_qwen4exp_ple_table *);
#endif
