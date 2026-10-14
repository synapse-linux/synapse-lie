/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOOL_ARGUMENTS_H
#define LIE_TOOL_ARGUMENTS_H
#include "lie/executor.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const char *name, *value;
    size_t name_bytes, value_bytes;
    bool is_string;
} lie_tool_argument_view;
/* Resolve bounded legacy strings or explicit spans. Data remains borrowed;
 * refusal preserves *out. Both names and decoded string values are UTF-8 with
 * embedded NUL permitted. Raw JSON text is UTF-8 without literal NUL. */
bool lie_tool_argument_view_init(const lie_tool_argument *, lie_tool_argument_view *);
/* At most 128 distinct exact keys, aggregate input <=8MiB, complete finite
 * JSON for each non-string value, <=32 levels and <=32768 JSON events. No
 * normalization, HTTP, model, GPU, execution or mutation of arguments. */
bool lie_tool_arguments_valid(const lie_tool_call *);
/* Owned compact JSON with exact key/string lengths and raw non-string JSON
 * spellings preserved. Complete validation precedes publication; UTF-8 and
 * JSON escaping are locale-neutral. Output <=8MiB plus a trailing NUL, which
 * is not counted. Initialize *out=NULL; free after use. Refusal preserves
 * the output pointer and byte count. Outputs must not overlap argument storage. */
bool lie_tool_arguments_json(const lie_tool_call *, char **out, size_t *bytes);
#ifdef __cplusplus
}
#endif
#endif
