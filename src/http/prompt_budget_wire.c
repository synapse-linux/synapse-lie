/* SPDX-License-Identifier: MIT */
#include "prompt_budget_wire.h"

json_object *lie_http_prompt_budget_json(const lie_prompt_budget_info *info) {
    if (!info || info->abi_version != LIE_PROMPT_BUDGET_ABI ||
        info->struct_bytes != sizeof(*info))
        return NULL;
    json_object *j=json_object_new_object();
    if (!j) return NULL;
    json_object_object_add(j,"job_id",json_object_new_uint64(info->job_id));
    json_object_object_add(j,"observed",json_object_new_boolean(info->observed));
    json_object_object_add(j,"prompt_tokens_valid",json_object_new_boolean(info->prompt_tokens_valid));
    json_object_object_add(j,"prompt_tokens_required",info->observed&&info->prompt_tokens_valid?
        json_object_new_uint64(info->prompt_tokens_required):NULL);
#define BUDGET_UINT(name) json_object_object_add(j,#name,info->observed?json_object_new_uint64(info->name):NULL)
    BUDGET_UINT(context_tokens);BUDGET_UINT(requested_output_tokens);BUDGET_UINT(output_limit);
#undef BUDGET_UINT
    json_object_object_add(j,"tokenizer_status",info->observed?json_object_new_int(info->tokenizer_status):NULL);
    json_object_object_add(j,"automatic_output",info->observed?json_object_new_boolean(info->automatic_output):NULL);
    json_object_object_add(j,"fits_context_budget",info->observed?json_object_new_boolean(info->fits_context_budget):NULL);
    return j;
}
