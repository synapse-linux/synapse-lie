/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROMPT_BUDGET_H
#define LIE_PROMPT_BUDGET_H
#include "lie/executor.h"
#include <stdbool.h>
#include <stdint.h>

#define LIE_PROMPT_BUDGET_ABI 1u
/* Latest retired job, including refused prompts. This is the owner's physical
 * prompt-preparation result, not a client estimate, KV allocation or successful
 * inference verdict. No input bytes, token IDs or provider error text. */
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint64_t job_id, context_tokens, prompt_tokens_required;
    uint32_t requested_output_tokens, output_limit;
    lie_status tokenizer_status;
    bool observed, prompt_tokens_valid, automatic_output, fits_context_budget;
} lie_prompt_budget_info;
#ifdef __cplusplus
extern "C" {
#endif
void lie_prompt_budget_info_init(lie_prompt_budget_info *);
#ifdef __cplusplus
}
#endif
#endif
