/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/tool_format.h"
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Existing providers remain linkable without claiming a new sampler binding.
 * CUDA/HIP supply strong model-facing implementations when bound. */
__attribute__((weak)) uint32_t lie_model_tool_syntax_supported(lie_model *m) {
  (void)m; return 0;
}

/* Identity is computed before selecting a resident slot. */
lie_status lie_core_prepare_scope(lie_job *j, lie_vision_prompt *vision,
                                  lie_error *error) {
  lie_status rc = vision ? lie_vision_prompt_cache_scope(vision, j->semantic_scope, error)
              : LIE_OK;
  if (rc == LIE_OK && j->prefill.chunk_tokens != j->prefill.capacity_tokens) {
    /* Chunk boundaries may change provider rounding. Keep the existing scope
     * byte-identical for the old capacity==chunk path; otherwise bind the
     * immutable job choice before composing vision/steering cache identity. */
    unsigned char input[52] = {'L','I','E','-','P','R','E','F','I','L','L',1};
    unsigned char scope[32]; unsigned bytes = 0;
    memcpy(input + 16, j->semantic_scope, 32);
    for (unsigned k=0;k<4;++k)
      input[48+k]=(unsigned char)(j->prefill.chunk_tokens>>(8*k));
    if (!EVP_Digest(input,sizeof(input),scope,&bytes,EVP_sha256(),NULL) || bytes!=32) {
      rc=LIE_RESOURCE_LIMIT;
      snprintf(error->message,sizeof(error->message),"prefill cache identity unavailable");
    } else memcpy(j->semantic_scope,scope,32);
  }
  memcpy(j->cache_scope,j->semantic_scope,32);
  return rc;
}

/* Admission configures one provider sequence before publishing it to the
 * owner slot. Keep the caller's prompt handle synchronized with retirement. */
lie_status lie_core_configure_sequence(lie_core *w, lie_job *j,
                                     lie_sequence *sequence,
                                     lie_vision_prompt **vision,
                                     const lie_chat_tool *tools,
                                     size_t tool_count,
                                     const lie_core_owner_view *wi,
                                     lie_error *error) {
  lie_core_request *r = &j->request;
  lie_status rc = LIE_OK;
  if (rc == LIE_OK && *vision)
    rc = lie_sequence_attach_vision(sequence, *vision, error);
  if (lie_core_close_vision_prompt(vision, error) != LIE_OK)
    rc = LIE_BACKEND_FAILED;
  if (rc == LIE_OK && j->prefill.chunk_tokens != j->prefill.capacity_tokens)
    rc = lie_sequence_configure_prefill(sequence, j->prefill.chunk_tokens,
                                        j->semantic_scope, error);
  if (rc == LIE_OK && w->steering_path) {
    unsigned char combined[32];
    rc = lie_sequence_steering_cache_scope(sequence, j->semantic_scope, combined, error);
    if (rc == LIE_OK) memcpy(j->cache_scope, combined, sizeof(combined));
  }
  if (rc == LIE_OK)
    rc = lie_sequence_configure(sequence, &j->request.generation, error);
  if (rc == LIE_OK && r->eos_policy != LIE_EOS_STOP)
    rc = lie_sequence_set_eos_policy(sequence, r->eos_policy, error);
  if (rc == LIE_OK) {
    lie_generation_constraints constraints = {
        .format = j->require_reasoning_object ? LIE_FORMAT_JSON_OBJECT : r->format,
        .schema_json = r->schema_json,
        .strict = r->strict,
        .required =
            r->tool_choice >= LIE_TOOLS_REQUIRED || r->chat.require_tool_call,
        .parallel = r->parallel_tool_calls,
        .required_answer_close = j->require_reasoning_answer ? j->reasoning_format.close_marker : NULL,
        .thinking = r->kind == LIE_INPUT_MESSAGES &&
                    r->chat.reasoning.mode == LIE_THINKING_ON};
    lie_tool_format_plan plan;
    lie_tool_format_plan_init(&plan);
    rc = lie_tool_format_select(tools, tool_count, constraints.required, NULL,
                                LIE_TOOL_FORMAT_JSON, &plan, error);
    if (rc == LIE_OK && plan.constrained) {
      constraints.tools = tools;
      constraints.tool_count = tool_count;
    }
    if (rc == LIE_OK &&
        (constraints.format != LIE_FORMAT_TEXT || plan.constrained ||
         j->require_reasoning_answer)) {
      const bool syntax_only = constraints.format == LIE_FORMAT_TEXT &&
          !j->require_reasoning_answer && !constraints.required &&
          !plan.strict[0] && !plan.strict[1];
      if (!syntax_only || lie_model_tool_syntax_supported(w->model))
        rc = lie_sequence_constrain(sequence, &constraints, error);
    }
  }
  if (rc == LIE_OK && r->generation.logprobs) {
    j->reporting_logits =
        calloc(wi->vocab_tokens, sizeof(*j->reporting_logits));
    if (!j->reporting_logits) {
      rc = LIE_RESOURCE_LIMIT;
      snprintf(error->message, sizeof(error->message),
               "logprob_allocation_failed");
    }
  }
  return rc;
}
