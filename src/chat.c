/* SPDX-License-Identifier: MIT */
#include "lie/chat.h"
#include "lie/tools.h"
#include "lie/reasoning.h"
#include <json-c/json.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lie_chat_free(lie_chat_request *r) {
    if (!r) return;
    for (size_t i = 0; i < r->count; ++i) {
        free((void *)r->messages[i].content);
        for (size_t k=0;k<r->details[i].call_count;++k)
            free((void *)r->details[i].calls[k].arguments);
        free((void *)r->details[i].calls);
    }
    for(size_t i=0;i<r->image_count;++i)free((void *)r->images[i].data);
    lie_chat_arguments_free(r);
    json_object_put(r->json_owner);
    memset(r, 0, sizeof(*r));
}
static bool literal(json_object *j, const char *value) {
    return json_object_is_type(j, json_type_string) &&
           (size_t)json_object_get_string_len(j) == strlen(value) &&
           !memcmp(json_object_get_string(j), value, strlen(value));
}
static const char *const penalty_keys[] = {
  "repeat_penalty", "repeat_last_n", "dry_multiplier", "dry_base",
  "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers"
};
static bool penalty_key(const char *key) {
  for (size_t i=0;i<sizeof(penalty_keys)/sizeof(*penalty_keys);++i)
    if (!strcmp(key,penalty_keys[i])) return true;
  return false;
}
static bool parse_penalties(json_object *root, lie_generation_options *g, const char **bad) {
  const char *flags[]={"--repeat-penalty","--repeat-last-n","--dry-multiplier",
                       "--dry-base","--dry-allowed-length","--dry-penalty-last-n"};
  for (size_t i=0;i<6;++i) {
    json_object *v=NULL;
    if (!json_object_object_get_ex(root,penalty_keys[i],&v)) continue;
    *bad=penalty_keys[i];
    bool integer=i==1 || i==4 || i==5;
    if ((!json_object_is_type(v,json_type_int) &&
         (integer || !json_object_is_type(v,json_type_double))) ||
        lie_penalty_cli(&g->penalties,&g->frequency_penalty,&g->presence_penalty,
                        flags[i],json_object_get_string(v))!=1) return false;
  }
  json_object *v=NULL;
  if (json_object_object_get_ex(root,"dry_sequence_breakers",&v)) {
    *bad="dry_sequence_breakers";
    if (!json_object_is_type(v,json_type_array) ||
        json_object_array_length(v)>LIE_DRY_BREAKERS_MAX) return false;
    g->penalties.set|=LIE_PENALTY_DRY_BREAKERS;
    g->penalties.breaker_count=(uint32_t)json_object_array_length(v);
    for (size_t i=0;i<g->penalties.breaker_count;++i) {
      json_object *x=json_object_array_get_idx(v,i);
      if (!lie_json_text(x) || !json_object_get_string_len(x) ||
          (unsigned)json_object_get_string_len(x)>LIE_DRY_BREAKER_BYTES) return false;
      memcpy(g->penalties.breakers[i],json_object_get_string(x),
             (size_t)json_object_get_string_len(x)+1);
    }
  }
  return lie_penalty_options_valid(&g->penalties);
}
bool lie_chat_parse_detailed(const char *body, size_t bytes, const char *model_id,
                    lie_chat_request *out, char error[256], char **parameter) {
  if (parameter)
    *parameter = NULL;
  if (!out || !error)
    return false;
  memset(out, 0, sizeof(*out));
  out->choices = 1;
  out->sampling_inherit = LIE_SAMPLING_INHERIT_ALL;
  out->generation =
      (lie_generation_options){.abi_version = LIE_GENERATION_ABI,
                               .struct_bytes = sizeof(lie_generation_options),
                               .top_p = 1,
                               .seed = -1};
  const char *why = "invalid_json";
  const char *failure_parameter = NULL;
  json_object *root = NULL;
  if (!model_id)
    goto fail;
  bool valid = false;
  root = lie_json_parse(body, bytes, &valid);
  if (!valid || !json_object_is_type(root, json_type_object))
    goto fail;
  why = "unsupported_request_field";
  json_object_object_foreach(root, name, value) {
    (void)value;
    if (strcmp(name, "model") && strcmp(name, "messages") &&
        strcmp(name, "max_tokens") && strcmp(name, "stream") &&
        strcmp(name, "temperature") && strcmp(name, "seed") &&
        strcmp(name, "stream_options") &&
        strcmp(name, "chat_template_kwargs") && strcmp(name, "tools") &&
        strcmp(name, "tool_choice") && strcmp(name, "parallel_tool_calls") &&
        strcmp(name, "max_completion_tokens") && strcmp(name, "store") &&
        strcmp(name, "top_p") && strcmp(name, "top_k") &&
        strcmp(name, "min_p") && strcmp(name, "frequency_penalty") &&
        strcmp(name, "presence_penalty") && strcmp(name, "stop") &&
        strcmp(name, "n") && strcmp(name, "logit_bias") &&
        strcmp(name, "logprobs") && strcmp(name, "top_logprobs") &&
        strcmp(name, "response_format") && strcmp(name, "metadata") &&
        strcmp(name, "user") && strcmp(name, "safety_identifier") &&
        strcmp(name, "service_tier") && strcmp(name, "reasoning_effort") &&
        strcmp(name, "reasoning_budget") &&
        strcmp(name, "dir_steering_plan") && !penalty_key(name)) {
      if (parameter && !(*parameter = strdup(name)))
        why = "allocation_failed";
      goto fail;
    }
  }
  json_object *v;
  why = "unknown_model";
  if (!json_object_object_get_ex(root, "model", &v) || !literal(v, model_id))
    goto fail;
  why = "invalid_sampling";
  const char *keys[] = {"temperature", "top_p", "frequency_penalty",
                        "presence_penalty", "min_p"};
  double *values[] = {&out->generation.temperature, &out->generation.top_p,
                      &out->generation.frequency_penalty,
                      &out->generation.presence_penalty, &out->generation.min_p};
  const double lo[] = {0, 0, -2, -2, 0}, hi[] = {2, 1, 2, 2, 1};
  for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); ++i)
    if (json_object_object_get_ex(root, keys[i], &v)) {
      /* OpenAI's optional standard controls admit null as an omitted value.
       * LIE's min_p extension still requires a number when supplied. */
      if (!v && i < 4)
        continue;
      failure_parameter = keys[i];
      if ((!json_object_is_type(v, json_type_double) &&
           !json_object_is_type(v, json_type_int)) ||
          !isfinite(json_object_get_double(v)))
        goto fail;
      double x = json_object_get_double(v);
      /* Validate the wire double before the provider's float conversion. */
      if (x < lo[i] || x > hi[i])
        goto fail;
      *values[i] = x;
      if (i==0) out->sampling_inherit &= ~LIE_SAMPLING_INHERIT_TEMPERATURE;
      if (i==1) out->sampling_inherit &= ~LIE_SAMPLING_INHERIT_TOP_P;
      if (i==2) out->generation.penalties.set|=LIE_PENALTY_FREQUENCY;
      if (i==3) out->generation.penalties.set|=LIE_PENALTY_PRESENCE;
      failure_parameter = NULL;
    }
  const char *bad_penalty=NULL;
  if (!parse_penalties(root,&out->generation,&bad_penalty)) {
    if (parameter && bad_penalty && !(*parameter=strdup(bad_penalty))) why="allocation_failed";
    goto fail;
  }
  if (json_object_object_get_ex(root, "top_k", &v)) {
    failure_parameter = "top_k";
    if (!json_object_is_type(v, json_type_int) || json_object_get_int64(v) < 0 ||
        json_object_get_uint64(v) > INT32_MAX)
      goto fail;
    out->generation.top_k = (int32_t)json_object_get_int64(v);
    out->sampling_inherit &= ~LIE_SAMPLING_INHERIT_TOP_K;
    failure_parameter = NULL;
  }
  if (json_object_object_get_ex(root, "seed", &v) && v) {
    failure_parameter = "seed";
    if (!json_object_is_type(v, json_type_int) || json_object_get_int64(v) < 0 ||
        json_object_get_uint64(v) > INT64_MAX)
      goto fail;
    out->generation.seed = json_object_get_int64(v);
    failure_parameter = NULL;
  }
  why = "invalid_store";
  if (json_object_object_get_ex(root, "store", &v)) {
    if (!json_object_is_type(v, json_type_boolean))
      goto fail;
    out->store = json_object_get_boolean(v);
  }
  why = "invalid_n";
  if (json_object_object_get_ex(root, "n", &v)) {
    if (!json_object_is_type(v, json_type_int) || json_object_get_int(v) < 1 ||
        json_object_get_int(v) > LIE_CORE_JOBS)
      goto fail;
    out->choices = (unsigned)json_object_get_int(v);
  }
  why = "invalid_stop";
  if (json_object_object_get_ex(root, "stop", &v) && v) {
    if (json_object_is_type(v, json_type_string)) {
      out->stop[0] = json_object_get_string(v);
      out->stop_count = 1;
    } else if (json_object_is_type(v, json_type_array)) {
      out->stop_count = json_object_array_length(v);
      if (out->stop_count > LIE_STOP_MAX)
        goto fail;
      for (size_t i = 0; i < out->stop_count; ++i) {
        json_object *s = json_object_array_get_idx(v, i);
        if (!lie_json_text(s))
          goto fail;
        out->stop[i] = json_object_get_string(s);
      }
    } else
      goto fail;
    for (size_t i = 0; i < out->stop_count; ++i)
      if (!*out->stop[i] || strlen(out->stop[i]) > LIE_STOP_BYTES ||
          !lie_utf8_valid(out->stop[i], strlen(out->stop[i]), false))
        goto fail;
  }
  why = "invalid_logprobs";
  if (json_object_object_get_ex(root, "logprobs", &v) && v) {
    if (!json_object_is_type(v, json_type_boolean))
      goto fail;
    out->generation.logprobs = json_object_get_boolean(v);
  }
  if (json_object_object_get_ex(root, "top_logprobs", &v) && v) {
    if (!json_object_is_type(v, json_type_int) || json_object_get_int(v) < 0 ||
        json_object_get_int(v) > (int)LIE_TOP_LOGPROBS_MAX ||
        !out->generation.logprobs)
      goto fail;
    out->generation.top_logprobs = (unsigned)json_object_get_int(v);
  }
  why = "invalid_logit_bias";
  if (json_object_object_get_ex(root, "logit_bias", &v) && v) {
    if (!json_object_is_type(v, json_type_object) ||
        (unsigned)json_object_object_length(v) > LIE_LOGIT_BIAS_MAX)
      goto fail;
    json_object_object_foreach(v, key, value) {
      if (!*key)
        goto fail;
      uint64_t id = 0;
      for (const char *p = key; *p; ++p) {
        if (*p < '0' || *p > '9' || id > INT32_MAX / 10u)
          goto fail;
        id = id * 10u + (unsigned)(*p - '0');
        if (id > INT32_MAX)
          goto fail;
      }
      if ((!json_object_is_type(value, json_type_int) &&
           !json_object_is_type(value, json_type_double)) ||
          !isfinite(json_object_get_double(value)) ||
          fabs(json_object_get_double(value)) > 100)
        goto fail;
      for (size_t i = 0; i < out->generation.logit_bias_count; ++i)
        if (out->bias[i].token == (int32_t)id)
          goto fail;
      out->bias[out->generation.logit_bias_count++] =
          (lie_logit_bias){(int32_t)id, json_object_get_double(value)};
    }
    out->generation.logit_bias =
        out->generation.logit_bias_count ? out->bias : NULL;
  }
  why = "invalid_response_format";
  if (json_object_object_get_ex(root, "response_format", &v) && v) {
    if (!json_object_is_type(v, json_type_object))
      goto fail;
    json_object *type = NULL, *spec = NULL;
    if (!json_object_object_get_ex(v, "type", &type))
      goto fail;
    if (literal(type, "text")) {
      if (json_object_object_length(v) != 1)
        goto fail;
    } else if (literal(type, "json_object")) {
      if (json_object_object_length(v) != 1)
        goto fail;
      out->format = LIE_FORMAT_JSON_OBJECT;
    } else if (literal(type, "json_schema")) {
      if (json_object_object_length(v) != 2 ||
          !json_object_object_get_ex(v, "json_schema", &spec) ||
          !json_object_is_type(spec, json_type_object))
        goto fail;
      json_object *schema = NULL, *name = NULL, *strict = NULL;
      if (!json_object_object_get_ex(spec, "name", &name) ||
          !lie_json_text(name) ||
          !lie_tool_name(json_object_get_string(name)) ||
          !json_object_object_get_ex(spec, "schema", &schema) ||
          !json_object_is_type(schema, json_type_object))
        goto fail;
      json_object_object_foreach(spec, k, x) {
        (void)x;
        if (strcmp(k, "name") && strcmp(k, "description") &&
            strcmp(k, "schema") && strcmp(k, "strict"))
          goto fail;
      }
      if (json_object_object_get_ex(spec, "strict", &strict)) {
        if (!json_object_is_type(strict, json_type_boolean))
          goto fail;
        out->strict = json_object_get_boolean(strict);
      }
      out->format = LIE_FORMAT_JSON_SCHEMA;
      out->schema_json =
          json_object_to_json_string_ext(schema, JSON_C_TO_STRING_PLAIN);
    } else
      goto fail;
  }
  why = "invalid_metadata";
  if (json_object_object_get_ex(root, "metadata", &v) && v) {
    if (!json_object_is_type(v, json_type_object) ||
        json_object_object_length(v) > 16)
      goto fail;
    json_object_object_foreach(v, k, x) {
      if (strlen(k) > 64 || !lie_json_text(x) ||
          json_object_get_string_len(x) > 512)
        goto fail;
    }
  }
  const char *identity[] = {"user", "safety_identifier"};
  for (size_t i = 0; i < 2; ++i)
    if (json_object_object_get_ex(root, identity[i], &v) && v &&
        (!lie_json_text(v) || json_object_get_string_len(v) > 512))
      goto fail;
  why = "unsupported_service_tier";
  if (json_object_object_get_ex(root, "service_tier", &v) && v &&
      !literal(v, "auto") && !literal(v, "default"))
    goto fail;
  why = "invalid_max_tokens";
  json_object *alias = NULL;
  if (json_object_object_get_ex(root, "max_completion_tokens", &alias) &&
      json_object_object_get_ex(root, "max_tokens", &v))
    goto fail;
  if (json_object_object_get_ex(root, "max_tokens", &v) ||
      json_object_object_get_ex(root, "max_completion_tokens", &v)) {
    if (v && (!json_object_is_type(v, json_type_int) ||
        json_object_get_int64(v) < 1 ||
        json_object_get_int64(v) > LIE_CHAT_MAX_OUTPUT))
      goto fail;
    if (v)
      out->max_tokens = (unsigned)json_object_get_int(v);
  }
  why = "invalid_stream";
  if (json_object_object_get_ex(root, "stream", &v)) {
    if (!json_object_is_type(v, json_type_boolean))
      goto fail;
    out->stream = json_object_get_boolean(v);
  }
  why = "unsupported_stream_options";
  if (json_object_object_get_ex(root, "stream_options", &v)) {
    json_object *flag;
    if (!out->stream || !json_object_is_type(v, json_type_object) ||
        json_object_object_length(v) != 1 ||
        !json_object_object_get_ex(v, "include_usage", &flag) ||
        !json_object_is_type(flag, json_type_boolean))
      goto fail;
    out->include_usage = json_object_get_boolean(flag);
  }
  why = "invalid_reasoning_effort";
  if (json_object_object_get_ex(root, "reasoning_effort", &v) && v) {
    if (!json_object_is_type(v, json_type_string) ||
        (size_t)json_object_get_string_len(v) !=
            strlen(json_object_get_string(v)) ||
        lie_reasoning_effort_parse(json_object_get_string(v),
                                   &out->reasoning.effort) != LIE_OK)
      goto fail;
    out->reasoning.mode = out->reasoning.effort ? LIE_THINKING_ON
                                               : LIE_THINKING_OFF;
  }
  why = "invalid_chat_template_kwargs";
  if (json_object_object_get_ex(root, "chat_template_kwargs", &v)) {
    json_object *flag;
    if (!json_object_is_type(v, json_type_object))
      goto fail;
    json_object_object_foreach(v, key, value) {
      if (strcmp(key, "enable_thinking") && strcmp(key, "preserve_thinking"))
        goto fail;
      if (!json_object_is_type(value, json_type_boolean))
        goto fail;
    }
    if (json_object_object_get_ex(v, "enable_thinking", &flag)) {
      lie_thinking_mode mode =
          json_object_get_boolean(flag) ? LIE_THINKING_ON : LIE_THINKING_OFF;
      if (out->reasoning.mode && out->reasoning.mode != mode)
        goto fail;
      out->reasoning.mode = mode;
    }
    if (json_object_object_get_ex(v, "preserve_thinking", &flag)) {
      out->reasoning.discard_history = !json_object_get_boolean(flag);
      out->reasoning_history_set = true;
    }
  }
  why = "invalid_reasoning_budget";
  if (json_object_object_get_ex(root, "reasoning_budget", &v)) {
    if (!v || !json_object_is_type(v, json_type_int) ||
        json_object_get_int64(v) < 0 || json_object_get_int64(v) > LIE_CORE_MAX_OUTPUT ||
        (out->reasoning.mode == LIE_THINKING_OFF && json_object_get_int64(v)))
      goto fail;
    out->reasoning.budget_tokens = (uint32_t)json_object_get_int64(v);
    out->reasoning.budget_set = 1;
  }
  if (!lie_chat_tools_parse(root, out, &why) ||
      !lie_chat_messages_parse(root, out, &why))
    goto fail;
  out->json_owner = root;
  error[0] = 0;
  return true;
fail:
  if (parameter && failure_parameter && !*parameter &&
      !(*parameter = strdup(failure_parameter)))
    why = "allocation_failed";
  if (root)
    json_object_put(root);
  lie_chat_free(out);
  snprintf(error, 256, "%s", why);
  return false;
}
bool lie_chat_parse(const char *body, size_t bytes, const char *model_id,
                    lie_chat_request *out, char error[256]) {
  return lie_chat_parse_detailed(body, bytes, model_id, out, error, NULL);
}
