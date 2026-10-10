/* SPDX-License-Identifier: MIT */
#include "lie/responses.h"
#include "lie/tools.h"
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_object *get(json_object *o,const char *key) {
    json_object *v=NULL; (void)json_object_object_get_ex(o,key,&v); return v;
}
static bool literal(json_object *o,const char *s) {
    return json_object_is_type(o,json_type_string) && (size_t)json_object_get_string_len(o)==strlen(s) && !memcmp(json_object_get_string(o),s,strlen(s));
}
static bool fields(json_object *o,const char *const *names,size_t n) {
    if (!json_object_is_type(o,json_type_object)) return false;
    json_object_object_foreach(o,key,value) {
        (void)value; bool found=false;
        for (size_t i=0;i<n;++i) if (!strcmp(key,names[i])) found=true;
        if (!found) return false;
    }
    return true;
}
static bool reasoning_append(json_object *value, const char *text, size_t n) {
  size_t old = (size_t)json_object_get_string_len(value);
  if (n > LIE_CHAT_BODY_BYTES - old)
    return false;
  char *copy = malloc(old + n + 1);
  if (!copy)
    return false;
  memcpy(copy, json_object_get_string(value), old);
  memcpy(copy + old, text, n);
  copy[old + n] = 0;
  bool ok = json_object_set_string_len(value, copy, (int)(old + n));
  free(copy);
  return ok;
}
static json_object *message(const char *role,json_object *content) {
    json_object *o=json_object_new_object(); json_object_object_add(o,"role",json_object_new_string(role));
    json_object_object_add(o,"content",json_object_get(content)); return o;
}
json_object *lie_chat_history_json(const lie_core_request *r) {
  if (!r || r->kind != LIE_INPUT_MESSAGES)
    return NULL;
  json_object *messages = json_object_new_array();
  const char *roles[] = {"system", "user", "assistant", "tool"};
  for (size_t i = 0; i < r->chat.count; ++i) {
    const lie_chat_message *msg = &r->chat.messages[i];
    const lie_chat_details *d = r->chat.details ? &r->chat.details[i] : NULL;
    json_object *m = json_object_new_object();
    json_object_object_add(m, "role", json_object_new_string(roles[msg->role]));
    json_object *parts = NULL;
    size_t offset = 0;
    for (size_t k = 0; k < r->image_count; ++k)
      if (r->images[k].message_index == i) {
        const lie_image_input *image = &r->images[k];
        if (!parts)
          parts = json_object_new_array();
        if (image->text_offset > offset) {
          json_object *p = json_object_new_object();
          json_object_object_add(p, "type", json_object_new_string("text"));
          json_object_object_add(
              p, "text",
              json_object_new_string_len(msg->content + offset,
                                         (int)(image->text_offset - offset)));
          json_object_array_add(parts, p);
        }
        size_t cap = 4 * ((image->bytes + 2) / 3) + 64;
        char *url = malloc(cap);
        if (!url) {
          json_object_put(parts);
          json_object_put(m);
          json_object_put(messages);
          return NULL;
        }
        int prefix = snprintf(url, cap, "data:%s;base64,",
                              image->format == LIE_IMAGE_PNG ? "image/png"
                                                             : "image/jpeg");
        EVP_EncodeBlock((unsigned char *)url + prefix, image->data,
                        (int)image->bytes);
        json_object *p = json_object_new_object(),
                    *image_url = json_object_new_object();
        json_object_object_add(p, "type", json_object_new_string("image_url"));
        json_object_object_add(image_url, "url", json_object_new_string(url));
        json_object_object_add(p, "image_url", image_url);
        json_object_array_add(parts, p);
        free(url);
        offset = image->text_offset;
      }
    if (parts) {
      if (offset < msg->bytes) {
        json_object *p = json_object_new_object();
        json_object_object_add(p, "type", json_object_new_string("text"));
        json_object_object_add(
            p, "text",
            json_object_new_string_len(msg->content + offset,
                                       (int)(msg->bytes - offset)));
        json_object_array_add(parts, p);
      }
      json_object_object_add(m, "content", parts);
    } else
      json_object_object_add(
          m, "content",
          json_object_new_string_len(msg->content, (int)msg->bytes));
    if (d && d->reasoning_content)
      json_object_object_add(m, "reasoning_content",
                             json_object_new_string(d->reasoning_content));
    if (d && d->tool_call_id)
      json_object_object_add(m, "tool_call_id",
                             json_object_new_string(d->tool_call_id));
    if (d && d->call_count) {
      json_object *calls = json_object_new_array();
      for (size_t k = 0; k < d->call_count; ++k) {
        const lie_tool_call *c = &d->calls[k];
        json_object *call = json_object_new_object(),
                    *fn = json_object_new_object(),
                    *args = json_object_new_object();
        for (size_t a = 0; a < c->argument_count; ++a) {
          const lie_tool_argument *arg = &c->arguments[a];
          bool valid = true;
          json_object *v =
              arg->is_string
                  ? json_object_new_string(arg->value)
                  : lie_json_parse(arg->value, strlen(arg->value), &valid);
          if (!valid) {
            json_object_put(args);
            json_object_put(fn);
            json_object_put(call);
            json_object_put(calls);
            json_object_put(m);
            json_object_put(messages);
            return NULL;
          }
          json_object_object_add(args, arg->name, v);
        }
        json_object_object_add(call, "id", json_object_new_string(c->id));
        json_object_object_add(call, "type",
                               json_object_new_string("function"));
        json_object_object_add(fn, "name", json_object_new_string(c->name));
        json_object_object_add(
            fn, "arguments",
            json_object_new_string(
                json_object_to_json_string_ext(args, JSON_C_TO_STRING_PLAIN)));
        json_object_put(args);
        json_object_object_add(call, "function", fn);
        json_object_array_add(calls, call);
      }
      json_object_object_add(m, "tool_calls", calls);
    }
    json_object_array_add(messages, m);
  }
  return messages;
}
bool lie_responses_parse_history_detailed(const char *body, size_t bytes,
                                 const char *model,
                                 const lie_core_request *history,
                                 lie_chat_request *out, char error[256],
                                 char **parameter) {
  if (parameter)
    *parameter = NULL;
  if (!out || !error)
    return false;
  memset(out, 0, sizeof(*out));
  snprintf(error, 256, "invalid_responses_request");
  bool ok = false;
  json_object *root = lie_json_parse(body, bytes, &ok);
  const char *const allowed[] = {"model",
                                 "input",
                                 "instructions",
                                 "tools",
                                 "tool_choice",
                                 "parallel_tool_calls",
                                 "max_output_tokens",
                                 "temperature",
                                 "top_p",
                                 "top_k",
                                 "min_p",
                                 "seed",
                                 "frequency_penalty",
                                 "presence_penalty",
                        "repeat_penalty", "repeat_last_n", "dry_multiplier", "dry_base",
                        "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers",
                                 "stream",
                                 "store",
                                 "text",
                                 "background",
                                 "previous_response_id",
                                 "metadata",
                                 "user",
                                 "safety_identifier",
                                 "service_tier",
                                 "top_logprobs",
                                 "include",
                                 "truncation",
                                 "dir_steering_plan",
                                 "reasoning",
                                 "reasoning_budget",
                                 "chat_template_kwargs"};
  json_object *chat = json_object_new_object(),
              *messages = json_object_new_array();
  json_object_object_add(chat, "messages", messages);
  if (!ok || !json_object_is_type(root, json_type_object))
    goto fail;
  json_object_object_foreach(root, name, value) {
    (void)value;
    bool found = false;
    for (size_t i = 0; i < sizeof(allowed) / sizeof(*allowed); ++i)
      if (!strcmp(name, allowed[i])) { found = true; break; }
    if (!found) {
      snprintf(error, 256, "unsupported_request_field");
      if (parameter && !(*parameter = strdup(name)))
        snprintf(error, 256, "allocation_failed");
      goto fail;
    }
  }
  json_object *previous = get(root, "previous_response_id");
  if (previous && (!lie_json_text(previous) ||
                   !json_object_get_string_len(previous) || !history)) {
    snprintf(error, 256, "invalid_previous_response_id");
    goto fail;
  }
  json_object *v = get(root, "background");
  if (v && !json_object_is_type(v, json_type_boolean)) {
    snprintf(error, 256, "invalid_background");
    goto fail;
  }
  bool background = v && json_object_get_boolean(v);
  const char *keys[] = {"model",
                        "temperature",
                        "top_p",
                        "top_k",
                        "min_p",
                        "seed",
                        "frequency_penalty",
                        "presence_penalty",
                        "repeat_penalty", "repeat_last_n", "dry_multiplier", "dry_base",
                        "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers",
                        "stream",
                        "store",
                        "parallel_tool_calls",
                        "metadata",
                        "user",
                        "safety_identifier",
                        "service_tier",
                        "dir_steering_plan",
                        "reasoning_budget",
                        "chat_template_kwargs"};
  for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); ++i)
    /* Preserve sampling nulls for the shared parser: standard controls use
     * defaults, while LIE extensions retain their explicit type checks. */
    if (json_object_object_get_ex(root, keys[i], &v) &&
        (v || !strcmp(keys[i], "temperature") || !strcmp(keys[i], "top_p") ||
         !strcmp(keys[i], "top_k") || !strcmp(keys[i], "min_p") ||
         !strcmp(keys[i], "seed") || !strcmp(keys[i], "frequency_penalty") ||
         !strcmp(keys[i], "presence_penalty") ||
         !strcmp(keys[i], "repeat_penalty") || !strcmp(keys[i], "repeat_last_n") ||
         !strncmp(keys[i], "dry_", 4) ||
         !strcmp(keys[i], "dir_steering_plan") || !strcmp(keys[i], "reasoning_budget")))
      json_object_object_add(chat, keys[i], json_object_get(v));
  if ((v = get(root, "reasoning"))) {
    const char *const keys2[] = {"effort", "summary", "preserve_thinking"};
    if (!fields(v, keys2, 3))
      goto fail;
    json_object *effort = get(v, "effort"), *summary = get(v, "summary"),
                *preserve = get(v, "preserve_thinking");
    if (effort)
      json_object_object_add(chat, "reasoning_effort", json_object_get(effort));
    if (summary && !literal(summary, "auto") && !literal(summary, "concise") &&
        !literal(summary, "detailed"))
      goto fail;
    if (preserve) {
      if (!json_object_is_type(preserve, json_type_boolean))
        goto fail;
      json_object *kwargs = get(chat, "chat_template_kwargs");
      if (!kwargs) {
        kwargs = json_object_new_object();
        json_object_object_add(chat, "chat_template_kwargs", kwargs);
      }
      if (!json_object_is_type(kwargs, json_type_object) ||
          get(kwargs, "preserve_thinking"))
        goto fail;
      json_object_object_add(kwargs, "preserve_thinking",
                             json_object_get(preserve));
    }
  }
  if ((v = get(root, "instructions"))) {
    if (!json_object_is_type(v, json_type_string))
      goto fail;
    json_object_array_add(messages, message("developer", v));
  }
  if (history) {
    json_object *prior = lie_chat_history_json(history);
    if (!prior)
      goto fail;
    for (size_t i = 0; i < json_object_array_length(prior); ++i)
      json_object_array_add(
          messages, json_object_get(json_object_array_get_idx(prior, i)));
    json_object_put(prior);
  }
  if (!get(root, "store"))
    json_object_object_add(chat, "store", json_object_new_boolean(true));
  if ((v = get(root, "truncation")) && !literal(v, "disabled") &&
      !literal(v, "auto")) {
    snprintf(error, 256, "invalid_truncation");
    goto fail;
  }
  if ((v = get(root, "top_logprobs"))) {
    json_object_object_add(chat, "logprobs", json_object_new_boolean(true));
    json_object_object_add(chat, "top_logprobs", json_object_get(v));
  }
  if ((v = get(root, "include"))) {
    if (!json_object_is_type(v, json_type_array))
      goto fail;
    for (size_t i = 0; i < json_object_array_length(v); ++i)
      if (!literal(json_object_array_get_idx(v, i),
                   "message.output_text.logprobs"))
        goto fail;
    if(json_object_array_length(v))json_object_object_add(chat, "logprobs", json_object_new_boolean(true));
  }
  json_object *input = get(root, "input");
  if (json_object_is_type(input, json_type_string))
    json_object_array_add(messages, message("user", input));
  else if (json_object_is_type(input, json_type_array)) {
    if (!json_object_array_length(input) ||
        json_object_array_length(input) > LIE_CHAT_MAX_MESSAGES)
      goto fail;
    json_object *pending_reasoning = NULL;
    for (size_t i = 0; i < json_object_array_length(input); ++i) {
      json_object *item = json_object_array_get_idx(input, i),
                  *type = get(item, "type"), *content = get(item, "content");
      if (literal(type, "reasoning")) {
        const char *const rk[] = {"type", "id", "status", "summary", "content"};
        if (pending_reasoning || !fields(item, rk, 5))
          goto fail;
        json_object *parts = get(item, "content");
        if (!parts)
          parts = get(item, "summary");
        if (!json_object_is_type(parts, json_type_array))
          goto fail;
        pending_reasoning = json_object_new_string("");
        json_object_object_add(item, "lie_reasoning_text", pending_reasoning);
        for (size_t k = 0; k < json_object_array_length(parts); ++k) {
          json_object *part = json_object_array_get_idx(parts, k),
                      *text = get(part, "text");
          if ((!literal(get(part, "type"), "reasoning_text") &&
               !literal(get(part, "type"), "summary_text")) ||
              !lie_json_text(text))
            goto fail;
          if (k && !reasoning_append(pending_reasoning, "\n", 1))
            goto fail;
          if (!reasoning_append(pending_reasoning, json_object_get_string(text),
                                json_object_get_string_len(text)))
            goto fail;
        }
        continue;
      }
      if (literal(type, "function_call")) {
        const char *const keys2[] = {"type", "id",        "call_id",
                                     "name", "arguments", "status"};
        if (!fields(item, keys2, 6))
          goto fail;
        json_object *call = json_object_new_object(),
                    *f = json_object_new_object(),
                    *calls = json_object_new_array(),
                    *m = message("assistant", NULL);
        json_object_object_add(call, "id",
                               json_object_get(get(item, "call_id")));
        json_object_object_add(call, "type",
                               json_object_new_string("function"));
        json_object_object_add(f, "name", json_object_get(get(item, "name")));
        json_object_object_add(f, "arguments",
                               json_object_get(get(item, "arguments")));
        json_object_object_add(call, "function", f);
        json_object_array_add(calls, call);
        json_object_object_add(m, "tool_calls", calls);
        if (pending_reasoning) {
          json_object_object_add(m, "reasoning_content",
                                 json_object_get(pending_reasoning));
          pending_reasoning = NULL;
        }
        /* A Responses assistant turn may be split into multiple call items
         * with system/developer updates between them. Keep those updates in
         * place while finding the same unfinished assistant call group. */
        json_object *prior = NULL;
        for (size_t j=json_object_array_length(messages);j>0;--j) {
          json_object *candidate=json_object_array_get_idx(messages,j-1);
          if (literal(get(candidate,"role"),"system") || literal(get(candidate,"role"),"developer")) continue;
          prior=candidate;break;
        }
        json_object *prior_calls = get(prior, "tool_calls");
        if (prior_calls) {
          json_object *thought = get(m, "reasoning_content");
          if (thought)
            json_object_object_add(prior, "reasoning_content",
                                   json_object_get(thought));
          json_object_array_add(prior_calls, json_object_get(call));
          json_object_put(m);
        } else
          json_object_array_add(messages, m);
      } else if (literal(type, "function_call_output")) {
        if (pending_reasoning)
          goto fail;
        const char *const keys2[] = {"type", "id", "call_id", "output",
                                     "status"};
        if (!fields(item, keys2, 5))
          goto fail;
        json_object *m = message("tool", get(item, "output"));
        json_object_object_add(m, "tool_call_id",
                               json_object_get(get(item, "call_id")));
        json_object_array_add(messages, m);
      } else {
        const char *const keys2[] = {"type", "id", "role", "content", "status"};
        if (!fields(item, keys2, 5) || (type && !literal(type, "message")))
          goto fail;
        json_object *m = json_object_new_object();
        json_object_object_add(m, "role", json_object_get(get(item, "role")));
        if (pending_reasoning && !literal(get(item,"role"),"system") &&
            !literal(get(item,"role"),"developer")) {
          if (!literal(get(item, "role"), "assistant")) {
            json_object_put(m);
            goto fail;
          }
          json_object_object_add(m, "reasoning_content",
                                 json_object_get(pending_reasoning));
          pending_reasoning = NULL;
        }
        if (json_object_is_type(content, json_type_array)) {
          json_object *parts = json_object_new_array();
          for (size_t j = 0; j < json_object_array_length(content); ++j) {
            json_object *part = json_object_array_get_idx(content, j),
                        *pt = get(part, "type");
            if (literal(pt, "input_image")) {
              const char *const ik[] = {"type", "image_url", "detail"};
              if (!fields(part, ik, 3) ||
                  !json_object_is_type(get(part, "image_url"),
                                       json_type_string)) {
                json_object_put(parts);
                json_object_put(m);
                goto fail;
              }
              json_object *image = json_object_new_object(),
                          *p = json_object_new_object();
              json_object_object_add(p, "type",
                                     json_object_new_string("image_url"));
              json_object_object_add(p, "image_url", image);
              json_object_object_add(image, "url",
                                     json_object_get(get(part, "image_url")));
              if (get(part, "detail"))
                json_object_object_add(image, "detail",
                                       json_object_get(get(part, "detail")));
              json_object_array_add(parts, p);
              continue;
            }
            if ((!literal(pt, "input_text") && !literal(pt, "output_text")) ||
                !json_object_is_type(get(part, "text"), json_type_string)) {
              json_object_put(parts);
              json_object_put(m);
              goto fail;
            }
            json_object *p = json_object_new_object();
            json_object_object_add(p, "type", json_object_new_string("text"));
            json_object_object_add(p, "text",
                                   json_object_get(get(part, "text")));
            json_object_array_add(parts, p);
          }
          json_object_object_add(m, "content", parts);
        } else
          json_object_object_add(m, "content", json_object_get(content));
        json_object_array_add(messages, m);
      }
    }
    if (pending_reasoning)
      goto fail;
  } else
    goto fail;
  if ((v = get(root, "max_output_tokens")))
    json_object_object_add(chat, "max_completion_tokens", json_object_get(v));
  if ((v = get(root, "text"))) {
    const char *const keys2[] = {"format"};
    if (!fields(v, keys2, 1))
      goto fail;
    json_object *format = get(v, "format");
    if (!json_object_is_type(format, json_type_object))
      goto fail;
    if (literal(get(format, "type"), "json_schema")) {
      const char *const keys3[] = {"type", "name", "schema", "strict",
                                   "description"};
      if (!fields(format, keys3, 5))
        goto fail;
      json_object *f = json_object_new_object(),
                  *spec = json_object_new_object();
      json_object_object_add(f, "type", json_object_new_string("json_schema"));
      for (size_t i = 1; i < 5; ++i)
        if (get(format, keys3[i]))
          json_object_object_add(spec, keys3[i],
                                 json_object_get(get(format, keys3[i])));
      json_object_object_add(f, "json_schema", spec);
      json_object_object_add(chat, "response_format", f);
    } else
      json_object_object_add(chat, "response_format", json_object_get(format));
  }
  if ((v = get(root, "tools"))) {
    if (!json_object_is_type(v, json_type_array))
      goto fail;
    json_object *tools = json_object_new_array();
    json_object_object_add(chat, "tools", tools);
    const char *const keys2[] = {"type", "name", "description", "parameters",
                                 "strict"};
    for (size_t i = 0; i < json_object_array_length(v); ++i) {
      json_object *t = json_object_array_get_idx(v, i);
      if (!fields(t, keys2, 5) || !literal(get(t, "type"), "function"))
        goto fail;
      json_object *o = json_object_new_object(), *f = json_object_new_object();
      json_object_object_add(o, "type", json_object_new_string("function"));
      for (size_t k = 1; k < 5; ++k)
        if (get(t, keys2[k]))
          json_object_object_add(f, keys2[k],
                                 json_object_get(get(t, keys2[k])));
      json_object_object_add(o, "function", f);
      json_object_array_add(tools, o);
    }
  }
  if ((v = get(root, "tool_choice"))) {
    if (json_object_is_type(v, json_type_string))
      json_object_object_add(chat, "tool_choice", json_object_get(v));
    else if(literal(get(v,"type"),"allowed_tools")) {
      const char *const keys2[]={"type","mode","tools"},*const refkeys[]={"type","name"};
      json_object *refs=get(v,"tools");
      if(!fields(v,keys2,3) || !json_object_is_type(refs,json_type_array) ||
         json_object_array_length(refs)>LIE_CHAT_MAX_TOOLS) goto fail;
      json_object *o=json_object_new_object(),*allowed=json_object_new_object(),*list=json_object_new_array();
      json_object_object_add(o,"type",json_object_new_string("allowed_tools"));
      json_object_object_add(allowed,"mode",json_object_get(get(v,"mode")));
      json_object_object_add(allowed,"tools",list);json_object_object_add(o,"allowed_tools",allowed);
      json_object_object_add(chat,"tool_choice",o);
      for(size_t i=0;i<json_object_array_length(refs);++i) {
        json_object *ref=json_object_array_get_idx(refs,i);
        if(!fields(ref,refkeys,2) || !literal(get(ref,"type"),"function")) goto fail;
        json_object *item=json_object_new_object(),*fn=json_object_new_object();
        json_object_object_add(item,"type",json_object_new_string("function"));
        json_object_object_add(fn,"name",json_object_get(get(ref,"name")));
        json_object_object_add(item,"function",fn);json_object_array_add(list,item);
      }
    }
    else {
      const char *const keys2[] = {"type", "name"};
      if (!fields(v, keys2, 2) || !literal(get(v, "type"), "function"))
        goto fail;
      json_object *o = json_object_new_object(), *f = json_object_new_object();
      json_object_object_add(o, "type", json_object_new_string("function"));
      json_object_object_add(f, "name", json_object_get(get(v, "name")));
      json_object_object_add(o, "function", f);
      json_object_object_add(chat, "tool_choice", o);
    }
  }
  const char *normalized =
      json_object_to_json_string_ext(chat, JSON_C_TO_STRING_PLAIN);
  ok = lie_chat_parse_detailed(normalized, strlen(normalized), model, out, error,
                               parameter);
  if (ok)
    out->truncate_oldest = literal(get(root, "truncation"), "auto");
  if (ok) {
    out->background = background;
    out->previous_response_id =
        previous ? json_object_get_string(previous) : NULL;
    json_object_object_add(out->json_owner, "lie_response",
                           json_object_get(root));
  }
  json_object_put(root);
  json_object_put(chat);
  return ok;
fail:
  json_object_put(root);
  json_object_put(chat);
  return false;
}
bool lie_responses_parse_history(const char *body, size_t bytes, const char *model,
                                 const lie_core_request *history,
                                 lie_chat_request *out, char error[256]) {
  return lie_responses_parse_history_detailed(body, bytes, model, history,
                                              out, error, NULL);
}
bool lie_responses_parse(const char *body, size_t bytes, const char *model,
                         lie_chat_request *out, char error[256]) {
  return lie_responses_parse_history(body, bytes, model, NULL, out, error);
}
static json_object *text_item(const char *id,const char *text,size_t n,const char *status) {
    json_object *item=json_object_new_object(), *parts=json_object_new_array(), *part=json_object_new_object();
    char item_id[128]; snprintf(item_id,sizeof(item_id),"msg_%s",id);
    json_object_object_add(item,"id",json_object_new_string(item_id)); json_object_object_add(item,"type",json_object_new_string("message"));
    json_object_object_add(item,"role",json_object_new_string("assistant")); json_object_object_add(item,"status",json_object_new_string(status));
    json_object_object_add(part,"type",json_object_new_string("output_text")); json_object_object_add(part,"text",json_object_new_string_len(text,(int)n));
    json_object_object_add(part,"annotations",json_object_new_array()); json_object_array_add(parts,part);
    json_object_object_add(item,"content",parts); return item;
}
static json_object *call_item(const char *id,json_object *call) {
    json_object *item=json_object_new_object(), *f=get(call,"function");
    json_object_object_add(item,"id",json_object_new_string(id)); json_object_object_add(item,"type",json_object_new_string("function_call"));
    json_object_object_add(item,"status",json_object_new_string("completed"));
    json_object_object_add(item,"call_id",json_object_get(get(call,"id")));
    json_object_object_add(item,"name",json_object_get(get(f,"name"))); json_object_object_add(item,"arguments",json_object_get(get(f,"arguments"))); return item;
}
json_object *lie_response_object(const char *id, const char *model,
                                 int64_t created, const char *text, size_t n,
                                 json_object *calls, const lie_job_info *info) {
  bool done = info && (info->finish == LIE_FINISH_STOP ||
                       info->finish == LIE_FINISH_LENGTH);
  const char *status = !info                               ? "in_progress"
                       : info->finish == LIE_FINISH_CANCEL ? "cancelled"
                       : info->finish == LIE_FINISH_LENGTH ? "incomplete"
                       : done                              ? "completed"
                                                           : "failed";
  json_object *o = json_object_new_object(), *output = json_object_new_array();
  json_object_object_add(o, "id", json_object_new_string(id));
  json_object_object_add(o, "object", json_object_new_string("response"));
  json_object_object_add(o, "created_at", json_object_new_int64(created));
  json_object_object_add(o, "model", json_object_new_string(model));
  json_object_object_add(o, "status", json_object_new_string(status));
  json_object_object_add(o, "store", json_object_new_boolean(false));
  json_object_object_add(o, "background", json_object_new_boolean(false));
  json_object_object_add(o, "max_output_tokens",
                         info && info->prepared
                             ? json_object_new_uint64(info->output_token_limit)
                             : NULL);
  json_object_object_add(o, "error", NULL);
  json_object_object_add(o, "incomplete_details", NULL);
  json_object_object_add(o, "instructions", NULL);
  json_object_object_add(o, "previous_response_id", NULL);
  json_object_object_add(o, "metadata", json_object_new_object());
  if (info && !done && info->finish != LIE_FINISH_CANCEL) {
    json_object *e = json_object_new_object();
    json_object_object_add(e, "code",
                           json_object_new_string("inference_failed"));
    json_object_object_add(e, "message", json_object_new_string(info->error));
    json_object_object_add(o, "error", e);
  }
  if (info && info->finish == LIE_FINISH_LENGTH) {
    json_object *d = json_object_new_object();
    json_object_object_add(d, "reason",
                           json_object_new_string("max_output_tokens"));
    json_object_object_add(o, "incomplete_details", d);
  }
  if (done) {
    if (n || !calls)
      json_object_array_add(output, text_item(id, text, n, status));
    for (size_t i = 0; calls && i < json_object_array_length(calls); ++i) {
      char item_id[128];
      snprintf(item_id, sizeof(item_id), "fc_%s_%zu", id, i);
      json_object_array_add(
          output, call_item(item_id, json_object_array_get_idx(calls, i)));
    }
  }
  json_object_object_add(o, "output", output);
  json_object *u = NULL;
  if (done) {
    u = json_object_new_object();
    json_object_object_add(u, "input_tokens",
                           json_object_new_int64(info->prompt_tokens));
    json_object_object_add(u, "output_tokens",
                           json_object_new_int64(info->output_tokens));
    json_object_object_add(u, "total_tokens",
                           json_object_new_int64((uint64_t)info->prompt_tokens +
                                                 info->output_tokens));
    json_object *in = json_object_new_object(), *out = json_object_new_object();
    json_object_object_add(in, "cached_tokens",
                           json_object_new_int64(info->cached_tokens));
    json_object_object_add(out, "reasoning_tokens",
                           json_object_new_int64(info->reasoning_tokens));
    json_object_object_add(u, "input_tokens_details", in);
    json_object_object_add(u, "output_tokens_details", out);
  }
  json_object_object_add(o, "usage", u);
  return o;
}
static json_object *event(const char *type,uint64_t *sequence) {
    json_object *o=json_object_new_object(); json_object_object_add(o,"type",json_object_new_string(type));
    json_object_object_add(o,"sequence_number",json_object_new_uint64((*sequence)++)); return o;
}
static char *serialize(json_object *o) {
    const char *type=json_object_get_string(get(o,"type")), *json=json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN);
    size_t n=strlen(type)+strlen(json)+20; char *s=malloc(n);
    if (s) snprintf(s,n,"event: %s\ndata: %s\n\n",type,json);
    json_object_put(o); return s;
}
static bool append(char **s,char *part) {
    if (!part) return false;
    size_t n=*s?strlen(*s):0, m=strlen(part);
    if (n>32u*1024u*1024u || m>32u*1024u*1024u-n) { free(part); return false; }
    char *copy=realloc(*s,n+m+1); if (!copy) { free(part); return false; }
    memcpy(copy+n,part,m+1); *s=copy; free(part); return true;
}
static void text_location(json_object *o,const char *id) {
    char item_id[128]; snprintf(item_id,sizeof(item_id),"msg_%s",id);
    json_object_object_add(o,"item_id",json_object_new_string(item_id));
    json_object_object_add(o,"output_index",json_object_new_int(0)); json_object_object_add(o,"content_index",json_object_new_int(0));
}
static bool text_start(char **s,const char *id,uint64_t *sequence) {
    json_object *o=event("response.output_item.added",sequence);
    json_object_object_add(o,"output_index",json_object_new_int(0));
    json_object *item=text_item(id,"",0,"in_progress");
    json_object_object_add(item,"content",json_object_new_array()); json_object_object_add(o,"item",item);
    if (!append(s,serialize(o))) return false;
    o=event("response.content_part.added",sequence); text_location(o,id);
    json_object *p=json_object_new_object(); json_object_object_add(p,"type",json_object_new_string("output_text"));
    json_object_object_add(p,"text",json_object_new_string("")); json_object_object_add(p,"annotations",json_object_new_array());
    json_object_object_add(o,"part",p); return append(s,serialize(o));
}
char *lie_response_begin(const char *id,const char *model,int64_t created,uint64_t *sequence,bool text) {
    char *s=NULL;
    const char *types[]={"response.created","response.in_progress"};
    for (size_t i=0;i<2;++i) {
        json_object *o=event(types[i],sequence); json_object_object_add(o,"response",lie_response_object(id,model,created,"",0,NULL,NULL));
        if (!append(&s,serialize(o))) { free(s); return NULL; }
    }
    if (text && !text_start(&s,id,sequence)) { free(s); return NULL; } return s;
}
char *lie_response_delta(const char *id,const char *text,size_t n,uint64_t *sequence) {
    json_object *o=event("response.output_text.delta",sequence); text_location(o,id);
    json_object_object_add(o,"delta",json_object_new_string_len(text,(int)n)); return serialize(o);
}
char *lie_response_text_event(const char *id,const char *text,size_t n,uint64_t *sequence,bool *started) {
  char *s=NULL;
  if(!*started && !text_start(&s,id,sequence)) {free(s);return NULL;}
  if(!append(&s,lie_response_delta(id,text,n,sequence))) {free(s);return NULL;}
  *started=true;return s;
}
char *lie_response_tool_event(const char *id,const lie_output_call *call,bool start,
                              size_t index,uint64_t *sequence) {
  char item_id[128];snprintf(item_id,sizeof(item_id),"fc_%s_%zu",id,call->index);
  json_object *o=event(start?"response.output_item.added":"response.function_call_arguments.delta",sequence);
  json_object_object_add(o,"output_index",json_object_new_int64((int64_t)index));
  if(start) {
    json_object *item=json_object_new_object();
    json_object_object_add(item,"id",json_object_new_string(item_id));
    json_object_object_add(item,"type",json_object_new_string("function_call"));
    json_object_object_add(item,"status",json_object_new_string("in_progress"));
    json_object_object_add(item,"call_id",json_object_new_string(call->id));
    json_object_object_add(item,"name",json_object_new_string(call->name));
    json_object_object_add(item,"arguments",json_object_new_string(""));
    json_object_object_add(o,"item",item);
  } else {
    json_object_object_add(o,"item_id",json_object_new_string(item_id));
    json_object_object_add(o,"delta",json_object_new_string_len(call->arguments_json,(int)call->arguments_bytes));
  }
  return serialize(o);
}
char *lie_response_end(const char *id,const char *model,int64_t created,
                       const char *text,size_t n,json_object *calls,
                       const lie_job_info *info,uint64_t *sequence,bool text_started) {
  return lie_response_end_streamed(id,model,created,text,n,calls,info,sequence,text_started,0);
}
char *lie_response_end_streamed(const char *id, const char *model, int64_t created,
                       const char *text, size_t n, json_object *calls,
                       const lie_job_info *info, uint64_t *sequence,
                       bool text_started,size_t started_calls) {
  char *s = NULL;
  bool done =
      info->finish == LIE_FINISH_STOP || info->finish == LIE_FINISH_LENGTH;
  if (done && (n || !calls)) {
    if (!text_started &&
        (!text_start(&s, id, sequence) ||
         !append(&s, lie_response_delta(id, text, n, sequence))))
      goto fail;
    json_object *o = event("response.output_text.done", sequence);
    text_location(o, id);
    json_object_object_add(o, "text", json_object_new_string_len(text, (int)n));
    if (!append(&s, serialize(o)))
      goto fail;
    o = event("response.content_part.done", sequence);
    text_location(o, id);
    json_object *item = text_item(
                    id, text, n,
                    info->finish == LIE_FINISH_CANCEL   ? "cancelled"
                    : info->finish == LIE_FINISH_LENGTH ? "incomplete"
                                                        : "completed"),
                *part = json_object_array_get_idx(get(item, "content"), 0);
    json_object_object_add(o, "part", json_object_get(part));
    if (!append(&s, serialize(o))) {
      json_object_put(item);
      goto fail;
    }
    o = event("response.output_item.done", sequence);
    json_object_object_add(o, "output_index", json_object_new_int(0));
    json_object_object_add(o, "item", item);
    if (!append(&s, serialize(o)))
      goto fail;
  }
  if (done && calls)
    for (size_t i = 0; i < json_object_array_length(calls); ++i) {
      size_t index = i + (n ? 1 : 0);
      char item_id[128];
      snprintf(item_id, sizeof(item_id), "fc_%s_%zu", id, i);
      json_object *item =
          call_item(item_id, json_object_array_get_idx(calls, i));
      if(i>=started_calls) {
      json_object *start = NULL;
      if (json_object_deep_copy(item, &start, NULL)) {
        json_object_put(item);
        goto fail;
      }
      json_object_object_add(start, "status",
                             json_object_new_string("in_progress"));
      json_object_object_add(start, "arguments", json_object_new_string(""));
      json_object *o = event("response.output_item.added", sequence);
      json_object_object_add(o, "output_index",
                             json_object_new_int64((int64_t)index));
      json_object_object_add(o, "item", start);
      if (!append(&s, serialize(o))) {
        json_object_put(item);
        goto fail;
      }
      o = event("response.function_call_arguments.delta", sequence);
      json_object_object_add(o, "item_id", json_object_new_string(item_id));
      json_object_object_add(o, "output_index",
                             json_object_new_int64((int64_t)index));
      json_object_object_add(o, "delta",
                             json_object_get(get(item, "arguments")));
      if (!append(&s, serialize(o))) {
        json_object_put(item);
        goto fail;
      }
      }
      json_object *o = event("response.function_call_arguments.done", sequence);
      json_object_object_add(o, "item_id", json_object_new_string(item_id));
      json_object_object_add(o, "output_index",
                             json_object_new_int64((int64_t)index));
      json_object_object_add(o, "name", json_object_get(get(item, "name")));
      json_object_object_add(o, "arguments",
                             json_object_get(get(item, "arguments")));
      if (!append(&s, serialize(o))) {
        json_object_put(item);
        goto fail;
      }
      o = event("response.output_item.done", sequence);
      json_object_object_add(o, "output_index",
                             json_object_new_int64((int64_t)index));
      json_object_object_add(o, "item", item);
      if (!append(&s, serialize(o)))
        goto fail;
    }
  json_object *o =
      event(!done                               ? "response.failed"
            : info->finish == LIE_FINISH_LENGTH ? "response.incomplete"
                                                : "response.completed",
            sequence);
  json_object_object_add(
      o, "response",
      lie_response_object(id, model, created, text, n, calls, info));
  if (!append(&s, serialize(o)))
    goto fail;
  return s;
fail:
  free(s);
  return NULL;
}

json_object *lie_response_reasoning_item(const char *id, const char *text,
                                         size_t n, const char *status) {
  char item_id[128];
  snprintf(item_id, sizeof(item_id), "rs_%s", id);
  json_object *item = json_object_new_object(),
              *content = json_object_new_array(),
              *part = json_object_new_object();
  json_object_object_add(item, "id", json_object_new_string(item_id));
  json_object_object_add(item, "type", json_object_new_string("reasoning"));
  json_object_object_add(item, "status", json_object_new_string(status));
  json_object_object_add(item, "summary", json_object_new_array());
  json_object_object_add(part, "type",
                         json_object_new_string("reasoning_text"));
  json_object_object_add(part, "text",
                         json_object_new_string_len(text, (int)n));
  json_object_array_add(content, part);
  json_object_object_add(item, "content", content);
  return item;
}
void lie_response_add_reasoning(json_object *response, const char *id,
                                const char *text, size_t n,
                                const char *status) {
  json_object *prior = get(response, "output");
  if (!json_object_is_type(prior, json_type_array))
    return;
  if (json_object_array_length(prior) &&
      literal(get(json_object_array_get_idx(prior, 0), "type"), "reasoning"))
    return;
  json_object *output = json_object_new_array();
  json_object_array_add(output,
                        lie_response_reasoning_item(id, text, n, status));
  for (size_t i = 0; i < json_object_array_length(prior); ++i)
    json_object_array_add(output,
                          json_object_get(json_object_array_get_idx(prior, i)));
  json_object_object_add(response, "output", output);
}
static void reasoning_location(json_object *o, const char *id) {
  char item_id[128];
  snprintf(item_id, sizeof(item_id), "rs_%s", id);
  json_object_object_add(o, "item_id", json_object_new_string(item_id));
  json_object_object_add(o, "output_index", json_object_new_int(0));
  json_object_object_add(o, "content_index", json_object_new_int(0));
}
char *lie_response_reasoning_event(const char *id, const char *text, size_t n,
                                   uint64_t *sequence, bool *started) {
  char *s = NULL;
  if (!*started) {
    json_object *o = event("response.output_item.added", sequence);
    json_object *item = lie_response_reasoning_item(id, "", 0, "in_progress");
    json_object_object_add(item, "content", json_object_new_array());
    json_object_object_add(o, "output_index", json_object_new_int(0));
    json_object_object_add(o, "item", item);
    if (!append(&s, serialize(o)))
      goto fail;
    o = event("response.content_part.added", sequence);
    reasoning_location(o, id);
    json_object *part = json_object_new_object();
    json_object_object_add(part, "type",
                           json_object_new_string("reasoning_text"));
    json_object_object_add(part, "text", json_object_new_string(""));
    json_object_object_add(o, "part", part);
    if (!append(&s, serialize(o)))
      goto fail;
  }
  json_object *o = event("response.reasoning_text.delta", sequence);
  reasoning_location(o, id);
  json_object_object_add(o, "delta", json_object_new_string_len(text, (int)n));
  if (!append(&s, serialize(o)))
    goto fail;
  *started = true;
  return s;
fail:
  free(s);
  return NULL;
}
/* Rewrite transport indices after a prepended reasoning item. This never
 * changes sequence numbers, item/call IDs, physical usage or retained events.
 */
static char *reasoning_shift(char *owned, const char *id, const char *thought,
                             size_t n, const lie_job_info *info, size_t shift) {
  if (!owned || !shift)
    return owned;
  char *s = NULL;
  const char *p = owned;
  while (*p) {
    const char *end = strstr(p, "\n\n"), *data = strstr(p, "data: ");
    if (!end || !data || data >= end)
      goto fail;
    char *raw = strndup(data + 6, (size_t)(end - data - 6));
    json_object *o = raw ? json_tokener_parse(raw) : NULL;
    free(raw);
    if (!o)
      goto fail;
    json_object *index = get(o, "output_index");
    if (index)
      json_object_object_add(
          o, "output_index",
          json_object_new_int64(json_object_get_int64(index) + (int64_t)shift));
    json_object *response = get(o, "response");
    if (response && info &&
        (info->finish == LIE_FINISH_STOP || info->finish == LIE_FINISH_LENGTH))
      lie_response_add_reasoning(
          response, id, thought, n,
          info->finish == LIE_FINISH_LENGTH ? "incomplete" : "completed");
    if (!append(&s, serialize(o)))
      goto fail;
    p = end + 2;
  }
  free(owned);
  return s;
fail:
  free(owned);
  free(s);
  return NULL;
}
char *lie_response_text_event_at(const char *id, const char *text, size_t n,
                                 uint64_t *sequence, bool *started,
                                 size_t index) {
  return reasoning_shift(
      lie_response_text_event(id, text, n, sequence, started), id, NULL, 0,
      NULL, index);
}
char *lie_response_end_reasoning(const char *id, const char *model,
                                 int64_t created, const char *text, size_t n,
                                 json_object *calls, const lie_job_info *info,
                                 uint64_t *sequence, bool text_started,
                                 size_t started_calls, const char *thought,
                                 size_t tn, bool reasoning_started) {
  bool valid =
      info->finish == LIE_FINISH_STOP || info->finish == LIE_FINISH_LENGTH;
  bool reasoning = reasoning_started || tn || info->reasoning_tokens;
  char *s = NULL;
  if (valid && reasoning) {
    if (!reasoning_started &&
        !append(&s, lie_response_reasoning_event(id, thought, tn, sequence,
                                                 &reasoning_started)))
      goto fail;
    json_object *o = event("response.reasoning_text.done", sequence);
    reasoning_location(o, id);
    json_object_object_add(o, "text",
                           json_object_new_string_len(thought, (int)tn));
    if (!append(&s, serialize(o)))
      goto fail;
    json_object *item = lie_response_reasoning_item(
        id, thought, tn,
        info->finish == LIE_FINISH_LENGTH ? "incomplete" : "completed");
    o = event("response.content_part.done", sequence);
    reasoning_location(o, id);
    json_object_object_add(
        o, "part",
        json_object_get(json_object_array_get_idx(get(item, "content"), 0)));
    if (!append(&s, serialize(o))) {
      json_object_put(item);
      goto fail;
    }
    o = event("response.output_item.done", sequence);
    json_object_object_add(o, "output_index", json_object_new_int(0));
    json_object_object_add(o, "item", item);
    if (!append(&s, serialize(o)))
      goto fail;
  }
  char *tail = reasoning_shift(
      lie_response_end_streamed(id, model, created, text, n, calls, info,
                                sequence, text_started, started_calls),
      id, thought, tn, info, reasoning ? 1 : 0);
  if (!append(&s, tail))
    goto fail;
  return s;
fail:
  free(s);
  return NULL;
}
