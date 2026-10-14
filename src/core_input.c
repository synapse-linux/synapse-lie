/* SPDX-License-Identifier: MIT */
#include "core_input.h"
#include "lie/text.h"
#include "lie/tool_arguments.h"
#include "schema_text_policy.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void lie_core_request_init(lie_core_request *r) {
    if (!r) return;
    *r=(lie_core_request){.abi_version=LIE_CORE_REQUEST_ABI,.struct_bytes=sizeof(*r),
        .kind=LIE_INPUT_MESSAGES,.max_tokens=128,.parallel_tool_calls=true,
        .generation={.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(lie_generation_options),.top_p=1,.seed=-1}};
}
typedef struct {
  unsigned char *data;
  size_t used, capacity;
  bool valid;
} arena;
static void *reserve(arena *a, size_t n) {
    size_t align=_Alignof(max_align_t), padding=(align-a->used%align)%align;
    if (!a->valid || padding>a->capacity-a->used || n>a->capacity-a->used-padding) {
        a->valid=false; return NULL;
    }
    a->used+=padding;
    void *p=a->data?a->data+a->used:NULL;
    a->used+=n;
    return p;
}
static const char *data_span(arena *a, const char *s, size_t n, bool allow_nul) {
    if (!s || n>=LIE_CORE_INPUT_BYTES || !lie_utf8_valid(s,n,allow_nul)) { a->valid=false; return NULL; }
    char *p=reserve(a,n+1);
    if (p) { memcpy(p,s,n);p[n]=0; }
    return p;
}
static const char *span(arena *a, const char *s, size_t n) {
    return data_span(a, s, n, false);
}
static const char *string(arena *a, const char *s, bool required) {
    if (!s) { if (required) a->valid=false; return NULL; }
    size_t n=strnlen(s,LIE_CORE_INPUT_BYTES);
    if (required && !n) { a->valid=false;return NULL; }
    return span(a,s,n);
}
static const char *schema_text(arena *a, const char *s, bool required) {
    const char *copy = string(a, s, required);
    if (a->valid && s && lie_schema_text_has_nul(s, strlen(s)))
        a->valid = false;
    return copy;
}
static bool generation_valid(const lie_generation_options *o) {
  return o->abi_version == LIE_GENERATION_ABI &&
         o->struct_bytes == sizeof(*o) && lie_penalty_options_valid(&o->penalties) && isfinite(o->temperature) &&
         o->temperature >= 0 && o->temperature <= 2 && isfinite(o->top_p) &&
         o->top_p >= 0 && o->top_p <= 1 && o->top_k >= 0 &&
         isfinite(o->min_p) && o->min_p >= 0 && o->min_p <= 1 &&
         isfinite(o->frequency_penalty) &&
         o->frequency_penalty >= -2 && o->frequency_penalty <= 2 &&
         isfinite(o->presence_penalty) && o->presence_penalty >= -2 &&
         o->presence_penalty <= 2 && o->seed >= -1 &&
         o->logit_bias_count <= LIE_LOGIT_BIAS_MAX &&
         (!o->logit_bias_count || o->logit_bias) && o->logprobs <= 1 &&
         o->top_logprobs <= LIE_TOP_LOGPROBS_MAX &&
         (!o->top_logprobs || o->logprobs);
}
static bool layout(const lie_core_request *r, lie_core_request *out, arena *a) {
  *out = *r;
  lie_logit_bias *bias =
      reserve(a, r->generation.logit_bias_count * sizeof(*bias));
  for (size_t i = 0; i < r->generation.logit_bias_count; ++i) {
    lie_logit_bias b = r->generation.logit_bias[i];
    if (b.token < 0 || !isfinite(b.bias) || b.bias < -100 || b.bias > 100)
      return false;
    for (size_t k = 0; k < i; ++k)
      if (r->generation.logit_bias[k].token == b.token)
        return false;
    if (bias)
      bias[i] = b;
  }
  out->generation.logit_bias = r->generation.logit_bias_count ? bias : NULL;
  out->schema_json =
      schema_text(a, r->schema_json, r->format == LIE_FORMAT_JSON_SCHEMA);
  for (size_t i = 0; i < r->stop_count; ++i) {
    if (!r->stop[i] || !*r->stop[i] ||
        strnlen(r->stop[i], LIE_STOP_BYTES + 1) > LIE_STOP_BYTES)
      return false;
    out->stop[i] = string(a, r->stop[i], true);
  }
  if (!lie_cache_metadata_valid(&r->cache))
    return false;
  if (r->cache.text_bytes) {
    char *p = reserve(a, r->cache.text_bytes + 1);
    if (p) {
      memcpy(p, r->cache.text, r->cache.text_bytes);
      p[r->cache.text_bytes] = 0;
    }
    out->cache.text = p;
  }
  if (r->cache.trailer_bytes) {
    void *p = reserve(a, r->cache.trailer_bytes);
    if (p)
      memcpy(p, r->cache.trailer, r->cache.trailer_bytes);
    out->cache.trailer = p;
  }

  if (r->kind == LIE_INPUT_TOKENS) {
    int32_t *p = reserve(a, r->token_count * sizeof(*p));
    for (size_t i = 0; i < r->token_count; ++i)
      if (r->tokens[i] < 0)
        return false;
    if (p)
      memcpy(p, r->tokens, r->token_count * sizeof(*p));
    out->tokens = p;
    return a->valid;
  }
  if (r->kind == LIE_INPUT_TEXT) {
    out->text = span(a, r->text, r->text_bytes);
    return a->valid;
  }
  const lie_chat_template *t = &r->chat;
  lie_image_input *images = reserve(a, r->image_count * sizeof(*images));
  uint64_t pixels = 0, encoded = 0;
  for (size_t i = 0; i < r->image_count; ++i) {
    lie_image_input image = r->images[i];
    lie_image_dimensions dimensions;
    if (image.message_index >= t->count ||
        t->messages[image.message_index].role != LIE_CHAT_USER ||
        !t->messages[image.message_index].content ||
        image.text_offset > t->messages[image.message_index].bytes ||
        (image.text_offset < t->messages[image.message_index].bytes &&
         ((unsigned char)t->messages[image.message_index]
              .content[image.text_offset] &
          0xc0) == 0x80) ||
        lie_image_inspect(&image, &dimensions, NULL) != LIE_OK)
      return false;
    if (i && (image.message_index < r->images[i - 1].message_index ||
              (image.message_index == r->images[i - 1].message_index &&
               image.text_offset < r->images[i - 1].text_offset)))
      return false;
    pixels += (uint64_t)dimensions.width * dimensions.height;
    encoded += image.bytes;
    if (pixels > LIE_VISION_MAX_PIXELS || encoded > LIE_VISION_MAX_BYTES)
      return false;
    unsigned char *data = reserve(a, image.bytes);
    if (data)
      memcpy(data, image.data, image.bytes);
    image.data = data;
    if (images)
      images[i] = image;
  }
  out->images = r->image_count ? images : NULL;
  lie_chat_message *messages = reserve(a, t->count * sizeof(*messages));
  lie_chat_details *details = reserve(a, t->count * sizeof(*details));
  lie_chat_tool *tools = reserve(a, t->tool_count * sizeof(*tools));
  out->chat.messages = messages;
  out->chat.details = details;
  out->chat.tools = tools;
  for (size_t i = 0; i < t->count && a->valid; ++i) {
    lie_chat_message m = t->messages[i];
    lie_chat_details d = t->details ? t->details[i] : (lie_chat_details){0};
    if (m.role < LIE_CHAT_SYSTEM || m.role > LIE_CHAT_TOOL ||
        d.call_count > LIE_CHAT_MAX_CALLS || (d.call_count && !d.calls))
      return false;
    m.content = span(a, m.content, m.bytes);
    d.tool_call_id = string(a, d.tool_call_id, false);
    d.name = string(a, d.name, false);
    if (d.reasoning_content && m.role != LIE_CHAT_ASSISTANT)
      return false;
    d.reasoning_content = string(a, d.reasoning_content, false);
    lie_tool_call *calls = reserve(a, d.call_count * sizeof(*calls));
    const lie_tool_call *src = t->details ? t->details[i].calls : NULL;
    for (size_t k = 0; k < d.call_count && a->valid; ++k) {
      lie_tool_call c = src[k];
      if (!lie_tool_arguments_valid(&c))
        return false;
      c.id = string(a, c.id, true);
      c.name = string(a, c.name, true);
      lie_tool_argument *args = reserve(a, c.argument_count * sizeof(*args));
      for (size_t n = 0; n < c.argument_count && a->valid; ++n) {
        lie_tool_argument arg = c.arguments[n];
        lie_tool_argument_view view;
        if (!lie_tool_argument_view_init(&arg, &view))
          return false;
        arg.name = data_span(a, view.name, view.name_bytes, true);
        arg.value = data_span(a, view.value, view.value_bytes, view.is_string);
        arg.name_bytes = view.name_bytes;
        arg.value_bytes = view.value_bytes;
        if (args)
          args[n] = arg;
      }
      c.arguments = args;
      if (calls)
        calls[k] = c;
    }
    d.calls = calls;
    if (messages)
      messages[i] = m;
    if (details)
      details[i] = d;
  }
  out->named_tool = string(a, r->named_tool, r->tool_choice == LIE_TOOLS_NAMED);
  bool named = false;
  for (size_t i = 0; i < t->tool_count && a->valid; ++i) {
    lie_chat_tool tool = t->tools[i];
    tool.name = string(a, tool.name, true);
    tool.description = string(a, tool.description, false);
    tool.parameters_json = schema_text(a, tool.parameters_json, true);
    tool.definition_json = string(a, tool.definition_json, true);
    if (a->valid && r->named_tool && !strcmp(r->named_tool, t->tools[i].name))
      named = true;
    if (tools)
      tools[i] = tool;
  }
  return a->valid && (r->tool_choice != LIE_TOOLS_NAMED || named);
}
bool lie_core_input_copy_sized(const lie_core_request *r, lie_core_request *out,
                               void **storage, size_t *allocated) {
  if (!r || !out || !storage || *storage ||
      r->abi_version != LIE_CORE_REQUEST_ABI || r->struct_bytes != sizeof(*r) ||
      r->max_tokens > LIE_CORE_MAX_OUTPUT ||
      !generation_valid(&r->generation) || r->kind < LIE_INPUT_MESSAGES ||
      r->kind > LIE_INPUT_TEXT || r->tool_choice < LIE_TOOLS_AUTO ||
      r->tool_choice > LIE_TOOLS_NAMED || r->format < LIE_FORMAT_TEXT ||
      r->format > LIE_FORMAT_JSON_SCHEMA || r->stop_count > LIE_STOP_MAX ||
      (r->format != LIE_FORMAT_JSON_SCHEMA && r->schema_json) ||
      (r->strict && r->format != LIE_FORMAT_JSON_SCHEMA) ||
      (r->truncate_oldest && r->kind != LIE_INPUT_MESSAGES) ||
      (r->eos_policy != LIE_EOS_STOP && r->eos_policy != LIE_EOS_IGNORE) ||
      (r->eos_policy == LIE_EOS_IGNORE &&
       (r->kind == LIE_INPUT_MESSAGES || r->format != LIE_FORMAT_TEXT ||
        r->stop_count)))
    return false;
  if ((r->image_count &&
       (!LIE_VISION || !r->images || r->kind != LIE_INPUT_MESSAGES)) ||
      (!r->image_count && r->images) || r->image_count > LIE_VISION_MAX_IMAGES)
    return false;
  if (r->kind == LIE_INPUT_MESSAGES) {
    if (!r->chat.messages || !r->chat.count ||
        r->chat.count > LIE_CHAT_MAX_MESSAGES ||
        r->chat.tool_count > LIE_CHAT_MAX_TOOLS ||
        (r->chat.tool_count && !r->chat.tools) ||
        r->chat.require_tool_call > 1 ||
        r->chat.reasoning.mode > LIE_THINKING_ON ||
        r->chat.reasoning.effort > LIE_REASONING_XHIGH ||
        r->chat.reasoning.discard_history > 1 ||
        r->chat.reasoning.budget_set > 1 ||
        r->chat.reasoning.budget_tokens > LIE_CORE_MAX_OUTPUT ||
        (r->chat.reasoning.mode == LIE_THINKING_OFF && r->chat.reasoning.budget_tokens) ||
        (r->chat.require_tool_call &&
         (!r->chat.tool_count || r->tool_choice == LIE_TOOLS_NONE)) ||
        (r->tool_choice >= LIE_TOOLS_REQUIRED && !r->chat.tool_count) ||
        r->tokens || r->token_count || r->text || r->text_bytes)
      return false;
  } else {
    if (r->chat.messages || r->chat.details || r->chat.count || r->chat.tools ||
        r->chat.tool_count || r->chat.require_tool_call ||
        r->chat.reasoning.mode || r->chat.reasoning.effort ||
        r->chat.reasoning.discard_history || r->chat.reasoning.budget_tokens ||
        r->chat.reasoning.budget_set || r->tool_choice != LIE_TOOLS_AUTO ||
        r->named_tool)
      return false;
    if (r->kind == LIE_INPUT_TOKENS &&
        (!r->tokens || !r->token_count ||
         r->token_count > LIE_CORE_MAX_CONTEXT || r->text || r->text_bytes))
      return false;
    if (r->kind == LIE_INPUT_TEXT &&
        (!r->text || !r->text_bytes || r->text_bytes > LIE_CHAT_BODY_BYTES ||
         r->tokens || r->token_count))
      return false;
  }
  arena a = {.capacity = LIE_CORE_INPUT_BYTES, .valid = true};
  lie_core_request copied;
  if (!layout(r, &copied, &a))
    return false;
  size_t bytes = a.used;
  a = (arena){
      .data = malloc(bytes ? bytes : 1), .capacity = bytes, .valid = true};
  if (!a.data)
    return false;
  if (!layout(r, &copied, &a) || a.used != bytes) {
    free(a.data);
    return false;
  }
  *out = copied;
  *storage = a.data;
  if (allocated)
    *allocated = bytes;
  return true;
}

bool lie_core_input_copy(const lie_core_request *r, lie_core_request *out,
                         void **storage) {
  return lie_core_input_copy_sized(r, out, storage, NULL);
}
