/* SPDX-License-Identifier: MIT */
#include "lie/reasoning_format.h"
#include "lie/text.h"
#include <string.h>
void lie_reasoning_format_init(lie_reasoning_format *f) {
  if (f) *f = (lie_reasoning_format){
    .abi_version = LIE_REASONING_FORMAT_ABI, .struct_bytes = sizeof(*f)};
}
static bool text_valid(const char *p, size_t capacity) {
  const char *end = memchr(p, 0, capacity);
  return end && lie_utf8_valid(p, (size_t)(end - p), false);
}
bool lie_reasoning_format_valid(const lie_reasoning_format *f) {
  if (!f || f->abi_version != LIE_REASONING_FORMAT_ABI ||
      f->struct_bytes != sizeof(*f) || f->supported > 1 ||
      !text_valid(f->open_text, sizeof(f->open_text)) ||
      !text_valid(f->close_marker, sizeof(f->close_marker)) ||
      !text_valid(f->close_text, sizeof(f->close_text))) return false;
  if (!f->supported)
    return !f->open_text[0] && !f->close_marker[0] && !f->close_text[0];
  return f->close_marker[0] &&
    (!f->close_text[0] || strstr(f->close_text, f->close_marker));
}
