/* SPDX-License-Identifier: MIT */
#include "lie/reasoning.h"
#include <assert.h>

int main(void) {
  const char *const levels[] = {
      "none", "minimal", "low", "medium", "high", "xhigh"};
  for (unsigned i = 0; i < sizeof(levels) / sizeof(levels[0]); ++i) {
    lie_reasoning_effort effort = LIE_REASONING_XHIGH;
    assert(lie_reasoning_effort_parse(levels[i], &effort) == LIE_OK);
    assert(effort == (lie_reasoning_effort)i);
    lie_reasoning_options options = {.discard_history = 1, .budget_tokens = 32, .budget_set = 1};
    assert(lie_reasoning_set_effort(&options, levels[i]) == LIE_OK);
    assert(options.effort == effort && options.mode == (i ? LIE_THINKING_ON : LIE_THINKING_OFF));
    assert(options.discard_history == 1 && options.budget_tokens == 32 && options.budget_set == 1);
  }
  const char *const invalid[] = {"", "LOW", "low ", " low", "default", "1"};
  for (unsigned i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    lie_reasoning_effort effort = LIE_REASONING_HIGH;
    assert(lie_reasoning_effort_parse(invalid[i], &effort) == LIE_INVALID);
    assert(effort == LIE_REASONING_HIGH);
  }
  lie_reasoning_effort effort = LIE_REASONING_MEDIUM;
  assert(lie_reasoning_effort_parse(NULL, &effort) == LIE_INVALID);
  assert(effort == LIE_REASONING_MEDIUM);
  assert(lie_reasoning_effort_parse("low", NULL) == LIE_INVALID);
  lie_reasoning_options options = {.mode = LIE_THINKING_OFF, .effort = LIE_REASONING_HIGH};
  assert(lie_reasoning_set_effort(&options, "invalid") == LIE_INVALID);
  assert(options.mode == LIE_THINKING_OFF && options.effort == LIE_REASONING_HIGH);
  return 0;
}
