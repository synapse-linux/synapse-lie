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
  return 0;
}
