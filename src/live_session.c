/* SPDX-License-Identifier: MIT */
#include "lie/live_session.h"
/* ELF optional-provider defaults. Strong implementations live in the same
 * provider object as backend_open, so selecting that provider also selects
 * its capability. Unqualified providers never inherit another model's state
 * operations. */
__attribute__((weak)) lie_status lie_sequence_live_check(
    lie_sequence *s, const int32_t *tokens, size_t count, lie_error *error) {
  (void)s; (void)tokens; (void)count; (void)error;
  return LIE_UNSUPPORTED;
}
__attribute__((weak)) lie_status lie_sequence_live_begin(
    lie_sequence *s, const int32_t *tokens, size_t count, lie_error *error) {
  (void)s; (void)tokens; (void)count; (void)error;
  return LIE_UNSUPPORTED;
}
