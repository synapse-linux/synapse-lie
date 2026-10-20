/* SPDX-License-Identifier: MIT */
#ifndef LIE_PREPARATION_FIXTURE_H
#define LIE_PREPARATION_FIXTURE_H
#include <stdbool.h>
/* One fixture model at a time. Test-side completions emulate asynchronous I/O,
 * not numerical work. No background thread is introduced by the fixture. */
void preparation_fixture_reset(unsigned capacity, bool bad_bind);
void preparation_fixture_fail_release(bool enabled);
unsigned preparation_fixture_submitted(unsigned tag);
unsigned preparation_fixture_outstanding(void);
bool preparation_fixture_released(unsigned tag);
unsigned preparation_fixture_polls(void);
void preparation_fixture_complete(unsigned tag, bool failed);
void preparation_fixture_lookahead(bool ready_immediately);
unsigned preparation_fixture_hints(unsigned tag);
unsigned preparation_fixture_hint_attempts(unsigned tag);
unsigned preparation_fixture_promotions(unsigned tag);
void preparation_fixture_hold_forward(bool);
bool preparation_fixture_forward_waiting(void);
void preparation_fixture_deferred_binding(void);
#endif
