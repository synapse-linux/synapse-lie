/* SPDX-License-Identifier: MIT */
#ifndef LIE_PREPARATION_FIXTURE_H
#define LIE_PREPARATION_FIXTURE_H
#include <stdbool.h>
/* One fixture model at a time. Test-side completions emulate asynchronous I/O,
 * not numerical work. No background thread is introduced by the fixture. */
void preparation_fixture_reset(unsigned capacity, bool bad_bind);
unsigned preparation_fixture_submitted(unsigned tag);
unsigned preparation_fixture_outstanding(void);
unsigned preparation_fixture_polls(void);
void preparation_fixture_complete(unsigned tag, bool failed);
#endif
