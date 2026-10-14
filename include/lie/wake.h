/* SPDX-License-Identifier: MIT */
#ifndef LIE_WAKE_H
#define LIE_WAKE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Fixed-storage Linux reactor notification, independent of any device/model.
 * Creator owns arm/drain/close. Signal may run on a foreign callback thread;
 * caller MUST establish its quiescence before close. No thread is created. */
typedef struct lie_wake lie_wake;
typedef struct { uint32_t watchdog_ms;uint64_t memory_budget_bytes; } lie_wake_options;
typedef struct { uint64_t notifications,watchdog_ticks; } lie_wake_events;
enum { LIE_WAKE_NOTICE=0,LIE_WAKE_WATCHDOG=1 };
size_t lie_wake_storage(void);
lie_status lie_wake_create(const lie_wake_options *,lie_wake **,lie_error *);
/* Periodic fallback only while armed. A tick is a request to inspect state,
 * never proof of completion, timeout, failure or permission to free inputs. */
lie_status lie_wake_arm(lie_wake *,uint32_t armed,lie_error *);
/* Coalesced nonblocking notice, no payload. Failures latch for owner drain. */
void lie_wake_signal(lie_wake *);
/* Borrowed poll/epoll FDs. Never close/read/write them externally. */
int lie_wake_fd(const lie_wake *,unsigned kind);
/* Drain BEFORE observing producer state. Counts are wakeups, not work units. */
lie_status lie_wake_drain(lie_wake *,lie_wake_events *,lie_error *);
/* External callbacks must be quiescent. This cannot cancel their producers. */
lie_status lie_wake_close(lie_wake **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
