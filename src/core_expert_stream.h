/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_EXPERT_STREAM_H
#define LIE_CORE_EXPERT_STREAM_H
#include "lie/core.h"
/* Private common-core admission, not an overridable provider/kernel opener.
 * lie_core owns the cache, source/slot policy, budget and request lifetimes.
 * Future executor preparation capabilities report immutable dependencies and
 * device completion; kernels consume ready tensor views only. No filesystem,
 * residency, priority or scheduler callback belongs inside a kernel.
 * This gate currently refuses before opening a resident model: the common-core
 * execution/preparation integration is still NOT_IMPLEMENTED. No fallback. */
lie_status lie_core_expert_stream_open(lie_core *,const lie_model_options *,lie_error *);
void lie_core_expert_stream_publish(lie_core *);
void lie_core_expert_stream_collect(lie_core *);
/* Returns1 only after all core I/O/device/source loans retire. */
int lie_core_expert_stream_close(lie_core *);
#endif
