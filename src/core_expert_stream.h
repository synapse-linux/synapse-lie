/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_EXPERT_STREAM_H
#define LIE_CORE_EXPERT_STREAM_H
#include "lie/core.h"
#include "core_execution.h"
/* Private common-core admission, not an overridable provider/kernel opener.
 * lie_core owns the cache, source/slot policy, budget and request lifetimes.
 * Future executor preparation capabilities report immutable dependencies and
 * device completion; kernels consume ready tensor views only. No filesystem,
 * residency, priority or scheduler callback belongs inside a kernel.
 * Admission requires a metadata-only load and region execution. No fallback. */
lie_status lie_core_expert_stream_open(lie_core *,const lie_model_options *,lie_error *);
/* Copy an owner snapshot under the core gate, alongside readiness. */
void lie_core_expert_stream_publish_locked(lie_core *, const lie_core_execution_info *);
void lie_core_expert_stream_publish(lie_core *);
void lie_core_expert_stream_collect(lie_core *);
/* Returns1 only after all core I/O/device/source loans retire. */
int lie_core_expert_stream_close(lie_core *);
#endif
