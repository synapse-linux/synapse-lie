/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_SAMPLING_OBSERVER_INTERNAL_H
#define LIE_CORE_SAMPLING_OBSERVER_INTERNAL_H
#include "worker_internal.h"
#include "lie/inference.h"
lie_status lie_core_run_sampling_observed(lie_core *, lie_inference_row *,
    const size_t *, size_t, lie_inference_batch *, const bool *, lie_error *);
#endif
