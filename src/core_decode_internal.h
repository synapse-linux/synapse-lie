/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_DECODE_INTERNAL_H
#define LIE_CORE_DECODE_INTERNAL_H

#include "worker_internal.h"
#include "lie/inference.h"

/* The owner owns this stack result until every row has either committed its
 * output credit or aborted it. No provider or HTTP client retains it. */
typedef struct {
  size_t bytes[LIE_CORE_JOBS];
  size_t original_bytes[LIE_CORE_JOBS];
  unsigned reasoning_tokens[LIE_CORE_JOBS];
  size_t answer_bytes[LIE_CORE_JOBS];
  char original[LIE_CORE_JOBS][LIE_CORE_TOKEN_BYTES];
} lie_core_decode_output;

lie_status lie_core_dispatch_decode_batch(lie_core *w, lie_inference_row *rows,
                                          const size_t *indices, size_t n,
                                          lie_inference_batch *batch,
                                          const lie_core_owner_view *wi,
                                          bool *forced_rows, lie_error *error);
lie_status lie_core_validate_decode_batch(lie_core *w, lie_inference_row *rows,
                                          const size_t *indices, size_t n,
                                          const bool *forced_rows,
                                          lie_core_decode_output *output,
                                          lie_status rc, lie_error *error);
bool lie_core_publish_decode_batch(lie_core *w, lie_inference_row *rows,
                                   const size_t *indices, size_t n,
                                   const bool *forced_rows,
                                   const lie_core_decode_output *output,
                                   lie_status rc, lie_error *error,
                                   bool selected);

#endif
