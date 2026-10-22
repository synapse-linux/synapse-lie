// SPDX-License-Identifier: MIT
// Fixture facade; numerical body and binding owner are shared with the model.
#include "indexer-query-pair.h"
extern "C" bool lie_qualify_indexer_query_pair(const lie_indexer_pair_binding* b,
                                              void* stream) {
  return lie_hip_qwen_indexer_pair(b,stream);
}
