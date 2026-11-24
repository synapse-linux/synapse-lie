/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SQLITE_NATIVE_INDEXER_H
#define LIE_QUAL_SQLITE_NATIVE_INDEXER_H
#include "activation_frontier_trace.h"

/* Read-only capture of the final SQLite query, during its original forward. */
typedef bool (*lie_qual_indexer_writer)(void *, const char *, const void *, size_t);
bool lie_qual_sqlite_indexer_begin(const lie_qual_activation_trace *,
                                  lie_qual_indexer_writer, void *context);
bool lie_qual_sqlite_indexer_end(void);
#endif
