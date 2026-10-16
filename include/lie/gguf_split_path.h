/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_SPLIT_PATH_H
#define LIE_GGUF_SPLIT_PATH_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Native NUL-terminated POSIX paths. Preserves the selected filename grammar
 * ^(.*)-([0-9]+)-of-([0-9]+)\.gguf$ and the original minimum decimal widths.
 * Numeric filename fields supply widths, not shard identities; metadata does.
 * Views borrow path bytes. Formatting allocates only a pathname, no file I/O.
 */
typedef struct {
  size_t directory_bytes, prefix_bytes, index_width, count_width;
} lie_gguf_split_name;
lie_status lie_gguf_split_path_parse(const char *, lie_gguf_split_name *,
                                     lie_error *);
lie_status lie_gguf_split_path_format(const char *, const lie_gguf_split_name *,
                                      uint32_t, uint32_t, char **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
