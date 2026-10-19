/* SPDX-License-Identifier: MIT */
#ifndef LIE_FILE_MAPPING_H
#define LIE_FILE_MAPPING_H
#include "lie/status.h"
#include <stddef.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Shared read-only OS ownership, independent of model/parser/backend types.
 * No payload read, conversion, registration, prefault or model checksum.
 * Mutations/close require exclusive access; immutable published views may be
 * borrowed concurrently until close begins. No thread-affinity change. */
typedef struct lie_file_mapping lie_file_mapping;
/* Exact caller flags are preserved; write/create/truncate modes are refused.
 * Metadata is published before acquiring OS resources. Failed open/duplicate/
 * map can leave a non-null owner which the caller must checked-close. */
lie_status lie_file_mapping_open(const char *,int flags,lie_file_mapping **,lie_error *);
lie_status lie_file_mapping_duplicate(int descriptor,lie_file_mapping **,lie_error *);
lie_status lie_file_mapping_map(lie_file_mapping *,size_t bytes,bool sequential,lie_error *);
/* Actual host object only, not mapped bytes or OS page tables. */
size_t lie_file_mapping_owned_bytes(const lie_file_mapping *);
int lie_file_mapping_descriptor(const lie_file_mapping *);
const void *lie_file_mapping_data(const lie_file_mapping *,size_t *bytes);
/* Unmap before descriptor close. Failed munmap keeps the address and descriptor;
 * failed close relinquishes its Linux descriptor number exactly once. Retry
 * resumes, never remaps or reopens. Failure preserves *owner. View access is
 * refused after retirement begins. Callback/reentrant close is refused. */
lie_status lie_file_mapping_close(lie_file_mapping **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
