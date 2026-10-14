/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_CACHE_EXTENT_H
#define LIE_CUDA_CACHE_EXTENT_H
#include "lie/cache_extent.h"
/* Physical numerical descriptors also admit the original maximum depth15 +
 * one slot. State/session token limits remain bounded by LOGICAL_MAX. These
 * are storage/shape limits; no long-context model quality is implied. */
#define LIE_CUDA_CONTEXT_LOGICAL_MAX 1048576u
#define LIE_CUDA_CACHE_RESERVE_MAX 16u
#define LIE_CUDA_CACHE_PHYSICAL_MAX (LIE_CUDA_CONTEXT_LOGICAL_MAX + LIE_CUDA_CACHE_RESERVE_MAX)
#endif
