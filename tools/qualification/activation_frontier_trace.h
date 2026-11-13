/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_ACTIVATION_FRONTIER_TRACE_H
#define LIE_QUAL_ACTIVATION_FRONTIER_TRACE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Diagnostic copies only. The writer borrows one completed F32 row for the
 * duration of its call; no input pointer is retained or used in a forward. */
enum lie_qual_activation_component { LIE_QUAL_ATTN = 1, LIE_QUAL_FFN = 2 };
typedef struct {
    uint32_t layers, width, ffn_branches;
    uint64_t position, max_bytes;
} lie_qual_activation_geometry;
typedef bool (*lie_qual_activation_writer)(void *, uint32_t layer,
    enum lie_qual_activation_component, const float *, size_t values);
typedef struct {
    lie_qual_activation_geometry geometry;
    lie_qual_activation_writer write;
    void *context;
    uint64_t bytes;
    uint32_t rows;
    unsigned char seen[48];
    bool initialized, failed, sealed, writing;
} lie_qual_activation_trace;

bool lie_qual_activation_init(lie_qual_activation_trace *,
    const lie_qual_activation_geometry *, lie_qual_activation_writer, void *);
bool lie_qual_activation_add(lie_qual_activation_trace *, uint32_t layer,
    enum lie_qual_activation_component, uint64_t position,
    const float *, size_t values);
/* An incomplete/failed finish never publishes a ready capture. */
bool lie_qual_activation_finish(lie_qual_activation_trace *);
bool lie_qual_activation_filename(char *, size_t, uint32_t layer,
    enum lie_qual_activation_component);
#endif
