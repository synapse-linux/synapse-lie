/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_TOPK_ROWS_H
#define LIE_QUAL_REFERENCE_TOPK_ROWS_H
#include "ggml.h"
#include "ggml-backend.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    unsigned ordinal,layer,cols,rows,k;
    size_t score_offset,id_offset;
} lie_qual_topk_row;
typedef struct {
    bool (*is_host)(void *,ggml_backend_buffer_t);
    int (*drain)(void *);
    int (*copy)(void *,void *,const void *,size_t);
    bool (*emit)(void *,const lie_qual_topk_row *,const float *,const int32_t *);
    void *context;
} lie_qual_topk_rows_ops;
typedef struct {
    lie_qual_topk_rows_ops ops;
    float *scores;
    int32_t *ids;
    unsigned records;
    bool pending,failed;
} lie_qual_topk_rows;

bool lie_qual_topk_rows_init(lie_qual_topk_rows *,const lie_qual_topk_rows_ops *);
/* Call after the actual original top-k operation; never changes its output.
 * Reads only the last row of exact named QSA tensors. Other operations ignored.
 * Fixed bounded private scope; no model or GPU computation on the host. */
bool lie_qual_topk_rows_observe(lie_qual_topk_rows *,const struct ggml_tensor *);
bool lie_qual_topk_rows_retire(lie_qual_topk_rows *);
bool lie_qual_topk_rows_close(lie_qual_topk_rows *);
#endif
