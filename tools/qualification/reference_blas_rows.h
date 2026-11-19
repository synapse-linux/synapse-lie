/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_BLAS_ROWS_H
#define LIE_QUAL_REFERENCE_BLAS_ROWS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Private F32 HC-down observation, not a production BLAS implementation.
 * The reference still submits its complete original graph. Only copies on
 * the existing BLAS stream are added; GPU invariance must be checked separately. */
typedef struct {
    void *handle;
    int32_t trans_a, trans_b, m, n, k;
    const float *alpha, *a;
    int32_t lda;
    const float *b;
    int32_t ldb;
    const float *beta;
    float *c;
    int32_t ldc;
} lie_qual_sgemm_call;
typedef int32_t (*lie_qual_sgemm_forward)(void *, const lie_qual_sgemm_call *);
typedef struct {
    int32_t (*stream)(void *, void *, void **);
    int32_t (*capture_status)(void *, void *, int32_t *);
    int32_t (*copy)(void *, void *, const void *, size_t, void *);
    int32_t (*drain)(void *, void *);
    bool (*write)(void *, unsigned, unsigned, const void *, size_t);
    void *context;
} lie_qual_blas_rows_ops;
typedef struct {
    lie_qual_blas_rows_ops ops;
    unsigned char *scratch;
    void *pending_stream;
    uint32_t batch_start, batch_rows, position, row_count;
    unsigned expected, first_ordinal, ordinal_count, hits, records;
    int32_t original_status;
    bool armed, busy, pending, failed, complete;
} lie_qual_blas_rows;

bool lie_qual_blas_rows_begin(lie_qual_blas_rows *, uint32_t, uint32_t,
    uint32_t, unsigned, const lie_qual_blas_rows_ops *);
/* Observe a contiguous row range and call-ordinal range. Still count and
 * validate every HC call, including those outside the copied range. */
bool lie_qual_blas_rows_begin_range(lie_qual_blas_rows *, uint32_t, uint32_t,
    uint32_t, uint32_t, unsigned, unsigned, unsigned,
    const lie_qual_blas_rows_ops *);
/* Always preserve the actual original API return. Observer errors are sticky
 * and inspected by finish; they never substitute a successful model result. */
int32_t lie_qual_blas_rows_sgemm(lie_qual_blas_rows *,
    lie_qual_sgemm_forward, void *, const lie_qual_sgemm_call *);
bool lie_qual_blas_rows_retire(lie_qual_blas_rows *);
bool lie_qual_blas_rows_finish(lie_qual_blas_rows *);
bool lie_qual_blas_rows_destroy(lie_qual_blas_rows *);
/* HOST encoding only. Output is exactly rows * 65 bytes: lowercase SHA256
 * followed by LF, in original row order. Never computes model activations. */
bool lie_qual_blas_rows_hash(const void *, size_t, uint32_t, size_t, char *, size_t,
    bool (*)(const void *, size_t, char [65]));
#endif
