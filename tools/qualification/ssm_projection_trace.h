/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SSM_PROJECTION_TRACE_H
#define LIE_QUAL_SSM_PROJECTION_TRACE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Private diagnostic for the reached layer0 Q8_0/F16 fused projection.
 * First2048-token prefill, M16384 K2560,10240convolution channels,taps4.
 * Copy only: no weight decoding, matrix evaluation or sampling on the HOST.
 * The raw QKV history tail contains the last3rows; the first of the4inputs
 * needed by the last convolution output need not have a raw-output copy. */
enum lie_qual_ssm_role { LIE_QUAL_SSM_WEIGHTS, LIE_QUAL_SSM_INPUT_TAIL,
    LIE_QUAL_SSM_CONV_WEIGHTS, LIE_QUAL_SSM_RAW_TAIL,
    LIE_QUAL_SSM_CONVOLVED_LAST, LIE_QUAL_SSM_F32_INPUT_TAIL, LIE_QUAL_SSM_ROLES };
typedef uint32_t (*lie_qual_ssm_copy)(void *,void *,const void *,size_t,void *);
typedef uint32_t (*lie_qual_ssm_drain)(void *,void *);
typedef bool (*lie_qual_ssm_write)(void *,enum lie_qual_ssm_role,const void *,size_t);
typedef struct {
    lie_qual_ssm_copy copy;
    lie_qual_ssm_drain drain;
    lie_qual_ssm_write write;
    void *context;
    unsigned char *scratch;
    const float *mixed;
    const void *mixed_half;
    void *source_stream;
    size_t scratch_bytes,bytes_written;
    void *pending_stream;
    uint32_t records;
    bool failed,pending,busy,sealed;
} lie_qual_ssm_projection;
const char *lie_qual_ssm_filename(enum lie_qual_ssm_role);
size_t lie_qual_ssm_bytes(enum lie_qual_ssm_role);
/* Zero/idle destination; fixed scratch allocation before any observed call. */
bool lie_qual_ssm_init(lie_qual_ssm_projection *,lie_qual_ssm_copy,
    lie_qual_ssm_drain,lie_qual_ssm_write,void *);
/* Borrow the completed HC output until its immediately following projection.
 * The exact half side-output pointer must match that projection's actual input.
 * Source tensors remain live on the same native stream, not reconstructed. */
bool lie_qual_ssm_mixed(lie_qual_ssm_projection *,const float *,const void *,
    uint32_t rows,uint32_t hidden,void *stream);
bool lie_qual_ssm_capture(lie_qual_ssm_projection *,bool tile128,
    const void *weights,const void *half_input,const float *conv_weights,
    const float *raw,const float *convolved,uint32_t rows,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void *stream);
/* A failed queue drain retains scratch and the borrowed queue until retry.
 * The source owner must remain live through retirement. */
bool lie_qual_ssm_retire(lie_qual_ssm_projection *);
bool lie_qual_ssm_destroy(lie_qual_ssm_projection *);
/* Actual HIP wrappers, unbound by default; bind only around the first prefill. */
void lie_qual_ssm_wrap_bind(lie_qual_ssm_projection *);
uint32_t lie_qual_ssm_hip_copy(void *,void *,const void *,size_t,void *);
uint32_t lie_qual_ssm_hip_drain(void *,void *);
#endif
