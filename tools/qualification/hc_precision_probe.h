/* SPDX-License-Identifier: MIT */
/* Private fixed-operand diagnostic; every matrix/activation executes on GPU. */
#ifndef LIE_QUAL_HC_PRECISION_PROBE_H
#define LIE_QUAL_HC_PRECISION_PROBE_H
#include "lie/gpu_resources.h"
#include "lie/gpu_transfers.h"
#include "lie/matrix_runtime.h"
enum lie_qual_hcp_row {LIE_QUAL_HCP_INPUT, LIE_QUAL_HCP_NATIVE_RAW,
    LIE_QUAL_HCP_FULL_RAW, LIE_QUAL_HCP_ROUNDED_RAW, LIE_QUAL_HCP_NATIVE_ACT,
    LIE_QUAL_HCP_FULL_ACT, LIE_QUAL_HCP_ROUNDED_ACT, LIE_QUAL_HCP_ROWS};
typedef bool (*lie_qual_hcp_writer)(void *,enum lie_qual_hcp_row,const float *,size_t);
typedef struct {
    lie_gpu_resources *resources;
    lie_gpu_transfers *transfers;
    lie_matrix_runtime *matrix;
    void *stream,*weights,*input,*rounded,*output[3];
    const float *native_activated;
    lie_qual_hcp_writer write;
    void *context;
    uint32_t source;
    bool normalized,submitted,complete,verified,fixture,negative,failed,busy;
} lie_qual_hcp;
const char *lie_qual_hcp_filename(enum lie_qual_hcp_row);
bool lie_qual_hcp_equal(const float *,const float *,size_t);
bool lie_qual_hcp_init(lie_qual_hcp *,lie_qual_hcp_writer,void *);
bool lie_qual_hcp_normalized(lie_qual_hcp *,const float *,void *);
bool lie_qual_hcp_matrix(lie_qual_hcp *,const void *,const void *,const float *,
    size_t,size_t,size_t,void *,uint32_t);
bool lie_qual_hcp_verify(lie_qual_hcp *,const float *,size_t);
/* Always drain the borrowed live model stream before closing child owners.
 * Failure retains every not-yet-retired owner for explicit cleanup retry. */
bool lie_qual_hcp_retire(lie_qual_hcp *);
void lie_qual_hcp_bind(lie_qual_hcp *);
#endif
