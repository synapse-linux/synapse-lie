/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_HC_PRECISION_H
#define LIE_QUAL_REFERENCE_HC_PRECISION_H
#include "layer0_reference.h"
#include "hc_blas_note.h"
enum lie_qual_reference_hc_role {LIE_QUAL_REF_HC_RAW,LIE_QUAL_REF_HC_SCALED};
typedef bool (*lie_qual_reference_hc_writer)(void *,enum lie_qual_reference_hc_role,const float *,size_t);
typedef struct {
    lie_qual_layer0_reference *base;
    lie_qual_reference_hc_writer write;
    void *context;
    const struct ggml_tensor *raw_tensor;
    float scratch[320];
    lie_qual_hc_blas_note blas;
    uint32_t rows;
    int32_t requested_precision,weight_storage,input_storage,output_storage;
    bool busy,failed,armed;
} lie_qual_reference_hc;
const char *lie_qual_reference_hc_filename(enum lie_qual_reference_hc_role);
/* -1invalid,0ignore,1raw,2scaled; source-bound GGML metadata only. */
int lie_qual_reference_hc_select(const struct ggml_tensor *,const lie_qual_reference_hc *);
bool lie_qual_reference_hc_add(lie_qual_reference_hc *,enum lie_qual_reference_hc_role,const float *,size_t);
bool lie_qual_reference_hc_callback(struct ggml_tensor *,bool,void *);
#endif
