/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_LAYER0_REFERENCE_H
#define LIE_QUAL_LAYER0_REFERENCE_H
#include "layer0_trace.h"
#include "ggml-backend.h"
typedef struct {
    const struct ggml_tensor *tensor;
    enum lie_qual_layer0_role role;
    size_t offset,count;
} lie_qual_layer0_reference_slice;
enum lie_qual_layer0_selection { LIE_QUAL_L0_IGNORE,LIE_QUAL_L0_SELECT,LIE_QUAL_L0_INVALID };
enum lie_qual_layer0_selection lie_qual_layer0_reference_select(
    const struct ggml_tensor *,const lie_qual_layer0_trace *,lie_qual_layer0_reference_slice *);
typedef struct {lie_qual_layer0_trace *sink;bool active,failed;uint32_t reason;} lie_qual_layer0_reference;
bool lie_qual_layer0_reference_callback(struct ggml_tensor *,bool,void *);
#endif
