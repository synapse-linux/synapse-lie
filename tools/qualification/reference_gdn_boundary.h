/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_GDN_BOUNDARY_H
#define LIE_QUAL_REFERENCE_GDN_BOUNDARY_H
#include "ggml-backend.h"

enum { GDN46_STATE_VALUES = 48 * 128 * 128, GDN46_CONV_VALUES = 3 * 10240 };
typedef struct { float *state, *conv; } lie_qual_gdn_boundary;

/* Inspect a scheduled CPY at the last position of the selected batch. On ask,
 * selected requests a barrier. Only the completed callback reads bytes. */
bool lie_qual_observe_gdn_boundary(lie_qual_gdn_boundary *, struct ggml_tensor *,
                                   bool ask, bool *selected);
#endif
