/* SPDX-License-Identifier: MIT */
#ifndef LIE_TENSORFOLD_PATH_H
#define LIE_TENSORFOLD_PATH_H
#include "lie/sampling.h"
/* Experimental full-upstream in-process baseline, explicitly selected at build.
 * No upstream/Python types cross this C17 boundary. This is delegation, not the
 * autonomous C17 model executor. Whole-path qualification precedes conversion.
 * One creator thread, one process-lifetime engine. Failed work is never retried.
 * The imported runtime retains its original scheduler/batching and I/O policy. */
typedef struct lie_tensorfold_path lie_tensorfold_path;
#define LIE_TENSORFOLD_PATH_ABI_VERSION 2
typedef struct {
    const char *root,*model;
    uint32_t context,slots,depth;
    double confidence;
    const char *kv;
    /* NULL selects v0.6.1; v0.3.6.3 is an explicit historical control. */
    const char *version,*source_root;
    uint32_t vision;
} lie_tensorfold_path_options;
lie_status lie_tensorfold_path_open(const lie_tensorfold_path_options *,lie_tensorfold_path **,lie_error *);
/* Immutable locale-neutral JSON loan, valid until next run/close. Completed
 * calls only; this baseline API is separate from executor/generation/state ABI.
 * No HTTP dependency or implicit production-provider selection. */
lie_status lie_tensorfold_path_header(lie_tensorfold_path *,const char **,size_t *,lie_error *);
/* Explicit measured core-window integration; original numerical methods stay
 * inside the adapter. Library is an absolute qualified C17 build path. Call
 * before inference; no automatic fallback or production-provider selection. */
lie_status lie_tensorfold_path_enable_reactive(lie_tensorfold_path *,const char *,uint64_t,uint32_t,lie_error *);
lie_status lie_tensorfold_path_run(lie_tensorfold_path *,const int32_t *,uint32_t,uint32_t,uint32_t,
                                  const lie_sampling *,uint32_t,const char **,size_t *,lie_error *);
/* Releases C loans; interpreter/upstream daemon retirement is process exit.
 * This limitation is explicit, not reusable-session or HTTP readiness evidence. */
lie_status lie_tensorfold_path_close(lie_tensorfold_path **,lie_error *);
#endif
