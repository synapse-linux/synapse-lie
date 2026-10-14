/* SPDX-License-Identifier: MIT */
#ifndef LIE_ORIGINAL_ARTIFACTS_H
#define LIE_ORIGINAL_ARTIFACTS_H
#include "lie/cuda_logprob_lse.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_original_artifacts lie_original_artifacts;
enum { LIE_ORIGINAL_MARKERS=1u, LIE_ORIGINAL_GRAMMAR=2u, LIE_ORIGINAL_LSE=4u };
typedef struct {
    uint32_t abi_version,struct_bytes,vocabulary,features,stop_count;
    const int32_t *stop_ids;
    uint64_t host_budget_bytes;
} lie_original_artifacts_options;
typedef struct {
    const int32_t *openers,*assistant;
    uint32_t opener_count,assistant_count,markers_available;
    const char *tokenizer_info;
    size_t tokenizer_info_bytes;
    const lie_cuda_logprob_lse_bundle *lse;
    uint64_t owned_host_bytes;
} lie_original_artifacts_view;
/* Startup-only, creator-owned immutable artifact input. Fixed package names:
 * markers.json, grammar-tokenizer-info + .json sidecar, lse/manifest.json and
 * lse/{parts,finish}.cubin. Original preparation tools supply these files.
 * Reads only bounded metadata/artifacts, never model weights or a GPU. Checks
 * original source pins, unchanged image digests, actual tokenizer/template
 * metadata, vocabulary and ordered stop IDs. This is input admission, not
 * installed SDK/dependency, numerical or performance acceptance.
 * No Python, tokenizer substitute, compiler, thread, event or queue is run.
 * Partial startup failure retains a closable owner in *out. */
lie_status lie_original_artifacts_open(const char *directory,const char *model_directory,
    const lie_original_artifacts_options *,lie_original_artifacts **,lie_error *);
/* View loans stay immutable through close. The enclosing client must retain
 * the owner until all engine/compiler/module consumers have actually closed,
 * including failed retirement. The owner creates no runtime consumer itself. */
lie_status lie_original_artifacts_get(lie_original_artifacts *,lie_original_artifacts_view *,lie_error *);
lie_status lie_original_artifacts_close(lie_original_artifacts **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
