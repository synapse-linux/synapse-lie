/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_MODEL_H
#define LIE_DEEPSEEK41_MODEL_H
#include "lie/deepseek41_expert_sources.h"
#include "lie/deepseek41_engram.h"
#include "lie/deepseek41_tokenizer.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DEEPSEEK41_MODEL_METADATA_ABI 1u
typedef struct lie_deepseek41_model_metadata lie_deepseek41_model_metadata;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t model_domain;
    lie_deepseek41_config config;
    const lie_deepseek41_gguf_catalog *catalog; /* Borrowed until metadata close. */
    lie_gguf_stats gguf;
    lie_deepseek41_expert_sources_info expert_sources; /* Source ranges borrow owner. */
} lie_deepseek41_model_metadata_info;
void lie_deepseek41_model_metadata_info_init(lie_deepseek41_model_metadata_info *);
/* Metadata-only model bootstrap: opens the bounded GGUF header, validates the
 * pinned V4.1 config/catalog, and creates the duplicated-FD routed source owner.
 * It reads/maps no tensor payload, computes no model hash and creates no cache,
 * worker, device state or numerical executor. On failure *out remains NULL.
 * Keep the returned owner alive until public lie_core/cache checked shutdown and
 * all source/catalog borrowers retire; close is exclusive. */
lie_status lie_deepseek41_model_metadata_open(const char *path,uint64_t model_domain,
    uint64_t descriptor_budget_bytes,lie_deepseek41_model_metadata **out,lie_error *);
/* Checks pinned file/source identity and publishes one complete snapshot or
 * leaves *out unchanged. catalog and expert_sources pointers borrow owner. */
lie_status lie_deepseek41_model_metadata_snapshot(const lie_deepseek41_model_metadata *,
    lie_deepseek41_model_metadata_info *,lie_error *);
typedef struct {
    uint64_t resident_limit; /* First byte of the disk-only region. */
    struct {
        uint64_t offset, bytes, rows;
    } engram[LIE_DEEPSEEK41_ENGRAM_COUNT];
} lie_deepseek41_weight_layout;

/* Derive the map limit and disk-only ranges from the whole tensor directory.
 * The limit is page-aligned and every non-Engram weight ends before it.
 * The output is unchanged on failure. No payload I/O or mapping. */
lie_status lie_deepseek41_model_weight_layout(const lie_deepseek41_model_metadata *,
    lie_deepseek41_weight_layout *, lie_error *);
/* Creates readers for the two tables using the same pinned model inode.
 * The per-table options supply the I/O mode and budgets. The owner overrides
 * descriptor, offset, rows, elements and encoding. The Engram owner may
 * outlive metadata. A partial owner on failed creation can only be closed. */
lie_status lie_deepseek41_model_engram_open(const lie_deepseek41_model_metadata *,
    const lie_row_reader_options *per_table, lie_deepseek41_engram **, lie_error *);
/* Opens a separate immutable tokenizer owner from the already-admitted GGUF
 * metadata, using the pinned model config's vocabulary size. The tokenizer
 * copies its data and remains valid after metadata-owner close. No payload or
 * device access. On failure, *out is unchanged. */
lie_status lie_deepseek41_model_tokenizer_open(const lie_deepseek41_model_metadata *,
    uint64_t memory_budget_bytes,lie_deepseek41_tokenizer **out,lie_error *);
void lie_deepseek41_model_metadata_close(lie_deepseek41_model_metadata **);
#ifdef __cplusplus
}
#endif
#endif
