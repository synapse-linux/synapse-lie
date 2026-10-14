/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHTS_H
#define LIE_WEIGHTS_H
#include "lie/executor.h"
#include "lie/io_batch.h"
#include "lie/row_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Bounded, read-only Safetensors shards. No model graph or device dependency.
 * Open reads metadata only. Reads use an owned FD, never the current path target.
 * Callers keep the shard alive through all reads/bindings; close is exclusive.
 * Concurrent pread calls are allowed. A failed read invalidates its output.
 * Stat checks detect ordinary mutation, not hostile writes or content identity. */
#define LIE_WEIGHT_HEADER_LIMIT (4u * 1024u * 1024u)
#define LIE_WEIGHT_TENSOR_LIMIT 16384u
#define LIE_WEIGHT_NAME_LIMIT 511u
#define LIE_WEIGHT_RANK_LIMIT 8u
typedef struct lie_weight_file lie_weight_file;
typedef enum {
    LIE_WEIGHT_BOOL=1, LIE_WEIGHT_U8, LIE_WEIGHT_I8, LIE_WEIGHT_U16,
    LIE_WEIGHT_I16, LIE_WEIGHT_F16, LIE_WEIGHT_BF16, LIE_WEIGHT_U32,
    LIE_WEIGHT_I32, LIE_WEIGHT_F32, LIE_WEIGHT_U64, LIE_WEIGHT_I64,
    LIE_WEIGHT_F64, LIE_WEIGHT_F8_E4M3
} lie_weight_dtype;
typedef struct {
    const char *name; /* Borrowed until file close. */
    lie_weight_dtype dtype;
    uint32_t rank;
    uint64_t shape[LIE_WEIGHT_RANK_LIMIT], bytes;
} lie_weight_info;
lie_status lie_weight_open(const char *, lie_weight_file **, lie_error *);
/* Duplicate a caller-owned regular-file descriptor into a raw immutable source
 * owner. The result has no tensor catalogue; use lie_weight_source_range to
 * create bounded ranges. The caller may close its descriptor independently. */
lie_status lie_weight_file_reference_fd(int fd,lie_weight_file **,lie_error *);
void lie_weight_close(lie_weight_file **);
size_t lie_weight_count(const lie_weight_file *);
const lie_weight_info *lie_weight_at(const lie_weight_file *, size_t);
/* SIZE_MAX means absent. Indices remain stable until close. */
size_t lie_weight_find(const lie_weight_file *, const char *);
lie_status lie_weight_read(const lie_weight_file *, size_t index, uint64_t offset,
                           void *out, size_t bytes, lie_error *);
/* Immutable physical source extent for original checkpoint I/O. Metadata
 * only; source/file/index outlive reads. Direct descriptors are independent
 * read-only opens of the pinned inode, never a reopening of the current path.
 * Only EINVAL refuses O_DIRECT; every other error is an actual failure. */
typedef struct {const lie_weight_file *file;uint64_t offset,bytes;} lie_weight_source;
/* File-absolute byte range for formats whose tensor catalogue is external to
 * Safetensors. Source and file owner remain borrowed through every read/upload. */
lie_status lie_weight_source_range(const lie_weight_file *,uint64_t offset,uint64_t bytes,lie_weight_source *,lie_error *);
lie_status lie_weight_source_tensor(const lie_weight_file *,size_t,uint64_t offset,size_t bytes,lie_weight_source *,lie_error *);
lie_status lie_weight_source_check(const lie_weight_source *,lie_error *);
/* Original Reader.release: whole pinned shard DONTNEED advice. Best effort;
 * advised=0 reports an OS refusal without treating it as completion. Ordinary
 * file identity changes are failures. No pathname reopen, read or GPU fence. */
lie_status lie_weight_file_release_pages(const lie_weight_file *,uint32_t *advised,lie_error *);
uint64_t lie_weight_source_file_bytes(const lie_weight_source *);
lie_status lie_weight_source_open_direct(const lie_weight_source *,int *fd,uint32_t *refused,lie_error *);
/* Independent buffered descriptor with original SSDTable RANDOM advice.
 * Opens the pinned inode, never the current pathname, and reads no payload.
 * Caller owns/retains fd through all checked reads, then closes it exclusively. */
lie_status lie_weight_source_open_random(const lie_weight_source *,int *fd,lie_error *);
lie_status lie_weight_source_read_fd(const lie_weight_source *,int fd,uint64_t offset,void *,size_t,lie_error *);
lie_status lie_weight_source_read(const lie_weight_source *,uint64_t offset,void *,size_t,lie_error *);
/* Read-only whole-file mapping of the existing owned FD. Maps address space,
 * never eagerly reads/locks/prefetches payload. RANDOM advice is best effort.
 * File metadata and FD remain borrowed until checked creator-owned close.
 * Immutable views/checks may be used by I/O workers; callers prove all views
 * retired before close. Stat checks do not defend against hostile truncation. */
typedef struct lie_weight_mapping lie_weight_mapping;
size_t lie_weight_mapping_storage(void);
uint64_t lie_weight_mapping_extent(const lie_weight_file *);
lie_status lie_weight_mapping_open(const lie_weight_file *,lie_weight_mapping **,lie_error *);
/* Original NumPy read-only memmap profile. Whole-file gather mappings and
 * each component mapping are distinct MAP_SHARED/PROT_READ views. Source
 * plans floor the file offset to the POSIX allocation granularity and include
 * only the leading page prefix plus the positive component payload. No read,
 * page fault or mapping occurs during planning. Legacy open remains private. */
typedef struct {uint64_t file_offset;size_t mapped_bytes,view_offset;} lie_weight_mapping_source_sizes;
lie_status lie_weight_mapping_source_plan(const lie_weight_source *,lie_weight_mapping_source_sizes *,lie_error *);
lie_status lie_weight_mapping_open_shared(const lie_weight_file *,lie_weight_mapping **,lie_error *);
lie_status lie_weight_mapping_open_source(const lie_weight_source *,lie_weight_mapping **,lie_error *);
lie_status lie_weight_mapping_source_view(const lie_weight_mapping *,const lie_weight_source *,const void **,lie_error *);
/* Actual mmap length, including its page prefix; not physical residency. */
uint64_t lie_weight_mapping_bytes(const lie_weight_mapping *);
const lie_weight_file *lie_weight_mapping_file(const lie_weight_mapping *);
lie_status lie_weight_mapping_view(const lie_weight_mapping *,size_t tensor,uint64_t offset,size_t bytes,const void **,lie_error *);
lie_status lie_weight_mapping_check(const lie_weight_mapping *,lie_error *);
/* Whole-table startup page reads use the already-owned file descriptor and
 * buffered pread, preserving page-cache warming under RANDOM mappings. These
 * helpers validate a borrowed mapping span; they never read through its pages
 * or create workers. Read destinations must not overlap the mapping. */
lie_status lie_weight_mapping_span_check(const lie_weight_mapping *,const void *,size_t,lie_error *);
lie_status lie_weight_mapping_read_span(const lie_weight_mapping *,const void *,size_t,void *,lie_error *);
/* Creator-owned best-effort mlock: a system refusal returns OK/locked0. Each
 * successful lock must be unlocked before checked mapping close. An unlock
 * failure keeps that concrete lock and mapping alive for a checked retry. */
lie_status lie_weight_mapping_lock_span(lie_weight_mapping *,const void *,size_t,uint32_t *locked,lie_error *);
lie_status lie_weight_mapping_unlock_span(lie_weight_mapping *,const void *,size_t,lie_error *);
uint64_t lie_weight_mapping_locked_views(const lie_weight_mapping *);
/* Failed munmap retains the live mapping/borrowed file for a checked retry. */
lie_status lie_weight_mapping_close(lie_weight_mapping **,lie_error *);

/* MLX affine4/group32: U32[N,K/8], BF16[N,K/32] scales and biases.
 * Bind can reference three different shards; it reads no tensor payload.
 * Host staging is byte-exact little-endian; it never dequantizes/requantizes.
 * These are blocking I/O primitives for a future bounded reactive I/O owner,
 * not calls to place on the HTTP loop or a running device owner. */
typedef struct lie_affine4 lie_affine4;
lie_status lie_affine4_bind(lie_weight_file *words, size_t wi,
                           lie_weight_file *scales, size_t si,
                           lie_weight_file *biases, size_t bi,
                           lie_affine4 **out, lie_error *);
/* Explicit matrix view of rank-3 [E,N,K/8] expert tensors (rank-2 permits only
 * plane 0). No payload read; the resulting binding borrows the three shards. */
lie_status lie_affine4_bind_plane(lie_weight_file *,size_t,lie_weight_file *,size_t,
                                 lie_weight_file *,size_t,uint32_t plane,lie_affine4 **,lie_error *);
void lie_affine4_close(lie_affine4 **);
uint32_t lie_affine4_rows(const lie_affine4 *);
uint32_t lie_affine4_columns(const lie_affine4 *);
/* Original mapped-file gather requires all three components in one file.
 * NULL means split components; legacy sparse pread remains separately named. */
const lie_weight_file *lie_affine4_shared_file(const lie_affine4 *);
/* Entire selected matrix plane extents, in original words/scales/biases
 * order. No payload read or allocation; supports rank-3 expert plane views. */
lie_status lie_affine4_sources(const lie_affine4 *,lie_weight_source out[3],lie_error *);
/* Whole checkpoint tensor plus the selected matrix plane, without reading
 * payload. Whole names are stable ReadAhead keys: routed expert views share
 * the same rank-3 upload instead of uploading it once per expert. The plane
 * offset is relative to tensor.offset; bytes excludes all other planes. */
typedef struct {
    const char *name;
    lie_weight_source tensor;
    uint64_t offset,bytes;
} lie_affine4_component;
lie_status lie_affine4_components(const lie_affine4 *,lie_affine4_component out[3],lie_error *);
lie_status lie_affine4_mapped_rows(const lie_affine4 *,const lie_weight_mapping *,uint32_t group,lie_row_source *,lie_error *);
typedef struct {
    uint32_t rows, columns, padded_rows;
    size_t words_bytes, scales_offset, biases_offset, bytes;
} lie_affine4_layout;
/* frag=0: checkpoint row-major staging; frag=1: TensorFold fragment layout,
 * words [ceil(N/128)*2][K/32][8][32], scales/biases [K/32][ceil(N/128)*128].
 * Shape/layout only: no allocation, no CUDA launch and no performance claim. */
lie_status lie_affine4_plan(uint32_t rows, uint32_t columns, int frag,
                           lie_affine4_layout *, lie_error *);
lie_status lie_affine4_read_rows(const lie_affine4 *, uint32_t first, uint32_t count,
                                void *out, size_t bytes, lie_error *);
typedef struct { uint32_t matrix,row; } lie_affine4_row;
typedef struct { uint64_t rows,unique_rows,read_calls,source_bytes,staged_bytes; } lie_affine4_gather_stats;
/* Bounded loading-owner sparse gather across 1..4096 same-width bindings.
 * 1..1048576 selections; deterministic order, duplicates scattered back.
 * Caller-owned aligned8 scratch contains a sort plan and <=1 MiB read window.
 * No dequantization, allocation, thread creation or implicit cache. Reads of
 * adjacent unique rows coalesce; each plane read <=1 MiB. Output is the raw
 * words/scales/biases stack in selection order. Any failure invalidates output
 * and scratch; stats publish only on success. Inputs/output/scratch disjoint. */
lie_status lie_affine4_gather_layout(uint32_t count,uint32_t columns,lie_affine4_layout *,size_t *scratch_bytes,lie_error *);
lie_status lie_affine4_gather(const lie_affine4 *const *,size_t,const lie_affine4_row *,uint32_t,
                            void *,size_t,void *,size_t,lie_affine4_gather_stats *,lie_error *);
/* Same extents/order/stats. Optional dispatcher overlaps up to 64 disjoint
 * reads within the existing 1 MiB window; all reads drain before return. */
lie_status lie_affine4_gather_with_io(const lie_affine4 *const *,size_t,const lie_affine4_row *,uint32_t,
                                    void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
/* Stack 1..64 same-width matrices in the supplied row order, keeping one raw
 * words/scales/biases layout. Bindings remain borrowed; no allocation or
 * dequantization. A failed read invalidates the complete destination. */
lie_status lie_affine4_stack_plan(const lie_affine4 *const *,size_t,lie_affine4_layout *,lie_error *);
lie_status lie_affine4_stack_read(const lie_affine4 *const *,size_t,void *,size_t,lie_error *);
/* Caller owns non-overlapping buffers. Buffers may be unaligned. Invalid
 * dimensions/capacity/overlap are rejected before writing any destination. */
lie_status lie_affine4_pack(uint32_t rows, uint32_t columns,
                           const void *src, size_t src_bytes,
                           void *dst, size_t dst_bytes, lie_error *);
/* Original HC tiled words [ceil(N/64),K/32,64,4] U32, scales/biases
 * [K/32,N] BF16, without row padding. Byte rearrangement only, no numerical forward.
 * Separate from fragment packing: every source nibble/BF16 bit is retained.
 * Caller-owned, possibly unaligned, disjoint spans; word padding is zero. Invalid
 * dimensions/capacity/overlap reject before changing destination/layout. */
lie_status lie_affine4_tiled_plan(uint32_t rows,uint32_t columns,lie_affine4_layout *,lie_error *);
lie_status lie_affine4_pack_tiled(uint32_t rows,uint32_t columns,const void *,size_t,void *,size_t,lie_error *);

/* Complete Safetensors index: metadata-only open of a pinned directory and
 * every referenced shard. No tokenizer, configuration or model is inferred.
 * The index owns all shard FDs; affine bindings borrow them and must retire
 * before index close. Independent range reads may run concurrently. */
#define LIE_WEIGHT_INDEX_LIMIT (4u * 1024u * 1024u)
#define LIE_WEIGHT_TOTAL_HEADER_LIMIT (16u * 1024u * 1024u)
#define LIE_WEIGHT_SHARD_LIMIT 256u
#define LIE_WEIGHT_INDEX_TENSOR_LIMIT 65536u
typedef struct lie_weight_index lie_weight_index;
typedef struct {
    uint32_t shards, tensors;
    uint64_t index_bytes, header_bytes, payload_bytes;
} lie_weight_index_stats;
lie_status lie_weight_index_open(const char *directory, lie_weight_index **, lie_error *);
void lie_weight_index_close(lie_weight_index **);
lie_weight_index_stats lie_weight_index_get_stats(const lie_weight_index *);
const lie_weight_file *lie_weight_index_file(const lie_weight_index *,uint32_t shard);
size_t lie_weight_index_find(const lie_weight_index *, const char *name);
const lie_weight_info *lie_weight_index_at(const lie_weight_index *, size_t);
/* Original weight_map insertion ordinal to stable name-sorted index. Keeping
 * both orders lets read-ahead preserve first-shard occurrence without changing
 * existing lookup/binding indices. SIZE_MAX means an invalid ordinal. */
size_t lie_weight_index_original(const lie_weight_index *,size_t ordinal);
lie_status lie_weight_index_source(const lie_weight_index *,size_t,lie_weight_source *,lie_error *);
/* Immutable complete tensor descriptor; caller keeps index/file alive. */
typedef struct {const lie_weight_info *info;lie_weight_source tensor;} lie_weight_component;
lie_status lie_weight_index_component(const lie_weight_index *,size_t,lie_weight_component *,lie_error *);
lie_status lie_weight_index_read(const lie_weight_index *, size_t, uint64_t offset,
                                void *out, size_t bytes, lie_error *);
/* Resolve stem.weight, stem.scales and stem.biases across indexed shards. */
lie_status lie_weight_index_affine4(const lie_weight_index *, const char *stem,
                                   lie_affine4 **, lie_error *);
lie_status lie_weight_index_affine4_plane(const lie_weight_index *,const char *stem,
                                         uint32_t plane,lie_affine4 **,lie_error *);
/* Read a bounded JSON sidecar relative to the pinned directory. No path
 * separators, max 1 MiB. Missing files are errors; no silent defaults. */
lie_status lie_weight_index_metadata(const lie_weight_index *,const char *name,
                                    void *,size_t capacity,size_t *bytes,lie_error *);
/* Same pinned sidecar read, with a successful absent result only for ENOENT.
 * present is set to 0/1 on success and left unchanged on every error. */
lie_status lie_weight_index_metadata_optional(const lie_weight_index *,const char *name,
                                             void *,size_t capacity,size_t *bytes,unsigned *present,lie_error *);
/* Group32 expert layout [N/32,K/32,M,160] U32, M=1 or 2. Packing writes only
 * the selected matrix slot; caller fills every slot before device upload.
 * N/K must be multiples of 32. No dequantization or floating-point conversion. */
lie_status lie_expert4_bytes(uint32_t n,uint32_t k,uint32_t matrices,size_t *,lie_error *);
lie_status lie_expert4_pack(uint32_t n,uint32_t k,uint32_t matrices,uint32_t slot,
                           const void *,size_t,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
