/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIRECT_READER_H
#define LIE_DIRECT_READER_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DIRECT_READ_PIECE (64u*1024u*1024u)
#define LIE_DIRECT_READ_ALIGN 4096u
#define LIE_DIRECT_READ_SLOT_BYTES (LIE_DIRECT_READ_PIECE+3u*LIE_DIRECT_READ_ALIGN)
typedef struct lie_direct_reader lie_direct_reader;
typedef struct lie_direct_host lie_direct_host;
/* Backend owns only allocations and ordered copy/event operations. A failed
 * copy/record retains its source until wait(slot) or drain proves retirement.
 * wait handles an uncertain record by draining its concrete stream. Host
 * allocation/free must support borrowed I/O callers; other callbacks belong
 * to the reader creator/device. blocking copies retire before returning OK.
 * No model, HTTP, inference or thread policy is delegated to this backend. */
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;
    lie_status (*allocate)(void *,size_t,uint32_t pinned,void **,lie_error *);
    lie_status (*release)(void *,void *,uint32_t pinned,lie_error *);
    lie_status (*copy)(void *,void *device,const void *host,size_t,uint32_t blocking,uint32_t slot,lie_error *);
    lie_status (*record)(void *,uint32_t slot,lie_error *);
    lie_status (*wait)(void *,uint32_t slot,lie_error *);
    lie_status (*drain)(void *,lie_error *);
} lie_direct_reader_backend;
typedef struct {uint64_t metadata_bytes,pinned_bytes,total_bytes;} lie_direct_reader_sizes;
typedef struct {
    uint32_t direct,failed,turn,pending_slots,borrowers,host_loans,active_host_reads;
    uint64_t device_reads,host_reads,direct_pieces,buffered_pieces,direct_refusals,source_bytes;
} lie_direct_reader_state;
/* Original Reader algorithms: 64 MiB pieces, 4096 alignment, exactly two lazy
 * pinned device slots with alternating event reuse, and sticky EINVAL buffered
 * fallback. Plan/create read no payload and start no worker. Budget includes
 * both full slot allocations even before they are needed; supply additional
 * room for the largest complete pageable device-read fallback. Host-read loans
 * use their separate per-read envelope. Backend/OS overhead is separate.
 * Source/model parents remain externally pinned through reads. */
lie_status lie_direct_reader_plan(lie_direct_reader_sizes *,lie_error *);
lie_status lie_direct_reader_create(const lie_direct_reader_backend *,uint64_t budget,lie_direct_reader **,lie_error *);
/* Creator/device initialization operation. Submission is not completion;
 * caller keeps the destination alive through its stream retirement. On failure
 * close retains every uncertain slot/fallback buffer until actual drain. */
lie_status lie_direct_reader_device(lie_direct_reader *,const lie_weight_source *,void *device,size_t capacity,lie_error *);
/* Pin before dispatching foreign host reads; unpin only after every callback
 * returned. Host reads return a checked allocation loan (possibly an unaligned
 * pinned view) and never submit GPU work. Each admitted host budget covers the
 * complete allocation/possible unpinned alignment clone. On a read failure,
 * a nonnull output retains an allocation whose release failed; close it before
 * closing the reader. Close/unpin require externally quiescent callbacks. */
lie_status lie_direct_reader_pin(lie_direct_reader *,lie_error *);
lie_status lie_direct_reader_unpin(lie_direct_reader *,lie_error *);
/* Metadata-only complete host allocation/alignment-clone envelope, valid for
 * either current direct mode or its sticky buffered fallback. */
lie_status lie_direct_reader_host_plan(const lie_weight_source *,uint32_t pinned,uint64_t *,lie_error *);
lie_status lie_direct_reader_host(lie_direct_reader *,const lie_weight_source *,uint32_t pinned,uint64_t budget,lie_direct_host **,lie_error *);
const void *lie_direct_host_data(const lie_direct_host *);
size_t lie_direct_host_bytes(const lie_direct_host *);
uint32_t lie_direct_host_pinned(const lie_direct_host *);
lie_status lie_direct_host_close(lie_direct_host **,lie_error *);
lie_status lie_direct_reader_snapshot(lie_direct_reader *,lie_direct_reader_state *,lie_error *);
/* Creator only; refuses borrowers/host loans/active reads before mutation.
 * Waits only the two original slots and retained failed fallback work. Release
 * failures preserve concrete allocations for retry. No foreign process work. */
lie_status lie_direct_reader_close(lie_direct_reader **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
