/* SPDX-License-Identifier: MIT */
/* LIE-owned speculative decoding contract. Proposals remain private to the
 * provider; only target-verified output is published to the caller. */
#ifndef LIE_MTP_H
#define LIE_MTP_H

#include "lie/executor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LIE_MTP_ABI 1u
#define LIE_MTP_MAX_OUTPUT 32u
#define LIE_MTP_MAX_DRAFT (LIE_MTP_MAX_OUTPUT - 1u)

typedef struct {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t max_draft_tokens;
    uint32_t max_output_tokens;
    uint32_t prefix_state_supported;
} lie_mtp_info;

typedef struct {
    lie_status status;
    int32_t tokens[LIE_MTP_MAX_OUTPUT];
    uint32_t emitted;
    uint32_t stop;
    uint32_t position;
    uint64_t drafted;
    uint64_t accepted;
} lie_mtp_outcome;

lie_status lie_model_mtp_info(lie_model *, lie_mtp_info *, lie_error *);
lie_status lie_backend_open_mtp(const char *, const lie_model_options *,
                                uint32_t, const char *, uint32_t, lie_model **,
                                lie_error *);
lie_status lie_sequences_decode_mtp(lie_sequence *const *, const uint32_t *,
                                    size_t, lie_mtp_outcome *, lie_error *);

#ifdef __cplusplus
}
#endif

#endif
