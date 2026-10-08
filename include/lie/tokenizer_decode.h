/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOKENIZER_DECODE_H
#define LIE_TOKENIZER_DECODE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_TOKENIZER_DECODE_ABI 1u
typedef struct lie_tokenizer_decoder lie_tokenizer_decoder;
typedef struct {
    uint32_t abi_version,struct_bytes,vocabulary,max_token_bytes;
    uint64_t max_json_bytes,max_owned_host_bytes;
} lie_tokenizer_decoder_options;
/* Shared C17 ByteLevel output decoder, independent of HTTP/model forward.
 * Read the actual tokenizer.json BPE vocabulary and added-token overrides.
 * Requires the original serializer's unique vocabulary keys/physical IDs.
 * Other decoder/model kinds return UNSUPPORTED; this does not encode prompts
 * or render Jinja. Startup is synchronous and creates no worker/GPU resource.
 * Input JSON is borrowed only through this call. No partial owner is published. */
lie_status lie_tokenizer_decoder_create(const void *,size_t,const lie_tokenizer_decoder_options *,
                                        lie_tokenizer_decoder **,lie_error *);
uint64_t lie_tokenizer_decoder_owned_host_bytes(const lie_tokenizer_decoder *);
/* Caller admits these conservative raw-workspace/UTF8-output extents before
 * decode. Planning reads IDs/metadata only and does not convert token bytes. */
lie_status lie_tokenizer_decoder_layout(const lie_tokenizer_decoder *,const int32_t *,uint32_t,
                                        size_t *,size_t *,lie_error *);
/* Equivalent selected ByteLevel decode with skip_special_tokens=false:
 * added IDs win, unknown IDs are omitted, token bytes join before UTF8 loss.
 * Counted output can contain NUL. BUFFER_SMALL publishes required bytes only;
 * output stays unchanged. Raw workspace must meet layout and is writable:
 * the full ByteLevel byte vector is produced before joined UTF8 conversion.
 * No allocation, scheduling, wait or State mutation.
 * Immutable decoder and IDs stay borrowed through return. IDs/output/required
 * and raw workspace must be disjoint. Decoder can be shared until all consumers
 * have retired. An undersized workspace is refused before required/output writes. */
lie_status lie_tokenizer_decoder_decode(const lie_tokenizer_decoder *,const int32_t *,uint32_t,
                                        void *,size_t,char *,size_t,size_t *,lie_error *);
/* Creator-only release after all consumers retire; no implicit cancellation. */
lie_status lie_tokenizer_decoder_close(lie_tokenizer_decoder **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
