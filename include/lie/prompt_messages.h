/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROMPT_MESSAGES_H
#define LIE_PROMPT_MESSAGES_H
#include "lie/executor.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PROMPT_MESSAGES_ABI 1u
typedef struct lie_prompt_messages lie_prompt_messages;
typedef enum {LIE_PROMPT_LATE_SYSTEM,LIE_PROMPT_LATE_USER} lie_prompt_late_role;
typedef enum {LIE_PROMPT_MESSAGE_ARRAY,LIE_PROMPT_REQUEST_BODY} lie_prompt_input_kind;
typedef struct {
    uint32_t abi_version,struct_bytes,maximum_nodes,maximum_depth;
    lie_prompt_late_role late_system;lie_prompt_input_kind input_kind;bool allow_images;
    size_t maximum_body_bytes,maximum_decoded_bytes,maximum_normalized_bytes,maximum_number_bytes;
    size_t metadata_budget_bytes,float_scratch_budget_bytes;
} lie_prompt_messages_options;
typedef struct {
    uint32_t nodes,messages,converted_argument_objects,json_materialized;
    size_t owned_host_bytes,normalized_bytes,float_scratch_peak_bytes;
} lie_prompt_messages_status;
/* Original normalize_messages followed by _normalize_tool_call_arguments.
 * Shared C17 owner, independent of HTTP/model/kernel execution. All counted
 * input bytes are copied during admission; caller mutation is never required.
 * REQUEST_BODY additionally runs original text-only validate_modalities then
 * reads messages. MESSAGE_ARRAY is the direct ChatTemplate message input.
 * allow_images preserves validated visual user parts for the separate vision
 * executor; it does not load/encode/run media. Caller supplies late_system from
 * the actual template probe. Unknown message metadata is retained.
 * Native JSON uses the shared original numerical/duplicate/Unicode parser;
 * lone surrogates remain explicitly unsupported, no lossy replacement.
 * Finite node/byte/depth ceilings refuse rather than truncate. No Python,
 * JSON-C, CUDA, queue, worker or model State dependency. Creator thread only. */
lie_status lie_prompt_messages_plan(const lie_prompt_messages_options *,size_t *,lie_error *);
lie_status lie_prompt_messages_create(const lie_prompt_messages_options *,const char *,size_t,lie_prompt_messages **,lie_error *);
/* Explicit JSON export for additional clients; materialize only on get, borrow
 * through close. A zero maximum_normalized_bytes disables this export. Native
 * template consumers borrow the internal normalized graph directly, without
 * serialization/reparse. This is not a rendered/tokenized prompt. */
lie_status lie_prompt_messages_get(lie_prompt_messages *,const char **,size_t *,uint32_t *,lie_error *);
lie_status lie_prompt_messages_snapshot(lie_prompt_messages *,lie_prompt_messages_status *,lie_error *);
lie_status lie_prompt_messages_close(lie_prompt_messages **,lie_error *);
/* Original late_system_role probe: generation prompt false, preserve late
 * system if the rendered text contains the sentinel, else use user. Render
 * refusal also selects user, matching the original caught exception. Callback
 * returns a counted rendered-text loan held through this outer synchronous
 * call. No ephemeral callback-local storage can back the returned loan. */
typedef lie_status (*lie_prompt_probe_render)(void *,const char *,size_t,bool,const char **,size_t *,lie_error *);
lie_status lie_prompt_messages_detect_late_system(lie_prompt_probe_render,void *,lie_prompt_late_role *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
