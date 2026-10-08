/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOKENIZER_STREAM_H
#define LIE_TOKENIZER_STREAM_H
#include "lie/tokenizer_decode.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_TOKENIZER_STREAM_ABI 1u
typedef struct lie_tokenizer_stream lie_tokenizer_stream;
typedef struct lie_tokenizer_stops lie_tokenizer_stops;
typedef struct {
    uint32_t abi_version,struct_bytes,max_tokens;
    uint64_t max_text_bytes,max_owned_host_bytes;
} lie_tokenizer_stream_options;
typedef struct { size_t raw_bytes,before_bytes,after_bytes; } lie_tokenizer_stream_layout;
typedef struct {
    void *raw;size_t raw_capacity;
    char *before;size_t before_capacity;
    char *after;size_t after_capacity;
} lie_tokenizer_stream_work;
/* Exact original StreamDecoder windows, including Unicode character slicing.
 * Immutable decoder is borrowed until close. Skip IDs are copied at startup.
 * History/text capacity is admitted upfront, with no allocation during add,
 * final, layout or view. All stream operations require its creator thread;
 * the shared reactive owner schedules it without a new worker or wait. */
lie_status lie_tokenizer_stream_create(const lie_tokenizer_decoder *,const int32_t *,uint32_t,
    const lie_tokenizer_stream_options *,lie_tokenizer_stream **,lie_error *);
uint64_t lie_tokenizer_stream_owned_host_bytes(const lie_tokenizer_stream *);
/* Metadata-only conservative workspace plan for adding these IDs. count=0
 * plans final/current windows. Raw, before and after loans must be disjoint,
 * admitted by the caller and held through return. No implicit byte cache. */
lie_status lie_tokenizer_stream_plan(const lie_tokenizer_stream *,const int32_t *,uint32_t,
    lie_tokenizer_stream_layout *,lie_error *);
/* Filter skip IDs before extending history; decode before and after windows.
 * Publish text only when after has more Unicode characters and does not end
 * in U+FFFD. On refusal the logical history/text/frontiers stay unchanged;
 * reserved history slots and supplied work buffers can have been written. */
lie_status lie_tokenizer_stream_add(lie_tokenizer_stream *,const int32_t *,uint32_t,
    const lie_tokenizer_stream_work *,lie_error *);
/* Borrow counted text through the next add/close; it can contain NUL and is
 * not terminated. A final snapshot includes the pending incomplete character
 * exactly as the original final(), without advancing frontiers or sealing. */
lie_status lie_tokenizer_stream_view(const lie_tokenizer_stream *,const char **,size_t *,lie_error *);
lie_status lie_tokenizer_stream_final(const lie_tokenizer_stream *,const lie_tokenizer_stream_work *,
    char *,size_t,size_t *,lie_error *);
lie_status lie_tokenizer_stream_close(lie_tokenizer_stream **,lie_error *);

typedef struct { const char *data;size_t bytes; } lie_tokenizer_stop_string;
typedef struct { uint32_t abi_version,struct_bytes;uint64_t max_owned_host_bytes; } lie_tokenizer_stop_options;
typedef struct { uint32_t filtered_tokens;size_t raw_bytes,text_bytes; } lie_tokenizer_stop_layout;
typedef struct {
    int32_t *ids;uint32_t id_capacity;
    void *raw;size_t raw_capacity;
    char *text;size_t text_capacity;
} lie_tokenizer_stop_work;
/* Immutable request StopStrings: copy counted, nonempty valid UTF8 strings
 * and skip IDs, tail=max(UTF8 stop bytes)+8. No EOS-stop/ignore_eos policy is
 * inferred; the caller supplies exactly the original skip set. Decoder loan
 * outlives this owner. No allocation or State/scheduling change on hot calls. */
lie_status lie_tokenizer_stops_create(const lie_tokenizer_decoder *,const lie_tokenizer_stop_string *,uint32_t,
    const int32_t *,uint32_t,const lie_tokenizer_stop_options *,lie_tokenizer_stops **,lie_error *);
uint64_t lie_tokenizer_stops_owned_host_bytes(const lie_tokenizer_stops *);
lie_status lie_tokenizer_stops_plan(const lie_tokenizer_stops *,const int32_t *,uint32_t,
    lie_tokenizer_stop_layout *,lie_error *);
/* Invoke after EVERY newly generated physical token, including within a batch.
 * Slice the physical tail BEFORE filtering skip IDs, decode it with special
 * skipping disabled, then search each stop. Logical input history is borrowed;
 * all writable loans and result must be disjoint from it and each other. */
lie_status lie_tokenizer_stops_hit(const lie_tokenizer_stops *,const int32_t *,uint32_t,
    const lie_tokenizer_stop_work *,bool *,lie_error *);
/* Return a counted prefix: earliest stop, otherwise optionally hold back the
 * longest proper Unicode prefix of any stop matching the text's suffix.
 * Input stays borrowed through return; empty stop sets preserve all text. */
lie_status lie_tokenizer_stops_visible(const lie_tokenizer_stops *,const char *,size_t,bool,size_t *,lie_error *);
/* Only close requires the creator; immutable stop hot calls may be shared.
 * All decoder/stop/stream consumers and returned views retire before close. */
lie_status lie_tokenizer_stops_close(lie_tokenizer_stops **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
