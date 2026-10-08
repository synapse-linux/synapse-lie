/* SPDX-License-Identifier: MIT */
#ifndef LIE_JSON_DOCUMENT_INTERNAL_H
#define LIE_JSON_DOCUMENT_INTERNAL_H
#include "lie/executor.h"
#define JP_NONE UINT32_MAX
/* Shared original counted JSON reader, extracted from grammar_request.c.
 * Storage/float lifetime is owned and admitted by the caller. Lexical/tree
 * work adds no allocator; original numeric temporaries use the caller's bounded
 * float context. No scheduling, model operation or upstream object is added. */
typedef enum {JP_OBJECT,JP_ARRAY,JP_STRING,JP_INTEGER,JP_FLOAT,JP_TRUE,JP_FALSE,JP_NULL} jp_kind;
typedef struct {
    jp_kind kind;uint32_t first,next,selected,duplicate,zero;
    size_t key,key_bytes,text,text_bytes;const char *integer;char floating[32];
} jp_value;
typedef struct {
    uint32_t maximum_nodes,maximum_depth;
    size_t maximum_body_bytes,maximum_number_bytes,maximum_decoded_bytes;
} jp_limits;
typedef struct {
    jp_limits options;uint32_t nodes;size_t decoded_bytes;
    jp_value *values;uint32_t *sort,*sort_scratch;
    char *decoded,*number;void *floats;
} jp_tree;
/* Append one complete JSON value, preserving existing nodes/decoded data.
 * Integer loans refer to input bytes. Caller retains them through all consumers.
 * A refused append may leave private tail storage written; caller can restore
 * nodes/decoded_bytes to discard it. Existing nodes are not rewritten. */
lie_status jp_parse(jp_tree *,const char *,size_t,uint32_t *,lie_error *);
uint32_t jp_member(const jp_tree *,uint32_t,const char *);
int jp_truth(const jp_tree *,uint32_t);
int jp_equal_string(const jp_tree *,uint32_t,const char *);
size_t jp_sorted_children(jp_tree *,uint32_t);
int jp_scalar(const char *,size_t,size_t *,uint32_t *);
/* Original grammar JSON formatting: first-position/last-value duplicate keys,
 * counted UTF8, arbitrary admitted integer digits and stored CPython repr. */
lie_status jp_json_write(jp_tree *,uint32_t,char *,size_t,size_t *,lie_error *);
#endif
