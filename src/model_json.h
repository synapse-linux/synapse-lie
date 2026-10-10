/* SPDX-License-Identifier: MIT */
/* Private bounded configuration tree, not a wire-protocol parser. */
#ifndef LIE_MODEL_JSON_H
#define LIE_MODEL_JSON_H
#include "lie/executor.h"
#define MJ_NONE UINT32_MAX
#define MJ_LIMIT 4096u
typedef enum { MJ_OBJECT, MJ_ARRAY, MJ_STRING, MJ_NUMBER, MJ_BOOL, MJ_NULL } mj_kind;
typedef struct {
    mj_kind kind;
    uint32_t first, next, count;
    char *key, *text;
    double number;
    uint64_t integer;
    unsigned is_uint;
} mj_value;
typedef struct { mj_value *values; uint32_t count, capacity; } mj_document;
lie_status mj_parse(const void *,size_t,mj_document *,lie_error *);
void mj_close(mj_document *);
const mj_value *mj_member(const mj_document *,const mj_value *,const char *);
const mj_value *mj_at(const mj_document *,const mj_value *,uint32_t);
#endif
