/* SPDX-License-Identifier: MIT */
#ifndef LIE_GRAMMAR_SPEC_H
#define LIE_GRAMMAR_SPEC_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Counted model-facing grammar description shared by request admission and
 * optional compiler adapters. Runtime parser state has its own grammar ABI. */
typedef enum {
    LIE_GRAMMAR_JSON,
    LIE_GRAMMAR_JSON_SCHEMA,
    LIE_GRAMMAR_REGEX,
    LIE_GRAMMAR_CHOICE,
    LIE_GRAMMAR_EBNF
} lie_grammar_kind;
typedef struct {
    lie_grammar_kind kind;
    const char *text;
    size_t text_bytes;
} lie_grammar_spec;
#ifdef __cplusplus
}
#endif
#endif
