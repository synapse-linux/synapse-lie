/* SPDX-License-Identifier: MIT */
/* Literal/framing segmentation follows independently fetched MIT Gufo
 * a41e88da, QwenChatTemplate::EncodeRendered. C17 owns validation and policy;
 * the contract is shared by model renderers and independent of a tokenizer. */
#include "lie/prompt.h"
#include <string.h>
void lie_prompt_description_init(lie_prompt_description *d) {
    if (d) *d = (lie_prompt_description){.abi_version=LIE_PROMPT_ABI,
        .struct_bytes=sizeof(*d)};
}
static bool valid(const lie_prompt_description *d) {
    if (!d || d->abi_version!=LIE_PROMPT_ABI || d->struct_bytes!=sizeof(*d) ||
        (!d->text && d->bytes) || d->begin>d->end || d->end>d->bytes ||
        d->content_count>LIE_PROMPT_MAX_SPANS ||
        (d->content_count && !d->content) ||
        d->special_count>LIE_PROMPT_MAX_SPECIALS ||
        (d->special_count && !d->specials)) return false;
    size_t end=0;
    for (size_t i=0;i<d->content_count;++i) {
        const lie_prompt_span s=d->content[i];
        if (!s.bytes || s.offset<end || s.offset>d->bytes || s.bytes>d->bytes-s.offset)
            return false;
        end=s.offset+s.bytes;
    }
    for (size_t i=0;i<d->special_count;++i) {
        const lie_prompt_special s=d->specials[i];
        if (!s.text || !s.bytes || s.bytes>LIE_PROMPT_MAX_SPECIAL_BYTES) return false;
    }
    return true;
}
static bool contains(const char *p,size_t n,lie_prompt_special s) {
    if (s.bytes>n) return false;
    size_t remaining=n-s.bytes+1;
    while (remaining) {
        const char *found=memchr(p,(unsigned char)s.text[0],remaining);
        if (!found) return false;
        if (!memcmp(found,s.text,s.bytes)) return true;
        const size_t step=(size_t)(found-p)+1;
        p+=step;remaining-=step;
    }
    return false;
}
static void emit(lie_prompt_segment *out,size_t *count,size_t a,size_t b,bool special) {
    if (a==b) return;
    if (out) out[*count]=(lie_prompt_segment){a,b-a,special};
    ++*count;
}
static size_t plan(const lie_prompt_description *d,lie_prompt_segment *out) {
    size_t cursor=d->begin,count=0;
    for (size_t i=0;i<d->content_count;++i) {
        const lie_prompt_span s=d->content[i];
        if (s.offset>=d->end) break;
        if (s.offset+s.bytes<=d->begin) continue;
        const size_t a=s.offset>d->begin?s.offset:d->begin;
        const size_t b=s.offset+s.bytes<d->end?s.offset+s.bytes:d->end;
        bool literal=false;
        for (size_t k=0;k<d->special_count && !literal;++k)
            literal=contains(d->text+a,b-a,d->specials[k]);
        if (!literal) continue;
        emit(out,&count,cursor,a,true);
        emit(out,&count,a,b,false);
        cursor=b;
    }
    emit(out,&count,cursor,d->end,true);
    return count;
}
lie_prompt_status lie_prompt_plan(const lie_prompt_description *d,
    lie_prompt_segment *out,size_t capacity,size_t *required) {
    if (!required || (!out && capacity) || !valid(d)) return LIE_PROMPT_INVALID;
    const size_t count=plan(d,NULL);
    if (count>capacity) { *required=count;return LIE_PROMPT_BUFFER_SMALL; }
    if (count) (void)plan(d,out);
    *required=count;return LIE_PROMPT_OK;
}
