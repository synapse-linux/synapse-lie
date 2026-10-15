/* SPDX-License-Identifier: MIT */
/* Qwen 3.5 pre-tokenizer semantics adapted from the independently pinned MIT
 * Gufo qwen/tokenizer.cpp (f783fedb). This is an ordinary-span CPU component;
 * special-token recognition and vocabulary binding remain model-specific. */
#include "qwen35_split.h"
#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#include <unicode/utf8.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { UChar32 value; size_t length; } point;
/* Match the pinned tokenizer's byte-preserving decoder, including incomplete
 * and noncanonical input sequences. HTTP UTF-8 validation is a separate owner. */
static point next(const char *s, size_t bytes, size_t at) {
    unsigned first=(unsigned char)s[at];
    if (first<128) return (point){(UChar32)first,1};
    size_t length=0;UChar32 value=0;
    if ((first&0xe0)==0xc0) {length=2;value=(UChar32)(first&0x1f);}
    else if ((first&0xf0)==0xe0) {length=3;value=(UChar32)(first&0x0f);}
    else if ((first&0xf8)==0xf0) {length=4;value=(UChar32)(first&0x07);}
    else return (point){(UChar32)first,1};
    if (length>bytes-at) return (point){(UChar32)first,1};
    for (size_t i=1;i<length;++i) {
        unsigned byte=(unsigned char)s[at+i];
        if ((byte&0xc0)!=0x80) return (point){(UChar32)first,1};
        value=(UChar32)((value<<6)|(byte&0x3f));
    }
    return (point){value,length};
}
static int letter(UChar32 c) { return (U_GET_GC_MASK(c)&U_GC_L_MASK)!=0; }
static int letter_or_mark(UChar32 c) { return (U_GET_GC_MASK(c)&(U_GC_L_MASK|U_GC_M_MASK))!=0; }
static int number(UChar32 c) {
    int type=u_charType(c);
    return type==U_DECIMAL_DIGIT_NUMBER || type==U_LETTER_NUMBER || type==U_OTHER_NUMBER;
}
static int space(UChar32 c) { return u_isUWhiteSpace(c)!=0; }
static int newline(UChar32 c) { return c=='\r' || c=='\n'; }

static size_t piece_end(const char *s, size_t bytes, size_t at) {
    if (s[at]=='\'') {
        static const char *suffixes[]={"s","t","re","ve","m","ll","d"};
        for (size_t k=0; k<sizeof(suffixes)/sizeof(*suffixes); ++k) {
            size_t end=at+1, j=0;
            for (; suffixes[k][j] && end<bytes; ++j) {
                point c=next(s,bytes,end);
                if (u_foldCase(c.value,U_FOLD_CASE_DEFAULT)!=suffixes[k][j]) break;
                end+=c.length;
            }
            if (!suffixes[k][j]) return end;
        }
    }
    point first=next(s,bytes,at);
    if (letter_or_mark(first.value)) {
        size_t end=at+first.length;
        while (end<bytes) {
            point c=next(s,bytes,end);
            if (!letter_or_mark(c.value)) break;
            end+=c.length;
        }
        return end;
    }
    if (!newline(first.value) && !letter(first.value) && !number(first.value) && at+first.length<bytes) {
        size_t end=at+first.length;
        point c=next(s,bytes,end);
        if (letter_or_mark(c.value)) {
            end+=c.length;
            while (end<bytes) {
                c=next(s,bytes,end);
                if (!letter_or_mark(c.value)) break;
                end+=c.length;
            }
            return end;
        }
    }
    if (number(first.value)) return at+first.length;
    size_t punct=at;
    if (first.value==' ' && at+first.length<bytes) {
        point c=next(s,bytes,at+first.length);
        if (!space(c.value) && !letter_or_mark(c.value) && !number(c.value)) punct+=first.length;
    }
    point c=next(s,bytes,punct);
    if (!space(c.value) && !letter_or_mark(c.value) && !number(c.value)) {
        size_t end=punct;
        while (end<bytes) {
            c=next(s,bytes,end);
            if (space(c.value) || letter_or_mark(c.value) || number(c.value)) break;
            end+=c.length;
        }
        while (end<bytes) {
            c=next(s,bytes,end);
            if (!newline(c.value)) break;
            end+=c.length;
        }
        return end;
    }
    if (space(first.value)) {
        size_t end=at, last=at, last_newline=at;
        while (end<bytes) {
            c=next(s,bytes,end);
            if (!space(c.value)) break;
            last=end; end+=c.length;
            if (newline(c.value)) last_newline=end;
        }
        if (last_newline!=at) return last_newline;
        return end<bytes && last>at ? last : end;
    }
    return at+first.length;
}

void lie_qwen35_pieces_close(lie_qwen35_pieces *p) {
    if (!p) return;
    free(p->text); free(p->offsets);
    *p=(lie_qwen35_pieces){0};
}
/* ICU normalizeUTF8 preserves malformed byte subsequences. The C API exposes
 * UTF-16 normalization, so normalize each maximal valid UTF-8 run and copy the
 * malformed separators unchanged. They cannot participate in NFC composition. */
static lie_status normalize_run(const UNormalizer2 *nfc,const char *text,
                                size_t bytes,char **out,size_t *used) {
    if (!bytes) return LIE_OK;
    UErrorCode error=U_ZERO_ERROR;
    int32_t length=0,normalized_length=0,utf8_length=0;
    u_strFromUTF8(NULL,0,&length,text,(int32_t)bytes,&error);
    if (error!=U_BUFFER_OVERFLOW_ERROR) return LIE_INVALID;
    UChar *unicode=malloc(((size_t)length+1)*sizeof(*unicode)),*normalized=NULL;
    if (!unicode) return LIE_RESOURCE_LIMIT;
    error=U_ZERO_ERROR;
    u_strFromUTF8(unicode,length+1,NULL,text,(int32_t)bytes,&error);
    if (U_FAILURE(error)) goto invalid;
    error=U_ZERO_ERROR;
    normalized_length=unorm2_normalize(nfc,unicode,length,NULL,0,&error);
    if (error!=U_BUFFER_OVERFLOW_ERROR) goto invalid;
    normalized=malloc(((size_t)normalized_length+1)*sizeof(*normalized));
    if (!normalized) {free(unicode);return LIE_RESOURCE_LIMIT;}
    error=U_ZERO_ERROR;
    unorm2_normalize(nfc,unicode,length,normalized,normalized_length+1,&error);
    if (U_FAILURE(error)) goto invalid;
    error=U_ZERO_ERROR;
    u_strToUTF8(NULL,0,&utf8_length,normalized,normalized_length,&error);
    if (error!=U_BUFFER_OVERFLOW_ERROR) goto invalid;
    if ((size_t)utf8_length>SIZE_MAX-*used-1) goto memory;
    char *grown=realloc(*out,*used+(size_t)utf8_length+1);
    if (!grown) goto memory;
    *out=grown;error=U_ZERO_ERROR;
    u_strToUTF8(*out+*used,utf8_length+1,NULL,normalized,normalized_length,&error);
    if (U_FAILURE(error)) goto invalid;
    *used+=(size_t)utf8_length;
    free(unicode);free(normalized);return LIE_OK;
memory:
    free(unicode);free(normalized);return LIE_RESOURCE_LIMIT;
invalid:
    free(unicode);free(normalized);return LIE_INVALID;
}
lie_status lie_qwen35_split(const char *text, size_t bytes, lie_qwen35_pieces *out) {
    if (!out || (!text && bytes)) return LIE_INVALID;
    *out=(lie_qwen35_pieces){0};
    if (bytes>LIE_QWEN_TOKENIZER_MAX_INPUT_BYTES) return LIE_RESOURCE_LIMIT;
    int non_ascii=0;
    for (size_t i=0;i<bytes;++i) if ((unsigned char)text[i]>=128) {non_ascii=1;break;}
    lie_status status=LIE_OK;
    if (non_ascii) {
        UErrorCode error=U_ZERO_ERROR;
        const UNormalizer2 *nfc=unorm2_getNFCInstance(&error);
        if (U_FAILURE(error)) return LIE_INVALID;
        size_t start=0;
        for (int32_t pos=0;pos<(int32_t)bytes;) {
            int32_t before=pos;UChar32 value;
            U8_NEXT(text,pos,(int32_t)bytes,value);
            if (value>=0) continue;
            status=normalize_run(nfc,text+start,(size_t)before-start,&out->text,&out->bytes);
            if (status!=LIE_OK) goto fail;
            size_t invalid_bytes=(size_t)(pos-before);
            char *grown=realloc(out->text,out->bytes+invalid_bytes+1);
            if (!grown) {status=LIE_RESOURCE_LIMIT;goto fail;}
            out->text=grown;
            memcpy(out->text+out->bytes,text+before,invalid_bytes);
            out->bytes+=invalid_bytes;start=(size_t)pos;
        }
        status=normalize_run(nfc,text+start,bytes-start,&out->text,&out->bytes);
        if (status!=LIE_OK) goto fail;
    } else {
        out->text=malloc(bytes+1);
        if (!out->text) {status=LIE_RESOURCE_LIMIT;goto fail;}
        if (bytes) memcpy(out->text,text,bytes);
        out->bytes=bytes;
    }
    if (!out->text) {out->text=malloc(1);if(!out->text){status=LIE_RESOURCE_LIMIT;goto fail;}}
    out->text[out->bytes]=0;
    if (out->bytes>(SIZE_MAX/sizeof(*out->offsets))-1) {status=LIE_RESOURCE_LIMIT;goto fail;}
    out->offsets=malloc((out->bytes+1)*sizeof(*out->offsets));
    if (!out->offsets) {status=LIE_RESOURCE_LIMIT;goto fail;}
    out->offsets[0]=0;
    for (size_t at=0;at<out->bytes;) {
        size_t end=piece_end(out->text,out->bytes,at);
        if (end<=at || end>out->bytes) {status=LIE_INVALID;goto fail;}
        out->offsets[++out->count]=end;at=end;
    }
    return LIE_OK;
fail:
    lie_qwen35_pieces_close(out);return status;
}
