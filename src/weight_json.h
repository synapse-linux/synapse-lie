/* SPDX-License-Identifier: MIT */
/* Private bounded JSON lexical helpers shared by checkpoint metadata readers. */
#ifndef LIE_WEIGHT_JSON_H
#define LIE_WEIGHT_JSON_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct { const unsigned char *p, *end; } json;
static inline void space(json *j) {
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t')) ++j->p;
}
static inline bool take(json *j, unsigned char c) {
    space(j);
    if (j->p == j->end || *j->p != c) return false;
    ++j->p;
    return true;
}
static inline bool hex4(json *j, uint32_t *out) {
    uint32_t n=0;
    for (unsigned i=0; i<4; ++i) {
        if (j->p == j->end) return false;
        unsigned char c=*j->p++;
        unsigned v=c>='0'&&c<='9' ? c-'0' : c>='a'&&c<='f' ? c-'a'+10 : c>='A'&&c<='F' ? c-'A'+10 : 16;
        if (v==16) return false;
        n=(n<<4)|v;
    }
    *out=n;
    return true;
}
/* Decode strings before duplicate-key comparison; the default wrapper rejects
 * embedded NUL, while counted tokenizer values can explicitly permit it. Reject invalid
 * UTF-8, lone surrogates and oversized decoded names. Metadata values may use
 * the whole bounded header and are validated without retaining their bytes. */
static inline bool string_counted(json *j, char *out, size_t cap, size_t *length, bool allow_nul) {
    if (out && !cap) return false;
    if (!take(j, '"')) return false;
    size_t used=0;
    while (j->p<j->end) {
        uint32_t c=*j->p++;
        if (c=='"') { if (out) out[used]=0; if(length)*length=used; return true; }
        if (c<32) return false;
        if (c=='\\') {
            if (j->p==j->end) return false;
            c=*j->p++;
            switch (c) {
            case '"': case '\\': case '/': break;
            case 'b': c=8; break;
            case 'f': c=12; break;
            case 'n': c=10; break;
            case 'r': c=13; break;
            case 't': c=9; break;
            case 'u': {
                if (!hex4(j,&c)) return false;
                if (c>=0xd800 && c<=0xdbff) {
                    uint32_t lo;
                    if (j->end-j->p<2 || j->p[0]!='\\' || j->p[1]!='u') return false;
                    j->p+=2;
                    if (!hex4(j,&lo) || lo<0xdc00 || lo>0xdfff) return false;
                    c=0x10000+((c-0xd800)<<10)+(lo-0xdc00);
                } else if (c>=0xdc00 && c<=0xdfff) return false;
                break;
            }
            default: return false;
            }
        } else if (c>=128) {
            unsigned extra; uint32_t minimum;
            if (c>=0xc2 && c<=0xdf) { extra=1; minimum=0x80; c&=31; }
            else if (c>=0xe0 && c<=0xef) { extra=2; minimum=0x800; c&=15; }
            else if (c>=0xf0 && c<=0xf4) { extra=3; minimum=0x10000; c&=7; }
            else return false;
            for (unsigned i=0;i<extra;++i) {
                if (j->p==j->end || (*j->p&0xc0)!=0x80) return false;
                c=(c<<6)|(*j->p++&63);
            }
            if (c<minimum || c>0x10ffff || (c>=0xd800 && c<=0xdfff)) return false;
        }
        if (!c && !allow_nul) return false;
        unsigned char bytes[4]; size_t n;
        if (c<0x80) { bytes[0]=(unsigned char)c; n=1; }
        else if (c<0x800) { bytes[0]=0xc0|(c>>6); bytes[1]=0x80|(c&63); n=2; }
        else if (c<0x10000) { bytes[0]=0xe0|(c>>12); bytes[1]=0x80|((c>>6)&63); bytes[2]=0x80|(c&63); n=3; }
        else { bytes[0]=0xf0|(c>>18); bytes[1]=0x80|((c>>12)&63); bytes[2]=0x80|((c>>6)&63); bytes[3]=0x80|(c&63); n=4; }
        if (out) {
            if (n>=cap-used) return false;
            memcpy(out+used,bytes,n);
        }
        used+=n;
    }
    return false;
}
/* Existing metadata names retain their NUL-free contract. Counted tokenizer
 * values can contain U+0000 without treating it as a string terminator. */
static inline bool string(json *j, char *out, size_t cap) {
    return string_counted(j,out,cap,NULL,false);
}
static inline bool number(json *j, uint64_t *out) {
    space(j);
    if (j->p==j->end || *j->p<'0' || *j->p>'9') return false;
    uint64_t n=*j->p++-'0';
    if (!n && j->p<j->end && *j->p>='0' && *j->p<='9') return false;
    while (j->p<j->end && *j->p>='0' && *j->p<='9') {
        unsigned d=*j->p++-'0';
        if (n>(UINT64_MAX-d)/10) return false;
        n=n*10+d;
    }
    *out=n;
    return true;
}
static inline bool array(json *j, uint64_t *values, uint32_t cap, uint32_t *n) {
    if (!take(j,'[')) return false;
    *n=0;
    if (take(j,']')) return true;
    do {
        if (*n==cap || !number(j,&values[(*n)++])) return false;
        if (take(j,']')) return true;
    } while (take(j,','));
    return false;
}
#endif
