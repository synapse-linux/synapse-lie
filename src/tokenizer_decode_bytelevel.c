/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* C translation of HF Tokenizers 0.23.1 bytes_char/ByteLevel.decode_chain,
 * 7f1623b90b5adfb9bc327d4c3468d2f70bbce262. Retain the reference/LICENSE
 * under third_party/tokenizers-v0231-decoder. C transport: Synapse (MIT). */
/* Copyright Hugging Face Tokenizers contributors; native adaptation Synapse. */
#include "tokenizer_decode_internal.h"
#include <stdint.h>
#include <string.h>
static uint32_t codepoint(const unsigned char *s,size_t *at) {
    uint32_t c=s[(*at)++];unsigned n=0;
    if(c>=0xf0){c&=7;n=3;}else if(c>=0xe0){c&=15;n=2;}else if(c>=0xc0){c&=31;n=1;}
    while(n--)c=(c<<6)|(s[(*at)++]&63);
    return c;
}
static int byte_of(uint32_t c) {
    if((c>=33 && c<=126) || (c>=161 && c<=172) || (c>=174 && c<=255))return (int)c;
    if(c>=256 && c<=288)return (int)c-256;
    if(c>=289 && c<=322)return (int)c-256+94;
    return c==323?173:-1;
}
size_t lie_bytelevel_token_bytes(const char *text,size_t bytes,unsigned char *out) {
    const unsigned char *s=(const unsigned char *)text;size_t at=0,n=0;
    while(at<bytes) {
        int byte=byte_of(codepoint(s,&at));
        if(byte<0) {
            /* Original try_fold discards the whole converted prefix. */
            if(out && bytes)memcpy(out,text,bytes);
            return bytes;
        }
        if(out)out[n]=(unsigned char)byte;
        ++n;
    }
    return n;
}
