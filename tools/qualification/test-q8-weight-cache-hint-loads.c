/* SPDX-License-Identifier: MIT */
/* Synthetic original-byte transport only; no dot products or model forward. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* A separate, equally instrumented translation unit performs the actual
 * accesses. No LTO or mocked loads; the producer cannot fold them away. */
#ifdef __cplusplus
extern "C" {
#endif
uint16_t lie_qualify_q8_hint_scale_read(const void *);
uint32_t lie_qualify_q8_hint_word_read(const void *,unsigned);
#ifdef __cplusplus
}
#endif

int main(void) {
#ifdef __cplusplus
    alignas(64) unsigned char storage[128];
#else
    _Alignas(64) unsigned char storage[128];
#endif
    unsigned char before[sizeof storage];
    uint64_t scale_checks=0, word_checks=0;
    const unsigned offsets[]={0,2,4,6};
    for(unsigned a=0;a<4;++a) {
        unsigned char *block=storage+32+offsets[a];
        for(uint32_t bits=0;bits<65536u;++bits) {
            memset(storage,0xa5,sizeof storage);
            block[0]=(unsigned char)bits; block[1]=(unsigned char)(bits>>8);
            for(unsigned i=0;i<32;++i)
                block[2+i]=(unsigned char)((bits*17u)^(bits>>(i%11u))^(i*71u));
            memcpy(before,storage,sizeof storage);
            const uint16_t scale=lie_qualify_q8_hint_scale_read(block);
            if(scale!=bits)return 1;
            ++scale_checks;
            for(unsigned word=0;word<8;++word) {
                const unsigned char *p=block+2+4*word;
                const uint32_t expected=(uint32_t)p[0]|((uint32_t)p[1]<<8)|
                    ((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);
                if(lie_qualify_q8_hint_word_read(block+2,word)!=expected)return 2;
                ++word_checks;
            }
            if(memcmp(storage,before,sizeof storage))return 3;
        }
    }
    printf("{\"passed\":true,\"hint_mode\":%u,\"scale_bit_checks\":%llu,"
           "\"code_word_checks\":%llu,\"alignments\":4,"
           "\"all_65536_scale_patterns\":true,\"model_forward\":false}\n",
           (unsigned)LIE_Q8_WEIGHT_CACHE_HINT_ENABLED,
           (unsigned long long)scale_checks,(unsigned long long)word_checks);
    return 0;
}
