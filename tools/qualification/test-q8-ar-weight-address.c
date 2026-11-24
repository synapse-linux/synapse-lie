/* SPDX-License-Identifier: MIT */
#include "q8-ar-weight-address.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    const uint32_t shapes[]={16384,13312};
    uint64_t cases=0,code_words=0;
    for(unsigned shape=0;shape<2;++shape) {
        const uint32_t m=shapes[shape];
        for(uint32_t row=0;row<m;++row) {
            unsigned owners[80][4]={{0}};
            for(uint32_t thread=0;thread<64;++thread)for(uint32_t j=0;j<5;++j) {
                /* Independent original 64-bit pointer arithmetic and owner map. */
                const uint64_t step=thread/32+j*2;
                const uint64_t block=(thread%32)/4+step*8;
                const uint64_t expected=(row*UINT64_C(80)+block)*34;
                uint32_t offset=UINT32_MAX;
                assert(lie_q8_ar_weight_offset(m,row,thread,j,&offset));
                assert(offset==expected&&offset==lie_q8_ar_weight_block_offset(row,thread%32,thread/32,j));
                assert(expected+34<=m*UINT64_C(80)*34);
                const uint32_t kqs=2*(thread%4);
                for(uint32_t word=0;word<2;++word) {
                    assert(offset+2+4*(kqs+word)==expected+2+4*(kqs+word));
                    assert(offset+2+4*(kqs+word)+4<=m*UINT64_C(80)*34);
                    ++code_words;
                }
                assert(++owners[block][thread%4]==1);
                ++cases;
            }
            for(unsigned b=0;b<80;++b)for(unsigned lane=0;lane<4;++lane)assert(owners[b][lane]==1);
        }
        uint32_t untouched=123;
        assert(!lie_q8_ar_weight_offset(m,m,0,0,&untouched)&&untouched==123);
        assert(!lie_q8_ar_weight_offset(m,0,64,0,&untouched)&&untouched==123);
        assert(!lie_q8_ar_weight_offset(m,0,0,5,&untouched)&&untouched==123);
        assert(!lie_q8_ar_weight_offset(m,0,0,0,0));
    }
    uint32_t untouched=123;
    assert(!lie_q8_ar_weight_offset(16383,0,0,0,&untouched)&&untouched==123);
    assert(!lie_q8_ar_weight_offset(UINT32_MAX,0,0,0,&untouched)&&untouched==123);
    assert(cases==UINT64_C(9502720)&&code_words==UINT64_C(19005440));
    printf("{\"passed\":true,\"GPU_used\":false,\"block_offsets\":%" PRIu64 ",\"code_words\":%" PRIu64 ",\"two_shapes\":true,\"independent_64bit_oracle\":true}\n",cases,code_words);
    return 0;
}
