/* SPDX-License-Identifier: MIT */
/* Address/bit-transport oracle only; no CPU inference or dot-product forward. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    uint64_t local_reads=0,peer_reads=0,peer_writes=0;
    for(uint32_t seed=0;seed<65536;++seed) {
        uint32_t original[10][32][2],owned[5][32][2],peer[5][32][2];
        unsigned char owners[10][32]={{0}},seen[5][32]={{0}};
        for(unsigned step=0;step<10;++step)for(unsigned lane=0;lane<32;++lane) {
            original[step][lane][0]=(seed+step*32+lane)*UINT32_C(0x9e3779b9);
            original[step][lane][1]=(seed^UINT32_C(0x80000000))+
                step*UINT32_C(0x10001)+lane*UINT32_C(0x10203);
        }
        /* Original two producers own alternating K groups. Publish arbitrary
         * F32 bit patterns; the CPU fixture deliberately performs no FMA. */
        for(unsigned worker=0;worker<64;++worker)for(unsigned group=0;group<5;++group) {
            const unsigned lane=worker%32,wave=worker/32;
            const unsigned original_step=wave+2*group;
            assert(!owners[original_step][lane]++);
            if(wave==0)memcpy(owned[group][lane],original[original_step][lane],8);
            else {
                assert(!seen[group][lane]++);
                memcpy(peer[group][lane],original[original_step][lane],8);
                peer_writes+=2;
            }
        }
        /* Read in the independent native0..9 order and compare the identity
         * of both product and scale at every step, including signed/NaN bits. */
        for(unsigned step=0;step<10;++step)for(unsigned lane=0;lane<32;++lane) {
            const uint32_t *actual=step%2?peer[step/2][lane]:owned[step/2][lane];
            assert(owners[step][lane]==1);
            if(step%2){assert(seen[step/2][lane]==1);peer_reads+=2;}
            else local_reads+=2;
            assert(memcmp(actual,original[step][lane],8)==0);
        }
    }
    assert(local_reads==UINT64_C(20971520)&&peer_reads==local_reads&&peer_writes==peer_reads);
    printf("{\"GPU_used\":false,\"patterns\":65536,\"local_product_scale_reads\":%llu,\"cross_wave_reads\":%llu,\"cross_wave_writes\":%llu,\"native_order_preserved\":true}\n",
        (unsigned long long)local_reads,(unsigned long long)peer_reads,(unsigned long long)peer_writes);
    return 0;
}
