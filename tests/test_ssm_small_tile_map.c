/* SPDX-License-Identifier: MIT */
/* Address and ordered-K ownership only; no CPU model forward. */
#include "../tools/qualification/ssm-small-tile-probe.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned char seen[64][128]={{0}};
    unsigned coordinates=0,plans=0;
    /* Independent inverse of the unchanged WMMA/transpose coordinate map. */
    for(unsigned wave=0;wave<8;++wave)
      for(unsigned i=0;i<2;++i)for(unsigned j=0;j<2;++j)
        for(unsigned lane=0;lane<32;++lane)for(unsigned l=0;l<8;++l) {
            unsigned row=((wave/2)*2+i)*16+2*l+lane/16;
            unsigned token=((wave%2)*2+j)*16+lane%16;
            assert(row<128&&token<64&&!seen[token][row]++);
            ++coordinates;
        }
    assert(coordinates==8192);
    for(unsigned t=0;t<64;++t)for(unsigned r=0;r<128;++r)assert(seen[t][r]==1);
    /* Both wave partitions retire consecutive 32-token convolution tiles.
     * Check raw/history boundary ownership independently of accumulator IDs. */
    const unsigned contexts[]={1024,1025,1055,1056,2047,2048,2049,8192};
    for(unsigned cidx=0;cidx<sizeof contexts/sizeof contexts[0];++cidx) {
        const unsigned n=contexts[cidx];
        for(unsigned t=0;t<n;++t) {
            const unsigned native_t=(t/128)*128+((t%128)/32)*32;
            const unsigned private_t=(t/64)*64+((t%64)/32)*32;
            assert(native_t==private_t&&t-native_t==t%32);
            const unsigned local=t-private_t;
            assert((local<3||local>=29||t+3>=n)==
                   (t%32<3||t%32>=29||t+3>=n));
            assert((local>=3)==(t%32>=3));
        }
    }
    const void *w=(void*)0x10000,*x=(void*)0x20000,*c=(void*)0x30000;
    const void *hist=(void*)0x40000,*q=(void*)0x50000,*out=(void*)0x60000;
    for(unsigned bk=2;bk<=4;bk+=2) {
        unsigned next=0;
        for(unsigned stage=0;stage<80;stage+=bk)
          for(unsigned part=0;part<bk;++part)for(unsigned half=0;half<2;++half)
            assert((stage+part)*2+half==next++);
        assert(next==160);
        for(unsigned n=1024;n<=8192;++n) {
            lie_qwen_f16_projection_plan p;
            assert(lie_qualify_ssm_small_tile_plan(bk,w,x,c,hist,q,out,n,
                        16384,2560,10240,4,&p));
            assert(p.grid_x==n/64+(n%64!=0)&&p.grid_y==128&&p.threads==256);
            assert(p.boundary_grid_x==40&&p.boundary_grid_y==(n+31)/32);
            assert((p.grid_x-1)*64<n&&p.grid_x*64>=n);
            ++plans;
        }
    }
    for(unsigned bk=0;bk<7;++bk)if(bk!=2&&bk!=4) {
        lie_qwen_f16_projection_plan p,before;
        memset(&p,0xa7,sizeof p);memcpy(&before,&p,sizeof p);
        assert(!lie_qualify_ssm_small_tile_plan(bk,w,x,c,hist,q,out,2048,
                    16384,2560,10240,4,&p));
        assert(memcmp(&before,&p,sizeof p)==0);
    }
    printf("{\"GPU_used\":false,\"tile_coordinates\":%u,\"valid_plans\":%u,\"ordered_K16_terms\":160}\n",coordinates,plans);
    return 0;
}
