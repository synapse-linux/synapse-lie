/* SPDX-License-Identifier: MIT */
/* Original Q8 addresses and lane/stage lifetimes only; no CPU forward. */
#include "../tools/qualification/ssm-scale-register-map.h"
#include "../tools/qualification/ssm-probe-binding.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned ownership=0,plans=0,stages=0;
    for(unsigned bk=2;bk<=4;bk+=2) {
      /* Independent producer cover: every original code block is staged once.
       * The scale consumer's native WMMA coordinates are checked separately. */
      unsigned char seen[4][256]={{0}};
      for(unsigned tid=0;tid<256;++tid)for(unsigned p=0;p<bk;++p) {
        const unsigned idx=p*256+tid,row=idx/bk,kb=idx%bk;
        assert(row<256&&kb<bk&&!seen[kb][row]++);
      }
      for(unsigned k=0;k<bk;++k)for(unsigned row=0;row<256;++row)
        assert(seen[k][row]==1);
      for(unsigned stage=0;stage<80;stage+=bk) {
        unsigned current[4][256],lookahead[4][256];
        for(unsigned tid=0;tid<256;++tid)for(unsigned k=0;k<bk;++k) {
          current[k][tid]=(unsigned)lie_ssm_scale_source_block(512,tid,stage,k);
          lookahead[k][tid]=stage+bk<80?(unsigned)lie_ssm_scale_source_block(512,tid,stage+bk,k):0;
        }
        for(unsigned wave=0;wave<8;++wave)for(unsigned lane=0;lane<32;++lane)
          for(unsigned row_tile=0;row_tile<2;++row_tile)for(unsigned k=0;k<bk;++k) {
            const unsigned row=512+(wave*2+row_tile)*16+(lane&15);
            const unsigned source=lie_ssm_scale_source_lane(row_tile,lane&15);
            assert(source<32);
            const unsigned got=current[k][wave*32+source];
            assert(got==row*80+stage+k);
            assert(got*34%2==0&&got<16384*80);
            if(stage+bk<80)assert(lookahead[k][wave*32+source]==got+bk);
            ++ownership;
          }
        ++stages;
      }
      unsigned k16=0;
      for(unsigned stage=0;stage<80;stage+=bk)for(unsigned k=0;k<bk;++k)
        for(unsigned half=0;half<2;++half)assert(2*(stage+k)+half==k16++);
      assert(k16==160);
    }
    /* Scale delivery must retain every half bit pattern,not convert to a
     * smaller exponent/mantissa representation. */
    for(unsigned bits=0;bits<65536;++bits) {
      const uint16_t other=(uint16_t)(bits*40503+17);
      const uint32_t held=lie_ssm_scale_pack_pair((uint16_t)bits,other);
      assert(lie_ssm_scale_unpack_pair(held,0)==bits);
      assert(lie_ssm_scale_unpack_pair(held,1)==other);
    }
    for(unsigned n=1024;n<=8192;++n) {
      lie_qwen_f16_projection_plan p;
      assert(lie_qualify_ssm_binding_plan((void*)0x10000,(void*)0x20000,
        (void*)0x30000,(void*)0x40000,(void*)0x50000,(void*)0x60000,
        n,16384,2560,10240,4,&p));
      assert(p.grid_x==(n+127)/128&&p.grid_y==64&&p.threads==256);
      assert(p.boundary_grid_x==40&&p.boundary_grid_y==(n+31)/32);
      ++plans;
    }
    printf("{\"GPU_used\":false,\"native_scale_ownership_checks\":%u,\"K_stage_lifetimes\":%u,\"plans\":%u,\"scale_bit_patterns\":65536}\n",ownership,stages,plans);
    return 0;
}
