/* SPDX-License-Identifier: MIT */
#include "ssm-register-b-map.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>

int main(void) {
  const uint32_t shapes[]={1,31,32,127,128,129,1024,1025,2048,2049,4096,8192};
  uint64_t checks=0,tail=0;
  for(size_t shape=0;shape<sizeof(shapes)/sizeof(shapes[0]);++shape){
    const uint32_t n=shapes[shape];
    for(uint32_t base=0;base<n;base+=128){
      for(uint32_t stage=0;stage<80;stage+=2){
        /* Independent reconstruction of the original cooperative B publication:
         * producer tid maps to token=tid/2 and K32 bank=tid%2. */
        uint64_t shared[2][128];
        for(uint32_t tid=0;tid<256;++tid){
          const uint64_t token=(uint64_t)base+tid/2;
          shared[tid%2][tid/2]=token<n?token*2560+(stage+tid%2)*32:UINT64_MAX;
        }
        for(uint32_t wave=0;wave<8;++wave){
          for(uint32_t j=0;j<8;++j){
            for(uint32_t lane=0;lane<32;++lane){
              for(uint32_t kb=0;kb<2;++kb){
                uint64_t actual=UINT64_MAX-1;
                const uint64_t native=shared[kb][j*16+(lane&15)];
                const bool live=lie_ssm_register_b_offset(base,j,lane&15,
                    stage,kb,n,&actual);
                assert(live==(native!=UINT64_MAX));
                if(live){
                  assert(actual==native);
                  assert(actual%32==0&&actual+31<(uint64_t)n*2560);
                  /* All four vector words and all eight half values in each
                   * word have the same address; swizzle changes LDS addresses
                   * only, never this reconstructed original source offset. */
                  for(uint32_t q=0;q<4;++q)
                    assert(actual+q*8+7==native+q*8+7);
                }else{assert(actual==UINT64_MAX-1);++tail;}
                ++checks;
              }
            }
          }
        }
      }
    }
  }
  /* Deliberate token/K substitutions are observably different from the native
   * map, including cross-token/tail transitions. */
  uint64_t a=0,b=0;
  assert(lie_ssm_register_b_offset(0,0,0,0,0,1025,&a));
  assert(lie_ssm_register_b_offset(0,1,0,0,0,1025,&b)&&a!=b);
  assert(lie_ssm_register_b_offset(0,0,0,0,1,1025,&b)&&a!=b);
  b=UINT64_MAX;
  assert(!lie_ssm_register_b_offset(1024,0,1,78,1,1025,&b)&&b==UINT64_MAX);
  assert(tail>0);
  printf("SSM register-B map: %"PRIu64" coordinates, %"PRIu64" zero-tail checks passed\n",checks,tail);
  return 0;
}
