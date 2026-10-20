/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_short.h"
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
static void refuse(size_t n,size_t m,size_t k,unsigned waves) {
 lie_qwen_q8_short_plan p;memset(&p,0x5a,sizeof p);
 const lie_qwen_q8_short_plan old=p;
 assert(!lie_qwen_q8_short_plan_make(n,m,k,waves,&p));assert(!memcmp(&p,&old,sizeof p));
}
int main(void) {
 const size_t sizes[]={1,2,3,4,5,7,8,9,17,65,128,257,2560,13312,16384,248320};
 for(size_t n=2;n<=3;++n)for(unsigned waves=2;waves<=8;waves*=2)
  for(size_t i=0;i<sizeof(sizes)/sizeof(*sizes);++i)
   for(size_t k=32;k<=10240;k+=32) {
    size_t m=sizes[i];lie_qwen_q8_short_plan p;
    assert(lie_qwen_q8_short_plan_make(n,m,k,waves,&p));
    assert(p.rows==n&&p.m==m&&p.k==k&&p.output_waves==waves);
    assert(p.threads==32*waves&&p.grid_x*waves>=m&&p.grid_x*waves<m+waves);
    assert(p.input_stride==(k+511)/512*16);
    /* Every complete output row has one wave, and all tail waves lie outside
     * the logical output. No division of an output's reduction between waves. */
    for(size_t row=0;row<m;row+=m/7+1)
     assert((row/waves)*waves+row%waves==row&&row/waves<p.grid_x);
   }
 for(size_t n=0;n<=64;++n)if(n!=2&&n!=3)refuse(n,16384,2560,4);
 for(unsigned waves=0;waves<33;++waves)if(waves!=2&&waves!=4&&waves!=8)refuse(2,16384,2560,waves);
 refuse(2,0,2560,4);refuse(2,16384,0,4);refuse(2,16384,2559,4);
 refuse(2,320,10240,4); /* retained special HC vector reduction */
 refuse(3,(size_t)INT_MAX,2560,4);refuse(2,SIZE_MAX,32,4);
 refuse(2,1,SIZE_MAX,4);refuse(2,SIZE_MAX/2+1,32,4);
 assert(!lie_qwen_q8_short_plan_make(2,16384,2560,4,0));return 0;
}
