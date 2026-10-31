/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ssm_grid.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned seen[64][16]={{0}},checks=0,refusals=0;
    for(uint32_t y=0;y<64;++y)for(uint32_t x=0;x<16;++x) {
        lie_ssm_grid_tile p={UINT32_MAX,UINT32_MAX};
        assert(lie_ssm_grid4_fixed_map(16,64,x,y,&p));
        /* Independent original grouped-grid arithmetic, with fixed grid16. */
        const unsigned group=y/4,within=(y%4)*16+x;
        assert(p.feature==group*4+within%4 && p.token==within/4);
        assert(p.feature<64 && p.token<16 && !seen[p.feature][p.token]++);
        assert(x==(p.token%4)*4+p.feature%4);
        assert(y==(p.feature/4)*4+p.token/4);++checks;
    }
    for(unsigned f=0;f<64;++f)for(unsigned t=0;t<16;++t)assert(seen[f][t]==1);
    const uint32_t bad[]={0,1,4,15,17,63,65,UINT32_MAX};
    lie_ssm_grid_tile out={123,456},before=out;
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        if(bad[i]!=16){assert(!lie_ssm_grid4_fixed_map(bad[i],64,0,0,&out));++refusals;}
        if(bad[i]!=64){assert(!lie_ssm_grid4_fixed_map(16,bad[i],0,0,&out));++refusals;}
        assert(memcmp(&out,&before,sizeof(out))==0);
    }
    assert(!lie_ssm_grid4_fixed_map(16,64,16,0,&out));++refusals;
    assert(!lie_ssm_grid4_fixed_map(16,64,0,64,&out));++refusals;
    assert(!lie_ssm_grid4_fixed_map(16,64,UINT32_MAX,UINT32_MAX,&out));++refusals;
    assert(!lie_ssm_grid4_fixed_map(16,64,0,0,NULL));++refusals;
    assert(memcmp(&out,&before,sizeof(out))==0);
    printf("{\"GPU_used\":false,\"unique_tiles\":%u,\"coverage\":1024,\"refusals\":%u}\n",checks,refusals);
}
