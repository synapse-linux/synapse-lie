/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>
int main(void) {
    lie_qwen_hc_down8_plan p;
    assert(lie_qwen_hc_down8_plan_make(1,8,320,10240,0x1000,0x2000,&p));
    assert(p.grid_x==80 && p.threads==128);
    assert(lie_qwen_hc_down8_plan_make(1,8,320,10240,0x1008,0x2010,&p));
    for (uint32_t type=0;type<32;++type)
        for (uint32_t rows=0;rows<=16;++rows)
            for (uint32_t m=319;m<=321;++m)
                for (uint32_t k=10239;k<=10241;++k)
                    for (uintptr_t off=0;off<16;++off) {
                        memset(&p,0x5a,sizeof(p)); const lie_qwen_hc_down8_plan saved=p;
                        const bool expected=type==1 && rows==8 && m==320 && k==10240 && off%8==0;
                        const bool actual=lie_qwen_hc_down8_plan_make(type,rows,m,k,0x1000+off,0x2000,&p);
                        assert(actual==expected);
                        if(!actual)assert(memcmp(&p,&saved,sizeof(p))==0);
                    }
    memset(&p,0x5a,sizeof(p));const lie_qwen_hc_down8_plan saved=p;
    assert(!lie_qwen_hc_down8_plan_make(1,8,320,10240,0,0x2000,&p));
    assert(!lie_qwen_hc_down8_plan_make(1,8,320,10240,0x1000,0,&p));
    assert(!lie_qwen_hc_down8_plan_make(1,8,320,10240,0x1000,0x2004,&p));
    assert(memcmp(&p,&saved,sizeof(p))==0);
    assert(!lie_qwen_hc_down8_plan_make(1,8,320,10240,0x1000,0x2000,0));
    lie_qwen_hc_cache_rows_plan c;
    for(uint32_t rows=0;rows<=2049;++rows) {
        for(unsigned direction=0;direction<2;++direction) {
            const uint32_t m=direction?10240:320,k=direction?320:10240;
            memset(&c,0x5a,sizeof(c));const lie_qwen_hc_cache_rows_plan old=c;
            bool selected=lie_qwen_hc_cache_rows_plan_make(1,rows,m,k,0x1000,0x2000,&c);
            assert(selected==(rows>=8&&rows<=2048));
            if(!selected)assert(memcmp(&c,&old,sizeof(c))==0);
            else {
                assert(c.groups>0&&c.groups<=256&&c.threads==128&&c.grid_x*4==m);
                assert(c.consumed_rows==c.groups*8&&c.tail_rows<8);
                assert(c.consumed_rows+c.tail_rows==rows);
            }
        }
    }
    memset(&c,0x5a,sizeof(c));const lie_qwen_hc_cache_rows_plan old=c;
    assert(!lie_qwen_hc_cache_rows_plan_make(8,2047,320,10240,0x1000,0x2000,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,319,10240,0x1000,0x2000,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10239,0x1000,0x2000,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10240,0x1002,0x2000,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10240,0x1000,0x2004,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10240,0,0x2000,&c));
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10240,0x1000,0,&c));
    assert(memcmp(&c,&old,sizeof(c))==0);
    assert(!lie_qwen_hc_cache_rows_plan_make(1,2047,320,10240,0x1000,0x2000,0));
    return 0;
}
