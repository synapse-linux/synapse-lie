/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_window_shift.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
static unsigned refused;
static lie_cuda_span device(unsigned index,uint64_t bytes) {
    return (lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x100000000)+index*UINT64_C(0x4000000)),bytes};
}
static lie_cuda_span host(const void *p,size_t n) {return (lie_cuda_span){(void *)p,n};}
static void reject(const lie_cuda_window_shift_args *a) {
    lie_cuda_window_shift_sizes out;memset(&out,0x5a,sizeof(out));lie_cuda_window_shift_sizes old=out;
    assert(lie_cuda_window_shift_validate(a,&out,NULL)==LIE_INVALID && !memcmp(&out,&old,sizeof(out)));++refused;
}
int main(void) {
    const unsigned taps[]={1,2,3,4,7,9,16,31,32};unsigned geometries=0;
    for(unsigned li=1;li<=2;++li)for(unsigned n=1;n<=3;n+=2)for(unsigned ti=0;ti<9;++ti) {
        lie_cuda_window_shift_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=li,.streams=n,
            .rows=n*3u,.max_rows=n*3u+4u,.channels=5120,.taps=taps[ti],.row_stride=8240,.stream=(void *)16,
            .launch={1,sizeof(lie_cuda_window_shift_launch),0,INT32_MAX,65535,65535,1024}};
        a.layer_stride=(uint64_t)a.max_rows*a.row_stride;
        lie_cuda_window_shift_sizes s;assert(lie_cuda_window_shift_layout(&a,&s,NULL)==LIE_OK);
        assert(s.threads==128 && s.grid_x==li && s.grid_y==20 && s.grid_z==n &&
               s.padded_taps>=a.taps && s.padded_taps<=32 && s.window_bytes==(uint64_t)a.taps*5120u*2u);
        lie_cuda_span windows[6];int32_t kept[]={0,1,3},starts[]={0,3,6,9};
        for(unsigned i=0;i<li*n;++i)windows[i]=device(8u+i,s.window_bytes);
        a.window_loans=host(windows,(size_t)li*n*sizeof(*windows));a.kept=host(kept,(size_t)n*4u);
        a.starts=host(starts,((size_t)n+1u)*4u);
        for(unsigned i=0;i<4;++i)a.buffers[i]=device(i,s.bytes[i]);
        assert(lie_cuda_window_shift_validate(&a,&s,NULL)==LIE_OK);
        lie_cuda_window_shift_args factory=a;factory.buffers[LIE_WINDOW_SHIFT_COUNTS]=(lie_cuda_span){0};
        lie_cuda_window_shift_sizes fs;
        assert(lie_cuda_window_shift_factory_validate(&factory,&fs,NULL)==LIE_OK && !memcmp(&fs,&s,sizeof(s)));
        reject(&factory);
        lie_cuda_window_shift_sizes unchanged;memset(&unchanged,0x5a,sizeof(unchanged));fs=unchanged;
        assert(lie_cuda_window_shift_factory_validate(&a,&fs,NULL)==LIE_INVALID && !memcmp(&fs,&unchanged,sizeof(fs)));
        factory.buffers[LIE_WINDOW_SHIFT_COUNTS].bytes=4;
        assert(lie_cuda_window_shift_factory_validate(&factory,&fs,NULL)==LIE_INVALID && !memcmp(&fs,&unchanged,sizeof(fs)));
        factory.buffers[LIE_WINDOW_SHIFT_COUNTS]=(lie_cuda_span){0};
        factory.buffers[LIE_WINDOW_SHIFT_NEW]=windows[0];
        assert(lie_cuda_window_shift_factory_validate(&factory,&fs,NULL)==LIE_INVALID && !memcmp(&fs,&unchanged,sizeof(fs)));
        assert(lie_cuda_window_shift_guard_validate(&a,device(32,4),NULL)==LIE_OK);++geometries;
        lie_cuda_window_shift_args bad=a;
        bad.channels--;reject(&bad);bad=a;bad.taps=33;reject(&bad);bad=a;bad.taps=0;reject(&bad);
        bad=a;bad.layer_stride--;reject(&bad);bad=a;bad.max_rows=a.rows-1;reject(&bad);
        bad=a;bad.row_stride=5119;reject(&bad);bad=a;bad.launch.grid_y=19;reject(&bad);
        bad=a;bad.launch.threads=127;reject(&bad);
        for(unsigned pseudo=0;pseudo<3;++pseudo){bad=a;bad.stream=(void *)(uintptr_t)pseudo;reject(&bad);}
        bad=a;bad.abi_version=0;reject(&bad);
        bad=a;bad.window_loans.bytes--;reject(&bad);
        bad=a;bad.kept.bytes--;reject(&bad);bad=a;bad.starts.bytes--;reject(&bad);
        for(unsigned i=0;i<4;++i){bad=a;bad.buffers[i].bytes--;reject(&bad);}
        kept[0]=-1;reject(&a);kept[0]=4;reject(&a);kept[0]=0;
        starts[n]--;reject(&a);starts[n]++;starts[0]=1;reject(&a);starts[0]=0;
        lie_cuda_span saved=windows[0];windows[0]=a.buffers[LIE_WINDOW_SHIFT_NEW];reject(&a);windows[0]=saved;
        if(li*n>1){saved=windows[1];windows[1]=windows[0];reject(&a);windows[1]=saved;}
        bad=a;bad.buffers[LIE_WINDOW_SHIFT_STARTS]=a.starts;reject(&bad);
        assert(lie_cuda_window_shift_guard_validate(&a,(lie_cuda_span){a.buffers[LIE_WINDOW_SHIFT_COUNTS].data,4},NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_guard_validate(&a,(lie_cuda_span){windows[0].data,4},NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_guard_validate(&a,host(kept,4),NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_guard_validate(&a,(lie_cuda_span){0},NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_validate(&a,(lie_cuda_window_shift_sizes *)&a,NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_validate(&a,(lie_cuda_window_shift_sizes *)windows,NULL)==LIE_INVALID);
        assert(lie_cuda_window_shift_validate(&a,&s,NULL)==LIE_OK);
    }
    lie_cuda_window_shift_args huge={.abi_version=1,.struct_bytes=sizeof(huge),.layers=65535,.streams=1,
        .rows=1,.max_rows=1,.channels=256,.taps=3,.row_stride=256,.layer_stride=UINT64_MAX};
    lie_cuda_window_shift_sizes out;memset(&out,0x5a,sizeof(out));lie_cuda_window_shift_sizes old=out;
    assert(lie_cuda_window_shift_layout(&huge,&out,NULL)==LIE_INVALID && !memcmp(&out,&old,sizeof(out)));
    printf("CPU window-shift contract: %u geometries and %u unchanged-size refusals; sealed metadata/loans only, no GPU/model arithmetic\n",geometries,refused);
    return 0;
}
