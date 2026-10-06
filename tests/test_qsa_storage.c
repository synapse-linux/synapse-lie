/* SPDX-License-Identifier: MIT */
/* Synthetic HOST span/stride contracts only; no CPU/GPU numerical forward. */
#include "lie/cuda_qsa_score.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static lie_error error;
static unsigned cases;
static int oracle;

static void check(uint32_t fixed,uint32_t capacity,uint32_t rows,uint32_t mode) {
    lie_cuda_qsa_score_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,
        .capacity=fixed,.context=capacity,.budget=2048,.rope_mode=mode,
        .section_h=11,.section_w=10,.epsilon=1e-6f,.stream=(void*)1};
    lie_cuda_qsa_score_sizes s;
    assert(lie_cuda_qsa_score_storage_layout(&a,capacity,&s,&error)==LIE_OK);
    assert(s.blocks==(fixed+3)/4 && s.launch_blocks==(capacity+3)/4);
    assert(s.keys==(uint64_t)capacity*256 && s.pooled==(uint64_t)((capacity+3)/4)*256);
    assert(s.scores==(uint64_t)rows*((fixed+3)/4)*4);
    assert(s.rope==(mode==LIE_QSA_ROPE_AXES?(uint64_t)capacity*12:0));
    lie_cuda_span *spans[]={&a.position,&a.keys,&a.pooled,&a.queries,&a.scale,&a.inv_freq,
        &a.rope,&a.delta,&a.scores,&a.pool_status,&a.row_status};
    const uint64_t sizes[]={s.position,s.keys,s.pooled,s.queries,s.scale,s.inv_freq,
        s.rope,s.delta,s.scores,s.pool_status,s.row_status};
    uintptr_t next=0x1000;
    for(unsigned i=0;i<11;++i)if(sizes[i]) { *spans[i]=(lie_cuda_span){(void*)next,sizes[i]};next+=(uintptr_t)((sizes[i]+15)&~UINT64_C(15))+16; }
    lie_cuda_span guard={(void*)next,4};
    assert(lie_cuda_qsa_score_storage_validate(&a,capacity,&s,&error)==LIE_OK);
    assert(lie_cuda_qsa_score_storage_guard_validate(&a,capacity,guard,&error)==LIE_OK);
    for(unsigned i=0;i<11;++i)if(sizes[i]) {
        --spans[i]->bytes;
        assert(lie_cuda_qsa_score_storage_validate(&a,capacity,&s,&error)==LIE_INVALID);
        ++spans[i]->bytes;
        assert(lie_cuda_qsa_score_storage_guard_validate(&a,capacity,*spans[i],&error)==LIE_INVALID);
    }
    if(capacity<fixed)assert(lie_cuda_qsa_score_validate(&a,&s,&error)==LIE_INVALID);
    else assert(lie_cuda_qsa_score_validate(&a,&s,&error)==LIE_OK);
    assert(lie_cuda_qsa_score_storage_layout(&a,capacity,&s,&error)==LIE_OK);
    lie_cuda_qsa_score_sizes unchanged=s;
    assert(lie_cuda_qsa_score_storage_layout(&a,capacity-1,&s,&error)==LIE_INVALID && !memcmp(&s,&unchanged,sizeof(s)));
    assert(lie_cuda_qsa_score_storage_layout(&a,fixed+1,&s,&error)==LIE_INVALID && !memcmp(&s,&unchanged,sizeof(s)));
    assert(lie_cuda_qsa_score_storage_layout(&a,0,&s,&error)==LIE_INVALID && !memcmp(&s,&unchanged,sizeof(s)));
    lie_cuda_qsa_score_args pool=a;pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
    lie_cuda_qsa_score_sizes p;
    assert(lie_cuda_qsa_pool_storage_validate(&pool,capacity,&p,&error)==LIE_OK);
    assert(p.keys==s.keys && p.pooled==s.pooled && p.blocks==s.blocks && !p.queries && !p.scores && !p.row_status);
    assert(lie_cuda_qsa_pool_storage_guard_validate(&pool,capacity,guard,&error)==LIE_OK);
    assert(lie_cuda_qsa_pool_storage_guard_validate(&pool,capacity,pool.keys,&error)==LIE_INVALID);
    assert(lie_cuda_qsa_score_storage_validate(&pool,capacity,&p,&error)==LIE_INVALID);
    if(oracle)printf("%s{\"fixed\":%u,\"cache\":%u,\"rows\":%u,\"mode\":%u,\"score_stride\":%u,\"launch_blocks\":%u,\"keys\":%" PRIu64 ",\"pooled\":%" PRIu64 ",\"scores\":%" PRIu64 ",\"rope\":%" PRIu64 "}",cases?",":"",fixed,capacity,rows,mode,s.blocks,s.launch_blocks,s.keys,s.pooled,s.scores,s.rope);
    ++cases;
}

int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--oracle")));
    oracle=argc==2;if(oracle)printf("[");
    const uint32_t fixed[]={8199,131079,262151,1048583};
    const uint32_t storage[]={17,256,8192,139264,262151,1048583};
    const uint32_t rows[]={1,33,257,513};
    for(unsigned f=0;f<4;++f)for(unsigned c=0;c<6;++c)for(unsigned r=0;r<4;++r)for(unsigned mode=0;mode<3;++mode)
        if(storage[c]<=fixed[f] && rows[r]<=storage[c])check(fixed[f],storage[c],rows[r],mode);
    lie_cuda_qsa_score_sizes s;
    assert(lie_cuda_qsa_score_storage_layout(NULL,256,&s,&error)==LIE_INVALID);
    assert(lie_cuda_qsa_pool_storage_layout(NULL,256,&s,&error)==LIE_INVALID);
    assert(lie_cuda_qsa_score_storage_guard_validate(NULL,256,(lie_cuda_span){0},&error)==LIE_INVALID);
    if(oracle)puts("]");else printf("Dynamic QSA storage and fixed score strides: %u geometries PASS (HOST ONLY)\n",cases);
    return 0;
}
