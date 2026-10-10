/* SPDX-License-Identifier: MIT */
/* Pure HOST geometry and numerical descriptors; no CUDA/model execution. */
#include "lie/cuda_cache_extent.h"
#include "lie/cuda_attn_prep.h"
#include "lie/cuda_qsa_score.h"
#include "lie/cuda_qsa.h"
#include "lie/cuda_attention.h"
#include "../src/cuda_qwen_state_internal.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
static const lie_qwen_mlx_config config={.hidden=512,.layers=1,.vocab=129,.hc_streams=1,
    .layer_types={LIE_QWEN_ATTENTION},.heads=24,.kv_heads=2,.head_dim=256,
    .index_heads=4,.index_kv_heads=1,.index_dim=128,.index_ratio=4,.index_budget=2048,.rotary_dim=64};
static void check(uint32_t logical,uint32_t reserve,uint32_t minimum,uint32_t rows,uint32_t bits,int emit) {
    lie_cache_extent x;assert(lie_cache_extent_plan(logical,reserve,minimum,4,&x,NULL)==LIE_OK);
    uint64_t expected=(uint64_t)logical+reserve;if(expected<minimum)expected=minimum;
    assert(x.physical_positions==expected && x.blocks==(expected+3)/4);
    lie_cuda_qwen_state_options o={logical,rows,bits,1,UINT64_MAX,UINT64_MAX};
    lie_qwen_state_layout state;assert(lie_cuda_qwen_state_layout_reserved(&config,&o,reserve,&state,NULL)==LIE_OK);
    assert(state.cache_capacity==logical+reserve && state.rope.bytes==(uint64_t)(logical+reserve)*12);
    /* State currently allocates its admitted final extent (minimum0). */
    lie_cuda_attn_prep_args p={.abi_version=1,.struct_bytes=sizeof(p),.rows=rows,.capacity=x.physical_positions,.context=logical,.bits=bits,.epsilon=1e-5f};
    lie_cuda_attn_prep_sizes ps;assert(lie_cuda_attn_prep_layout(&p,&ps,NULL)==LIE_OK);
    lie_cuda_qsa_score_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=rows,.capacity=x.physical_positions,.context=logical,.budget=2048,.epsilon=1e-5f};
    lie_cuda_qsa_score_sizes qs;assert(lie_cuda_qsa_score_layout(&q,&qs,NULL)==LIE_OK);
    lie_cuda_qsa_select_args s={.abi_version=1,.struct_bytes=sizeof(s),.rows=rows,.capacity=x.physical_positions,.context=logical,.budget=2048,.ratio=4};
    lie_cuda_qsa_select_sizes ss;assert(lie_cuda_qsa_select_layout(&s,&ss,NULL)==LIE_OK);
    lie_cuda_attention_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.capacity=x.physical_positions,.context=logical,.bits=bits};
    lie_cuda_attention_sizes as;assert(lie_cuda_attention_layout(&a,&as,NULL)==LIE_OK);
    assert(qs.blocks==x.blocks && ss.blocks==x.blocks && qs.scores==ss.scores && qs.scores==(uint64_t)rows*x.blocks*4);
    assert(ps.k==as.k && ps.v==as.v && ps.k_scales==as.k_scales && ps.index_keys==qs.keys);
    assert(qs.launch_blocks==(logical+3)/4 && ss.launch_blocks==qs.launch_blocks);
    if(!minimum) {
        if(state.layer[0].k.bytes!=ps.k || state.layer[0].v.bytes!=ps.v || state.layer[0].k_scales.bytes!=(ps.k_scales?ps.k_scales:2) || state.layer[0].index_keys.bytes!=qs.keys || state.layer[0].pooled.bytes!=qs.pooled)
            fprintf(stderr,"extent mismatch logical=%u reserve=%u bits=%u state K/V/KS/index/pooled=%llu/%llu/%llu/%llu/%llu ops=%llu/%llu/%llu/%llu\n",logical,reserve,bits,
                (unsigned long long)state.layer[0].k.bytes,(unsigned long long)state.layer[0].v.bytes,(unsigned long long)state.layer[0].k_scales.bytes,(unsigned long long)state.layer[0].index_keys.bytes,(unsigned long long)state.layer[0].pooled.bytes,
                (unsigned long long)ps.k,(unsigned long long)ps.v,(unsigned long long)ps.k_scales,(unsigned long long)qs.keys);
        assert(state.layer[0].k.bytes==ps.k && state.layer[0].v.bytes==ps.v && state.layer[0].k_scales.bytes==(ps.k_scales?ps.k_scales:2));
        assert(state.layer[0].index_keys.bytes==qs.keys && state.layer[0].pooled.bytes==qs.pooled);
    }
    if(emit)printf("{\"logical\":%u,\"reserve\":%u,\"minimum\":%u,\"rows\":%u,\"kv_bits\":%u,\"physical\":%u,\"blocks\":%u,\"scores_bytes\":%"PRIu64",\"index_keys_bytes\":%"PRIu64",\"pooled_bytes\":%"PRIu64",\"native_k_bytes\":%"PRIu64",\"native_k_scale_bytes\":%"PRIu64"}\n",
        logical,reserve,minimum,rows,bits,x.physical_positions,x.blocks,qs.scores,qs.keys,qs.pooled,ps.k,ps.k_scales);
    /* Numerical metadata admits physical padding, including the canonical
     * multi descriptor; all actual stream endpoints are owned by logical state. */
    p.context=q.context=s.context=a.context=x.physical_positions;
    assert(lie_cuda_attn_prep_layout(&p,&ps,NULL)==LIE_OK && lie_cuda_qsa_score_layout(&q,&qs,NULL)==LIE_OK);
    assert(lie_cuda_qsa_select_layout(&s,&ss,NULL)==LIE_OK && lie_cuda_attention_layout(&a,&as,NULL)==LIE_OK);
    p.capacity=q.capacity=s.capacity=a.capacity=LIE_CUDA_CACHE_PHYSICAL_MAX+1;
    assert(lie_cuda_attn_prep_layout(&p,&ps,NULL)==LIE_INVALID && lie_cuda_qsa_score_layout(&q,&qs,NULL)==LIE_INVALID);
    assert(lie_cuda_qsa_select_layout(&s,&ss,NULL)==LIE_INVALID && lie_cuda_attention_layout(&a,&as,NULL)==LIE_INVALID);
}
int main(int argc,char **argv) {
    int emit=argc==2 && !strcmp(argv[1],"--oracle");assert(argc==1 || emit);
    const uint32_t logical[]={1,17,2048,2049,8192,65536,131072,262144,1048576},reserves[]={0,1,7,16};
    for(unsigned i=0;i<sizeof(logical)/sizeof(*logical);++i)for(unsigned j=0;j<4;++j)for(unsigned minimum=0;minimum<=256;minimum+=256)for(unsigned bits=0;bits<=8;bits+=8)
        check(logical[i],reserves[j],minimum,logical[i]<35?logical[i]:35,bits,emit);
    lie_cache_extent out={123,456},saved=out;
    assert(lie_cache_extent_plan(0,7,256,4,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    assert(lie_cache_extent_plan(1,0,0,0,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    assert(lie_cache_extent_plan(UINT32_MAX,1,0,4,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    assert(lie_cache_extent_plan(1,0,0,4,NULL,NULL)==LIE_INVALID);
    assert(lie_cache_extent_plan(UINT32_MAX,0,0,UINT32_MAX,&out,NULL)==LIE_OK && out.physical_positions==UINT32_MAX && out.blocks==1);
    lie_cuda_qwen_state_options o={262144,35,8,0,UINT64_MAX,UINT64_MAX};lie_cuda_qwen_state_sizes z={0},before=z;
    assert(lie_cuda_qwen_state_plan_reserved(&config,&o,17,&z,NULL)==LIE_INVALID && !memcmp(&z,&before,sizeof(z)));
    o.capacity=1048577;assert(lie_cuda_qwen_state_plan_reserved(&config,&o,0,&z,NULL)==LIE_INVALID && !memcmp(&z,&before,sizeof(z)));
    if(!emit)puts("Logical/physical cache, padding, QSA stride and descriptor limits PASS (HOST METADATA ONLY)");
    return 0;
}
