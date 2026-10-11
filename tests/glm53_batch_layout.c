/* SPDX-License-Identifier: MIT */
/* C17 resource geometry only; no original weights or numerical model forward. */
#include "../src/models/glm53/batch_internal.h"
#include "../src/models/glm53/index_plan.h"
#include "../src/models/glm53/qwen_routed_internal.h"
#include "../src/models/glm53/qwen_dense_internal.h"
#include "../src/models/glm53/mha_internal.h"
#include "../src/models/glm53/latent_prefill_internal.h"
#include "../src/models/glm53/kda_chunk_internal.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static unsigned checks;
#define CHECK(x) do{++checks;if(!(x)){fprintf(stderr,"Batch plan check failed at %d\n",__LINE__);exit(1);}}while(0)
#ifndef LIE_GLM53_INDEX_SCORE_TILE512
#define LIE_GLM53_INDEX_SCORE_TILE512 0
#endif
int main(void) {
#if LIE_GLM53_BATCH_STAGE_REUSE
    void *stage_probe[GB_BUFFERS];
    for(unsigned i=0;i<GB_BUFFERS;++i)stage_probe[i]=(void *)(uintptr_t)(i+1u);
    lie_glm53_batch_bind_stage_reuse(stage_probe,4096);
    CHECK(stage_probe[GB_SCORES]!=(void *)(uintptr_t)(GB_HC1+1u));
    CHECK(lie_glm53_batch_stage_backing(GB_SCORES,4096)==GB_SCORES);
    lie_glm53_batch_bind_stage_reuse(stage_probe,131072);
    CHECK(stage_probe[GB_SCORES]!=(void *)(uintptr_t)(GB_HC1+1u));
    CHECK(stage_probe[GB_Q_LOW]==stage_probe[GB_FF_GATE]);
    CHECK(stage_probe[GB_ATTENDED]==stage_probe[GB_FF_UP]);
    CHECK(stage_probe[GB_DSA_Q]==stage_probe[GB_FF_MID]);
    CHECK(stage_probe[GB_SCORES]!=stage_probe[GB_Q_LOW] &&
          stage_probe[GB_Q_LOW]!=stage_probe[GB_ATTENDED] &&
          stage_probe[GB_ATTENDED]!=stage_probe[GB_DSA_Q]);
#endif
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
    void *alias_probe[GB_BUFFERS];
    for(unsigned i=0;i<GB_BUFFERS;++i)alias_probe[i]=(void *)(uintptr_t)(i+1u);
    lie_glm53_batch_bind_flat(alias_probe);
    CHECK(alias_probe[GB_FLAT]==alias_probe[GB_HC2]);
    CHECK(alias_probe[GB_FLAT]!=alias_probe[GB_HC0]);
    {void *swap=alias_probe[GB_HC0];alias_probe[GB_HC0]=alias_probe[GB_HC2];
     alias_probe[GB_HC2]=swap;}
    lie_glm53_batch_bind_flat(alias_probe);
    CHECK(alias_probe[GB_FLAT]==alias_probe[GB_HC2]);
    CHECK(alias_probe[GB_FLAT]!=alias_probe[GB_HC0]);
#endif
    lie_error e={{0}};lie_glm53_batch_plan p,prior;
    const uint32_t contexts[]={1,3,4,7,2048,4096,131072,131200,
        262143,262144,262272,524288,1048576};
    const uint32_t tokens[]={1,3,4,7,16,33,2048,4096};
    for(unsigned c=0;c<sizeof(contexts)/sizeof(contexts[0]);++c)
    for(unsigned t=0;t<8;++t)if(tokens[t]<=contexts[c] &&
        (tokens[t]<4096 || contexts[c]<=524288
#if LIE_GLM53_INDEX_SCORE_TILE512
         || contexts[c]>=LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT
#endif
        )) {
        CHECK(lie_glm53_batch_plan_make(contexts[c],tokens[t],&p,&e)==LIE_OK);
        CHECK(p.tokens==tokens[t] && p.context==contexts[c]);
#if LIE_GLM53_BATCH_STAGE_REUSE
        if(contexts[c]>=LIE_GLM53_BATCH_STAGE_REUSE_MIN_CONTEXT)
            CHECK(p.bytes[GB_FF_GATE]>=(size_t)tokens[t]*8*2048*4);
        else CHECK(p.bytes[GB_FF_GATE]==(size_t)tokens[t]*8*2048*4);
#else
        CHECK(p.bytes[GB_FF_GATE]==(size_t)tokens[t]*8*2048*4);
#endif
        CHECK(p.bytes[GB_EXPERT]>=(size_t)tokens[t]*8*4096*4);
#if LIE_GLM53_DSA_VERIFY_SPLIT
        CHECK(p.bytes[GB_EXPERT]>=(size_t)3*64*LIE_GLM53_DSA_VERIFY_SPLITS*(512+2)*sizeof(float));
#endif
#if LIE_GLM53_HC_FUSED_PREFILL
        uint32_t target=512u/tokens[t];if(!target)target=1;if(target>128)target=128;
        uint32_t target_cols=(16384u+target-1u)/target;
        uint32_t chunk_cols=((target_cols+255u)/256u)*256u;
        uint32_t chunks=(16384u+chunk_cols-1u)/chunk_cols;
        size_t hc_partials=chunks>1?(size_t)tokens[t]*chunks*25u*4u:0;
        CHECK(p.bytes[GB_SCRATCH]>=hc_partials);
#endif
        if(tokens[t]>16 && tokens[t]<=2048) {
            uint32_t prefix=contexts[c]<2048?contexts[c]:2048;
            lie_glm53_mha_plan mha;
            CHECK(lie_glm53_mha_plan_make(prefix-tokens[t],tokens[t],&mha,&e)==LIE_OK);
            CHECK(mha.cache_bytes<=p.bytes[GB_Q_LOW] && mha.cache_bytes<=p.bytes[GB_ATTENDED]);
            CHECK(mha.workspace_bytes<=p.bytes[GB_EXPERT]);
            CHECK(mha.projection_offset==16777216u && mha.weight_bytes==8912896u);
            CHECK(mha.workspace_bytes==16777216u+(size_t)prefix*65536);
            if(contexts[c]>2048) {
                lie_glm53_latent_prefill_plan sparse;
                CHECK(lie_glm53_latent_prefill_plan_make(contexts[c]-tokens[t],
                    tokens[t],contexts[c],&sparse,&e)==LIE_OK);
                CHECK(sparse.workspace_bytes<=p.bytes[GB_EXPERT]);
                /* Index WMMA stages two F16 query planes here before sparse
                 * attention reuses the same scratch allocation. */
                CHECK(sparse.workspace_bytes>=(size_t)tokens[t]*4096*4);
                CHECK(sparse.slice_tokens<=64 && sparse.score_stride==2112);
                CHECK(sparse.workspace_bytes<=38830080u);
                CHECK(sparse.score_offset==(size_t)sparse.slice_tokens*64*512*2);
                CHECK(sparse.stats_offset==sparse.score_offset+(size_t)sparse.slice_tokens*64*2112*4);
            }
        }
        lie_glm53_routed_plan routed;
        CHECK(lie_glm53_routed_plan_make(tokens[t],4096,2048,288,8,&routed,&e)==LIE_OK);
        CHECK(routed.scratch_bytes<=p.bytes[GB_FF_UP]);
        CHECK(routed.mid_bytes<=p.bytes[GB_FF_MID] && routed.output_bytes<=p.bytes[GB_EXPERT]);
        const unsigned dense_shapes[][2]={{16384,4096},{2560,2048},{128,8192},{1536,16384}};
        for(unsigned d=0;d<4;++d) {
            lie_glm53_dense_plan dense;
            CHECK(lie_glm53_dense_plan_make(dense_shapes[d][0],dense_shapes[d][1],tokens[t],&dense,&e)==LIE_OK);
            CHECK(dense.scratch_bytes<=p.bytes[GB_SCRATCH]);
        }
        uint32_t score_tokens=tokens[t];
#if LIE_GLM53_INDEX_SCORE_TILE512
        if(contexts[c]>=LIE_GLM53_INDEX_SCORE_TILE512_MIN_CONTEXT && score_tokens>512) {
            uint32_t tile_rows=LIE_GLM53_INDEX_SCORE_TILE_ROWS(contexts[c]);
            score_tokens=score_tokens<tile_rows?score_tokens:tile_rows;
        }
#endif
        CHECK(p.bytes[GB_SCORES]==(size_t)score_tokens*(contexts[c]/4?contexts[c]/4:1)*4);
#if LIE_GLM53_BATCH_STAGE_REUSE
        if(contexts[c]>=LIE_GLM53_BATCH_STAGE_REUSE_MIN_CONTEXT) {
            CHECK(lie_glm53_batch_stage_backing(GB_SCORES,contexts[c])==GB_SCORES);
            CHECK(p.bytes[GB_FF_GATE]>=p.bytes[GB_Q_LOW]);
            CHECK(p.bytes[GB_FF_UP]>=p.bytes[GB_ATTENDED]);
            CHECK(p.bytes[GB_FF_MID]>=p.bytes[GB_DSA_Q]);
        }
#endif
        size_t total=0;for(unsigned i=0;i<GB_BUFFERS;++i) {
            CHECK(p.bytes[i]>0 && p.bytes[i]<=2147483648u);
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
            if(i==GB_FLAT)continue;
#endif
            if(lie_glm53_batch_stage_backing(i,contexts[c])!=(int)i)continue;
            total+=p.bytes[i];
        }
        CHECK(total==p.total_bytes);
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
        CHECK(p.bytes[GB_FLAT]==(size_t)tokens[t]*16384*4);
#endif
        lie_glm53_mmq_plan m;
        CHECK(lie_glm53_mmq_plan_make(16,4096,2048,tokens[t],288,8,0,0,&m,&e)==LIE_OK);
        CHECK(m.packed_bytes<=p.bytes[GB_SCRATCH]);
        CHECK(m.scratch_bytes<=p.bytes[GB_SCRATCH]+p.bytes[GB_MAPS]);
        for(unsigned h=0;h<2;++h) {
            lie_glm53_mmq_heads_plan a;
            CHECK(lie_glm53_mmq_heads_make(8,h?512:256,h?256:512,64,tokens[t],0,&a,&e)==LIE_OK);
            CHECK(a.scratch_bytes<=p.bytes[GB_SCRATCH]);
            CHECK(a.packed_head_words==(size_t)tokens[t]*144);
        }
        CHECK(lie_glm53_mmq_plan_make(10,2048,4096,tokens[t],288,8,1,0,&m,&e)==LIE_OK);
        CHECK(m.packed_bytes<=p.bytes[GB_SCRATCH]);
        CHECK(m.scratch_bytes<=p.bytes[GB_SCRATCH]+p.bytes[GB_MAPS]);
    }
    memset(&p,0x5a,sizeof(p));prior=p;
    CHECK(lie_glm53_batch_plan_make(0,1,&p,&e)==LIE_INVALID);
    CHECK(lie_glm53_batch_plan_make(1048577,1,&p,&e)==LIE_INVALID);
    CHECK(lie_glm53_batch_plan_make(2048,0,&p,&e)==LIE_INVALID);
    CHECK(lie_glm53_batch_plan_make(4096,4097,&p,&e)==LIE_INVALID);
    CHECK(lie_glm53_batch_plan_make(3,4,&p,&e)==LIE_INVALID);
    CHECK(!memcmp(&p,&prior,sizeof(p)));
    CHECK(lie_glm53_batch_plan_make(2048,2048,NULL,&e)==LIE_INVALID);
    lie_glm53_batch_plan selected2048,selected4096,plan_saved;
    CHECK(lie_glm53_batch_plan_make_for_prefill(131200,2048,&selected2048,&e)==LIE_OK);
    CHECK(lie_glm53_batch_plan_make_for_prefill(131200,4096,&selected4096,&e)==LIE_OK);
    CHECK(selected2048.tokens==2048 && selected4096.tokens==4096);
    CHECK(selected4096.total_bytes>selected2048.total_bytes);
    CHECK(lie_glm53_batch_plan_make_for_prefill(2048,4096,&selected4096,&e)==LIE_OK);
    CHECK(selected4096.tokens==2048);
    memset(&selected4096,0x5a,sizeof(selected4096));plan_saved=selected4096;
    CHECK(lie_glm53_batch_plan_make_for_prefill(131200,0,&selected4096,&e)==LIE_INVALID);
    CHECK(!memcmp(&selected4096,&plan_saved,sizeof(selected4096)));
    CHECK(lie_glm53_batch_plan_make_for_prefill(0,4096,&selected4096,&e)==LIE_INVALID);
    CHECK(lie_glm53_batch_plan_make(131072,2048,&p,&e)==LIE_OK);
    CHECK(lie_glm53_mha_eligible(0,2048));
    CHECK(lie_glm53_mha_eligible(2031,17));
    CHECK(!lie_glm53_mha_eligible(2032,17));
    CHECK(!lie_glm53_mha_eligible(0,16));
    CHECK(!lie_glm53_mha_eligible(UINT32_MAX,17));
    lie_glm53_mha_plan invalid,saved;
    memset(&invalid,0x5a,sizeof(invalid));saved=invalid;
    CHECK(lie_glm53_mha_plan_make(0,16,&invalid,&e)==LIE_INVALID);
    CHECK(lie_glm53_mha_plan_make(0,UINT32_MAX,&invalid,&e)==LIE_INVALID);
    CHECK(!memcmp(&invalid,&saved,sizeof(invalid)));
    CHECK(lie_glm53_mha_plan_make(0,2048,NULL,&e)==LIE_INVALID);
    lie_glm53_latent_prefill_plan sparse,sparse_saved;
    CHECK(lie_glm53_latent_prefill_eligible(2032,17));
    CHECK(!lie_glm53_latent_prefill_eligible(2031,17));
    CHECK(!lie_glm53_latent_prefill_eligible(4096,1));
    CHECK(!lie_glm53_latent_prefill_eligible(4096,16));
    CHECK(!lie_glm53_latent_prefill_eligible(UINT32_MAX,17));
    CHECK(lie_glm53_latent_prefill_plan_make(1046528,2048,1048576,&sparse,&e)==LIE_OK);
    CHECK(sparse.query_bytes==268435456u && sparse.latent_bytes==1073741824u);
    CHECK(sparse.workspace_bytes==38830080u && sparse.slice_tokens==64);
    sparse_saved=sparse;
    CHECK(lie_glm53_latent_prefill_plan_make(2048,17,2064,&sparse,&e)==LIE_INVALID);
    CHECK(lie_glm53_latent_prefill_plan_make(2048,1,4096,&sparse,&e)==LIE_INVALID);
    CHECK(lie_glm53_latent_prefill_plan_make(2048,17,1048577,&sparse,&e)==LIE_INVALID);
    CHECK(lie_glm53_latent_prefill_plan_make(UINT32_MAX,17,4096,&sparse,&e)==LIE_INVALID);
    CHECK(lie_glm53_latent_prefill_plan_make(2048,17,4096,NULL,&e)==LIE_INVALID);
    CHECK(!memcmp(&sparse,&sparse_saved,sizeof(sparse)));
    const unsigned kda_shapes[][2]={{1,1},{1,65},{64,512},{64,2048}};
    for(unsigned i=0;i<4;++i) {
        unsigned h=kda_shapes[i][0],t=kda_shapes[i][1];
        lie_glm53_kda_chunk_plan kda;
        CHECK(lie_glm53_kda_chunk_make(h,t,&kda,&e)==LIE_OK);
        size_t a=(size_t)h*t*128;
        size_t offsets[]={kda.q,kda.k,kda.v,kda.gate,kda.beta,kda.akk,kda.aqk,kda.output,kda.state};
        size_t extents[]={a*2,a*2,a*2,a*4,(size_t)h*t*2,(size_t)h*t*128,(size_t)h*t*128,a*2,(size_t)h*128*128*4};
        for(unsigned j=0;j<9;++j) {
            CHECK(offsets[j]%256==0);
            CHECK(offsets[j]+extents[j]<=(j==8?kda.workspace_bytes:offsets[j+1]));
        }
        if(t>=512) {
            lie_glm53_batch_plan batch;
            CHECK(lie_glm53_batch_plan_make(131072,t,&batch,&e)==LIE_OK);
            CHECK(kda.workspace_bytes<=batch.bytes[GB_EXPERT]);
        }
    }
    lie_glm53_kda_chunk_plan kda,kda_saved;
    memset(&kda,0x5a,sizeof(kda));kda_saved=kda;
    CHECK(lie_glm53_kda_chunk_make(0,2048,&kda,&e)==LIE_INVALID);
    CHECK(lie_glm53_kda_chunk_make(65,2048,&kda,&e)==LIE_INVALID);
    CHECK(lie_glm53_kda_chunk_make(64,0,&kda,&e)==LIE_INVALID);
    CHECK(lie_glm53_kda_chunk_make(64,4097,&kda,&e)==LIE_INVALID);
    CHECK(lie_glm53_kda_chunk_make(UINT32_MAX,UINT32_MAX,&kda,&e)==LIE_INVALID);
    CHECK(lie_glm53_kda_chunk_make(64,2048,NULL,&e)==LIE_INVALID);
    CHECK(!memcmp(&kda,&kda_saved,sizeof(kda)));
    CHECK(lie_glm53_kda_chunk_make(64,4096,&kda,&e)==LIE_OK);
    lie_glm53_batch_plan chunk4096;
    CHECK(lie_glm53_batch_plan_make(131072,4096,&chunk4096,&e)==LIE_OK);
    CHECK(kda.workspace_bytes<=chunk4096.bytes[GB_EXPERT]);
    lie_glm53_latent_prefill_plan sparse4096;
    CHECK(lie_glm53_latent_prefill_plan_make(131200-4096,4096,131200,
        &sparse4096,&e)==LIE_OK);
    const size_t packed_index_query_bytes=(size_t)4096*4096*sizeof(uint16_t);
    CHECK(chunk4096.bytes[GB_EXPERT]>=packed_index_query_bytes);
    CHECK(sparse4096.workspace_bytes<packed_index_query_bytes*2);
    /* Exact physical 256K prompt plus TG128, not a 256K-only capacity. */
    lie_glm53_batch_plan full256;
    CHECK(lie_glm53_batch_plan_make(262272,2048,&full256,&e)==LIE_OK);
#if LIE_GLM53_INDEX_SCORE_TILE512
    CHECK(full256.bytes[GB_SCORES]==UINT64_C(268566528));
#else
    CHECK(full256.bytes[GB_SCORES]==UINT64_C(537133056));
#endif
#if LIE_GLM53_INDEX_SCORE_TILE512
    lie_glm53_batch_plan below_tile,at_tile;
    CHECK(lie_glm53_batch_plan_make(131071,2048,&below_tile,&e)==LIE_OK);
    CHECK(below_tile.bytes[GB_SCORES]==UINT64_C(268427264));
    CHECK(lie_glm53_batch_plan_make(131072,2048,&at_tile,&e)==LIE_OK);
    CHECK(at_tile.bytes[GB_SCORES]==UINT64_C(134217728));
    CHECK(lie_glm53_batch_plan_make(131200,2048,&at_tile,&e)==LIE_OK);
    CHECK(at_tile.bytes[GB_SCORES]==UINT64_C(134348800));
    CHECK(lie_glm53_batch_plan_make(262143,2048,&below_tile,&e)==LIE_OK);
    CHECK(below_tile.bytes[GB_SCORES]==UINT64_C(268431360));
    CHECK(lie_glm53_batch_plan_make(262144,2048,&at_tile,&e)==LIE_OK);
    CHECK(at_tile.bytes[GB_SCORES]==UINT64_C(268435456));
    CHECK(lie_glm53_batch_plan_make(524288,2048,&at_tile,&e)==LIE_OK);
    CHECK(at_tile.bytes[GB_SCORES]==UINT64_C(268435456));
    CHECK(lie_glm53_batch_plan_make(262144,513,&at_tile,&e)==LIE_OK);
    CHECK(at_tile.bytes[GB_SCORES]==UINT64_C(134479872));
#endif
    CHECK(lie_glm53_batch_plan_make_for_prefill(131200,4096,&selected4096,&e)==LIE_OK);
    printf("CPU Flash batch resource fixture: %u checks pass; no GPU or numerical forward; "
        "workspace131200/2048=%zu bytes, workspace131200/4096=%zu bytes, "
        "workspace262272/2048=%zu bytes\n",checks,selected2048.total_bytes,
        selected4096.total_bytes,full256.total_bytes);
    return 0;
}
