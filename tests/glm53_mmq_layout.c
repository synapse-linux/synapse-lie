/* SPDX-License-Identifier: MIT */
/* Workspace/indexing contract only. No model weights, GPU or CPU forward. */
#include "../src/models/glm53/qwen_mmq_internal.h"
#include "../src/models/glm53/qwen_routed_internal.h"
#include "../src/models/glm53/qwen_dense_internal.h"
#include <stdio.h>
#include <string.h>
#include "glm53_full_shapes.h"

static unsigned checks;
#define CHECK(x) do {++checks;if(!(x)) { \
    fprintf(stderr,"GLM matrix layout check failed at line %d: %s\n",__LINE__,#x); \
    return 1;}} while(0)
static int dense_layout(void) {
    const unsigned shapes[][3]={{32,4,LIE_GLM53_DENSE_I8},
        {128,8192,LIE_GLM53_DENSE_F16},{1536,16384,LIE_GLM53_DENSE_F16},
        {2560,2048,LIE_GLM53_DENSE_F16},{2592,2048,LIE_GLM53_DENSE_I8},
        {2560,2044,LIE_GLM53_DENSE_I8},{4096,128,LIE_GLM53_DENSE_I8},
        {4096,8192,LIE_GLM53_DENSE_I8},{8192,4096,LIE_GLM53_DENSE_I8},
        {16384,4096,LIE_GLM53_DENSE_I8},
        {4096,154880,LIE_GLM53_DENSE_I8}};
    const unsigned ts[]={1,15,16,17,95,96,97,2048};
    for(unsigned i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
        for(unsigned j=0;j<sizeof(ts)/sizeof(ts[0]);++j) {
            lie_glm53_dense_plan p;unsigned k=shapes[i][0],m=shapes[i][1],t=ts[j];
            CHECK(lie_glm53_dense_plan_make(k,m,t,&p,NULL)==LIE_OK);
            unsigned mode=(LIE_GLM53_Q8_WIDE_F16 && k==16384 && m==4096 && t>=96)?
                LIE_GLM53_DENSE_F16:shapes[i][2];
#if LIE_GLM53_Q8_DENSE_I8_BK4
            if(t>=96 && ((k==4096 && m==8192)||(k==8192 && m==4096)))
                mode=LIE_GLM53_DENSE_I8_BK4;
#endif
            CHECK(p.mode==mode && p.columns==k && p.rows==m && p.tokens==t);
            CHECK(p.input_bytes==(size_t)k*t*4 && p.output_bytes==(size_t)m*t*4);
            CHECK(p.weight_bytes==(size_t)m*(k/32)*34 && p.scratch_bytes%256==0);
            size_t last=p.mode==LIE_GLM53_DENSE_F16?(size_t)t*k*2:
                (size_t)((t+15)/16)*(k/32)*576;
            CHECK(p.scratch_bytes>=last && p.scratch_bytes-last<256);
        }
    const unsigned bad[][3]={{0,4,1},{31,4,1},{16416,4,1},{32,0,1},
        {32,3,1},{32,154884,1},{32,4,0},{32,4,4097}};
    lie_glm53_dense_plan p,prior;memset(&p,0xa5,sizeof(p));prior=p;
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        CHECK(lie_glm53_dense_plan_make(bad[i][0],bad[i][1],bad[i][2],&p,NULL)==LIE_INVALID);
        CHECK(!memcmp(&p,&prior,sizeof(p)));
    }
    CHECK(lie_glm53_dense_plan_make(128,8192,2048,NULL,NULL)==LIE_INVALID);
    for(unsigned shape=0;shape<2;++shape) {
        unsigned k=shape?8192:4096,m=shape?4096:8192;
        lie_glm53_q8_recon_plan recon;
        CHECK(lie_glm53_q8_recon_plan_make(k,m,2048,&recon,NULL)==LIE_OK);
        CHECK(recon.input_pitch==k+64u &&
            recon.workspace_bytes==117702656u &&
            recon.workspace_bytes<2048u*32768u*4u &&
            recon.input_offset==67108864u &&
            recon.output_offset==recon.input_offset+2048u*(k+64u)*2u);
        CHECK(lie_glm53_q8_recon_plan_make(k,m,512,&recon,NULL)==LIE_INVALID);
    }
    CHECK(lie_glm53_q8_recon_plan_make(4096,4096,2048,&(lie_glm53_q8_recon_plan){0},NULL)==LIE_INVALID);
    printf("{\"dense_plans\":88,\"checks\":%u,\"gpu_access\":false,\"pass\":true}\n",checks);
    return 0;
}
static int refusal(uint32_t type,uint32_t k,uint32_t m,uint32_t t,uint32_t e,
    uint32_t u,uint32_t unique,uint32_t tile,lie_status expected) {
    lie_glm53_mmq_plan p,original;memset(&p,0xa5,sizeof(p));original=p;
    CHECK(lie_glm53_mmq_plan_make(type,k,m,t,e,u,unique,tile,&p,NULL)==expected);
    CHECK(memcmp(&p,&original,sizeof(p))==0);return 0;
}
static int compact_layout(void) {
    const int32_t padded_bounds[]={0,16,80,208,352,352};
    uint64_t live[9]={0},live_tasks=0;
    CHECK(lie_glm53_routed_live_histogram(padded_bounds,5,128,
        live,&live_tasks,NULL)==LIE_OK);
    CHECK(live_tasks==5 && live[0]==1 && live[1]==2 && live[4]==1 &&
          live[8]==2 && live[2]==0 && live[3]==0 && live[5]==0 &&
          live[6]==0 && live[7]==0);
    const int32_t invalid_bounds[]={0,16,15};
    CHECK(lie_glm53_routed_live_histogram(invalid_bounds,2,128,
        live,&live_tasks,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_live_histogram(padded_bounds,5,0,
        live,&live_tasks,NULL)==LIE_INVALID);
    const unsigned ts[]={1,8,9,32,33,65,1024,2048},es[]={2,8,288};
    unsigned plans=0;
    for(unsigned i=0;i<8;++i)for(unsigned j=0;j<3;++j) {
        lie_glm53_routed_plan p;
        CHECK(lie_glm53_routed_plan_make(ts[i],4096,2048,es[j],es[j]<8?es[j]:8,&p,NULL)==LIE_OK);
        CHECK(p.gate_bytes==(size_t)es[j]*2048*16*66);
        CHECK(p.down_bytes==(size_t)es[j]*4096*8*84);
        CHECK(p.mid_bytes==(size_t)p.assignments*2048*4);
        if(ts[i]==2048 && es[j]==288) {
#if LIE_GLM53_IQ2_PAIR_BN128
            CHECK(p.pair_tile==128 && p.pair_capacity==413);
#elif LIE_GLM53_IQ2_PAIR80
            CHECK(p.pair_tile==80 && p.pair_capacity==489);
#else
            CHECK(p.pair_tile==64 && p.pair_capacity==539);
#endif
#if LIE_GLM53_Q2_DOWN_BN64_PACKED
            CHECK(p.down_tile==64 && p.down_capacity==539);
#else
            CHECK(p.down_tile==48 && p.down_capacity==623);
#endif
        }
        CHECK(p.scratch_bytes<=(size_t)p.tokens*4096*2+(size_t)p.assignments*2048*2+300000);
        for(unsigned concentrated=0;concentrated<=p.assignments;concentrated+=p.assignments/7+1) {
            unsigned counts[288]={0},rows=0,pt=0,dt=0;
            counts[0]=concentrated;
            for(unsigned n=concentrated;n<p.assignments;++n)++counts[n%p.experts];
            for(unsigned k=0;k<p.experts;++k) {
                unsigned padded=(counts[k]+15)/16*16;
                rows+=padded;pt+=(padded+p.pair_tile-1)/p.pair_tile;
                dt+=(padded+p.down_tile-1)/p.down_tile;
            }
            CHECK(rows<=p.compact_rows && pt<=p.pair_capacity && dt<=p.down_capacity);
        }
        CHECK(((p.assignments+15)/16*16+p.pair_tile-1)/p.pair_tile<=p.pair_capacity);
        CHECK(((p.assignments+15)/16*16+p.down_tile-1)/p.down_tile<=p.down_capacity);
        CHECK(p.down_offset+(size_t)p.down_capacity*4<=p.scratch_bytes);
        ++plans;
    }
    lie_glm53_routed_plan p,prior,wide;memset(&p,0xa5,sizeof(p));prior=p;
    CHECK(lie_glm53_routed_plan_make(0,4096,2048,288,8,&p,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_plan_make(4096,4096,2048,288,8,&wide,NULL)==LIE_OK);
    CHECK(wide.tokens==4096 && wide.assignments==32768);
    CHECK(lie_glm53_routed_plan_make(4097,4096,2048,288,8,&p,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_plan_make(1,4097,2048,288,8,&p,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_plan_make(1,4096,640,288,8,&p,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_plan_make(1,4096,2048,1,1,&p,NULL)==LIE_INVALID);
    CHECK(lie_glm53_routed_plan_make(1,4096,2048,288,9,&p,NULL)==LIE_INVALID);
    CHECK(!memcmp(&p,&prior,sizeof(p)));
    printf("{\"compact_plans\":%u,\"checks\":%u,\"gpu_access\":false,\"pass\":true}\n",plans,checks);
    return 0;
}
/* Enumerate ownership of logical tiles, independently of matrix arithmetic.
 * Each legal bucket may contain every assignment (including repeated IDs).
 * A reduced launch grid must cover all tiles exactly once, including tails. */
static int routed_grid(void) {
    const unsigned tokens[]={1,32,33,257,2048},tiles[]={16,32,64,80},experts[]={1,8,288};
    unsigned plans=0,buckets=0;
    CHECK(lie_glm53_mmq_prepared_column_grid(NULL)==0);
    lie_glm53_mmq_plan empty={0};CHECK(lie_glm53_mmq_prepared_column_grid(&empty)==0);
    for(unsigned t=0;t<5;++t)for(unsigned c=0;c<4;++c)for(unsigned e=0;e<3;++e) {
        lie_glm53_mmq_plan p;
        CHECK(lie_glm53_mmq_plan_make(16,4096,2048,tokens[t],experts[e],
            experts[e]==1?1:8,0,tiles[c],&p,NULL)==LIE_OK);
        const unsigned full=(p.assignments+p.tile_columns-1)/p.tile_columns;
        const unsigned grid=lie_glm53_mmq_prepared_column_grid(&p);
        CHECK(grid && grid<=full);
        if(p.experts==1)CHECK(grid==full);else CHECK(grid<=4);
        if(p.assignments==16384 && p.tile_columns==64)CHECK(full==256 && grid==4);
        const unsigned counts[]={0,1,p.tile_columns-1,p.tile_columns,
            p.tile_columns+1,p.assignments-1,p.assignments};
        for(unsigned n=0;n<sizeof(counts)/sizeof(counts[0]);++n) {
            const unsigned count=counts[n]>p.assignments?p.assignments:counts[n];
            const unsigned logical=(count+p.tile_columns-1)/p.tile_columns;
            unsigned seen[1024]={0};CHECK(logical<=1024);
            for(unsigned cta=0;cta<grid;++cta)
                for(unsigned start=cta*p.tile_columns;start<count;start+=grid*p.tile_columns)
                    ++seen[start/p.tile_columns];
            for(unsigned j=0;j<1024;++j)CHECK(seen[j]==(j<logical?1u:0u));
            ++buckets;
        }
        ++plans;
    }
    printf("{\"checks\":%u,\"plans\":%u,\"bucket_geometries\":%u,"
        "\"all_tiles_covered_once\":true,\"dense_grid_unchanged\":true,"
        "\"gpu_access\":false,\"model_forward\":false}\n",checks,plans,buckets);
    return 0;
}

static int routed_short_prep_policy(void) {
    CHECK(!lie_glm53_routed_short_prep(0,1));
    CHECK(!lie_glm53_routed_short_prep(1,0));
    CHECK(lie_glm53_routed_short_prep(1,1));
    CHECK(lie_glm53_routed_short_prep(1,2));
    CHECK(lie_glm53_routed_short_prep(1,3));
    CHECK(!lie_glm53_routed_short_prep(1,4));
    return 0;
}
/* The recorded model-role specification is independent of the new test-case
 * catalog. Verify complete eligible geometry coverage and bounded plans before
 * any large synthetic allocation or original-weight inference is admitted. */
static int full_shapes(void) {
    typedef struct role_spec {
        const char *name,*kind;
        unsigned type,rank,k,m,banks;
    } role_spec;
    static const role_spec model_roles[]={
#define GLM_ROLE(name,suffix,kind,type,rank,k,m,banks) \
        {suffix,#kind,type,rank,k,m,(rank)==3?(banks):1},
#include "lie/glm53_roles.def"
#undef GLM_ROLE
    };
    CHECK(lie_test_glm53_full_shape_count()==14);
    CHECK(lie_test_glm53_full_shape_find(NULL)==-1);
    CHECK(lie_test_glm53_full_shape_find("")==-1);
    CHECK(lie_test_glm53_full_shape_find("ffn_gate")==-1);
    CHECK(lie_test_glm53_full_shape_find("FFN_GATE.weight")==-1);
    CHECK(lie_test_glm53_full_shape_find("output.weight")==-1);
    CHECK(lie_test_glm53_full_shape_find("kda_f_b.weight")==-1);
    for(size_t i=0;i<lie_test_glm53_full_shape_count();++i) {
        const lie_test_glm53_full_shape *s=&lie_test_glm53_full_shapes[i];
        CHECK(lie_test_glm53_full_shape_find(s->role)==(int)i);
        const char *names[]={s->role,s->paired};
        for(unsigned j=0;j<(s->paired?2u:1u);++j) {
            const role_spec *found=NULL;
            for(size_t n=0;n<sizeof(model_roles)/sizeof(model_roles[0]);++n)
                if(!strcmp(model_roles[n].name,names[j]))found=&model_roles[n];
            CHECK(found && found->type==s->type && found->k==s->columns &&
                found->m==s->rows && found->banks==s->banks);
        }
        lie_glm53_mmq_plan p;
        CHECK(lie_glm53_mmq_plan_make(s->type,s->columns,s->rows,2048,
            s->banks,s->banks==1?1:8,0,0,&p,NULL)==LIE_OK);
        CHECK(p.tokens==2048 && p.input_rows==2048);
        CHECK(p.input_bytes==(size_t)2048*s->columns*4);
        CHECK(p.output_bytes==(size_t)2048*(s->banks==1?1:8)*s->rows*4);
        CHECK(p.tile_columns==(s->banks==1?80u:64u));
    }
    unsigned covered=0;
    for(size_t n=0;n<sizeof(model_roles)/sizeof(model_roles[0]);++n) {
        const role_spec *r=&model_roles[n];
        if(!strcmp(r->kind,"GLOBAL") || !strcmp(r->kind,"MTP") ||
           r->rank<2 || r->k%256 || r->banks==64 ||
           (r->type!=8 && r->type!=10 && r->type!=12 && r->type!=16))continue;
        int found=0;
        for(size_t i=0;i<lie_test_glm53_full_shape_count();++i) {
            const lie_test_glm53_full_shape *s=&lie_test_glm53_full_shapes[i];
            if(r->type==s->type && r->k==s->columns && r->m==s->rows &&
               r->banks==s->banks)found=1;
        }
        if(!strcmp(r->name,"ffn_down_exps.weight")) {
            lie_glm53_mmq_plan down;
            CHECK(lie_glm53_mmq_plan_make(r->type,r->k,r->m,2048,288,8,1,0,
                &down,NULL)==LIE_OK);
            CHECK(down.input_rows==16384 && down.output_bytes==UINT64_C(268435456));
            CHECK(down.weight_bytes==UINT64_C(792723456) && down.tile_columns==64);
            found=1; /* Existing full gate/up helper includes the Q2 down chain. */
        }
        CHECK(found);++covered;
    }
    printf("{\"checks\":%u,\"full_shape_groups\":14,\"covered_projection_roles\":%u,"
        "\"tokens\":2048,\"gpu_access\":false,\"model_forward\":false,"
        "\"scope\":\"C17 full Flash test geometry catalog and workspace bounds\"}\n",checks,covered);
    return 0;
}
int main(int argc,char **argv) {
    CHECK(routed_short_prep_policy()==0);
    if(argc==2 && !strcmp(argv[1],"--dense-only"))return dense_layout();
    if(argc==2 && !strcmp(argv[1],"--compact-experts-only"))return compact_layout();
    if(argc==2 && !strcmp(argv[1],"--routed-grid-only"))return routed_grid();
    if(argc==2 && !strcmp(argv[1],"--full-shapes-only"))return full_shapes();
    if(argc!=1) {
        fprintf(stderr,"Usage: test_glm53_mmq_layout [--full-shapes-only|--routed-grid-only|--compact-experts-only|--dense-only]\n");
        return 2;
    }
    const uint32_t types[]={8,10,12,16},tokens[]={1,8,9,32,33,2048};
    for(unsigned i=0;i<4;++i)for(unsigned j=0;j<6;++j) {
        lie_glm53_mmq_plan dense,shared,unique;
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],1,1,0,0,&dense,NULL)==LIE_OK);
        CHECK(dense.input_rows==tokens[j] && dense.assignments==tokens[j]);
        CHECK(dense.input_bytes==(size_t)tokens[j]*4096*4);
        CHECK(dense.output_bytes==(size_t)tokens[j]*2048*4);
        CHECK(dense.ids_src_offset==0 && dense.id_blocks==0);
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],288,8,0,0,&shared,NULL)==LIE_OK);
        CHECK(lie_glm53_mmq_plan_make(types[i],4096,2048,tokens[j],288,8,1,0,&unique,NULL)==LIE_OK);
        CHECK(shared.assignments==tokens[j]*8 && unique.assignments==shared.assignments);
        CHECK(shared.input_rows==tokens[j] && unique.input_rows==tokens[j]*8);
        CHECK(unique.input_bytes==shared.input_bytes*8);
        CHECK(unique.output_bytes==shared.output_bytes && unique.scratch_bytes==shared.scratch_bytes);
        CHECK(shared.ids_src_offset>=shared.packed_bytes && shared.ids_src_offset%256==0);
        CHECK(shared.ids_dst_offset>=shared.ids_src_offset+shared.assignments*4u);
        CHECK(shared.bounds_offset>=shared.ids_dst_offset+shared.assignments*4u);
        CHECK(shared.ranks_offset>=shared.bounds_offset+289*4u);
        CHECK(shared.counts_offset>=shared.ranks_offset+shared.assignments*4u);
        CHECK(shared.scratch_bytes>=shared.counts_offset+(size_t)shared.id_blocks*289*4);
        CHECK(shared.scratch_bytes%256==0 && shared.scratch_bytes<=UINT64_C(2147483648));
    }
    lie_glm53_mmq_plan gate,down,ragged,wide_gate;
    CHECK(lie_glm53_mmq_plan_make(16,4096,2048,2048,288,8,0,0,&gate,NULL)==LIE_OK);
    CHECK(gate.weight_bytes==UINT64_C(622854144)); /* 16 IQ2 blocks *66 *2048 *288. */
    CHECK(gate.output_bytes==UINT64_C(134217728));
    CHECK(lie_glm53_mmq_plan_make(16,4096,2048,4096,288,8,0,0,&wide_gate,NULL)==LIE_OK);
    CHECK(wide_gate.tokens==4096 && wide_gate.assignments==32768);
    CHECK(lie_glm53_mmq_plan_make(10,2048,4096,2048,288,8,1,0,&down,NULL)==LIE_OK);
    CHECK(down.weight_bytes==UINT64_C(792723456)); /* 8 Q2 blocks *84 *4096 *288. */
    CHECK(down.input_bytes==gate.output_bytes && down.output_bytes==UINT64_C(268435456));
    CHECK(lie_glm53_mmq_plan_make(8,256,9,33,3,2,0,16,&ragged,NULL)==LIE_OK);
    CHECK(ragged.assignments==66 && ragged.tile_columns==16 && ragged.id_blocks==1);
    CHECK(refusal(13,4096,2048,32,288,8,0,0,LIE_UNSUPPORTED)==0);
    CHECK(refusal(8,128,2048,32,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,0,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,4097,288,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,289,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,9,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,3,8,0,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,1,1,1,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,8,2,0,LIE_INVALID)==0);
    CHECK(refusal(16,4096,2048,32,288,8,0,24,LIE_INVALID)==0);
    CHECK(refusal(8,16384,154880,2048,288,8,0,0,LIE_RESOURCE_LIMIT)==0);
    CHECK(refusal(16,4096,154880,2048,288,8,0,0,LIE_RESOURCE_LIMIT)==0);
    CHECK(lie_glm53_mmq_plan_make(8,256,9,1,1,1,0,0,NULL,NULL)==LIE_INVALID);
    printf("{\"checks\":%u,\"gpu_access\":false,\"model_forward\":false,"
           "\"scope\":\"C17 matrix workspace and indexing contract\"}\n",checks);
    return 0;
}
