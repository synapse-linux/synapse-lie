/* SPDX-License-Identifier: MIT */
/* Original draft policy/candidate HOST controls; no model forward. */
#include "lie/draft.h"
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_error error;
static unsigned calls,fail_at;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t z) {++calls;return calls==fail_at?NULL:__real_calloc(n,z);}
static void ok(lie_status r) {if(r!=LIE_OK)fprintf(stderr,"Draft control: %d: %s\n",r,error.message);assert(r==LIE_OK);}
static void chain(void) {
    lie_draft_chain_options o={1,sizeof(o),5,6,256,SIZE_MAX};size_t bytes=0;ok(lie_draft_chain_plan(&o,&bytes,&error));lie_draft_chain *c=NULL;
    lie_draft_chain_options bad=o;bad.metadata_budget_bytes=bytes-1;unsigned before=calls;assert(lie_draft_chain_create(&bad,&c,&error)==LIE_RESOURCE_LIMIT && !c && calls==before);
    fail_at=calls+1;assert(lie_draft_chain_create(&o,&c,&error)==LIE_RESOURCE_LIMIT && !c);fail_at=0;ok(lie_draft_chain_create(&o,&c,&error));
    int32_t a[]={10,11},b[]={20,21,22},d[]={30},copied[]={90,91,92};
    lie_draft_chain_stream streams[]={{0,2,8,10,256,10,2,8,a,0,NULL},{1,3,5,15,256,14,3,13,b,0,NULL},{2,1,1,20,256,21,4,21,d,0,NULL}};
    bad=o;bad.depth=65535;assert(lie_draft_chain_plan(&bad,&bytes,&error)==LIE_INVALID);
    ok(lie_draft_chain_begin(c,streams,3,.2,&error));const lie_draft_chain_result *results;uint32_t n;
    ok(lie_draft_chain_results(c,&results,&n,&error));assert(n==3 && results[0].mtp_len==8 && !results[0].mtp_drafted && results[1].mtp_len==11 && results[2].mtp_len==21 && results[2].mtp_drafted==4);
    const lie_draft_chain_window *windows;ok(lie_draft_chain_next(c,&windows,&n,&error));assert(n==2 && windows[0].rows==2 && windows[1].rows==3 && windows[1].source_row==15 && windows[0].source==LIE_DRAFT_MAIN_STREAMS);
    assert(!memcmp(windows[0].tokens,a,sizeof(a)));a[0]=99;assert(windows[0].tokens[0]==10);
    ok(lie_draft_chain_computed(c,&error));const lie_draft_chain_pick_row *rows;ok(lie_draft_chain_pick_rows(c,&rows,&n,&error));assert(n==2 && rows[0].position==9 && rows[1].position==14 && rows[0].residual_row==1 && rows[1].residual_row==4);
    lie_draft_pick picks[]={{70,.9},{80,.1}},invalid[]={{70,.9},{80,NAN}};before=calls;
    assert(lie_draft_chain_picked(c,invalid,2,&error)==LIE_INVALID && lie_draft_chain_state(c)==LIE_DRAFT_PICKS && !results[0].count);
    ok(lie_draft_chain_picked(c,picks,2,&error));ok(lie_draft_chain_next(c,&windows,&n,&error));assert(n==1 && windows[0].slot==0 && windows[0].source_row==1 && windows[0].source==LIE_DRAFT_HEAD_STREAMS && *windows[0].tokens==70);
    ok(lie_draft_chain_computed(c,&error));ok(lie_draft_chain_pick_rows(c,&rows,&n,&error));assert(n==1 && rows[0].position==10 && !rows[0].residual_row);
    picks[0]=(lie_draft_pick){71,.1};ok(lie_draft_chain_picked(c,picks,1,&error));assert(lie_draft_chain_state(c)==LIE_DRAFT_DONE && calls==before);
    assert(results[0].count==1 && results[0].tokens[0]==70 && results[0].mtp_len==11 && results[0].mtp_drafted==1 && results[1].count==1 && results[1].tokens[0]==80 && results[1].mtp_len==14 && !results[1].mtp_drafted && !results[2].count);
    streams[0].copy_count=3;streams[0].copy_tokens=copied;ok(lie_draft_chain_begin(c,streams,3,0,&error));ok(lie_draft_chain_computed(c,&error));ok(lie_draft_chain_results(c,&results,&n,&error));assert(results[0].count==3 && !memcmp(results[0].tokens,copied,sizeof(copied)));
    ok(lie_draft_chain_pick_rows(c,&rows,&n,&error));assert(n==1 && rows[0].slot==1 && rows[0].logit_row==1 && rows[0].residual_row==4);
    picks[0]=(lie_draft_pick){81,.1};ok(lie_draft_chain_picked(c,picks,1,&error));ok(lie_draft_chain_computed(c,&error));ok(lie_draft_chain_pick_rows(c,&rows,&n,&error));assert(n==1 && rows[0].position==15 && !rows[0].residual_row);
    picks[0]=(lie_draft_pick){82,.1};ok(lie_draft_chain_picked(c,picks,1,&error));assert(lie_draft_chain_state(c)==LIE_DRAFT_DONE && results[1].count==2 && results[1].mtp_len==15 && results[1].mtp_drafted==1);
    lie_draft_chain_close(&c);assert(!c);
    o.depth=0;ok(lie_draft_chain_create(&o,&c,&error));ok(lie_draft_chain_begin(c,streams+2,1,0,&error));assert(lie_draft_chain_state(c)==LIE_DRAFT_DONE);ok(lie_draft_chain_results(c,&results,&n,&error));assert(n==1 && results[0].mtp_len==21 && results[0].mtp_drafted==4 && !results[0].count);lie_draft_chain_close(&c);
}
static lie_draft_sampling configurations[6];
static uint32_t map[37];
static void configuration(void) {
    configurations[0]=(lie_draft_sampling){.present=0};configurations[1]=(lie_draft_sampling){{1,0,.95,20},0,1};
    configurations[2]=(lie_draft_sampling){{UINT64_MAX,.6,.8,2},.1,1};configurations[3]=(lie_draft_sampling){{1234,1,.95,20},0,1};
    configurations[4]=(lie_draft_sampling){{42,2,.2,0},.05,1};configurations[5]=(lie_draft_sampling){{777,1e-9,.95,1},2,1};
    for(unsigned i=0;i<37;++i)map[i]=(i*13+7)%179;
}
static lie_draft_sampler_options sampler_options(void) {return (lie_draft_sampler_options){1,sizeof(lie_draft_sampler_options),37,179,6,configurations,map,SIZE_MAX};}
static double probability(unsigned case_id,unsigned generation,unsigned slot) {
    if(case_id==1 && ((slot==0 && !generation) || (slot==1 && generation==1)))return .1;
    if(case_id==2 && slot==0 && generation==2)return .1;
    return .95;
}
static void chains(void) {
    for(unsigned case_id=0;case_id<8;++case_id) {
        lie_draft_chain_options o={1,sizeof(o),5,case_id==7?0:6,256,SIZE_MAX};lie_draft_chain *c=NULL;ok(lie_draft_chain_create(&o,&c,&error));
        int32_t a[]={10,11},b[]={20,21,22},d[]={30},copy_a[]={90,91,92,93,94,95,96},copy_b[]={80,81,82,83};
        lie_draft_chain_stream streams[]={{0,2,8,10,262151,10,2,8,a,0,NULL},{1,3,5,15,262151,14,3,13,b,0,NULL},{2,1,1,20,262151,21,4,21,d,0,NULL}};
        if(case_id==3 || case_id==4) {streams[0].copy_count=case_id==3?4:7;streams[0].copy_tokens=copy_a;}
        if(case_id==4) {streams[1].copy_count=4;streams[1].copy_tokens=copy_b;}
        if(case_id==5)streams[0].remaining_outputs=2;
        if(case_id==6) {streams[0].mtp_len=128002;streams[0].position=128000;}
        if(case_id==7)for(unsigned i=0;i<3;++i)streams[i].keep_rows=1;
        double confidence=case_id==1 || case_id==2?.2:0;printf("{\"case\":%u,\"depth\":%u,\"confidence\":%.17g,\"streams\":[",case_id,o.depth,confidence);
        for(unsigned i=0;i<3;++i) {lie_draft_chain_stream *s=streams+i;printf("%s{\"slot\":%u,\"position\":%llu,\"mtp_len\":%u,\"mtp_drafted\":%u,\"remaining\":%u,\"source_row\":%u,\"tokens\":[",i?",":"",s->slot,(unsigned long long)s->position,s->mtp_len,s->mtp_drafted,s->remaining_outputs,s->source_row);for(unsigned j=0;j<s->keep_rows;++j) {printf("%s%d",j?",":"",s->keep_tokens[j]);}printf("],\"copy\":[");for(unsigned j=0;j<s->copy_count;++j) {printf("%s%d",j?",":"",s->copy_tokens[j]);}printf("]}");}printf("],\"steps\":[");
        ok(lie_draft_chain_begin(c,streams,3,confidence,&error));unsigned generation=0,step=0;
        while(lie_draft_chain_state(c)==LIE_DRAFT_NEXT) {
            const lie_draft_chain_window *windows;const lie_draft_chain_result *results;uint32_t n,rn;ok(lie_draft_chain_next(c,&windows,&n,&error));ok(lie_draft_chain_results(c,&results,&rn,&error));
            printf("%s{\"windows\":[",step++?",":"");
            for(unsigned i=0;i<n;++i) {lie_draft_chain_window w=windows[i];uint32_t len=0;for(unsigned j=0;j<rn;++j)if(results[j].slot==w.slot)len=results[j].mtp_len;
                printf("%s{\"slot\":%u,\"mtp_len\":%u,\"source\":%u,\"source_row\":%u,\"tokens\":[",i?",":"",w.slot,len,(unsigned)w.source,w.source_row);for(unsigned j=0;j<w.rows;++j) {printf("%s%d",j?",":"",w.tokens[j]);}printf("]}");
            }ok(lie_draft_chain_computed(c,&error));printf("],\"picks\":[");
            if(lie_draft_chain_state(c)==LIE_DRAFT_PICKS) {const lie_draft_chain_pick_row *rows;ok(lie_draft_chain_pick_rows(c,&rows,&n,&error));lie_draft_pick picks[16];
                for(unsigned i=0;i<n;++i) {lie_draft_chain_pick_row r=rows[i];picks[i]=(lie_draft_pick){(int32_t)(100+generation*16+r.slot),probability(case_id,generation,r.slot)};
                    printf("%s{\"slot\":%u,\"logit_row\":%u,\"residual_row\":%u,\"position\":%llu,\"token\":%d,\"probability\":%.17g}",i?",":"",r.slot,r.logit_row,r.residual_row,(unsigned long long)r.position,picks[i].token,picks[i].probability);
                }ok(lie_draft_chain_picked(c,picks,n,&error));++generation;
            }printf("]}");
        }
        const lie_draft_chain_result *results;uint32_t n;ok(lie_draft_chain_results(c,&results,&n,&error));printf("],\"results\":[");
        for(unsigned i=0;i<n;++i) {lie_draft_chain_result r=results[i];printf("%s{\"slot\":%u,\"mtp_len\":%u,\"mtp_drafted\":%u,\"tokens\":[",i?",":"",r.slot,r.mtp_len,r.mtp_drafted);for(unsigned j=0;j<r.count;++j) {printf("%s%d",j?",":"",r.tokens[j]);}printf("]}");}puts("]}");lie_draft_chain_close(&c);
    }
}
static void choices(void) {
    configuration();lie_draft_sampler_options o=sampler_options();lie_draft_sampler *s=NULL;ok(lie_draft_sampler_create(&o,&s,&error));
    printf("{\"configurations\":[");for(unsigned i=0;i<6;++i) {lie_draft_sampling *p=configurations+i;printf("%s{\"present\":%u,\"seed\":%llu,\"temperature\":%.17g,\"top_p\":%.17g,\"top_k\":%u,\"min_p\":%.17g}",i?",":"",p->present,(unsigned long long)p->options.seed,p->options.temperature,p->options.top_p,p->options.top_k,p->min_p);}printf("],\"id_map\":[");for(unsigned i=0;i<37;++i) {printf("%s%u",i?",":"",map[i]);}puts("]}");
    unsigned before=calls;
    for(unsigned iteration=0;iteration<64;++iteration) {
        static const uint32_t selection[4][3]={{3,2,4},{4,0,0},{0,1,0},{5,2,0}};uint32_t n=iteration%4==0?3:iteration%4==1?1:2,slots[3];memcpy(slots,selection[iteration%4],n*4);
        uint32_t k;ok(lie_draft_sampler_width(s,slots,n,&k,&error));float values[3][37];int32_t columns[3][37];lie_draft_candidates packets[3];uint64_t positions[3];lie_draft_pick picked[3];
        for(unsigned row=0;row<n;++row) {
            float top=-INFINITY;uint32_t top_col=0;for(unsigned col=0;col<37;++col) {float v=(float)((int)((col*17+iteration*5+row*3)%101)-50)/8;if(v>top) {top=v;top_col=col;}}
            for(unsigned j=0;j<k;++j) {columns[row][j]=(int32_t)((j*7+iteration+row)%37);values[row][j]=(float)((int)(((unsigned)columns[row][j]*17+iteration*5+row*3)%101)-50)/8;}
            packets[row]=(lie_draft_candidates){k,top_col,0,values[row],columns[row],top,top+4};positions[row]=8193+iteration+row;
        }
        ok(lie_draft_sampler_pick(s,slots,positions,packets,n,picked,&error));printf("{\"iteration\":%u,\"rows\":[",iteration);
        for(unsigned row=0;row<n;++row) {printf("%s{\"slot\":%u,\"position\":%llu,\"top\":%.9g,\"top_column\":%u,\"logsumexp\":%.9g,\"values\":[",row?",":"",slots[row],(unsigned long long)positions[row],packets[row].top,packets[row].top_column,packets[row].logsumexp);
            for(unsigned j=0;j<k;++j) {printf("%s%.9g",j?",":"",values[row][j]);}printf("],\"columns\":[");for(unsigned j=0;j<k;++j) {printf("%s%d",j?",":"",columns[row][j]);}printf("],\"token\":%d,\"probability\":%.17g}",picked[row].token,picked[row].probability);
        }puts("]}");
    }
    assert(calls==before);lie_draft_sampler_close(&s);
}
static void sampling(void) {
    configuration();lie_draft_sampler_options o=sampler_options();size_t bytes=0;ok(lie_draft_sampler_plan(&o,&bytes,&error));lie_draft_sampler *s=NULL;
    lie_draft_sampler_options bad=o;bad.metadata_budget_bytes=bytes-1;unsigned before=calls;assert(lie_draft_sampler_create(&bad,&s,&error)==LIE_RESOURCE_LIMIT && !s && calls==before);
    for(unsigned i=1;i<=5;++i) {fail_at=calls+i;lie_status r=lie_draft_sampler_create(&o,&s,&error);assert(r==LIE_RESOURCE_LIMIT && !s);fail_at=0;}ok(lie_draft_sampler_create(&o,&s,&error));
    uint32_t slots[]={0,4},k=99;ok(lie_draft_sampler_width(s,slots,2,&k,&error));assert(k==1);uint64_t positions[]={8,9};float values[]={3,4};int32_t columns[]={1,2};
    lie_draft_candidates rows[]={{1,3,0,values,columns,5,9},{1,4,0,values+1,columns+1,6,10}};lie_draft_pick result[]={{-9,.9},{-8,.8}},saved[2];memcpy(saved,result,sizeof(saved));
    rows[1].status=1;assert(lie_draft_sampler_pick(s,slots,positions,rows,2,result,&error)==LIE_BACKEND_FAILED && !memcmp(result,saved,sizeof(result)));rows[1].status=0;
    rows[1].count=2;assert(lie_draft_sampler_pick(s,slots,positions,rows,2,result,&error)==LIE_INVALID && !memcmp(result,saved,sizeof(result)));rows[1].count=1;
    assert(lie_draft_sampler_pick(s,slots,positions,rows,2,(lie_draft_pick*)values,&error)==LIE_INVALID);
    ok(lie_draft_sampler_pick(s,slots,positions,rows,2,result,&error));assert(result[0].token==(int32_t)map[3] && result[1].token==(int32_t)map[2]);
    assert(fabs(result[0].probability-exp(-4))<1e-18 && fabs(result[1].probability-exp(-6))<1e-18);
    assert(!fesetround(FE_DOWNWARD));assert(lie_draft_sampler_pick(s,slots,positions,rows,2,result,&error)==LIE_UNSUPPORTED);assert(!fesetround(FE_TONEAREST));
    lie_draft_sampler_close(&s);assert(!s);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--choices")) {choices();return 0;}
    if(argc==2 && !strcmp(argv[1],"--chains")) {chains();return 0;}
    assert(argc==1);chain();sampling();puts("Original draft chain and mapped candidate consumer: confidence/trim/copy/room, min-p and atomic lifetime controls PASS (HOST ONLY)");return 0;
}
