/* SPDX-License-Identifier: MIT */
/* Pure scheduling metadata; no numerical CPU model forward. */
#include "lie/prompt_policy.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
    int dump=argc==2 && !strcmp(argv[1],"--observations");
    lie_error e={0};lie_prompt_policy_options o={4096,2048,128,16,8,0};lie_prompt_policy_timing t={0};
    uint32_t limit=99;assert(lie_prompt_policy_limit(&o,&t,0,&limit,&e)==LIE_OK && limit==4096);
    assert(lie_prompt_policy_limit(&o,&t,1,&limit,&e)==LIE_OK && limit==2048);
    lie_prompt_policy_request requests[16];lie_prompt_policy_piece pieces[16];
    for(uint32_t c=0;c<16;++c) {
        uint32_t n=c==15?0:c==14?16:4,live=c%2;
        o.rows=c==13?63:c==12?65:4096;o.share=c>=8?0.5:0;
        t=(lie_prompt_policy_timing){.round_seconds=c==10?0.00001:0.25,.row_seconds=0.001,.has_round=c>=8,.has_row=c>=8};
        for(uint32_t i=0;i<n;++i)requests[i]=(lie_prompt_policy_request){
            .slot=15-i,.start=i*2,.length=c==14?i*2+1:8192-i*512,
            .next_stop=c==11 && i==0?18:0,.background=c>=2?i%2:0,
            .arrival=i,.passed=c>=4 && i==3?c:0};
        if(c==1)for(uint32_t i=0;i<n;++i)requests[i].length=8192+i*2;
        if(c==6)requests[2].passed=11;
        uint32_t count=99;assert(lie_prompt_policy_limit(&o,&t,live,&limit,&e)==LIE_OK);
        assert(lie_prompt_policy_select(&o,&t,live,requests,n,pieces,16,&count,&e)==LIE_OK);
        lie_prompt_policy_piece forecast[16];uint32_t forecast_n=99;
        assert(lie_prompt_policy_forecast(o.rows,requests,n,pieces,count,forecast,16,&forecast_n,&e)==LIE_OK);
        if(dump) {
            printf("{\"case\":%u,\"options\":{\"rows\":%u,\"live_rows\":%u,\"minimum\":%u,\"ends\":%u,\"guard\":%u,\"share\":%.17g},\"timing\":{\"round_seconds\":%.17g,\"row_seconds\":%.17g,\"has_round\":%u,\"has_row\":%u},\"live\":%u,\"limit\":%u,\"requests\":[",c,o.rows,o.live_rows,o.minimum,o.ends,o.guard,o.share,t.round_seconds,t.row_seconds,t.has_round,t.has_row,live,limit);
            for(uint32_t i=0;i<n;++i) {lie_prompt_policy_request r=requests[i];printf("%s{\"slot\":%u,\"start\":%u,\"length\":%u,\"next_stop\":%u,\"background\":%u,\"arrival\":%"PRIu64",\"passed\":%"PRIu64"}",i?",":"",r.slot,r.start,r.length,r.next_stop,r.background,r.arrival,r.passed);}
            fputs("],\"pieces\":[",stdout);for(uint32_t i=0;i<count;++i) {lie_prompt_policy_piece p=pieces[i];printf("%s[%u,%u,%u,%u]",i?",":"",p.slot,p.start,p.rows,p.logits);}
            fputs("],\"forecast\":[",stdout);for(uint32_t i=0;i<forecast_n;++i) {lie_prompt_policy_piece p=forecast[i];printf("%s[%u,%u,%u,%u]",i?",":"",p.slot,p.start,p.rows,p.logits);}puts("]}");
        }
    }
    o=(lie_prompt_policy_options){4096,2048,128,16,8,0};t=(lie_prompt_policy_timing){0};
    lie_prompt_policy_piece untouched={99,98,97,96};pieces[0]=untouched;uint32_t count=77;
    requests[0]=(lie_prompt_policy_request){.slot=0,.length=2};requests[1]=requests[0];
    assert(lie_prompt_policy_select(&o,&t,0,requests,2,pieces,16,&count,&e)==LIE_INVALID && count==77 && !memcmp(pieces,&untouched,sizeof(untouched)));
    assert(lie_prompt_policy_select(&o,&t,0,requests,1,pieces,0,&count,&e)==LIE_INVALID && count==77 && !memcmp(pieces,&untouched,sizeof(untouched)));
    requests[0].start=3;assert(lie_prompt_policy_select(&o,&t,0,requests,1,pieces,16,&count,&e)==LIE_INVALID && count==77);
    o.share=NAN;limit=66;assert(lie_prompt_policy_limit(&o,&t,1,&limit,&e)==LIE_INVALID && limit==66);
    requests[0]=(lie_prompt_policy_request){.slot=4,.length=8192};requests[1]=(lie_prompt_policy_request){.slot=3,.length=8192};
    lie_prompt_policy_piece selected={4,0,8192,1};count=77;pieces[0]=untouched;
    assert(lie_prompt_policy_forecast(2048,requests,2,&selected,1,pieces,16,&count,&e)==LIE_OK && !count);
    /* An unselected queued prompt gets no read-ahead after its peer ends. */
    selected=(lie_prompt_policy_piece){4,0,18,0};count=77;
    assert(lie_prompt_policy_forecast(4096,requests,2,&selected,1,pieces,16,&count,&e)==LIE_OK && count==1 && pieces[0].slot==4 && pieces[0].start==18 && pieces[0].rows==4096);
    /* Read-ahead keeps full workspace width despite a live/share-limited pass. */
    count=77;pieces[0]=untouched;
    assert(lie_prompt_policy_forecast(4096,requests,2,&selected,1,pieces,0,&count,&e)==LIE_INVALID && count==77 && !memcmp(pieces,&untouched,sizeof(untouched)));
    selected.slot=99;assert(lie_prompt_policy_forecast(4096,requests,2,&selected,1,pieces,16,&count,&e)==LIE_INVALID && count==77 && !memcmp(pieces,&untouched,sizeof(untouched)));
    selected=(lie_prompt_policy_piece){4,0,UINT32_MAX,0};assert(lie_prompt_policy_forecast(4096,requests,2,&selected,1,pieces,16,&count,&e)==LIE_INVALID && count==77);
    static const double seconds[]={0.2,0.4,0.1,0.3,0.8,0.15};static const uint32_t rows[]={0,0,128,128,256,0};
    for(uint32_t i=0;i<6;++i) {
        assert(lie_prompt_policy_timed(&t,seconds[i],rows[i],&e)==LIE_OK);
        if(dump)printf("{\"timed\":%u,\"seconds\":%.17g,\"rows\":%u,\"round_seconds\":%.17g,\"row_seconds\":%.17g}\n",i,seconds[i],rows[i],t.round_seconds,t.row_seconds);
    }
    lie_prompt_policy_timing saved=t;assert(lie_prompt_policy_timed(&t,NAN,0,&e)==LIE_INVALID && !memcmp(&t,&saved,sizeof(t)));
    uint32_t return_round=99;
    assert(lie_prompt_policy_after_grammar(2,0,&return_round,&e)==LIE_OK && return_round==1);
    assert(lie_prompt_policy_after_grammar(2,1,&return_round,&e)==LIE_OK && return_round==0);
    assert(lie_prompt_policy_after_grammar(0,0,&return_round,&e)==LIE_OK && return_round==0);
    return_round=99;
    assert(lie_prompt_policy_after_grammar(1,2,&return_round,&e)==LIE_INVALID && return_round==99);
    uint32_t again=99;
    assert(lie_prompt_policy_fill_continue(0,1,0,0,0,&again,&e)==LIE_OK && again==1);
    assert(lie_prompt_policy_fill_continue(0,1,1,0,0,&again,&e)==LIE_OK && again==1);
    assert(lie_prompt_policy_fill_continue(0,1,0,1,0,&again,&e)==LIE_OK && again==0);
    assert(lie_prompt_policy_fill_continue(0,1,0,1,1,&again,&e)==LIE_OK && again==1);
    assert(lie_prompt_policy_fill_continue(0,1,0,2,1,&again,&e)==LIE_OK && again==0);
    assert(lie_prompt_policy_fill_continue(1,1,1,0,0,&again,&e)==LIE_OK && again==0);
    assert(lie_prompt_policy_fill_continue(0,0,0,0,0,&again,&e)==LIE_OK && again==0);
    again=99;assert(lie_prompt_policy_fill_continue(0,1,0,0,1,&again,&e)==LIE_INVALID && again==99);
    if(dump) {
        static const uint32_t cases[][5]={{0,1,0,0,0},{0,1,1,0,0},
            {0,1,0,1,0},{0,1,0,1,1},{0,1,0,2,1},{1,1,1,0,0},{0,0,0,0,0}};
        for(uint32_t i=0;i<sizeof(cases)/sizeof(cases[0]);++i) {
            const uint32_t *v=cases[i];
            assert(lie_prompt_policy_fill_continue(v[0],v[1],v[2],v[3],v[4],&again,&e)==LIE_OK);
            printf("{\"fill\":%u,\"live_before\":%u,\"selected\":%u,\"live_after\":%u,\"waiting\":%u,\"held\":%u,\"continue\":%u}\n",
                i,v[0],v[1],v[2],v[3],v[4],again);
        }
    }
    return 0;
}
