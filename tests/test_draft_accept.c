/* SPDX-License-Identifier: MIT */
/* Token/tree metadata only; no numerical model fixture. */
#include "lie/draft_accept.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void oracle(void) {
    int32_t tokens[64],parents[64],sampled[64],eos[64];uint32_t path[128];
    size_t bytes;assert(lie_draft_accept_plan(64,&bytes,NULL)==LIE_OK);
    void *workspace=malloc(bytes);assert(workspace);
    uint32_t rows,room,ends;
    while(scanf("%u %u %u",&rows,&room,&ends)==3) {
        assert(rows && rows<=64 && room<=128 && ends<=64);
        for(uint32_t i=0;i<rows;++i)assert(scanf("%d",tokens+i)==1);
        for(uint32_t i=0;i<rows;++i)assert(scanf("%d",parents+i)==1);
        for(uint32_t i=0;i<rows;++i)assert(scanf("%d",sampled+i)==1);
        for(uint32_t i=0;i<ends;++i)assert(scanf("%d",eos+i)==1);
        lie_draft_accept_args a={1,sizeof(a),rows,room,ends,tokens,parents,sampled,eos,workspace,bytes,path,128};
        lie_draft_accept_result r;assert(lie_draft_accept(&a,&r,NULL)==LIE_OK);
        printf("{\"path\":[");
        for(uint32_t i=0;i<r.kept;++i)printf("%s%u",i?",":"",path[i]);
        printf("],\"terminal\":%d}\n",r.terminal);
    }
    free(workspace);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--oracle")) {oracle();return 0;}
    assert(argc==1);size_t bytes=999;
    assert(lie_draft_accept_plan(0,&bytes,NULL)==LIE_INVALID && bytes==999);
    assert(lie_draft_accept_plan(65536,&bytes,NULL)==LIE_INVALID && bytes==999);
    assert(lie_draft_accept_plan(5,&bytes,NULL)==LIE_OK);
    void *work=malloc(bytes);assert(work);
    int32_t tokens[]={10,11,11,12,13},parents[]={-1,0,0,1,2},sampled[]={11,12,13,14,15},ends[]={12,99};
    uint32_t path[5];lie_draft_accept_result r={77,88};
    lie_draft_accept_args a={1,sizeof(a),5,5,0,tokens,parents,sampled,NULL,work,bytes,path,5};
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==3 && r.terminal==14 && path[0]==0 && path[1]==1 && path[2]==3);
    a.eos=ends;a.eos_count=2;
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==2 && r.terminal==12);
    ends[0]=11;
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==1 && r.terminal==11);
    a.eos_count=0;a.room=2;
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==2 && r.terminal==12);
    a.room=0;
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==1 && r.terminal==11);
    a.room=5;sampled[0]=16;
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==1 && r.terminal==16);
    sampled[0]=11;
    for(unsigned fault=0;fault<11;++fault) {
        lie_draft_accept_args bad=a;r=(lie_draft_accept_result){77,88};
        for(unsigned i=0;i<5;++i)path[i]=99;
        switch(fault) {
        case 0:bad.abi_version=0;break;
        case 1:bad.struct_bytes--;break;
        case 2:bad.rows=0;break;
        case 3:bad.workspace_bytes=bytes-1;break;
        case 4:bad.path_capacity=4;break;
        case 5:bad.path=(uint32_t *)tokens;break;
        case 6:bad.workspace=tokens;break;
        case 7:bad.sampled=(int32_t *)((char *)sampled+1);break;
        case 8:bad.eos_count=1;bad.eos=NULL;break;
        case 9:bad.path=(uint32_t *)(uintptr_t)(UINTPTR_MAX-3);break;
        default:bad.workspace=&bad;break;
        }
        assert(lie_draft_accept(&bad,&r,NULL)==LIE_INVALID && r.kept==77 && r.terminal==88);
        for(unsigned i=0;i<5;++i)assert(path[i]==99);
    }
    free(work);
    /* The admitted maximum depth never places row-sized storage on stack. */
    const uint32_t n=LIE_DRAFT_ACCEPT_MAX_ROWS;assert(lie_draft_accept_plan(n,&bytes,NULL)==LIE_OK);
    work=malloc(bytes);int32_t *ids=malloc((size_t)n*12);uint32_t *large=malloc((size_t)n*4);assert(work && ids && large);
    for(uint32_t i=0;i<n;++i) {ids[i]=(int32_t)i;ids[n+i]=(int32_t)i-1;ids[2*n+i]=(int32_t)i+1;}
    a=(lie_draft_accept_args){1,sizeof(a),n,n,0,ids,ids+n,ids+2*n,NULL,work,bytes,large,n};
    assert(lie_draft_accept(&a,&r,NULL)==LIE_OK && r.kept==n && r.terminal==(int32_t)n && large[n-1]==n-1);
    free(large);free(ids);free(work);
    puts("Original accept: duplicate child, EOS, room, loan refusal and maximum-row metadata controls passed");return 0;
}
