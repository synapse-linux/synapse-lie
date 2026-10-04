/* SPDX-License-Identifier: MIT */
/* CPU metadata comparison against the unchanged original host planner;
 * no CPU model forward, CUDA call or numerical/performance acceptance. */
#include "lie/tree_plan.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_error error;
static uint32_t word(FILE *f) {
    unsigned char v[4];assert(fread(v,1,4,f)==4);
    return (uint32_t)v[0]|((uint32_t)v[1]<<8)|((uint32_t)v[2]<<16)|((uint32_t)v[3]<<24);
}
static void unchanged(const void *memory,size_t n) {
    const unsigned char *p=memory;for(size_t i=0;i<n;++i)assert(p[i]==0xa5);
}
static void refusals(void) {
    int32_t parents[]={-1,0,1},entries[9],starts[2],scratch[35];
    lie_tree_sequence sequence={parents,3};lie_tree_plan_info info;
    lie_tree_plan_sizes sizes;assert(lie_tree_plan_layout(&sequence,1,&sizes,&error)==LIE_OK);
    assert(sizes.workspace_bytes==sizeof(scratch));
    memset(entries,0xa5,sizeof(entries));memset(starts,0xa5,sizeof(starts));memset(&info,0xa5,sizeof(info));
#define BUILD(E,EB,S,SB,W,WB,I) lie_tree_plan_build(&sequence,1,E,EB,S,SB,W,WB,I,&error)
    assert(BUILD(entries,sizeof(entries)-1,starts,sizeof(starts),scratch,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),starts,sizeof(starts)-1,scratch,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),starts,sizeof(starts),scratch,sizeof(scratch)-1,&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),entries,sizeof(starts),scratch,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),starts,sizeof(starts),entries,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(parents,sizeof(entries),starts,sizeof(starts),scratch,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),starts,sizeof(starts),scratch,sizeof(scratch),(lie_tree_plan_info*)scratch)==LIE_INVALID);
    assert(BUILD((int32_t*)(UINTPTR_MAX-3),sizeof(entries),starts,sizeof(starts),scratch,sizeof(scratch),&info)==LIE_INVALID);
    assert(BUILD(entries,sizeof(entries),starts,sizeof(starts),scratch,sizeof(scratch),NULL)==LIE_INVALID);
    assert(parents[0]==-1 && parents[1]==0 && parents[2]==1);
    unchanged(entries,sizeof(entries));unchanged(starts,sizeof(starts));unchanged(&info,sizeof(info));
    lie_tree_plan_sizes output;memset(&output,0xa5,sizeof(output));
    lie_tree_sequence bad[]={{parents,INT32_MAX},{parents,1}};
    assert(lie_tree_plan_layout(bad,2,&output,&error)==LIE_RESOURCE_LIMIT);unchanged(&output,sizeof(output));
    assert(lie_tree_plan_layout((const lie_tree_sequence*)((const char*)&sequence+1),1,&output,&error)==LIE_INVALID);
    assert(lie_tree_plan_layout(NULL,1,&output,&error)==LIE_INVALID);unchanged(&output,sizeof(output));
    /* One late invalid stream must preserve every output, including earlier streams. */
    int32_t invalid[]={-1,-1};lie_tree_sequence several[]={{parents,3},{invalid,2}};
    int32_t out[15],begin[3],work[36];memset(out,0xa5,sizeof(out));memset(begin,0xa5,sizeof(begin));
    assert(lie_tree_plan_build(several,2,out,sizeof(out),begin,sizeof(begin),work,sizeof(work),&info,&error)==LIE_INVALID);
    unchanged(out,sizeof(out));unchanged(begin,sizeof(begin));unchanged(&info,sizeof(info));
#undef BUILD
}
int main(int argc,char **argv) {
    assert(argc==2);refusals();FILE *f=fopen(argv[1],"rb");assert(f);
    assert(word(f)==UINT32_C(0x3150544c));uint32_t cases=word(f);assert(cases && cases<=100000);
    uint64_t fields=0;uint32_t valid=0,rejected=0;
    for(uint32_t c=0;c<cases;++c) {
        uint32_t count=word(f);assert(count && count<=64);
        lie_tree_sequence *sequences=calloc(count,sizeof(*sequences));assert(sequences);uint64_t total=0;uint32_t most=0;
        for(uint32_t i=0;i<count;++i) {
            uint32_t n=word(f);assert(n && n<=1048576);total+=n;assert(total<=1048576);
            int32_t *p=malloc((size_t)n*4);assert(p);for(uint32_t j=0;j<n;++j)p[j]=(int32_t)word(f);
            sequences[i]=(lie_tree_sequence){p,n};if(n>most)most=n;
        }
        uint32_t expected_status=word(f),slots=0,max_rows=0;
        size_t ebytes=(size_t)total*12,sbytes=((size_t)count+1)*4;
        int32_t *gold=NULL,*begins=NULL;
        if(expected_status==LIE_OK) {
            slots=word(f);max_rows=word(f);gold=malloc(ebytes);begins=malloc(sbytes);assert(gold && begins);
            for(size_t i=0;i<total*3;++i)gold[i]=(int32_t)word(f);
            for(uint32_t i=0;i<=count;++i)begins[i]=(int32_t)word(f);
        }
        lie_tree_plan_sizes sizes;assert(lie_tree_plan_layout(sequences,count,&sizes,&error)==LIE_OK);
        assert(sizes.rows==total && sizes.streams==count && sizes.max_rows==most);
        int32_t *entries=malloc(ebytes),*starts=malloc(sbytes);void *memory=malloc((size_t)sizes.workspace_bytes);assert(entries && starts && memory);
        memset(entries,0xa5,ebytes);memset(starts,0xa5,sbytes);lie_tree_plan_info info;memset(&info,0xa5,sizeof(info));
        lie_status got=lie_tree_plan_build(sequences,count,entries,ebytes,starts,sbytes,memory,(size_t)sizes.workspace_bytes,&info,&error);
        if(got!=(lie_status)expected_status)fprintf(stderr,"case%u status%u expected%u: %s\n",c,(unsigned)got,expected_status,error.message);
        assert(got==(lie_status)expected_status);
        if(got==LIE_OK) {
            assert(info.abi_version==LIE_TREE_PLAN_ABI && info.struct_bytes==sizeof(info));
            assert(info.rows==total && info.streams==count && info.slots==slots && info.max_rows==max_rows);
            if(memcmp(entries,gold,ebytes))fprintf(stderr,"case%u tree entry ordering differs\n",c);
            assert(!memcmp(entries,gold,ebytes) && !memcmp(starts,begins,sbytes));fields+=total*3+count+1;++valid;
        } else { unchanged(entries,ebytes);unchanged(starts,sbytes);unchanged(&info,sizeof(info));++rejected; }
        for(uint32_t i=0;i<count;++i)free((void*)sequences[i].parents);
        free(sequences);free(entries);free(starts);free(memory);free(gold);free(begins);
    }
    assert(fgetc(f)==EOF);assert(fclose(f)==0);
    printf("{\"scope\":\"CPU host metadata only, unchanged original tree planner\",\"cases\":%u,\"valid\":%u,\"refused\":%u,\"int32_fields_exact\":%llu,\"gpu_model_qualified\":false}\n",cases,valid,rejected,(unsigned long long)fields);
    return 0;
}
