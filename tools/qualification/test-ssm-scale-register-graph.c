/* SPDX-License-Identifier: MIT */
/* Real host argument parser/refusal coverage; no device memory is accessed. */
#if defined(LIE_TEST_SSM_BUFFER_STAGES)
#include "ssm-buffer-stages-graph.h"
#elif defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
#include "ssm-q8-token-buffer-probe.h"
#else
#include "ssm-probe-graph.h"
#endif
#include <assert.h>
#include <stdio.h>

#if defined(LIE_TEST_SSM_BUFFER_STAGES)
static bool graph_node(unsigned comparison,const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t lds) {
  return comparison==1 && lie_ssm_buffer_stages_graph_node(b,
    (const uint64_t *)(uintptr_t)0x700000000ULL,LIE_SSM_BUFFER_STAGE_WORDS,
    arm,stage,args,nargs,grid,block,lds);
}
enum { comparison_count=1 };
#elif defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
static bool graph_node(unsigned comparison,const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t lds) {
  return comparison==1 && lie_ssm_q8_token_buffer_graph_node(
      b,arm,stage,args,nargs,grid,block,lds);
}
enum { comparison_count=1 };
#elif defined(LIE_TEST_SSM_FULL_TOKENS) && LIE_TEST_SSM_FULL_TOKENS
static bool graph_node(unsigned comparison,const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t lds) {
  return comparison==1 && lie_ssm_full_tokens_graph_node(
      b,arm,stage,args,nargs,grid,block,lds);
}
enum { comparison_count=1 };
#elif defined(LIE_TEST_SSM_Q8_ADDRESS) && LIE_TEST_SSM_Q8_ADDRESS
static bool graph_node(unsigned comparison,const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t lds) {
  return (comparison==1 || comparison==2) && lie_scm_graph_node_layout(
      b,arm,stage,args,nargs,grid,block,lds,true,false);
}
enum { comparison_count=2 };
#else
#define graph_node lie_ssm_scale_register_graph_node
enum { comparison_count=4 };
#endif

static lie_scm_binding binding(void) {
  lie_scm_binding b={(void *)(uintptr_t)0x100000000ULL,
      (void *)(uintptr_t)0x200000000ULL,(void *)(uintptr_t)0x300000000ULL,
      (void *)(uintptr_t)0x400000000ULL,(void *)(uintptr_t)0x500000000ULL,
      (void *)(uintptr_t)0x600000000ULL,2048};
  return b;
}

int main(void) {
  lie_scm_binding b=binding();assert(lie_scm_valid(&b));
  unsigned refused=0;
  for(unsigned comparison=1;comparison<=comparison_count;comparison++)
  for(unsigned arm=0;arm<2;arm++)for(unsigned stage=0;stage<2;stage++) {
    unsigned char values[13][72]={{0}};
    const void *args[13];for(unsigned i=0;i<13;i++)args[i]=values[i];
    const void *ptrs[12]={b.weights,b.input,b.qkv,NULL,NULL,NULL,
                         NULL,NULL,NULL,b.conv,b.convolved,NULL};
    size_t batch=b.rows,m=16384,k=2560;
    uint32_t rows=b.rows,channels=10240,stride=16384;
    if(stage) {
      ptrs[0]=b.qkv;ptrs[1]=b.conv;ptrs[2]=b.history;ptrs[3]=b.convolved;
      for(unsigned i=0;i<4;i++)memcpy(values[i],&ptrs[i],8);
      memcpy(values[4],&rows,4);memcpy(values[5],&channels,4);memcpy(values[6],&stride,4);
    } else {
      for(unsigned i=0;i<11;i++)memcpy(values[i],&ptrs[i],8);
      memcpy(values[3],&batch,8);memcpy(values[4],&m,8);memcpy(values[5],&k,8);
    }
    const bool small=false;
    uint32_t grid[3]={stage?40:small?32:16,stage?64:small?128:64,stage?3:1},block[3]={256,1,1};
#if defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
    if(arm==1 && stage==0){grid[0]=8;block[0]=512;}
#endif
    size_t count=stage?7:12;
#if defined(LIE_TEST_SSM_BUFFER_STAGES)
    if(arm==1 && stage==0){
      const void *stamps=(void *)(uintptr_t)0x700000000ULL;
      memcpy(values[12],&stamps,sizeof stamps);count=13;
    }
#endif
#define VALID() graph_node(comparison,&b,arm,stage,args,count,grid,block,0)
    assert(VALID());
#if defined(LIE_TEST_SSM_FULL_TOKENS) && LIE_TEST_SSM_FULL_TOKENS
    for(unsigned n=0;n<=8193;++n)if(n!=2048) {
      lie_scm_binding neighbor=b;neighbor.rows=n;
      assert(!graph_node(comparison,&neighbor,arm,stage,args,count,grid,block,0));
      ++refused;
    }
#endif
    for(unsigned arg=0;arg<count;arg++) {
      const size_t bytes=stage&&arg>=4?4:!stage&&arg==11?72:8;
      for(size_t byte=0;byte<bytes;byte++) {
        values[arg][byte]^=1;assert(!VALID());refused++;values[arg][byte]^=1;
      }
      const void *saved=args[arg];args[arg]=NULL;assert(!VALID());refused++;args[arg]=saved;
    }
    for(unsigned i=0;i<3;i++) {
      grid[i]++;assert(!VALID());refused++;grid[i]--;
      block[i]++;assert(!VALID());refused++;block[i]--;
    }
    assert(!graph_node(comparison,&b,arm,stage,args,count-1,grid,block,0));
    assert(!graph_node(comparison,&b,arm,stage,args,count+1,grid,block,0));
    assert(!graph_node(comparison,&b,2,stage,args,count,grid,block,0));
    assert(!graph_node(comparison,&b,arm,2,args,count,grid,block,0));
    assert(!graph_node(comparison,&b,arm,stage,args,count,grid,block,16));
    assert(!graph_node(comparison,&b,arm,stage,NULL,count,grid,block,0));
    assert(!graph_node(comparison,&b,arm,stage,args,count,NULL,block,0));
    assert(!graph_node(comparison,&b,arm,stage,args,count,grid,NULL,0));
    assert(!graph_node(comparison,NULL,arm,stage,args,count,grid,block,0));
    assert(!graph_node(0,&b,arm,stage,args,count,grid,block,0));
    assert(!graph_node(comparison_count+1,&b,arm,stage,args,count,grid,block,0));
    refused+=11;
#undef VALID
  }
  lie_scm_binding bad=b;bad.rows=0;assert(!lie_scm_valid(&bad));
  bad=b;bad.weights=NULL;assert(!lie_scm_valid(&bad));
  bad=b;bad.input=(void *)((uintptr_t)b.qkv+16);assert(!lie_scm_valid(&bad));
  bad=b;bad.convolved=b.qkv;assert(!lie_scm_valid(&bad));
  bad=b;bad.qkv=(void *)(UINTPTR_MAX&~(uintptr_t)15);assert(!lie_scm_valid(&bad));
  bad=b;bad.weights=(void *)((uintptr_t)b.weights+1);assert(!lie_scm_valid(&bad));
  assert(!lie_scm_valid(NULL));refused+=7;
  unsigned edges[3][2]={{2,3},{0,1},{1,2}};
  assert(lie_scm_graph_edges(edges,3));
  for(unsigned i=0;i<3;i++)for(unsigned j=0;j<2;j++) {
    const unsigned old=edges[i][j];edges[i][j]=7;
    assert(!lie_scm_graph_edges(edges,3));refused++;edges[i][j]=old;
  }
  edges[0][0]=0;edges[0][1]=1;assert(!lie_scm_graph_edges(edges,3));refused++;
  assert(!lie_scm_graph_edges(NULL,3));assert(!lie_scm_graph_edges(edges,2));refused+=2;
  unsigned timing[5][2]={{4,5},{2,3},{0,1},{1,2},{3,4}};
  assert(lie_scm_graph_chain(timing,5,6));
  for(unsigned i=0;i<5;i++)for(unsigned j=0;j<2;j++) {
    const unsigned old=timing[i][j];timing[i][j]=8;
    assert(!lie_scm_graph_chain(timing,5,6));refused++;timing[i][j]=old;
  }
  assert(!lie_scm_graph_chain(timing,4,6));
  assert(!lie_scm_graph_chain(timing,5,4));
  assert(!lie_scm_graph_chain(timing,5,7));refused+=3;
  printf("SSM full-ABI graph: exact node arguments, %u refusals, no GPU work\n",refused);
  return 0;
}
