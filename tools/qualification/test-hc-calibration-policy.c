/* SPDX-License-Identifier: MIT */
#include "hc-calibration-policy.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
 unsigned negative=0;
 assert(lie_hc_graph_comparison_valid("a","b",10,4,true,LIE_HC_GRAPH_DISTINCT_VARIANTS));
 assert(lie_hc_graph_comparison_valid("a","b",10,10,true,LIE_HC_GRAPH_DISTINCT_VARIANTS));
 assert(lie_hc_graph_comparison_valid("a","a",10,10,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));
 assert(!lie_hc_graph_comparison_valid("a","a",10,10,true,LIE_HC_GRAPH_DISTINCT_VARIANTS));++negative;
 assert(!lie_hc_graph_comparison_valid("a","b",10,10,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));++negative;
 for(unsigned count=0;count<13;++count)if(count!=10) {
  assert(!lie_hc_graph_comparison_valid("a","a",count,10,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));++negative;
  assert(!lie_hc_graph_comparison_valid("a","a",10,count,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));++negative;
 }
 for(unsigned mode=0;mode<2;++mode) {
  assert(!lie_hc_graph_comparison_valid(NULL,"a",10,10,true,(lie_hc_graph_comparison)mode));++negative;
  assert(!lie_hc_graph_comparison_valid("a",NULL,10,10,true,(lie_hc_graph_comparison)mode));++negative;
  assert(!lie_hc_graph_comparison_valid("","a",10,10,true,(lie_hc_graph_comparison)mode));++negative;
  assert(!lie_hc_graph_comparison_valid("a","",10,10,true,(lie_hc_graph_comparison)mode));++negative;
  assert(!lie_hc_graph_comparison_valid("a",mode?"a":"b",10,10,false,(lie_hc_graph_comparison)mode));++negative;
 }
 assert(!lie_hc_graph_comparison_valid("a","b",10,10,true,(lie_hc_graph_comparison)2));++negative;
 unsigned first[4][2]={{0}},seen=0,warm[4]={0};
 for(unsigned e=0;e<14;++e) {
  unsigned cells=0;
  for(unsigned s=0;s<4;++s) {
   lie_hc_calibration_case p;assert(lie_hc_calibration_case_make(e,s,&p));
   assert(p.epoch==e&&p.slot==s&&p.cell<4&&!(cells&(1u<<p.cell)));cells|=1u<<p.cell;
   assert(p.first<2&&p.timed_graph_replays==16&&p.idle_ms==500);
   assert(p.prewarm_graph_replays==((p.cell&2u)?64u:0u));
   assert(p.private_candidate==((p.cell&1u)!=0));
   if(p.warmup)++warm[p.cell];else ++first[p.cell][p.first];++seen;
  }
  assert(cells==15);
 }
 assert(seen==56);for(unsigned c=0;c<4;++c)assert(warm[c]==2&&first[c][0]==6&&first[c][1]==6);
 lie_hc_calibration_case out;
 assert(!lie_hc_calibration_case_make(14,0,&out));++negative;
 assert(!lie_hc_calibration_case_make(0,4,&out));++negative;
 assert(!lie_hc_calibration_case_make(0,0,NULL));++negative;
 uint16_t w=0x1234,x=0x5678;
 assert(!lie_hc_calibration_fill(NULL,1,&x,1,0));++negative;
 assert(!lie_hc_calibration_fill(&w,1,NULL,1,0));++negative;
 assert(!lie_hc_calibration_fill(&w,1,&x,1,0));++negative;
 assert(w==0x1234&&x==0x5678);
 printf("{\"passed\":true,\"cases\":56,\"rejecting_controls\":%u,\"GPU_used\":false}\n",negative);
 return 0;
}
